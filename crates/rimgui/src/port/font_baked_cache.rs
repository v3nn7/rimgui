// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dynamic per-size font baking cache ported 1:1 from Dear ImGui 1.92
//! (`ImFontBaked` / `ImFontAtlas` dynamic glyph caching).
//!
//! Dear ImGui 1.92 replaced static per-size font atlases with dynamically
//! baked [`FontBaked`] instances keyed by `(font_id, size, density, flags,
//! oversample)`. Glyphs are baked on demand, tracked per frame for LRU
//! eviction, bounded by an explicit byte budget, and compacted when stale or
//! under memory pressure.
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`. Only `core` and `std::collections::HashMap` are used.
//!
//! # Main Types
//!
//! - [`BakedFontKey`] — canonical, quantized, hashable key identifying a
//!   baked font scale/density/configuration slot.
//! - [`BakedGlyphEntry`] — cached glyph record mirroring `ImFontGlyph` plus
//!   atlas footprint and LRU usage metadata.
//! - [`FontBaked`] — single baked size instance mirroring `ImFontBaked` with
//!   flat glyph storage, O(1) fast lookup arrays (`index_advance_x` /
//!   `index_lookup`) covering ASCII and Polish diacritics, and a sparse map
//!   for higher Unicode codepoints.
//! - [`FontBakedCache`] — multi-slot cache orchestrating frame-based LRU
//!   eviction, `get_or_bake`, multi-scale baked slots, ASCII/Polish
//!   pre-warming, fallback font and glyph resolution, memory budget tracking,
//!   and compaction statistics.
//! - [`GlyphBakeProvider`] — trait decoupling cache logic from rasterization,
//!   with [`NullGlyphProvider`] and [`SyntheticGlyphProvider`] built in.

use core::fmt;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Sentinel value stored in [`FontBaked::index_lookup`] for uncached glyphs.
///
/// Mirrors Dear ImGui's `IM_FONT_GLYPH_INDEX_INVALID` (adapted to `u32::MAX`).
pub const INDEX_LOOKUP_INVALID: u32 = u32::MAX;

/// Sentinel `pack_id` indicating a glyph has no packed atlas rectangle
/// (e.g., whitespace or empty fallback).
pub const PACK_ID_INVALID: i32 = -1;

/// Default Unicode replacement character used as primary fallback glyph.
pub const UNICODE_FALLBACK_CHAR: u32 = 0xFFFD;

/// Default Unicode horizontal ellipsis character (`…`).
pub const UNICODE_ELLIPSIS_CHAR: u32 = 0x2026;

/// Highest valid Unicode scalar codepoint (`IM_UNICODE_CODEPOINT_MAX`).
pub const UNICODE_CODEPOINT_MAX: u32 = 0x10_FFFF;

/// First printable ASCII codepoint (`' '`).
pub const ASCII_PRINTABLE_START: u32 = 0x0020;

/// Last printable ASCII codepoint (`'~'`).
pub const ASCII_PRINTABLE_END: u32 = 0x007E;

/// Default size quantization step (in logical pixels) for [`BakedFontKey`].
pub const DEFAULT_SIZE_QUANT_STEP: f32 = 0.5;

/// Default rasterizer density quantization step for [`BakedFontKey`].
pub const DEFAULT_DENSITY_QUANT_STEP: f32 = 0.25;

/// Minimum allowed logical font size when constructing a [`BakedFontKey`].
pub const MIN_FONT_SIZE: f32 = 1.0;

/// Maximum allowed logical font size when constructing a [`BakedFontKey`].
pub const MAX_FONT_SIZE: f32 = 512.0;

/// Minimum allowed rasterizer density (DPI scale factor).
pub const MIN_DENSITY: f32 = 0.25;

/// Maximum allowed rasterizer density (DPI scale factor).
pub const MAX_DENSITY: f32 = 8.0;

/// Default fast-lookup table size covering ASCII, Latin-1 Supplement
/// (including `Ó`/`ó`), Latin Extended-A (all remaining Polish diacritics),
/// and the start of Latin Extended-B.
pub const DEFAULT_FAST_LOOKUP_LIMIT: usize = 0x0250;

/// Default maximum number of concurrently cached [`FontBaked`] slots.
pub const DEFAULT_MAX_BAKED_SLOTS: usize = 32;

/// Default cache memory budget (8 MiB).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 8 * 1024 * 1024;

/// Default soft watermark ratio at which automatic compaction begins.
pub const DEFAULT_SOFT_WATERMARK_RATIO: f32 = 0.85;

/// Default TTL (in frames) before an unused unpinned baked slot is evicted.
pub const DEFAULT_BAKED_UNUSED_TTL_FRAMES: u64 = 120;

/// Default TTL (in frames) before an unused glyph is eligible for trimming.
pub const DEFAULT_GLYPH_UNUSED_TTL_FRAMES: u64 = 300;

/// Maximum number of historical [`CompactionStats`] snapshots retained.
pub const MAX_COMPACTION_HISTORY: usize = 64;

/// All 18 Polish diacritic letters (uppercase and lowercase pairs):
/// `Ą ą Ć ć Ę ę Ł ł Ń ń Ó ó Ś ś Ź ź Ż ż`.
pub const POLISH_DIACRITIC_CHARS: [u32; 18] = [
    0x0104, // Ą
    0x0105, // ą
    0x0106, // Ć
    0x0107, // ć
    0x0118, // Ę
    0x0119, // ę
    0x0141, // Ł
    0x0142, // ł
    0x0143, // Ń
    0x0144, // ń
    0x00D3, // Ó
    0x00F3, // ó
    0x015A, // Ś
    0x015B, // ś
    0x0179, // Ź
    0x017A, // ź
    0x017B, // Ż
    0x017C, // ż
];

/// Commonly needed UI punctuation pre-warmed alongside extended sets.
pub const COMMON_UI_PUNCT_CHARS: [u32; 6] = [
    0x00A0, // No-break space
    0x2013, // En dash
    0x2014, // Em dash
    0x2022, // Bullet
    0x2026, // Horizontal ellipsis
    0xFFFD, // Replacement character
];

// ---------------------------------------------------------------------------
// Quantization helpers
// ---------------------------------------------------------------------------

/// Quantizes `value` to the nearest multiple of `step`, clamped to
/// `[min, max]`, with non-finite values replaced safely and `-0.0` normalized
/// to `+0.0` so bit-level equality and hashing are canonical.
#[inline]
pub fn quantize_value(value: f32, step: f32, min: f32, max: f32) -> f32 {
    let lo = if min.is_finite() { min } else { 0.0 };
    let hi = if max.is_finite() && max >= lo { max } else { lo };
    if !value.is_finite() {
        return normalize_zero(lo);
    }
    let clamped = value.clamp(lo, hi);
    let snapped = if step.is_finite() && step > 0.0 {
        (clamped / step).round() * step
    } else {
        clamped
    };
    normalize_zero(snapped.clamp(lo, hi))
}

/// Normalizes IEEE-754 `-0.0` to `+0.0` so `to_bits()` matches numerical `==`.
#[inline]
pub fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Returns `true` if `cp` is a valid Unicode scalar value (excluding UTF-16
/// surrogates and values above [`UNICODE_CODEPOINT_MAX`]).
#[inline]
pub fn is_valid_codepoint(cp: u32) -> bool {
    cp <= UNICODE_CODEPOINT_MAX && !(0xD800..=0xDFFF).contains(&cp)
}

/// Computes the byte footprint of a packed glyph bitmap.
#[inline]
pub fn calc_bitmap_bytes(width: u16, height: u16, bytes_per_pixel: u8) -> usize {
    (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(bytes_per_pixel as usize)
}

// ---------------------------------------------------------------------------
// BakedFontKey
// ---------------------------------------------------------------------------

/// Canonical, hashable key uniquely identifying a baked font instance.
///
/// Mirrors the key tuple Dear ImGui 1.92 uses to locate an `ImFontBaked` slot
/// inside `ImFont`: logical font ID, quantized size, quantized rasterizer
/// density (DPI scale), builder flags, and oversampling factors.
///
/// Floating-point parameters are stored in quantized, `-0.0`-normalized
/// `u32` IEEE-754 bit patterns so derived `Eq`, `Hash`, and `Ord` are always
/// exact and consistent.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BakedFontKey {
    /// Identifier of the source font family/face.
    pub font_id: u32,
    /// Quantized logical pixel size stored as canonical `f32::to_bits()`.
    pub size_bits: u32,
    /// Quantized rasterizer density (DPI scale) stored as canonical `f32::to_bits()`.
    pub density_bits: u32,
    /// Rasterizer/builder flags affecting glyph outline or hinting.
    pub flags: u32,
    /// Horizontal oversampling factor (clamped to at least 1).
    pub oversample_h: u8,
    /// Vertical oversampling factor (clamped to at least 1).
    pub oversample_v: u8,
}

impl BakedFontKey {
    /// Constructs a key using default quantization steps and `1x1` oversampling.
    #[inline]
    pub fn new(font_id: u32, size: f32) -> Self {
        Self::from_params(
            font_id,
            size,
            1.0,
            0,
            1,
            1,
            DEFAULT_SIZE_QUANT_STEP,
            DEFAULT_DENSITY_QUANT_STEP,
        )
    }

    /// Constructs a key with full quantization and oversampling control.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn from_params(
        font_id: u32,
        size: f32,
        density: f32,
        flags: u32,
        oversample_h: u8,
        oversample_v: u8,
        size_step: f32,
        density_step: f32,
    ) -> Self {
        let q_size = quantize_value(size, size_step, MIN_FONT_SIZE, MAX_FONT_SIZE);
        let q_density = quantize_value(density, density_step, MIN_DENSITY, MAX_DENSITY);
        Self {
            font_id,
            size_bits: q_size.to_bits(),
            density_bits: q_density.to_bits(),
            flags,
            oversample_h: oversample_h.max(1),
            oversample_v: oversample_v.max(1),
        }
    }

    /// Returns a copy of this key with a different font ID.
    #[inline]
    pub fn with_font_id(self, font_id: u32) -> Self {
        Self { font_id, ..self }
    }

    /// Returns a copy of this key with a different quantized size.
    #[inline]
    pub fn with_size(self, size: f32, size_step: f32) -> Self {
        let q_size = quantize_value(size, size_step, MIN_FONT_SIZE, MAX_FONT_SIZE);
        Self {
            size_bits: q_size.to_bits(),
            ..self
        }
    }

    /// Returns a copy of this key with a different quantized rasterizer density.
    #[inline]
    pub fn with_density(self, density: f32, density_step: f32) -> Self {
        let q_density = quantize_value(density, density_step, MIN_DENSITY, MAX_DENSITY);
        Self {
            density_bits: q_density.to_bits(),
            ..self
        }
    }

    /// Returns a copy of this key with different rasterizer flags.
    #[inline]
    pub fn with_flags(self, flags: u32) -> Self {
        Self { flags, ..self }
    }

    /// Returns a copy of this key with different oversampling factors.
    #[inline]
    pub fn with_oversample(self, oversample_h: u8, oversample_v: u8) -> Self {
        Self {
            oversample_h: oversample_h.max(1),
            oversample_v: oversample_v.max(1),
            ..self
        }
    }

    /// Decodes the quantized logical pixel size.
    #[inline]
    pub fn size(&self) -> f32 {
        f32::from_bits(self.size_bits)
    }

    /// Decodes the quantized rasterizer density.
    #[inline]
    pub fn density(&self) -> f32 {
        f32::from_bits(self.density_bits)
    }

    /// Returns the effective rasterized pixel size (`size * density`).
    #[inline]
    pub fn effective_pixel_size(&self) -> f32 {
        self.size() * self.density()
    }

    /// Returns `true` if `other` belongs to the same font face and compatible
    /// rasterization configuration (ignoring size).
    #[inline]
    pub fn same_style(&self, other: &Self) -> bool {
        self.font_id == other.font_id
            && self.density_bits == other.density_bits
            && self.flags == other.flags
            && self.oversample_h == other.oversample_h
            && self.oversample_v == other.oversample_v
    }
}

impl Default for BakedFontKey {
    fn default() -> Self {
        Self::new(0, 13.0)
    }
}

impl fmt::Display for BakedFontKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BakedFontKey(font={}, size={:.2}, density={:.2}, flags=0x{:x}, os={}x{})",
            self.font_id,
            self.size(),
            self.density(),
            self.flags,
            self.oversample_h,
            self.oversample_v
        )
    }
}

// ---------------------------------------------------------------------------
// Glyph baking input / status / provider trait
// ---------------------------------------------------------------------------

/// Describes how a glyph lookup in [`FontBakedCache`] was resolved.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GlyphResolveStatus {
    /// Glyph was already present in the target [`FontBaked`] slot.
    CacheHit,
    /// Glyph was freshly baked into the target [`FontBaked`] slot.
    Baked,
    /// Glyph was resolved from a secondary fallback font in the font chain.
    FallbackFont,
    /// Glyph was resolved to a fallback character inside the target font
    /// (e.g., `U+FFFD`, `'?'`, or `' '`).
    FallbackGlyph,
    /// No glyph could be baked or resolved; a zero-bitmap placeholder was returned.
    Missing,
}

impl GlyphResolveStatus {
    /// Returns `true` if the lookup matched a real glyph for the requested
    /// codepoint (either from cache or newly baked).
    #[inline]
    pub fn is_exact(self) -> bool {
        matches!(self, Self::CacheHit | Self::Baked)
    }

    /// Returns `true` if resolution required falling back to another font or glyph.
    #[inline]
    pub fn is_fallback(self) -> bool {
        matches!(self, Self::FallbackFont | Self::FallbackGlyph)
    }
}

/// Metrics returned by a [`GlyphBakeProvider`] when baking a glyph on demand.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BakedGlyphMetrics {
    /// Horizontal pen advance in logical pixels.
    pub advance_x: f32,
    /// Bearing/quad bounds relative to the glyph origin `(x, baseline)`.
    pub x0: f32,
    /// Top Y offset relative to the line top.
    pub y0: f32,
    /// Right X offset relative to the glyph origin.
    pub x1: f32,
    /// Bottom Y offset relative to the line top.
    pub y1: f32,
    /// Atlas UV left coordinate `[0.0, 1.0]`.
    pub u0: f32,
    /// Atlas UV top coordinate `[0.0, 1.0]`.
    pub v0: f32,
    /// Atlas UV right coordinate `[0.0, 1.0]`.
    pub u1: f32,
    /// Atlas UV bottom coordinate `[0.0, 1.0]`.
    pub v1: f32,
    /// Assigned atlas pack identifier, or [`PACK_ID_INVALID`] if invisible.
    pub pack_id: i32,
    /// Rasterized bitmap width in atlas pixels.
    pub bitmap_w: u16,
    /// Rasterized bitmap height in atlas pixels.
    pub bitmap_h: u16,
    /// Bytes per pixel (`1` for Alpha8, `4` for Rgba32, `0` for invisible).
    pub bytes_per_pixel: u8,
    /// Whether the glyph contains embedded color channels (e.g., emoji).
    pub colored: bool,
    /// Whether the glyph produces visible geometry/pixels.
    pub visible: bool,
}

impl Default for BakedGlyphMetrics {
    fn default() -> Self {
        Self {
            advance_x: 0.0,
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            u0: 0.0,
            v0: 0.0,
            u1: 0.0,
            v1: 0.0,
            pack_id: PACK_ID_INVALID,
            bitmap_w: 0,
            bitmap_h: 0,
            bytes_per_pixel: 0,
            colored: false,
            visible: false,
        }
    }
}

/// Basic vertical font metrics returned when initializing a [`FontBaked`] slot.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FontVerticalMetrics {
    /// Distance from baseline to top of tallest glyph (positive upward).
    pub ascent: f32,
    /// Distance from baseline to bottom of lowest descender (negative downward).
    pub descent: f32,
    /// Recommended line-to-line vertical spacing.
    pub line_height: f32,
}

impl FontVerticalMetrics {
    /// Constructs metrics from font size with typical sans-serif proportions
    /// (ascent ~0.80, descent ~-0.20, line height 1.0).
    #[inline]
    pub fn from_size(size: f32) -> Self {
        let s = if size.is_finite() && size > 0.0 { size } else { 13.0 };
        let ascent = s * 0.8;
        let descent = -s * 0.2;
        Self {
            ascent,
            descent,
            line_height: ascent - descent,
        }
    }
}

impl Default for FontVerticalMetrics {
    fn default() -> Self {
        Self::from_size(13.0)
    }
}

/// Callback trait used by [`FontBakedCache`] to query vertical metrics and
/// rasterize individual glyphs on demand.
///
/// Decouples cache management from the underlying font backend (`stb_truetype`,
/// FreeType, or deterministic synthetic providers for tests).
pub trait GlyphBakeProvider {
    /// Returns vertical metrics for the given baked font key.
    fn font_metrics(&self, key: BakedFontKey) -> FontVerticalMetrics {
        FontVerticalMetrics::from_size(key.size())
    }

    /// Returns `true` if the provider can supply a glyph for `codepoint` in
    /// the given font/size slot.
    fn has_glyph(&self, key: BakedFontKey, codepoint: u32) -> bool {
        self.bake_glyph(key, codepoint).is_some()
    }

    /// Attempts to bake `codepoint` for `key`. Returns `None` if the font does
    /// not contain the glyph.
    fn bake_glyph(&self, key: BakedFontKey, codepoint: u32) -> Option<BakedGlyphMetrics>;
}

/// Provider that contains no glyphs; useful for testing fallback/missing paths.
#[derive(Copy, Clone, Debug, Default)]
pub struct NullGlyphProvider;

impl GlyphBakeProvider for NullGlyphProvider {
    fn has_glyph(&self, _key: BakedFontKey, _codepoint: u32) -> bool {
        false
    }

    fn bake_glyph(&self, _key: BakedFontKey, _codepoint: u32) -> Option<BakedGlyphMetrics> {
        None
    }
}

/// Deterministic procedural glyph provider supporting ASCII, Polish diacritics,
/// common UI punctuation, and configurable per-font coverage ranges.
///
/// Ideal for unit tests, headless tools, and pre-warming benchmarks without
/// needing external TTF files.
#[derive(Clone, Debug)]
pub struct SyntheticGlyphProvider {
    /// Width ratio relative to logical font size for average characters.
    pub width_ratio: f32,
    /// Bytes per pixel emitted for visible glyphs (`1` = Alpha8, `4` = Rgba32).
    pub bytes_per_pixel: u8,
    /// Whether font ID `0` supports ASCII printable characters.
    pub support_ascii: bool,
    /// Whether Polish diacritic codepoints are supported.
    pub support_polish: bool,
    /// Whether common UI punctuation codepoints are supported.
    pub support_punct: bool,
    /// Optional explicit per-font codepoint ranges `(font_id, start, end_inclusive)`.
    pub extra_ranges: Vec<(u32, u32, u32)>,
    /// Optional font IDs that only serve their `extra_ranges` (useful for testing
    /// fallback chains).
    pub restricted_fonts: Vec<u32>,
    /// Optional font IDs marked as color emoji/symbol fonts.
    pub color_fonts: Vec<u32>,
}

impl Default for SyntheticGlyphProvider {
    fn default() -> Self {
        Self {
            width_ratio: 0.55,
            bytes_per_pixel: 1,
            support_ascii: true,
            support_polish: true,
            support_punct: true,
            extra_ranges: Vec::new(),
            restricted_fonts: Vec::new(),
            color_fonts: Vec::new(),
        }
    }
}

impl SyntheticGlyphProvider {
    /// Creates a provider supporting ASCII, Polish, and common UI punctuation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a provider with ASCII only (no Polish or punctuation).
    pub fn ascii_only() -> Self {
        Self {
            support_polish: false,
            support_punct: false,
            ..Self::default()
        }
    }

    /// Restricts `font_id` so it only serves explicitly registered `extra_ranges`.
    pub fn restrict_font(&mut self, font_id: u32) -> &mut Self {
        if !self.restricted_fonts.contains(&font_id) {
            self.restricted_fonts.push(font_id);
        }
        self
    }

    /// Adds an inclusive codepoint range served by `font_id`.
    pub fn add_range(&mut self, font_id: u32, start: u32, end_inclusive: u32) -> &mut Self {
        self.extra_ranges.push((font_id, start, end_inclusive));
        self
    }

    /// Marks a font ID as emitting colored RGBA32 glyphs.
    pub fn mark_color_font(&mut self, font_id: u32) -> &mut Self {
        if !self.color_fonts.contains(&font_id) {
            self.color_fonts.push(font_id);
        }
        self
    }

    /// Checks whether `font_id` covers `codepoint`.
    pub fn covers(&self, font_id: u32, codepoint: u32) -> bool {
        if !is_valid_codepoint(codepoint) {
            return false;
        }
        for &(fid, lo, hi) in &self.extra_ranges {
            if fid == font_id && codepoint >= lo && codepoint <= hi {
                return true;
            }
        }
        if self.restricted_fonts.contains(&font_id) {
            return false;
        }
        if self.support_ascii && (ASCII_PRINTABLE_START..=ASCII_PRINTABLE_END).contains(&codepoint) {
            return true;
        }
        if self.support_polish && POLISH_DIACRITIC_CHARS.contains(&codepoint) {
            return true;
        }
        if self.support_punct && COMMON_UI_PUNCT_CHARS.contains(&codepoint) {
            return true;
        }
        false
    }

    fn advance_factor(cp: u32) -> f32 {
        match char::from_u32(cp) {
            Some(' ' | '\u{00A0}') => 0.55,
            Some('i' | 'l' | '!' | '.' | ',' | ':' | ';' | '|') => 0.5,
            Some('m' | 'w' | 'M' | 'W') => 1.35,
            Some('\u{2014}' | '\u{2026}') => 1.4,
            Some('Ł' | 'Ą' | 'Ę') => 1.1,
            Some('A'..='Z') => 1.1,
            _ => 1.0,
        }
    }
}

impl GlyphBakeProvider for SyntheticGlyphProvider {
    fn font_metrics(&self, key: BakedFontKey) -> FontVerticalMetrics {
        FontVerticalMetrics::from_size(key.size())
    }

    fn has_glyph(&self, key: BakedFontKey, codepoint: u32) -> bool {
        self.covers(key.font_id, codepoint)
    }

    fn bake_glyph(&self, key: BakedFontKey, codepoint: u32) -> Option<BakedGlyphMetrics> {
        if !self.covers(key.font_id, codepoint) {
            return None;
        }
        let size = key.size();
        let density = key.density();
        let factor = Self::advance_factor(codepoint);
        let advance_x = (size * self.width_ratio * factor).max(1.0);
        let is_space = codepoint == 0x0020 || codepoint == 0x00A0;
        if is_space {
            return Some(BakedGlyphMetrics {
                advance_x,
                visible: false,
                pack_id: PACK_ID_INVALID,
                bytes_per_pixel: 0,
                ..BakedGlyphMetrics::default()
            });
        }

        let is_color = self.color_fonts.contains(&key.font_id);
        let bpp = if is_color { 4 } else { self.bytes_per_pixel.max(1) };
        let logical_w = (advance_x * 0.85).max(1.0);
        let logical_h = (size * 0.75).max(1.0);
        let px_w = (logical_w * density * (key.oversample_h as f32))
            .ceil()
            .clamp(1.0, u16::MAX as f32) as u16;
        let px_h = (logical_h * density * (key.oversample_v as f32))
            .ceil()
            .clamp(1.0, u16::MAX as f32) as u16;

        // Deterministic synthetic UV tile inside a virtual 1024x1024 atlas.
        let slot = codepoint % 1024;
        let col = (slot % 32) as f32;
        let row = (slot / 32) as f32;
        let tile = 1.0 / 32.0;

        let metrics = self.font_metrics(key);
        let y0 = metrics.ascent - logical_h;
        let y1 = metrics.ascent;
        let x0 = (advance_x - logical_w) * 0.5;
        let x1 = x0 + logical_w;

        Some(BakedGlyphMetrics {
            advance_x,
            x0,
            y0,
            x1,
            y1,
            u0: col * tile,
            v0: row * tile,
            u1: (col + 0.75) * tile,
            v1: (row + 0.75) * tile,
            pack_id: (codepoint & 0x7FFF) as i32,
            bitmap_w: px_w,
            bitmap_h: px_h,
            bytes_per_pixel: bpp,
            colored: is_color,
            visible: true,
        })
    }
}

// ---------------------------------------------------------------------------
// BakedGlyphEntry (ImFontGlyph mirror)
// ---------------------------------------------------------------------------

/// A single cached glyph record inside a [`FontBaked`] slot.
///
/// Mirrors Dear ImGui's `ImFontGlyph` layout with added bookkeeping for atlas
/// memory accounting, fallback provenance, and frame-based LRU eviction.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BakedGlyphEntry {
    /// Unicode codepoint represented by this entry.
    pub codepoint: u32,
    /// Horizontal cursor advance in logical pixels.
    pub advance_x: f32,
    /// Left quad offset relative to pen position.
    pub x0: f32,
    /// Top quad offset relative to line top.
    pub y0: f32,
    /// Right quad offset relative to pen position.
    pub x1: f32,
    /// Bottom quad offset relative to line top.
    pub y1: f32,
    /// Atlas UV left coordinate.
    pub u0: f32,
    /// Atlas UV top coordinate.
    pub v0: f32,
    /// Atlas UV right coordinate.
    pub u1: f32,
    /// Atlas UV bottom coordinate.
    pub v1: f32,
    /// Pack identifier inside the font atlas, or [`PACK_ID_INVALID`].
    pub pack_id: i32,
    /// Rasterized bitmap width in atlas pixels.
    pub bitmap_w: u16,
    /// Rasterized bitmap height in atlas pixels.
    pub bitmap_h: u16,
    /// Atlas pixel stride (`1` = Alpha8, `4` = Rgba32, `0` = invisible).
    pub bytes_per_pixel: u8,
    /// Whether this glyph contains embedded color information.
    pub colored: bool,
    /// Whether this glyph produces visible pixels.
    pub visible: bool,
    /// Whether this entry was resolved via a fallback font or character.
    pub is_fallback: bool,
    /// Source font ID that supplied the glyph bitmap/metrics.
    pub source_font_id: u32,
    /// Most recent frame number during which this glyph was accessed.
    pub last_used_frame: u64,
    /// Cumulative access count for diagnostics and hotness inspection.
    pub access_count: u64,
}

impl Default for BakedGlyphEntry {
    fn default() -> Self {
        Self::empty(0, 0.0, 0, 0)
    }
}

impl BakedGlyphEntry {
    /// Constructs an invisible placeholder entry with zero bitmap footprint.
    #[inline]
    pub fn empty(codepoint: u32, advance_x: f32, source_font_id: u32, frame: u64) -> Self {
        Self {
            codepoint,
            advance_x,
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            u0: 0.0,
            v0: 0.0,
            u1: 0.0,
            v1: 0.0,
            pack_id: PACK_ID_INVALID,
            bitmap_w: 0,
            bitmap_h: 0,
            bytes_per_pixel: 0,
            colored: false,
            visible: false,
            is_fallback: false,
            source_font_id,
            last_used_frame: frame,
            access_count: 1,
        }
    }

    /// Constructs a visible/invisible entry from provider [`BakedGlyphMetrics`].
    #[inline]
    pub fn from_metrics(
        codepoint: u32,
        metrics: BakedGlyphMetrics,
        source_font_id: u32,
        is_fallback: bool,
        frame: u64,
    ) -> Self {
        let visible = metrics.visible && metrics.x1 > metrics.x0 && metrics.y1 > metrics.y0;
        let bpp = if visible { metrics.bytes_per_pixel } else { 0 };
        let (bw, bh) = if visible {
            (metrics.bitmap_w, metrics.bitmap_h)
        } else {
            (0, 0)
        };
        Self {
            codepoint,
            advance_x: metrics.advance_x,
            x0: metrics.x0,
            y0: metrics.y0,
            x1: metrics.x1,
            y1: metrics.y1,
            u0: metrics.u0,
            v0: metrics.v0,
            u1: metrics.u1,
            v1: metrics.v1,
            pack_id: if visible { metrics.pack_id } else { PACK_ID_INVALID },
            bitmap_w: bw,
            bitmap_h: bh,
            bytes_per_pixel: bpp,
            colored: metrics.colored,
            visible,
            is_fallback,
            source_font_id,
            last_used_frame: frame,
            access_count: 1,
        }
    }

    /// Returns the atlas bitmap memory footprint in bytes.
    #[inline]
    pub fn bitmap_bytes(&self) -> usize {
        if !self.visible {
            0
        } else {
            calc_bitmap_bytes(self.bitmap_w, self.bitmap_h, self.bytes_per_pixel)
        }
    }

    /// Returns the logical quad width (`x1 - x0`).
    #[inline]
    pub fn rect_width(&self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    /// Returns the logical quad height (`y1 - y0`).
    #[inline]
    pub fn rect_height(&self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    /// Returns the UV horizontal span (`u1 - u0`).
    #[inline]
    pub fn uv_width(&self) -> f32 {
        self.u1 - self.u0
    }

    /// Returns the UV vertical span (`v1 - v0`).
    #[inline]
    pub fn uv_height(&self) -> f32 {
        self.v1 - self.v0
    }

    /// Returns `true` if UV coordinates are finite and lie within `[0.0, 1.0]`.
    #[inline]
    pub fn has_valid_uv(&self) -> bool {
        let coords = [self.u0, self.v0, self.u1, self.v1];
        if !coords.iter().all(|c| c.is_finite() && *c >= 0.0 && *c <= 1.0) {
            return false;
        }
        !self.visible || (self.u1 >= self.u0 && self.v1 >= self.v0)
    }

    /// Returns `true` if all spatial bounds and advance values are finite and
    /// non-inverted.
    #[inline]
    pub fn has_valid_bounds(&self) -> bool {
        self.advance_x.is_finite()
            && self.advance_x >= 0.0
            && self.x0.is_finite()
            && self.y0.is_finite()
            && self.x1.is_finite()
            && self.y1.is_finite()
            && self.x1 >= self.x0
            && self.y1 >= self.y0
    }

    /// Updates LRU metadata for an access on `frame`.
    #[inline]
    pub fn touch(&mut self, frame: u64) {
        if frame > self.last_used_frame {
            self.last_used_frame = frame;
        }
        self.access_count = self.access_count.saturating_add(1);
    }

    /// Returns a copy with geometric metrics scaled by `scale` (preserving UVs
    /// and bitmap footprint). Useful for smooth temporary rendering from a
    /// nearest baked scale slot.
    #[inline]
    pub fn scaled(&self, scale: f32) -> Self {
        let s = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        Self {
            advance_x: self.advance_x * s,
            x0: self.x0 * s,
            y0: self.y0 * s,
            x1: self.x1 * s,
            y1: self.y1 * s,
            ..*self
        }
    }
}

// ---------------------------------------------------------------------------
// FontBaked (ImFontBaked mirror)
// ---------------------------------------------------------------------------

/// Dynamically baked font instance for a single [`BakedFontKey`].
///
/// Mirrors Dear ImGui 1.92's `ImFontBaked`:
/// - Flat `glyphs: Vec<BakedGlyphEntry>` storage.
/// - O(1) lookup tables (`index_advance_x` and `index_lookup`) covering
///   codepoints `0..fast_lookup_limit` (by default `0x0250`, spanning ASCII,
///   Latin-1 Supplement, and all Polish Latin Extended-A characters).
/// - Sparse `HashMap<u32, usize>` for codepoints `>= fast_lookup_limit`.
/// - Cached fallback glyph index and per-slot LRU/stats counters.
#[derive(Clone, Debug)]
pub struct FontBaked {
    /// Canonical key describing this baked size/density/style slot.
    pub key: BakedFontKey,
    /// Monotonic slot identifier unique within the owning [`FontBakedCache`].
    pub baked_id: u32,
    /// Owner font ID (`key.font_id`).
    pub owner_font_id: u32,
    /// Quantized logical pixel size (`key.size()`).
    pub size: f32,
    /// Quantized rasterizer density (`key.density()`).
    pub rasterizer_density: f32,
    /// Distance from baseline to top of tallest glyph.
    pub ascent: f32,
    /// Distance from baseline to bottom of lowest descender (negative).
    pub descent: f32,
    /// Recommended line-to-line vertical height.
    pub line_height: f32,
    /// Fallback horizontal advance used when no glyph or fallback is available.
    pub fallback_advance_x: f32,
    /// Primary fallback codepoint for this slot.
    pub fallback_char: u32,
    /// Horizontal ellipsis codepoint for text truncation.
    pub ellipsis_char: u32,
    /// Cached index into `glyphs` for `fallback_char`, if loaded.
    pub fallback_glyph_index: Option<usize>,
    /// Most recent frame during which any glyph was loaded/baked into this slot.
    pub last_load_frame: u64,
    /// Most recent frame during which this slot was queried or used.
    pub last_used_frame: u64,
    /// If `true`, lookups will not substitute `fallback_char`.
    pub load_no_fallback: bool,
    /// If `true`, slot is pinned and excluded from automatic LRU eviction.
    pub pinned: bool,
    /// Upper bound (exclusive) of the O(1) flat lookup tables.
    fast_lookup_limit: usize,
    /// Flat glyph storage indexed by glyph index.
    glyphs: Vec<BakedGlyphEntry>,
    /// O(1) advance cache for codepoints `< fast_lookup_limit`.
    index_advance_x: Vec<f32>,
    /// O(1) glyph index lookup for codepoints `< fast_lookup_limit`.
    index_lookup: Vec<u32>,
    /// Sparse lookup map for codepoints `>= fast_lookup_limit`.
    high_codepoint_map: HashMap<u32, usize>,
    /// Cached sum of `glyph.bitmap_bytes()` across `glyphs`.
    glyph_bitmap_bytes: usize,
    /// Per-slot cache hit counter.
    pub cache_hits: u64,
    /// Per-slot cache miss counter.
    pub cache_misses: u64,
    /// Per-slot fallback substitution counter.
    pub fallback_hits: u64,
    /// Per-slot cumulative evicted glyph count.
    pub evicted_glyph_count: u64,
}

impl FontBaked {
    /// Creates a new empty [`FontBaked`] instance.
    pub fn new(
        baked_id: u32,
        key: BakedFontKey,
        metrics: FontVerticalMetrics,
        fast_lookup_limit: usize,
        fallback_char: u32,
        current_frame: u64,
    ) -> Self {
        let size = key.size();
        let fallback_advance_x = (size * 0.55).max(1.0);
        let limit = fast_lookup_limit.max(ASCII_PRINTABLE_END as usize + 1);
        Self {
            key,
            baked_id,
            owner_font_id: key.font_id,
            size,
            rasterizer_density: key.density(),
            ascent: metrics.ascent,
            descent: metrics.descent,
            line_height: metrics.line_height.max(1.0),
            fallback_advance_x,
            fallback_char,
            ellipsis_char: UNICODE_ELLIPSIS_CHAR,
            fallback_glyph_index: None,
            last_load_frame: current_frame,
            last_used_frame: current_frame,
            load_no_fallback: false,
            pinned: false,
            fast_lookup_limit: limit,
            glyphs: Vec::new(),
            index_advance_x: Vec::new(),
            index_lookup: Vec::new(),
            high_codepoint_map: HashMap::new(),
            glyph_bitmap_bytes: 0,
            cache_hits: 0,
            cache_misses: 0,
            fallback_hits: 0,
            evicted_glyph_count: 0,
        }
    }

    /// Returns the exclusive upper bound for the flat O(1) lookup arrays.
    #[inline]
    pub fn fast_lookup_limit(&self) -> usize {
        self.fast_lookup_limit
    }

    /// Returns the number of cached glyphs in this slot.
    #[inline]
    pub fn glyph_count(&self) -> usize {
        self.glyphs.len()
    }

    /// Returns `true` if no glyphs are currently cached in this slot.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }

    /// Returns a slice of all cached glyphs.
    #[inline]
    pub fn glyphs(&self) -> &[BakedGlyphEntry] {
        &self.glyphs
    }

    /// Returns the sum of rasterized atlas bitmap bytes owned by this slot.
    #[inline]
    pub fn bitmap_memory_bytes(&self) -> usize {
        self.glyph_bitmap_bytes
    }

    /// Returns the estimated CPU-side storage overhead for glyph records and
    /// lookup tables.
    #[inline]
    pub fn table_memory_bytes(&self) -> usize {
        self.glyphs
            .len()
            .saturating_mul(core::mem::size_of::<BakedGlyphEntry>())
            .saturating_add(
                self.index_advance_x
                    .len()
                    .saturating_mul(core::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.index_lookup
                    .len()
                    .saturating_mul(core::mem::size_of::<u32>()),
            )
            .saturating_add(self.high_codepoint_map.len().saturating_mul(
                core::mem::size_of::<u32>() + core::mem::size_of::<usize>(),
            ))
    }

    /// Returns the total memory footprint tracked for this baked slot
    /// (atlas bitmap bytes + glyph/lookup table bytes).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.glyph_bitmap_bytes.saturating_add(self.table_memory_bytes())
    }

    /// Updates `last_used_frame` if `frame` is newer.
    #[inline]
    pub fn touch(&mut self, frame: u64) {
        if frame > self.last_used_frame {
            self.last_used_frame = frame;
        }
    }

    /// Returns how many frames have elapsed since this slot was last used.
    #[inline]
    pub fn age_in_frames(&self, current_frame: u64) -> u64 {
        current_frame.saturating_sub(self.last_used_frame)
    }

    /// Clears all baked glyphs and lookup tables while preserving vertical
    /// metrics and slot identity (mirrors `ImFontBaked::ClearOutputData`).
    pub fn clear_output_data(&mut self) {
        self.glyphs.clear();
        self.index_advance_x.clear();
        self.index_lookup.clear();
        self.high_codepoint_map.clear();
        self.fallback_glyph_index = None;
        self.glyph_bitmap_bytes = 0;
    }

    /// Looks up the glyph index for `codepoint` without fallback substitution.
    #[inline]
    pub fn find_glyph_index(&self, codepoint: u32) -> Option<usize> {
        let cp = codepoint as usize;
        if cp < self.fast_lookup_limit {
            let idx = *self.index_lookup.get(cp)?;
            if idx == INDEX_LOOKUP_INVALID {
                None
            } else {
                Some(idx as usize)
            }
        } else {
            self.high_codepoint_map.get(&codepoint).copied()
        }
    }

    /// Returns `true` if `codepoint` is currently loaded in this slot.
    #[inline]
    pub fn is_glyph_loaded(&self, codepoint: u32) -> bool {
        self.find_glyph_index(codepoint).is_some()
    }

    /// Finds a glyph entry without fallback substitution.
    #[inline]
    pub fn find_glyph_no_fallback(&self, codepoint: u32) -> Option<&BakedGlyphEntry> {
        let idx = self.find_glyph_index(codepoint)?;
        self.glyphs.get(idx)
    }

    /// Finds a mutable glyph entry without fallback substitution.
    #[inline]
    pub fn find_glyph_no_fallback_mut(&mut self, codepoint: u32) -> Option<&mut BakedGlyphEntry> {
        let idx = self.find_glyph_index(codepoint)?;
        self.glyphs.get_mut(idx)
    }

    /// Finds a glyph entry, falling back to `fallback_glyph_index` unless
    /// `load_no_fallback` is set (mirrors `ImFontBaked::FindGlyph`).
    #[inline]
    pub fn find_glyph(&self, codepoint: u32) -> Option<&BakedGlyphEntry> {
        if let Some(entry) = self.find_glyph_no_fallback(codepoint) {
            return Some(entry);
        }
        if !self.load_no_fallback {
            if let Some(fb_idx) = self.fallback_glyph_index {
                return self.glyphs.get(fb_idx);
            }
        }
        None
    }

    /// Finds a mutable glyph entry, falling back to `fallback_glyph_index`
    /// unless `load_no_fallback` is set.
    #[inline]
    pub fn find_glyph_mut(&mut self, codepoint: u32) -> Option<&mut BakedGlyphEntry> {
        if let Some(idx) = self.find_glyph_index(codepoint) {
            return self.glyphs.get_mut(idx);
        }
        if !self.load_no_fallback {
            if let Some(fb_idx) = self.fallback_glyph_index {
                return self.glyphs.get_mut(fb_idx);
            }
        }
        None
    }

    /// Returns the cached horizontal advance for `codepoint` in O(1) time.
    ///
    /// Mirrors `ImFontBaked::GetCharAdvance`.
    #[inline]
    pub fn get_char_advance(&self, codepoint: u32) -> f32 {
        let cp = codepoint as usize;
        if cp < self.index_advance_x.len() {
            let adv = self.index_advance_x[cp];
            if adv >= 0.0 {
                return adv;
            }
        } else if let Some(&idx) = self.high_codepoint_map.get(&codepoint) {
            if let Some(g) = self.glyphs.get(idx) {
                return g.advance_x;
            }
        }
        self.fallback_advance_x
    }

    /// Inserts or replaces a glyph entry and keeps lookup tables, cached
    /// fallback index, and bitmap byte totals synchronized.
    pub fn insert_glyph(&mut self, entry: BakedGlyphEntry) -> usize {
        let cp = entry.codepoint;
        let new_bitmap_bytes = entry.bitmap_bytes();
        let entry_frame = entry.last_used_frame;

        let idx = if let Some(existing) = self.find_glyph_index(cp) {
            let old_bytes = self.glyphs[existing].bitmap_bytes();
            self.glyph_bitmap_bytes = self
                .glyph_bitmap_bytes
                .saturating_sub(old_bytes)
                .saturating_add(new_bitmap_bytes);
            self.glyphs[existing] = entry;
            existing
        } else {
            let new_idx = self.glyphs.len();
            self.glyphs.push(entry);
            self.glyph_bitmap_bytes = self.glyph_bitmap_bytes.saturating_add(new_bitmap_bytes);
            new_idx
        };

        self.set_lookup_entry(cp, idx, self.glyphs[idx].advance_x);
        if cp == self.fallback_char {
            self.fallback_glyph_index = Some(idx);
            self.fallback_advance_x = self.glyphs[idx].advance_x;
        }
        if entry_frame > self.last_load_frame {
            self.last_load_frame = entry_frame;
        }
        if entry_frame > self.last_used_frame {
            self.last_used_frame = entry_frame;
        }
        idx
    }

    /// Removes the glyph for `codepoint` using swap-remove and repairs lookup
    /// tables and `fallback_glyph_index` in O(1) time.
    pub fn remove_glyph(&mut self, codepoint: u32) -> Option<BakedGlyphEntry> {
        let idx = self.find_glyph_index(codepoint)?;
        let removed = self.glyphs.swap_remove(idx);
        self.glyph_bitmap_bytes = self.glyph_bitmap_bytes.saturating_sub(removed.bitmap_bytes());
        self.clear_lookup_entry(codepoint);

        let last_idx = self.glyphs.len();
        if idx < last_idx {
            let moved_cp = self.glyphs[idx].codepoint;
            let moved_adv = self.glyphs[idx].advance_x;
            self.set_lookup_entry(moved_cp, idx, moved_adv);
            if self.fallback_glyph_index == Some(last_idx) {
                self.fallback_glyph_index = Some(idx);
            }
        }
        if codepoint == self.fallback_char {
            self.fallback_glyph_index = None;
        }
        Some(removed)
    }

    /// Rebuilds the flat `index_lookup` / `index_advance_x` arrays and
    /// `high_codepoint_map` from scratch to match `self.glyphs`, shrinking
    /// unused tail capacity in the flat tables.
    pub fn rebuild_lookup_tables(&mut self) {
        let mut max_fast_cp: Option<usize> = None;
        self.high_codepoint_map.clear();
        self.fallback_glyph_index = None;
        self.glyph_bitmap_bytes = 0;

        for (idx, g) in self.glyphs.iter().enumerate() {
            let cp = g.codepoint as usize;
            if cp < self.fast_lookup_limit {
                max_fast_cp = Some(max_fast_cp.map_or(cp, |m| m.max(cp)));
            } else {
                self.high_codepoint_map.insert(g.codepoint, idx);
            }
            if g.codepoint == self.fallback_char {
                self.fallback_glyph_index = Some(idx);
                self.fallback_advance_x = g.advance_x;
            }
            self.glyph_bitmap_bytes = self.glyph_bitmap_bytes.saturating_add(g.bitmap_bytes());
        }

        let target_len = max_fast_cp.map_or(0, |m| m + 1);
        self.index_lookup.clear();
        self.index_lookup.resize(target_len, INDEX_LOOKUP_INVALID);
        self.index_advance_x.clear();
        self.index_advance_x.resize(target_len, -1.0);

        for (idx, g) in self.glyphs.iter().enumerate() {
            let cp = g.codepoint as usize;
            if cp < target_len {
                self.index_lookup[cp] = idx as u32;
                self.index_advance_x[cp] = g.advance_x;
            }
        }

        self.index_lookup.shrink_to_fit();
        self.index_advance_x.shrink_to_fit();
        self.high_codepoint_map.shrink_to_fit();
    }

    /// Evicts glyphs whose `last_used_frame < min_frame`.
    ///
    /// Returns `(evicted_glyph_count, freed_bitmap_bytes)`.
    pub fn evict_unused_glyphs(
        &mut self,
        min_frame: u64,
        protect_fallback: bool,
    ) -> (usize, usize) {
        let mut evicted = 0usize;
        let mut freed_bitmap_bytes = 0usize;
        let mut to_remove = Vec::new();

        for g in &self.glyphs {
            if protect_fallback && g.codepoint == self.fallback_char {
                continue;
            }
            if g.last_used_frame < min_frame {
                to_remove.push(g.codepoint);
            }
        }

        for cp in to_remove {
            if let Some(removed) = self.remove_glyph(cp) {
                evicted += 1;
                freed_bitmap_bytes = freed_bitmap_bytes.saturating_add(removed.bitmap_bytes());
            }
        }

        if evicted > 0 {
            self.evicted_glyph_count = self.evicted_glyph_count.saturating_add(evicted as u64);
            self.rebuild_lookup_tables();
        }
        (evicted, freed_bitmap_bytes)
    }

    /// Evicts up to `max_evict` least-recently-used glyphs (oldest frame first,
    /// breaking ties by lowest access count).
    ///
    /// Returns `(evicted_glyph_count, freed_bytes_total_delta)`.
    pub fn evict_lru_glyphs(
        &mut self,
        max_evict: usize,
        protect_fallback: bool,
    ) -> (usize, usize) {
        if max_evict == 0 || self.glyphs.is_empty() {
            return (0, 0);
        }
        let before = self.memory_bytes();
        let mut candidates: Vec<(u64, u64, u32)> = self
            .glyphs
            .iter()
            .filter(|g| !(protect_fallback && g.codepoint == self.fallback_char))
            .map(|g| (g.last_used_frame, g.access_count, g.codepoint))
            .collect();
        candidates.sort_unstable();

        let mut evicted = 0usize;
        for (_, _, cp) in candidates.into_iter().take(max_evict) {
            if self.remove_glyph(cp).is_some() {
                evicted += 1;
            }
        }
        if evicted > 0 {
            self.evicted_glyph_count = self.evicted_glyph_count.saturating_add(evicted as u64);
            self.rebuild_lookup_tables();
        }
        let after = self.memory_bytes();
        (evicted, before.saturating_sub(after))
    }

    /// Computes total horizontal advance for a UTF-8 string using cached glyphs
    /// (falling back to `fallback_advance_x` for missing characters).
    pub fn measure_text_width(&self, text: &str) -> f32 {
        let mut max_line = 0.0f32;
        let mut cur_line = 0.0f32;
        for ch in text.chars() {
            if ch == '\n' {
                max_line = max_line.max(cur_line);
                cur_line = 0.0;
            } else {
                cur_line += self.get_char_advance(ch as u32);
            }
        }
        max_line.max(cur_line)
    }

    /// Verifies all internal invariants of this [`FontBaked`] slot.
    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.index_lookup.len() != self.index_advance_x.len() {
            return Err(format!(
                "slot {}: index_lookup.len() ({}) != index_advance_x.len() ({})",
                self.baked_id,
                self.index_lookup.len(),
                self.index_advance_x.len()
            ));
        }
        if self.index_lookup.len() > self.fast_lookup_limit {
            return Err(format!(
                "slot {}: lookup table length ({}) exceeds fast_lookup_limit ({})",
                self.baked_id,
                self.index_lookup.len(),
                self.fast_lookup_limit
            ));
        }

        let mut recomputed_bitmap = 0usize;
        let mut seen_codepoints = HashMap::with_capacity(self.glyphs.len());

        for (idx, g) in self.glyphs.iter().enumerate() {
            if seen_codepoints.insert(g.codepoint, idx).is_some() {
                return Err(format!(
                    "slot {}: duplicate glyph entry for U+{:04X}",
                    self.baked_id, g.codepoint
                ));
            }
            if !g.has_valid_bounds() {
                return Err(format!(
                    "slot {}: invalid bounds on glyph U+{:04X}",
                    self.baked_id, g.codepoint
                ));
            }
            if !g.has_valid_uv() {
                return Err(format!(
                    "slot {}: invalid UV on glyph U+{:04X}",
                    self.baked_id, g.codepoint
                ));
            }
            recomputed_bitmap = recomputed_bitmap.saturating_add(g.bitmap_bytes());

            let cp = g.codepoint as usize;
            if cp < self.fast_lookup_limit {
                let Some(&lookup_idx) = self.index_lookup.get(cp) else {
                    return Err(format!(
                        "slot {}: fast lookup missing entry for U+{:04X}",
                        self.baked_id, g.codepoint
                    ));
                };
                if lookup_idx as usize != idx {
                    return Err(format!(
                        "slot {}: index_lookup[{}] = {}, expected {}",
                        self.baked_id, cp, lookup_idx, idx
                    ));
                }
                let adv = self.index_advance_x[cp];
                if (adv - g.advance_x).abs() > 1e-5 {
                    return Err(format!(
                        "slot {}: index_advance_x[{}] = {}, expected {}",
                        self.baked_id, cp, adv, g.advance_x
                    ));
                }
            } else if self.high_codepoint_map.get(&g.codepoint).copied() != Some(idx) {
                return Err(format!(
                    "slot {}: high_codepoint_map mismatch for U+{:04X}",
                    self.baked_id, g.codepoint
                ));
            }
        }

        for (cp, &idx) in self.index_lookup.iter().enumerate() {
            if idx != INDEX_LOOKUP_INVALID {
                let i = idx as usize;
                if i >= self.glyphs.len() || self.glyphs[i].codepoint as usize != cp {
                    return Err(format!(
                        "slot {}: dangling index_lookup[{}] = {}",
                        self.baked_id, cp, idx
                    ));
                }
            } else if self.index_advance_x[cp] >= 0.0 {
                return Err(format!(
                    "slot {}: index_advance_x[{}] set without glyph",
                    self.baked_id, cp
                ));
            }
        }

        for (&cp, &idx) in &self.high_codepoint_map {
            if (cp as usize) < self.fast_lookup_limit {
                return Err(format!(
                    "slot {}: fast codepoint U+{:04X} stored in high_codepoint_map",
                    self.baked_id, cp
                ));
            }
            if idx >= self.glyphs.len() || self.glyphs[idx].codepoint != cp {
                return Err(format!(
                    "slot {}: dangling high_codepoint_map[U+{:04X}] = {}",
                    self.baked_id, cp, idx
                ));
            }
        }

        if let Some(fb_idx) = self.fallback_glyph_index {
            if fb_idx >= self.glyphs.len() || self.glyphs[fb_idx].codepoint != self.fallback_char {
                return Err(format!(
                    "slot {}: invalid fallback_glyph_index {}",
                    self.baked_id, fb_idx
                ));
            }
        } else if seen_codepoints.contains_key(&self.fallback_char) {
            return Err(format!(
                "slot {}: fallback glyph U+{:04X} loaded but fallback_glyph_index is None",
                self.baked_id, self.fallback_char
            ));
        }

        if recomputed_bitmap != self.glyph_bitmap_bytes {
            return Err(format!(
                "slot {}: glyph_bitmap_bytes ({}) != recomputed ({})",
                self.baked_id, self.glyph_bitmap_bytes, recomputed_bitmap
            ));
        }

        Ok(())
    }

    #[inline]
    fn set_lookup_entry(&mut self, codepoint: u32, idx: usize, advance_x: f32) {
        let cp = codepoint as usize;
        if cp < self.fast_lookup_limit {
            if cp >= self.index_lookup.len() {
                let new_len = cp + 1;
                self.index_lookup.resize(new_len, INDEX_LOOKUP_INVALID);
                self.index_advance_x.resize(new_len, -1.0);
            }
            self.index_lookup[cp] = idx as u32;
            self.index_advance_x[cp] = advance_x;
        } else {
            self.high_codepoint_map.insert(codepoint, idx);
        }
    }

    #[inline]
    fn clear_lookup_entry(&mut self, codepoint: u32) {
        let cp = codepoint as usize;
        if cp < self.fast_lookup_limit {
            if cp < self.index_lookup.len() {
                self.index_lookup[cp] = INDEX_LOOKUP_INVALID;
                self.index_advance_x[cp] = -1.0;
            }
        } else {
            self.high_codepoint_map.remove(&codepoint);
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration & Statistics
// ---------------------------------------------------------------------------

/// Configuration governing [`FontBakedCache`] capacity, budgets, and eviction.
#[derive(Clone, Debug, PartialEq)]
pub struct CacheConfig {
    /// Maximum number of concurrently live [`FontBaked`] slots before LRU eviction.
    pub max_baked_slots: usize,
    /// Hard memory budget in bytes (atlas bitmap bytes + lookup table overhead).
    pub max_memory_bytes: usize,
    /// Soft memory ratio (`0.0..=1.0`) that triggers background compaction in
    /// [`FontBakedCache::begin_frame`] when `auto_compact_on_pressure` is true.
    pub soft_memory_watermark_ratio: f32,
    /// Unused frame TTL for unpinned [`FontBaked`] slots.
    pub baked_unused_ttl_frames: u64,
    /// Unused frame TTL for individual glyphs inside live slots.
    pub glyph_unused_ttl_frames: u64,
    /// Size quantization step passed when constructing keys via `make_key`.
    pub size_quant_step: f32,
    /// Density quantization step passed when constructing keys via `make_key`.
    pub density_quant_step: f32,
    /// Exclusive upper bound for each slot's O(1) lookup tables.
    pub fast_lookup_limit: usize,
    /// Ordered fallback characters attempted inside the target font.
    pub fallback_codepoints: Vec<u32>,
    /// Whether `begin_frame` automatically compacts when exceeding the soft watermark.
    pub auto_compact_on_pressure: bool,
    /// Whether individual glyph eviction preserves each slot's `fallback_char`.
    pub protect_fallback_glyphs: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_baked_slots: DEFAULT_MAX_BAKED_SLOTS,
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            soft_memory_watermark_ratio: DEFAULT_SOFT_WATERMARK_RATIO,
            baked_unused_ttl_frames: DEFAULT_BAKED_UNUSED_TTL_FRAMES,
            glyph_unused_ttl_frames: DEFAULT_GLYPH_UNUSED_TTL_FRAMES,
            size_quant_step: DEFAULT_SIZE_QUANT_STEP,
            density_quant_step: DEFAULT_DENSITY_QUANT_STEP,
            fast_lookup_limit: DEFAULT_FAST_LOOKUP_LIMIT,
            fallback_codepoints: vec![UNICODE_FALLBACK_CHAR, b'?' as u32, b' ' as u32],
            auto_compact_on_pressure: true,
            protect_fallback_glyphs: true,
        }
    }
}

impl CacheConfig {
    /// Returns a sanitized copy clamping out-of-range fields safely.
    pub fn sanitized(&self) -> Self {
        let mut cfg = self.clone();
        cfg.max_baked_slots = cfg.max_baked_slots.max(1);
        cfg.soft_memory_watermark_ratio = if cfg.soft_memory_watermark_ratio.is_finite() {
            cfg.soft_memory_watermark_ratio.clamp(0.1, 1.0)
        } else {
            DEFAULT_SOFT_WATERMARK_RATIO
        };
        if !cfg.size_quant_step.is_finite() || cfg.size_quant_step <= 0.0 {
            cfg.size_quant_step = DEFAULT_SIZE_QUANT_STEP;
        }
        if !cfg.density_quant_step.is_finite() || cfg.density_quant_step <= 0.0 {
            cfg.density_quant_step = DEFAULT_DENSITY_QUANT_STEP;
        }
        cfg.fast_lookup_limit = cfg.fast_lookup_limit.max(ASCII_PRINTABLE_END as usize + 1);
        if cfg.fallback_codepoints.is_empty() {
            cfg.fallback_codepoints.push(UNICODE_FALLBACK_CHAR);
        }
        cfg
    }

    /// Returns the soft memory watermark in bytes.
    #[inline]
    pub fn soft_memory_watermark_bytes(&self) -> usize {
        if self.max_memory_bytes == 0 {
            0
        } else {
            ((self.max_memory_bytes as f64) * (self.soft_memory_watermark_ratio as f64)).round()
                as usize
        }
    }
}

/// Statistics describing a single compaction or eviction pass.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactionStats {
    /// Frame number when the compaction ran.
    pub frame: u64,
    /// Number of [`FontBaked`] slots evicted in this pass.
    pub baked_slots_evicted: usize,
    /// Number of individual glyphs evicted across live or dropped slots.
    pub glyphs_evicted: usize,
    /// Total bytes freed in this pass.
    pub bytes_freed: usize,
    /// Number of slot lookup tables rebuilt during this pass.
    pub lookup_tables_rebuilt: usize,
    /// Cache memory footprint before the pass.
    pub memory_before: usize,
    /// Cache memory footprint after the pass.
    pub memory_after: usize,
    /// Whether this pass was triggered by exceeding the memory budget.
    pub triggered_by_budget: bool,
    /// Whether this pass was triggered by exceeding `max_baked_slots`.
    pub triggered_by_slot_limit: bool,
    /// Whether this pass included frame-TTL expiration.
    pub triggered_by_ttl: bool,
}

impl CompactionStats {
    /// Returns `true` if anything was evicted or freed during this pass.
    #[inline]
    pub fn did_work(&self) -> bool {
        self.baked_slots_evicted > 0 || self.glyphs_evicted > 0 || self.bytes_freed > 0
    }

    /// Accumulates another pass into `self`.
    #[inline]
    pub fn merge_from(&mut self, other: &Self) {
        self.frame = self.frame.max(other.frame);
        self.baked_slots_evicted = self
            .baked_slots_evicted
            .saturating_add(other.baked_slots_evicted);
        self.glyphs_evicted = self.glyphs_evicted.saturating_add(other.glyphs_evicted);
        self.bytes_freed = self.bytes_freed.saturating_add(other.bytes_freed);
        self.lookup_tables_rebuilt = self
            .lookup_tables_rebuilt
            .saturating_add(other.lookup_tables_rebuilt);
        self.memory_after = other.memory_after;
        self.triggered_by_budget |= other.triggered_by_budget;
        self.triggered_by_slot_limit |= other.triggered_by_slot_limit;
        self.triggered_by_ttl |= other.triggered_by_ttl;
    }
}

/// Snapshot of runtime counters and memory metrics for [`FontBakedCache`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CacheStats {
    /// Number of currently live [`FontBaked`] slots.
    pub active_baked_slots: usize,
    /// Number of currently pinned [`FontBaked`] slots.
    pub pinned_baked_slots: usize,
    /// Total cached glyphs summed across all live slots.
    pub total_glyphs: usize,
    /// Current tracked memory footprint in bytes.
    pub total_memory_bytes: usize,
    /// Configured hard memory budget in bytes (`0` means unbounded).
    pub memory_budget_bytes: usize,
    /// High-water mark memory footprint in bytes since creation or reset.
    pub peak_memory_bytes: usize,
    /// Ratio `total_memory_bytes / memory_budget_bytes` (`0.0` if unbounded).
    pub budget_utilization: f32,
    /// Total cache hits across all lookups.
    pub cache_hits: u64,
    /// Total cache misses across all lookups.
    pub cache_misses: u64,
    /// Total lookups satisfied via a fallback font or fallback glyph.
    pub fallback_resolutions: u64,
    /// Hit ratio in `[0.0, 1.0]`.
    pub hit_rate: f32,
    /// Total number of on-demand glyph bakes performed.
    pub total_bakes: u64,
    /// Cumulative number of compaction passes executed.
    pub compaction_runs: u64,
    /// Cumulative number of evicted [`FontBaked`] slots.
    pub total_evicted_slots: u64,
    /// Cumulative number of evicted glyphs.
    pub total_evicted_glyphs: u64,
    /// Cumulative bytes freed by eviction and compaction.
    pub total_bytes_freed: u64,
    /// Largest byte count freed in a single compaction pass.
    pub peak_freed_single_run: usize,
    /// Current cache frame number.
    pub current_frame: u64,
    /// Statistics from the most recent compaction pass.
    pub last_compaction: CompactionStats,
}

// ---------------------------------------------------------------------------
// FontBakedCache
// ---------------------------------------------------------------------------

/// Multi-scale dynamic font glyph cache modeled 1:1 on Dear ImGui 1.92's
/// `ImFontBaked` lifecycle.
///
/// Key capabilities:
/// - **Multi-scale slots**: simultaneous baked sizes/densities per font face
///   plus nearest-scale lookup for deferred smooth scaling.
/// - **On-demand baking**: [`Self::get_or_bake`] caches glyphs lazily via a
///   caller-supplied [`GlyphBakeProvider`].
/// - **Fallback resolution**: tries the requested font slot, then the
///   registered per-font fallback chain, then fallback characters (`U+FFFD`,
///   `'?'`, `' '`).
/// - **Pre-warming**: built-in helpers for printable ASCII, all 18 Polish
///   diacritics, UI punctuation, custom ranges, and multi-scale batches.
/// - **Frame-based LRU eviction & memory budgets**: tracks bitmap + table
///   bytes across every slot, evicting stale slots/glyphs and enforcing hard
///   memory limits with detailed [`CompactionStats`].
#[derive(Clone, Debug)]
pub struct FontBakedCache {
    config: CacheConfig,
    slots: Vec<FontBaked>,
    key_to_slot: HashMap<BakedFontKey, usize>,
    fallback_chains: HashMap<u32, Vec<u32>>,
    next_baked_id: u32,
    current_frame: u64,
    total_memory_bytes: usize,
    peak_memory_bytes: usize,
    cache_hits: u64,
    cache_misses: u64,
    fallback_resolutions: u64,
    total_bakes: u64,
    compaction_runs: u64,
    total_evicted_slots: u64,
    total_evicted_glyphs: u64,
    total_bytes_freed: u64,
    peak_freed_single_run: usize,
    last_compaction: CompactionStats,
    compaction_history: Vec<CompactionStats>,
}

impl Default for FontBakedCache {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl FontBakedCache {
    /// Creates a new cache with the provided [`CacheConfig`] (sanitized).
    pub fn new(config: CacheConfig) -> Self {
        Self {
            config: config.sanitized(),
            slots: Vec::new(),
            key_to_slot: HashMap::new(),
            fallback_chains: HashMap::new(),
            next_baked_id: 1,
            current_frame: 0,
            total_memory_bytes: 0,
            peak_memory_bytes: 0,
            cache_hits: 0,
            cache_misses: 0,
            fallback_resolutions: 0,
            total_bakes: 0,
            compaction_runs: 0,
            total_evicted_slots: 0,
            total_evicted_glyphs: 0,
            total_bytes_freed: 0,
            peak_freed_single_run: 0,
            last_compaction: CompactionStats::default(),
            compaction_history: Vec::new(),
        }
    }

    /// Creates a new cache using [`CacheConfig::default`].
    pub fn with_defaults() -> Self {
        Self::new(CacheConfig::default())
    }

    /// Returns the active [`CacheConfig`].
    #[inline]
    pub fn config(&self) -> &CacheConfig {
        &self.config
    }

    /// Updates the hard memory budget in bytes (`0` disables the hard cap).
    pub fn set_memory_budget(&mut self, max_memory_bytes: usize) {
        self.config.max_memory_bytes = max_memory_bytes;
    }

    /// Updates the maximum number of concurrently cached baked slots.
    pub fn set_max_baked_slots(&mut self, max_baked_slots: usize) {
        self.config.max_baked_slots = max_baked_slots.max(1);
    }

    /// Returns the current cache frame number.
    #[inline]
    pub fn current_frame(&self) -> u64 {
        self.current_frame
    }

    /// Returns the number of live [`FontBaked`] slots.
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if no baked slots are currently allocated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Returns the tracked total memory footprint in bytes.
    #[inline]
    pub fn total_memory_bytes(&self) -> usize {
        self.total_memory_bytes
    }

    /// Returns the peak tracked memory footprint in bytes.
    #[inline]
    pub fn peak_memory_bytes(&self) -> usize {
        self.peak_memory_bytes
    }

    /// Returns retained history of recent compaction passes.
    #[inline]
    pub fn compaction_history(&self) -> &[CompactionStats] {
        &self.compaction_history
    }

    /// Constructs a canonical [`BakedFontKey`] using this cache's quantization
    /// steps.
    #[inline]
    pub fn make_key(
        &self,
        font_id: u32,
        size: f32,
        density: f32,
        flags: u32,
        oversample_h: u8,
        oversample_v: u8,
    ) -> BakedFontKey {
        BakedFontKey::from_params(
            font_id,
            size,
            density,
            flags,
            oversample_h,
            oversample_v,
            self.config.size_quant_step,
            self.config.density_quant_step,
        )
    }

    /// Registers an ordered fallback font chain for `font_id`.
    ///
    /// Self-references and duplicate IDs are stripped automatically.
    pub fn register_fallback_chain(&mut self, font_id: u32, fallbacks: Vec<u32>) {
        let mut dedup = Vec::with_capacity(fallbacks.len());
        for fid in fallbacks {
            if fid != font_id && !dedup.contains(&fid) {
                dedup.push(fid);
            }
        }
        self.fallback_chains.insert(font_id, dedup);
    }

    /// Returns the registered fallback font IDs for `font_id`.
    #[inline]
    pub fn fallback_chain_for(&self, font_id: u32) -> &[u32] {
        self.fallback_chains
            .get(&font_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Advances the frame counter by one and triggers automatic compaction if
    /// `auto_compact_on_pressure` is enabled and memory exceeds the soft
    /// watermark or slot count exceeds the configured limit.
    pub fn begin_frame(&mut self) -> Option<CompactionStats> {
        self.current_frame = self.current_frame.saturating_add(1);
        if self.config.auto_compact_on_pressure {
            let over_slots = self.slots.len() > self.config.max_baked_slots;
            let watermark = self.config.soft_memory_watermark_bytes();
            let over_soft_mem = self.config.max_memory_bytes > 0 && self.total_memory_bytes > watermark;
            if over_slots || over_soft_mem {
                let stats = self.compact();
                return Some(stats);
            }
        }
        None
    }

    /// Finishes the current frame, updating the peak memory high-water mark and
    /// enforcing the hard memory budget if exceeded.
    pub fn end_frame(&mut self) -> Option<CompactionStats> {
        if self.total_memory_bytes > self.peak_memory_bytes {
            self.peak_memory_bytes = self.total_memory_bytes;
        }
        if self.config.max_memory_bytes > 0 && self.total_memory_bytes > self.config.max_memory_bytes
        {
            return Some(self.enforce_memory_budget());
        }
        None
    }

    /// Looks up a baked slot without mutating LRU timestamps.
    #[inline]
    pub fn get_baked(&self, key: &BakedFontKey) -> Option<&FontBaked> {
        let &idx = self.key_to_slot.get(key)?;
        self.slots.get(idx)
    }

    /// Looks up a mutable baked slot without mutating LRU timestamps.
    #[inline]
    pub fn get_baked_mut(&mut self, key: &BakedFontKey) -> Option<&mut FontBaked> {
        let &idx = self.key_to_slot.get(key)?;
        self.slots.get_mut(idx)
    }

    /// Returns all currently cached baked slots for `font_id`, sorted by
    /// ascending logical pixel size.
    pub fn slots_for_font(&self, font_id: u32) -> Vec<&FontBaked> {
        let mut out: Vec<&FontBaked> = self
            .slots
            .iter()
            .filter(|s| s.owner_font_id == font_id)
            .collect();
        out.sort_by(|a, b| a.size.total_cmp(&b.size));
        out
    }

    /// Finds the closest existing baked slot for `font_id` matching the same
    /// density/flags/oversample as `(density, flags, os)` and returns
    /// `(slot, scale_ratio)` where `scale_ratio = desired_size / slot.size`.
    ///
    /// Useful when deferring a bake and scaling an existing nearby size slot.
    pub fn find_nearest_scale_slot(
        &self,
        font_id: u32,
        desired_size: f32,
        density: f32,
        flags: u32,
    ) -> Option<(&FontBaked, f32)> {
        if !desired_size.is_finite() || desired_size <= 0.0 {
            return None;
        }
        let target_density_bits = quantize_value(
            density,
            self.config.density_quant_step,
            MIN_DENSITY,
            MAX_DENSITY,
        )
        .to_bits();

        let mut best: Option<(&FontBaked, f32)> = None;
        for slot in &self.slots {
            if slot.owner_font_id != font_id
                || slot.key.density_bits != target_density_bits
                || slot.key.flags != flags
            {
                continue;
            }
            let diff = (slot.size - desired_size).abs();
            match best {
                None => best = Some((slot, diff)),
                Some((_, best_diff)) if diff < best_diff => best = Some((slot, diff)),
                _ => {}
            }
        }
        best.map(|(slot, _)| (slot, desired_size / slot.size))
    }

    /// Pins or unpins a baked slot to exempt it from automatic LRU eviction.
    pub fn pin_slot(&mut self, key: &BakedFontKey, pinned: bool) -> bool {
        if let Some(slot) = self.get_baked_mut(key) {
            slot.pinned = pinned;
            true
        } else {
            false
        }
    }

    /// Returns a mutable reference to the baked slot for `key`, creating it
    /// (and evicting an unpinned LRU slot if at capacity) if necessary.
    pub fn get_or_create_baked(
        &mut self,
        key: BakedFontKey,
        provider: &dyn GlyphBakeProvider,
    ) -> &mut FontBaked {
        let idx = self.ensure_slot_index(key, provider);
        self.slots[idx].touch(self.current_frame);
        &mut self.slots[idx]
    }

    /// Retrieves a cached glyph or bakes it on demand using `provider`.
    ///
    /// If the target font lacks `codepoint`, this method automatically checks
    /// the registered fallback font chain and then the configured fallback
    /// characters (`U+FFFD`, `'?'`, `' '`).
    pub fn get_or_bake(
        &mut self,
        key: BakedFontKey,
        codepoint: u32,
        provider: &dyn GlyphBakeProvider,
    ) -> (BakedGlyphEntry, GlyphResolveStatus) {
        let frame = self.current_frame;
        let slot_idx = self.ensure_slot_index(key, provider);
        self.slots[slot_idx].touch(frame);

        // 1. Fast cache-hit path in the target slot.
        if let Some(entry) = self.slots[slot_idx].find_glyph_no_fallback_mut(codepoint) {
            entry.touch(frame);
            let out = *entry;
            self.slots[slot_idx].cache_hits = self.slots[slot_idx].cache_hits.saturating_add(1);
            self.cache_hits = self.cache_hits.saturating_add(1);
            return (out, GlyphResolveStatus::CacheHit);
        }

        // Cache miss.
        self.slots[slot_idx].cache_misses = self.slots[slot_idx].cache_misses.saturating_add(1);
        self.cache_misses = self.cache_misses.saturating_add(1);

        // 2. Attempt on-demand bake in the target font.
        if let Some(metrics) = provider.bake_glyph(key, codepoint) {
            let entry = BakedGlyphEntry::from_metrics(codepoint, metrics, key.font_id, false, frame);
            self.insert_into_slot(slot_idx, entry);
            self.total_bakes = self.total_bakes.saturating_add(1);
            self.maybe_enforce_budget_after_bake();
            return (entry, GlyphResolveStatus::Baked);
        }

        // 3. Fallback font chain (same size/density/flags/oversample).
        if !self.slots[slot_idx].load_no_fallback {
            if let Some(entry) = self.try_fallback_chain(key, codepoint, provider) {
                // Re-resolve slot_idx because inserting the fallback slot may
                // have swapped or evicted the primary slot at capacity.
                if let Some(&idx) = self.key_to_slot.get(&key) {
                    self.slots[idx].fallback_hits =
                        self.slots[idx].fallback_hits.saturating_add(1);
                }
                self.fallback_resolutions = self.fallback_resolutions.saturating_add(1);
                return (entry, GlyphResolveStatus::FallbackFont);
            }

            // 4. Fallback characters inside the target font.
            if let Some(entry) = self.try_fallback_chars(slot_idx, key, provider) {
                self.slots[slot_idx].fallback_hits =
                    self.slots[slot_idx].fallback_hits.saturating_add(1);
                self.fallback_resolutions = self.fallback_resolutions.saturating_add(1);
                return (entry, GlyphResolveStatus::FallbackGlyph);
            }
        }

        // 5. Missing glyph placeholder.
        let adv = self.slots[slot_idx].fallback_advance_x;
        let mut missing = BakedGlyphEntry::empty(codepoint, adv, key.font_id, frame);
        missing.is_fallback = true;
        self.slots[slot_idx].fallback_hits = self.slots[slot_idx].fallback_hits.saturating_add(1);
        self.fallback_resolutions = self.fallback_resolutions.saturating_add(1);
        (missing, GlyphResolveStatus::Missing)
    }

    /// Attempts to bake `codepoint` strictly into `key` without consulting
    /// fallback fonts or fallback characters.
    pub fn bake_strict(
        &mut self,
        key: BakedFontKey,
        codepoint: u32,
        provider: &dyn GlyphBakeProvider,
    ) -> Option<BakedGlyphEntry> {
        let frame = self.current_frame;
        let slot_idx = self.ensure_slot_index(key, provider);
        self.slots[slot_idx].touch(frame);

        if let Some(entry) = self.slots[slot_idx].find_glyph_no_fallback_mut(codepoint) {
            entry.touch(frame);
            let out = *entry;
            self.slots[slot_idx].cache_hits = self.slots[slot_idx].cache_hits.saturating_add(1);
            self.cache_hits = self.cache_hits.saturating_add(1);
            return Some(out);
        }

        self.slots[slot_idx].cache_misses = self.slots[slot_idx].cache_misses.saturating_add(1);
        self.cache_misses = self.cache_misses.saturating_add(1);

        let metrics = provider.bake_glyph(key, codepoint)?;
        let entry = BakedGlyphEntry::from_metrics(codepoint, metrics, key.font_id, false, frame);
        self.insert_into_slot(slot_idx, entry);
        self.total_bakes = self.total_bakes.saturating_add(1);
        self.maybe_enforce_budget_after_bake();
        Some(entry)
    }

    /// Pre-warms all printable ASCII characters (`U+0020..=U+007E`).
    ///
    /// Returns the number of newly baked glyphs.
    pub fn prewarm_ascii(
        &mut self,
        key: BakedFontKey,
        provider: &dyn GlyphBakeProvider,
    ) -> usize {
        self.prewarm_range(key, ASCII_PRINTABLE_START, ASCII_PRINTABLE_END, provider)
    }

    /// Pre-warms all 18 Polish diacritic characters (`Ą ą Ć ć ... Ż ż`).
    ///
    /// Returns the number of newly baked glyphs.
    pub fn prewarm_polish(
        &mut self,
        key: BakedFontKey,
        provider: &dyn GlyphBakeProvider,
    ) -> usize {
        self.prewarm_chars(key, &POLISH_DIACRITIC_CHARS, provider)
    }

    /// Pre-warms printable ASCII, all 18 Polish diacritics, and common UI
    /// punctuation in a single call.
    ///
    /// Returns the number of newly baked glyphs.
    pub fn prewarm_ascii_and_polish(
        &mut self,
        key: BakedFontKey,
        provider: &dyn GlyphBakeProvider,
    ) -> usize {
        let mut baked = 0usize;
        baked += self.prewarm_ascii(key, provider);
        baked += self.prewarm_polish(key, provider);
        baked += self.prewarm_chars(key, &COMMON_UI_PUNCT_CHARS, provider);
        baked
    }

    /// Pre-warms an inclusive Unicode codepoint range `[start, end_inclusive]`.
    ///
    /// Returns the number of newly baked glyphs.
    pub fn prewarm_range(
        &mut self,
        key: BakedFontKey,
        start: u32,
        end_inclusive: u32,
        provider: &dyn GlyphBakeProvider,
    ) -> usize {
        if start > end_inclusive {
            return 0;
        }
        let frame = self.current_frame;
        let slot_idx = self.ensure_slot_index(key, provider);
        self.slots[slot_idx].touch(frame);

        let mut baked = 0usize;
        for cp in start..=end_inclusive {
            if !is_valid_codepoint(cp) || self.slots[slot_idx].is_glyph_loaded(cp) {
                continue;
            }
            if let Some(metrics) = provider.bake_glyph(key, cp) {
                let entry = BakedGlyphEntry::from_metrics(cp, metrics, key.font_id, false, frame);
                self.insert_into_slot(slot_idx, entry);
                baked += 1;
                self.total_bakes = self.total_bakes.saturating_add(1);
            }
        }
        if baked > 0 {
            self.maybe_enforce_budget_after_bake();
        }
        baked
    }

    /// Pre-warms an explicit slice of Unicode codepoints.
    ///
    /// Returns the number of newly baked glyphs.
    pub fn prewarm_chars(
        &mut self,
        key: BakedFontKey,
        chars: &[u32],
        provider: &dyn GlyphBakeProvider,
    ) -> usize {
        let frame = self.current_frame;
        let slot_idx = self.ensure_slot_index(key, provider);
        self.slots[slot_idx].touch(frame);

        let mut baked = 0usize;
        for &cp in chars {
            if !is_valid_codepoint(cp) || self.slots[slot_idx].is_glyph_loaded(cp) {
                continue;
            }
            if let Some(metrics) = provider.bake_glyph(key, cp) {
                let entry = BakedGlyphEntry::from_metrics(cp, metrics, key.font_id, false, frame);
                self.insert_into_slot(slot_idx, entry);
                baked += 1;
                self.total_bakes = self.total_bakes.saturating_add(1);
            }
        }
        if baked > 0 {
            self.maybe_enforce_budget_after_bake();
        }
        baked
    }

    /// Pre-warms multiple font scales at once for a given font family.
    ///
    /// Returns the total number of newly baked glyphs across all scales.
    pub fn prewarm_multi_scale(
        &mut self,
        font_id: u32,
        sizes: &[f32],
        density: f32,
        include_polish: bool,
        provider: &dyn GlyphBakeProvider,
    ) -> usize {
        let mut total = 0usize;
        for &size in sizes {
            let key = self.make_key(font_id, size, density, 0, 1, 1);
            if include_polish {
                total += self.prewarm_ascii_and_polish(key, provider);
            } else {
                total += self.prewarm_ascii(key, provider);
            }
        }
        total
    }

    /// Measures the pixel width of `text` using [`Self::get_or_bake`] so all
    /// referenced glyphs are resolved and accounted for in cache statistics.
    pub fn measure_text_width(
        &mut self,
        key: BakedFontKey,
        text: &str,
        provider: &dyn GlyphBakeProvider,
    ) -> f32 {
        let mut max_line = 0.0f32;
        let mut cur_line = 0.0f32;
        for ch in text.chars() {
            if ch == '\n' {
                max_line = max_line.max(cur_line);
                cur_line = 0.0;
            } else {
                let (entry, _) = self.get_or_bake(key, ch as u32, provider);
                cur_line += entry.advance_x;
            }
        }
        max_line.max(cur_line)
    }

    /// Removes a specific baked slot manually, returning it if it existed.
    pub fn evict_slot(&mut self, key: &BakedFontKey) -> Option<FontBaked> {
        let idx = self.key_to_slot.remove(key)?;
        let removed = self.slots.swap_remove(idx);
        let freed = removed.memory_bytes();
        self.total_memory_bytes = self.total_memory_bytes.saturating_sub(freed);

        if idx < self.slots.len() {
            let moved_key = self.slots[idx].key;
            self.key_to_slot.insert(moved_key, idx);
        }

        self.total_evicted_slots = self.total_evicted_slots.saturating_add(1);
        self.total_evicted_glyphs = self
            .total_evicted_glyphs
            .saturating_add(removed.glyph_count() as u64);
        self.total_bytes_freed = self.total_bytes_freed.saturating_add(freed as u64);
        Some(removed)
    }

    /// Evicts up to `max_to_evict` unpinned baked slots that have been unused
    /// for at least `min_age_frames`, oldest first.
    pub fn evict_lru_slots(
        &mut self,
        max_to_evict: usize,
        min_age_frames: u64,
    ) -> CompactionStats {
        let mem_before = self.total_memory_bytes;
        let mut stats = CompactionStats {
            frame: self.current_frame,
            memory_before: mem_before,
            memory_after: mem_before,
            ..CompactionStats::default()
        };
        if max_to_evict == 0 || self.slots.is_empty() {
            return stats;
        }

        let mut candidates: Vec<(u64, u32, BakedFontKey)> = self
            .slots
            .iter()
            .filter(|s| !s.pinned && s.age_in_frames(self.current_frame) >= min_age_frames)
            .map(|s| (s.last_used_frame, s.baked_id, s.key))
            .collect();
        candidates.sort_unstable();

        for (_, _, key) in candidates.into_iter().take(max_to_evict) {
            if let Some(removed) = self.evict_slot(&key) {
                stats.baked_slots_evicted += 1;
                stats.glyphs_evicted += removed.glyph_count();
                stats.bytes_freed = stats.bytes_freed.saturating_add(removed.memory_bytes());
            }
        }
        stats.memory_after = self.total_memory_bytes;
        stats
    }

    /// Evicts individual glyphs unused for at least `min_age_frames` across all
    /// unpinned slots.
    pub fn evict_stale_glyphs(
        &mut self,
        min_age_frames: u64,
        protect_fallback: bool,
    ) -> CompactionStats {
        let mem_before = self.total_memory_bytes;
        let mut stats = CompactionStats {
            frame: self.current_frame,
            memory_before: mem_before,
            memory_after: mem_before,
            triggered_by_ttl: true,
            ..CompactionStats::default()
        };
        let min_frame = self.current_frame.saturating_sub(min_age_frames);
        if min_frame == 0 {
            return stats;
        }

        let mut mem_delta_freed = 0usize;
        for slot in &mut self.slots {
            if slot.pinned {
                continue;
            }
            let before = slot.memory_bytes();
            let (evicted, _) = slot.evict_unused_glyphs(min_frame, protect_fallback);
            if evicted > 0 {
                let after = slot.memory_bytes();
                let freed = before.saturating_sub(after);
                mem_delta_freed = mem_delta_freed.saturating_add(freed);
                stats.glyphs_evicted += evicted;
                stats.lookup_tables_rebuilt += 1;
            }
        }

        if mem_delta_freed > 0 {
            self.recompute_total_memory();
        }
        stats.bytes_freed = mem_before.saturating_sub(self.total_memory_bytes);
        stats.memory_after = self.total_memory_bytes;
        if stats.glyphs_evicted > 0 {
            self.total_evicted_glyphs = self
                .total_evicted_glyphs
                .saturating_add(stats.glyphs_evicted as u64);
            self.total_bytes_freed = self
                .total_bytes_freed
                .saturating_add(stats.bytes_freed as u64);
        }
        stats
    }

    /// Runs a full compaction pass:
    /// 1. Evict unpinned baked slots older than `baked_unused_ttl_frames`.
    /// 2. Trim unpinned glyphs older than `glyph_unused_ttl_frames`.
    /// 3. Evict LRU slots while `slot_count() > max_baked_slots`.
    /// 4. Enforce `max_memory_bytes` by evicting LRU slots, then LRU glyphs.
    pub fn compact(&mut self) -> CompactionStats {
        let mem_before = self.total_memory_bytes;
        let mut combined = CompactionStats {
            frame: self.current_frame,
            memory_before: mem_before,
            memory_after: mem_before,
            triggered_by_ttl: true,
            ..CompactionStats::default()
        };

        // 1. TTL-based baked slot eviction.
        if self.config.baked_unused_ttl_frames > 0 {
            let ttl_slots = self.evict_lru_slots(self.slots.len(), self.config.baked_unused_ttl_frames);
            combined.merge_from(&ttl_slots);
        }

        // 2. TTL-based glyph trimming inside remaining slots.
        if self.config.glyph_unused_ttl_frames > 0 {
            let ttl_glyphs = self.evict_stale_glyphs(
                self.config.glyph_unused_ttl_frames,
                self.config.protect_fallback_glyphs,
            );
            combined.merge_from(&ttl_glyphs);
        }

        // 3. Enforce max_baked_slots.
        if self.slots.len() > self.config.max_baked_slots {
            let excess = self.slots.len() - self.config.max_baked_slots;
            let slot_evict = self.evict_lru_slots(excess, 0);
            combined.triggered_by_slot_limit = true;
            combined.merge_from(&slot_evict);
        }

        // 4. Enforce hard memory budget.
        if self.config.max_memory_bytes > 0 && self.total_memory_bytes > self.config.max_memory_bytes
        {
            let budget_stats = self.enforce_memory_budget_inner();
            combined.triggered_by_budget = true;
            combined.merge_from(&budget_stats);
        }

        combined.memory_before = mem_before;
        combined.memory_after = self.total_memory_bytes;
        combined.bytes_freed = mem_before.saturating_sub(self.total_memory_bytes);
        self.record_compaction(combined);
        combined
    }

    /// Enforces `config.max_memory_bytes` immediately by evicting LRU unpinned
    /// slots first, then LRU glyphs from remaining unpinned slots if still over
    /// budget.
    pub fn enforce_memory_budget(&mut self) -> CompactionStats {
        let stats = self.enforce_memory_budget_inner();
        self.record_compaction(stats);
        stats
    }

    /// Clears all baked slots and resets memory accounting (retaining config,
    /// fallback chains, and frame counter).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.key_to_slot.clear();
        self.total_memory_bytes = 0;
    }

    /// Resets lifetime diagnostic counters and compaction history.
    pub fn reset_stats(&mut self) {
        self.cache_hits = 0;
        self.cache_misses = 0;
        self.fallback_resolutions = 0;
        self.total_bakes = 0;
        self.compaction_runs = 0;
        self.total_evicted_slots = 0;
        self.total_evicted_glyphs = 0;
        self.total_bytes_freed = 0;
        self.peak_freed_single_run = 0;
        self.peak_memory_bytes = self.total_memory_bytes;
        self.last_compaction = CompactionStats::default();
        self.compaction_history.clear();
        for slot in &mut self.slots {
            slot.cache_hits = 0;
            slot.cache_misses = 0;
            slot.fallback_hits = 0;
            slot.evicted_glyph_count = 0;
        }
    }

    /// Recomputes and synchronizes `total_memory_bytes` across all live slots.
    pub fn recompute_total_memory(&mut self) -> usize {
        let sum = self
            .slots
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.memory_bytes()));
        self.total_memory_bytes = sum;
        if sum > self.peak_memory_bytes {
            self.peak_memory_bytes = sum;
        }
        sum
    }

    /// Returns a snapshot of current cache metrics and compaction statistics.
    pub fn stats(&self) -> CacheStats {
        let total_glyphs = self
            .slots
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.glyph_count()));
        let pinned_baked_slots = self.slots.iter().filter(|s| s.pinned).count();
        let total_lookups = self.cache_hits.saturating_add(self.cache_misses);
        let hit_rate = if total_lookups > 0 {
            self.cache_hits as f32 / total_lookups as f32
        } else {
            0.0
        };
        let budget_utilization = if self.config.max_memory_bytes > 0 {
            self.total_memory_bytes as f32 / self.config.max_memory_bytes as f32
        } else {
            0.0
        };

        CacheStats {
            active_baked_slots: self.slots.len(),
            pinned_baked_slots,
            total_glyphs,
            total_memory_bytes: self.total_memory_bytes,
            memory_budget_bytes: self.config.max_memory_bytes,
            peak_memory_bytes: self.peak_memory_bytes,
            budget_utilization,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            fallback_resolutions: self.fallback_resolutions,
            hit_rate,
            total_bakes: self.total_bakes,
            compaction_runs: self.compaction_runs,
            total_evicted_slots: self.total_evicted_slots,
            total_evicted_glyphs: self.total_evicted_glyphs,
            total_bytes_freed: self.total_bytes_freed,
            peak_freed_single_run: self.peak_freed_single_run,
            current_frame: self.current_frame,
            last_compaction: self.last_compaction,
        }
    }

    /// Verifies all invariants across the cache map, memory accounting, and
    /// every live [`FontBaked`] slot.
    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.slots.len() != self.key_to_slot.len() {
            return Err(format!(
                "slots.len() ({}) != key_to_slot.len() ({})",
                self.slots.len(),
                self.key_to_slot.len()
            ));
        }

        let mut recomputed_memory = 0usize;
        for (idx, slot) in self.slots.iter().enumerate() {
            match self.key_to_slot.get(&slot.key) {
                Some(&mapped) if mapped == idx => {}
                other => {
                    return Err(format!(
                        "key_to_slot mismatch for {}: mapped={other:?}, expected={idx}",
                        slot.key
                    ));
                }
            }
            if slot.owner_font_id != slot.key.font_id {
                return Err(format!(
                    "slot {}: owner_font_id ({}) != key.font_id ({})",
                    slot.baked_id, slot.owner_font_id, slot.key.font_id
                ));
            }
            slot.verify_invariants()?;
            recomputed_memory = recomputed_memory.saturating_add(slot.memory_bytes());
        }

        if recomputed_memory != self.total_memory_bytes {
            return Err(format!(
                "total_memory_bytes ({}) != recomputed ({})",
                self.total_memory_bytes, recomputed_memory
            ));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn ensure_slot_index(
        &mut self,
        key: BakedFontKey,
        provider: &dyn GlyphBakeProvider,
    ) -> usize {
        if let Some(&idx) = self.key_to_slot.get(&key) {
            return idx;
        }

        if self.slots.len() >= self.config.max_baked_slots {
            let need = self.slots.len() + 1 - self.config.max_baked_slots;
            let evicted = self.evict_lru_slots(need, 0);
            if evicted.did_work() {
                let mut record = evicted;
                record.triggered_by_slot_limit = true;
                self.record_compaction(record);
            }
        }

        let metrics = provider.font_metrics(key);
        let fallback_char = self
            .config
            .fallback_codepoints
            .first()
            .copied()
            .unwrap_or(UNICODE_FALLBACK_CHAR);
        let id = self.next_baked_id;
        self.next_baked_id = self.next_baked_id.wrapping_add(1).max(1);

        let slot = FontBaked::new(
            id,
            key,
            metrics,
            self.config.fast_lookup_limit,
            fallback_char,
            self.current_frame,
        );
        let initial_bytes = slot.memory_bytes();
        let idx = self.slots.len();
        self.slots.push(slot);
        self.key_to_slot.insert(key, idx);
        self.total_memory_bytes = self.total_memory_bytes.saturating_add(initial_bytes);
        if self.total_memory_bytes > self.peak_memory_bytes {
            self.peak_memory_bytes = self.total_memory_bytes;
        }
        idx
    }

    fn insert_into_slot(&mut self, slot_idx: usize, entry: BakedGlyphEntry) {
        let before = self.slots[slot_idx].memory_bytes();
        self.slots[slot_idx].insert_glyph(entry);
        let after = self.slots[slot_idx].memory_bytes();
        self.adjust_total_memory(before, after);
    }

    #[inline]
    fn adjust_total_memory(&mut self, before: usize, after: usize) {
        if after >= before {
            self.total_memory_bytes = self.total_memory_bytes.saturating_add(after - before);
        } else {
            self.total_memory_bytes = self.total_memory_bytes.saturating_sub(before - after);
        }
        if self.total_memory_bytes > self.peak_memory_bytes {
            self.peak_memory_bytes = self.total_memory_bytes;
        }
    }

    fn try_fallback_chain(
        &mut self,
        primary_key: BakedFontKey,
        codepoint: u32,
        provider: &dyn GlyphBakeProvider,
    ) -> Option<BakedGlyphEntry> {
        let chain: Vec<u32> = match self.fallback_chains.get(&primary_key.font_id) {
            Some(c) if !c.is_empty() => c.clone(),
            _ => return None,
        };
        let frame = self.current_frame;
        for fb_font_id in chain {
            let fb_key = primary_key.with_font_id(fb_font_id);
            if let Some(&fb_idx) = self.key_to_slot.get(&fb_key) {
                if let Some(entry) = self.slots[fb_idx].find_glyph_no_fallback_mut(codepoint) {
                    entry.touch(frame);
                    let mut out = *entry;
                    out.is_fallback = true;
                    self.slots[fb_idx].touch(frame);
                    return Some(out);
                }
            }
            if let Some(metrics) = provider.bake_glyph(fb_key, codepoint) {
                let fb_idx = self.ensure_slot_index(fb_key, provider);
                let entry =
                    BakedGlyphEntry::from_metrics(codepoint, metrics, fb_font_id, false, frame);
                self.insert_into_slot(fb_idx, entry);
                self.total_bakes = self.total_bakes.saturating_add(1);
                let mut out = entry;
                out.is_fallback = true;
                return Some(out);
            }
        }
        None
    }

    fn try_fallback_chars(
        &mut self,
        slot_idx: usize,
        key: BakedFontKey,
        provider: &dyn GlyphBakeProvider,
    ) -> Option<BakedGlyphEntry> {
        let frame = self.current_frame;
        let candidates = self.config.fallback_codepoints.clone();
        for fb_cp in candidates {
            if let Some(entry) = self.slots[slot_idx].find_glyph_no_fallback_mut(fb_cp) {
                entry.touch(frame);
                let mut out = *entry;
                out.is_fallback = true;
                return Some(out);
            }
            if let Some(metrics) = provider.bake_glyph(key, fb_cp) {
                let entry =
                    BakedGlyphEntry::from_metrics(fb_cp, metrics, key.font_id, false, frame);
                self.insert_into_slot(slot_idx, entry);
                self.total_bakes = self.total_bakes.saturating_add(1);
                let mut out = entry;
                out.is_fallback = true;
                return Some(out);
            }
        }
        None
    }

    fn maybe_enforce_budget_after_bake(&mut self) {
        if self.config.max_memory_bytes > 0
            && self.total_memory_bytes > self.config.max_memory_bytes
            && self.config.auto_compact_on_pressure
        {
            let stats = self.enforce_memory_budget_inner();
            if stats.did_work() {
                self.record_compaction(stats);
            }
        }
    }

    fn enforce_memory_budget_inner(&mut self) -> CompactionStats {
        let mem_before = self.total_memory_bytes;
        let budget = self.config.max_memory_bytes;
        let mut stats = CompactionStats {
            frame: self.current_frame,
            memory_before: mem_before,
            memory_after: mem_before,
            triggered_by_budget: budget > 0 && mem_before > budget,
            ..CompactionStats::default()
        };
        if budget == 0 || self.total_memory_bytes <= budget {
            return stats;
        }

        // First evict oldest unpinned slots (excluding the very most recently
        // used slot if possible so active text stays warm).
        while self.total_memory_bytes > budget {
            let unpinned_count = self.slots.iter().filter(|s| !s.pinned).count();
            if unpinned_count <= 1 {
                break;
            }
            let evicted = self.evict_lru_slots(1, 0);
            if evicted.baked_slots_evicted == 0 {
                break;
            }
            stats.baked_slots_evicted += evicted.baked_slots_evicted;
            stats.glyphs_evicted += evicted.glyphs_evicted;
        }

        // If still over budget, trim LRU glyphs from the remaining unpinned slots.
        if self.total_memory_bytes > budget {
            let protect_fb = self.config.protect_fallback_glyphs;
            let mut progress = true;
            while self.total_memory_bytes > budget && progress {
                progress = false;
                let mut target_idx: Option<usize> = None;
                let mut oldest_frame = u64::MAX;
                for (i, slot) in self.slots.iter().enumerate() {
                    if slot.pinned {
                        continue;
                    }
                    let min_removable = if protect_fb && slot.fallback_glyph_index.is_some() {
                        2
                    } else {
                        1
                    };
                    if slot.glyph_count() < min_removable {
                        continue;
                    }
                    if slot.last_used_frame <= oldest_frame {
                        oldest_frame = slot.last_used_frame;
                        target_idx = Some(i);
                    }
                }
                if let Some(i) = target_idx {
                    let count = (self.slots[i].glyph_count() / 4).max(1);
                    let slot_before = self.slots[i].memory_bytes();
                    let (evicted, _) = self.slots[i].evict_lru_glyphs(count, protect_fb);
                    if evicted > 0 {
                        let slot_after = self.slots[i].memory_bytes();
                        let freed = slot_before.saturating_sub(slot_after);
                        stats.glyphs_evicted += evicted;
                        stats.lookup_tables_rebuilt += 1;
                        self.total_evicted_glyphs =
                            self.total_evicted_glyphs.saturating_add(evicted as u64);
                        self.total_bytes_freed =
                            self.total_bytes_freed.saturating_add(freed as u64);
                        self.recompute_total_memory();
                        progress = true;
                    }
                }
            }
        }

        stats.memory_after = self.total_memory_bytes;
        stats.bytes_freed = mem_before.saturating_sub(self.total_memory_bytes);
        stats
    }

    fn record_compaction(&mut self, stats: CompactionStats) {
        self.compaction_runs = self.compaction_runs.saturating_add(1);
        if stats.bytes_freed > self.peak_freed_single_run {
            self.peak_freed_single_run = stats.bytes_freed;
        }
        self.last_compaction = stats;
        if self.compaction_history.len() >= MAX_COMPACTION_HISTORY {
            self.compaction_history.remove(0);
        }
        self.compaction_history.push(stats);
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_quantization_and_normalization() {
        let k1 = BakedFontKey::from_params(1, 14.12, 1.04, 0, 0, 0, 0.5, 0.25);
        let k2 = BakedFontKey::from_params(1, 14.24, 1.12, 0, 1, 1, 0.5, 0.25);
        assert_eq!(k1, k2);
        assert_eq!(k1.size(), 14.0);
        assert_eq!(k1.density(), 1.0);
        assert_eq!(k1.oversample_h, 1);
        assert_eq!(k1.oversample_v, 1);
        assert!((k1.effective_pixel_size() - 14.0).abs() < 1e-6);

        // Non-finite inputs clamp safely without panicking or breaking Eq/Hash.
        let k_nan = BakedFontKey::from_params(2, f32::NAN, f32::INFINITY, 3, 2, 1, 0.5, 0.25);
        assert_eq!(k_nan.size(), MIN_FONT_SIZE);
        assert_eq!(k_nan.density(), MIN_DENSITY);

        // Negative zero normalization.
        assert_eq!(normalize_zero(-0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(quantize_value(-0.0, 0.5, 0.0, 100.0).to_bits(), 0.0f32.to_bits());

        // same_style ignores size.
        let k_big = k1.with_size(28.0, 0.5);
        assert!(k1.same_style(&k_big));
        assert!(!k1.same_style(&k1.with_flags(7)));
    }

    #[test]
    fn key_display_and_hash_consistency() {
        let k = BakedFontKey::new(42, 18.0).with_density(2.0, 0.25);
        let s = format!("{k}");
        assert!(s.contains("font=42"));
        assert!(s.contains("size=18.00"));
        assert!(s.contains("density=2.00"));

        let mut map = HashMap::new();
        map.insert(k, "ui_heading");
        let k_dup = BakedFontKey::from_params(42, 18.1, 1.99, 0, 1, 1, 0.5, 0.25);
        assert_eq!(map.get(&k_dup).copied(), Some("ui_heading"));
    }

    #[test]
    fn glyph_entry_metrics_and_scaling() {
        let provider = SyntheticGlyphProvider::new();
        let key = BakedFontKey::new(0, 16.0).with_density(2.0, 0.25);
        let metrics = provider.bake_glyph(key, b'A' as u32).expect("glyph A");
        let entry = BakedGlyphEntry::from_metrics(b'A' as u32, metrics, 0, false, 10);

        assert!(entry.visible);
        assert!(entry.has_valid_bounds());
        assert!(entry.has_valid_uv());
        assert!(entry.bitmap_bytes() > 0);
        assert!(entry.rect_width() > 0.0);
        assert!(entry.rect_height() > 0.0);
        assert!(entry.uv_width() > 0.0);
        assert!(entry.uv_height() > 0.0);

        let scaled = entry.scaled(2.0);
        assert!((scaled.advance_x - entry.advance_x * 2.0).abs() < 1e-5);
        assert_eq!(scaled.u0, entry.u0);
        assert_eq!(scaled.bitmap_bytes(), entry.bitmap_bytes());

        // Space glyph is invisible with zero bitmap footprint.
        let space_m = provider.bake_glyph(key, b' ' as u32).expect("space");
        let space = BakedGlyphEntry::from_metrics(b' ' as u32, space_m, 0, false, 10);
        assert!(!space.visible);
        assert_eq!(space.bitmap_bytes(), 0);
        assert_eq!(space.pack_id, PACK_ID_INVALID);
    }

    #[test]
    fn font_baked_lookup_tables_and_swap_remove_repair() {
        let key = BakedFontKey::new(0, 14.0);
        let mut baked = FontBaked::new(
            1,
            key,
            FontVerticalMetrics::from_size(14.0),
            DEFAULT_FAST_LOOKUP_LIMIT,
            UNICODE_FALLBACK_CHAR,
            1,
        );
        let provider = SyntheticGlyphProvider::new();

        for cp in [b'A' as u32, 0x0104, 0x0142, 0x00F3, UNICODE_FALLBACK_CHAR, 0x4E2D] {
            let m = provider
                .bake_glyph(key, cp)
                .unwrap_or(BakedGlyphMetrics {
                    advance_x: 12.0,
                    visible: false,
                    ..BakedGlyphMetrics::default()
                });
            baked.insert_glyph(BakedGlyphEntry::from_metrics(cp, m, 0, false, 1));
        }

        assert_eq!(baked.glyph_count(), 6);
        assert!(baked.verify_invariants().is_ok());

        // Fast array covers ASCII and Polish diacritics (including U+0142 'ł').
        assert!(baked.find_glyph_index(0x0142).is_some());
        assert!(baked.is_glyph_loaded(0x00F3));
        assert!(baked.find_glyph(0x9999).is_some()); // falls back to U+FFFD
        assert_eq!(baked.find_glyph(0x9999).unwrap().codepoint, UNICODE_FALLBACK_CHAR);

        // Removing a middle glyph must repair swap-moved index and fallback_glyph_index.
        let removed = baked.remove_glyph(b'A' as u32).expect("remove A");
        assert_eq!(removed.codepoint, b'A' as u32);
        assert!(baked.find_glyph_no_fallback(b'A' as u32).is_none());
        assert!(baked.verify_invariants().is_ok());

        // Removing fallback clears fallback_glyph_index.
        assert!(baked.remove_glyph(UNICODE_FALLBACK_CHAR).is_some());
        assert!(baked.fallback_glyph_index.is_none());
        assert!(baked.verify_invariants().is_ok());

        // Clear restores empty state cleanly.
        baked.clear_output_data();
        assert!(baked.is_empty());
        assert_eq!(baked.bitmap_memory_bytes(), 0);
        assert!(baked.verify_invariants().is_ok());
    }

    #[test]
    fn get_or_bake_hit_miss_and_prewarm_ascii_polish() {
        let provider = SyntheticGlyphProvider::new();
        let mut cache = FontBakedCache::with_defaults();
        let key = cache.make_key(0, 16.0, 1.0, 0, 1, 1);

        cache.begin_frame();
        let (g1, s1) = cache.get_or_bake(key, b'R' as u32, &provider);
        assert_eq!(s1, GlyphResolveStatus::Baked);
        assert_eq!(g1.codepoint, b'R' as u32);

        let (g2, s2) = cache.get_or_bake(key, b'R' as u32, &provider);
        assert_eq!(s2, GlyphResolveStatus::CacheHit);
        assert_eq!(g2.access_count, 2);

        let baked_count = cache.prewarm_ascii_and_polish(key, &provider);
        // 95 ASCII - 1 ('R') + 18 Polish + 6 UI punct = 118.
        assert_eq!(baked_count, 118);

        // Polish word lookup must hit cache with zero extra bakes.
        let bakes_before = cache.stats().total_bakes;
        for ch in "Zażółć gęślą jaźń".chars() {
            let (entry, status) = cache.get_or_bake(key, ch as u32, &provider);
            assert_eq!(status, GlyphResolveStatus::CacheHit);
            assert_eq!(entry.codepoint, ch as u32);
        }
        assert_eq!(cache.stats().total_bakes, bakes_before);
        assert!(cache.verify_invariants().is_ok());
    }

    #[test]
    fn fallback_font_chain_and_fallback_glyph_resolution() {
        let mut provider = SyntheticGlyphProvider::new();
        // Font 0: primary (ASCII + Polish only).
        provider.restrict_font(0);
        provider.add_range(0, ASCII_PRINTABLE_START, ASCII_PRINTABLE_END);
        // Font 1: secondary CJK fallback font.
        provider.restrict_font(1);
        provider.add_range(1, 0x4E00, 0x4E10);
        // Font 2: color emoji fallback font.
        provider.restrict_font(2);
        provider.add_range(2, 0x1F600, 0x1F605);
        provider.mark_color_font(2);

        let mut cache = FontBakedCache::with_defaults();
        cache.register_fallback_chain(0, vec![1, 2, 0, 1]);
        assert_eq!(cache.fallback_chain_for(0), &[1, 2]);

        let key0 = cache.make_key(0, 16.0, 1.0, 0, 1, 1);

        // CJK resolves from fallback font 1.
        let (cjk, status_cjk) = cache.get_or_bake(key0, 0x4E01, &provider);
        assert_eq!(status_cjk, GlyphResolveStatus::FallbackFont);
        assert!(cjk.is_fallback);
        assert_eq!(cjk.source_font_id, 1);

        // Emoji resolves from color fallback font 2.
        let (emoji, status_emoji) = cache.get_or_bake(key0, 0x1F600, &provider);
        assert_eq!(status_emoji, GlyphResolveStatus::FallbackFont);
        assert!(emoji.colored);
        assert_eq!(emoji.bytes_per_pixel, 4);
        assert_eq!(emoji.source_font_id, 2);

        // Completely unsupported codepoint falls back to '?' in font 0.
        let (fb, status_fb) = cache.get_or_bake(key0, 0x2603, &provider);
        assert_eq!(status_fb, GlyphResolveStatus::FallbackGlyph);
        assert_eq!(fb.codepoint, b'?' as u32);
        assert!(fb.is_fallback);

        // With NullGlyphProvider everything resolves to Missing.
        let null_provider = NullGlyphProvider;
        let key_null = cache.make_key(99, 14.0, 1.0, 0, 1, 1);
        let (missing, status_missing) = cache.get_or_bake(key_null, b'X' as u32, &null_provider);
        assert_eq!(status_missing, GlyphResolveStatus::Missing);
        assert!(!missing.visible);
        assert!(missing.is_fallback);
        assert!(cache.verify_invariants().is_ok());
    }

    #[test]
    fn multi_scale_slots_and_nearest_scale_lookup() {
        let provider = SyntheticGlyphProvider::new();
        let mut cache = FontBakedCache::with_defaults();
        let baked = cache.prewarm_multi_scale(0, &[12.0, 16.0, 24.0, 32.0], 1.0, true, &provider);
        assert!(baked > 0);
        assert_eq!(cache.slot_count(), 4);

        let slots = cache.slots_for_font(0);
        assert_eq!(slots.len(), 4);
        let sizes: Vec<f32> = slots.iter().map(|s| s.size).collect();
        assert_eq!(sizes, vec![12.0, 16.0, 24.0, 32.0]);

        let (nearest, ratio) = cache
            .find_nearest_scale_slot(0, 17.5, 1.0, 0)
            .expect("nearest slot");
        assert_eq!(nearest.size, 16.0);
        assert!((ratio - 17.5 / 16.0).abs() < 1e-5);

        // Different density does not match.
        assert!(cache.find_nearest_scale_slot(0, 17.5, 2.0, 0).is_none());
        assert!(cache.verify_invariants().is_ok());
    }

    #[test]
    fn lru_frame_eviction_and_pinning() {
        let provider = SyntheticGlyphProvider::new();
        let cfg = CacheConfig {
            max_baked_slots: 3,
            baked_unused_ttl_frames: 5,
            auto_compact_on_pressure: false,
            ..CacheConfig::default()
        };
        let mut cache = FontBakedCache::new(cfg);

        let k10 = cache.make_key(0, 10.0, 1.0, 0, 1, 1);
        let k14 = cache.make_key(0, 14.0, 1.0, 0, 1, 1);
        let k18 = cache.make_key(0, 18.0, 1.0, 0, 1, 1);
        let k22 = cache.make_key(0, 22.0, 1.0, 0, 1, 1);

        // Frame 1: bake k10 and pin it.
        cache.begin_frame();
        cache.get_or_bake(k10, b'A' as u32, &provider);
        assert!(cache.pin_slot(&k10, true));

        // Frame 2: bake k14.
        cache.begin_frame();
        cache.get_or_bake(k14, b'B' as u32, &provider);

        // Frame 3: bake k18.
        cache.begin_frame();
        cache.get_or_bake(k18, b'C' as u32, &provider);
        assert_eq!(cache.slot_count(), 3);

        // Frame 4: adding k22 must evict oldest UNPINNED slot (k14), keeping pinned k10.
        cache.begin_frame();
        cache.get_or_bake(k22, b'D' as u32, &provider);
        assert_eq!(cache.slot_count(), 3);
        assert!(cache.get_baked(&k10).is_some(), "pinned slot must survive");
        assert!(cache.get_baked(&k14).is_none(), "oldest unpinned slot must evict");
        assert!(cache.get_baked(&k18).is_some());
        assert!(cache.get_baked(&k22).is_some());

        // Advance past TTL and compact: unpinned k18 and k22 expire, pinned k10 remains.
        for _ in 0..6 {
            cache.begin_frame();
        }
        let comp = cache.compact();
        assert!(comp.did_work());
        assert_eq!(comp.baked_slots_evicted, 2);
        assert_eq!(cache.slot_count(), 1);
        assert!(cache.get_baked(&k10).is_some());
        assert!(cache.verify_invariants().is_ok());
    }

    #[test]
    fn memory_budget_enforcement_and_compaction_stats() {
        let provider = SyntheticGlyphProvider::new();
        let mut probe = FontBakedCache::with_defaults();
        let k = probe.make_key(0, 32.0, 2.0, 0, 1, 1);
        probe.prewarm_ascii(k, &provider);
        let one_slot_bytes = probe.total_memory_bytes();
        assert!(one_slot_bytes > 0);

        let budget = one_slot_bytes + one_slot_bytes / 2;
        let cfg = CacheConfig {
            max_baked_slots: 16,
            max_memory_bytes: budget,
            auto_compact_on_pressure: true,
            baked_unused_ttl_frames: 100,
            glyph_unused_ttl_frames: 100,
            ..CacheConfig::default()
        };
        let mut cache = FontBakedCache::new(cfg);

        for (i, size) in [32.0, 34.0, 36.0].into_iter().enumerate() {
            cache.begin_frame();
            let key = cache.make_key(i as u32, size, 2.0, 0, 1, 1);
            cache.prewarm_ascii(key, &provider);
            cache.end_frame();
        }

        let stats = cache.stats();
        assert!(
            stats.total_memory_bytes <= budget,
            "memory {} exceeded budget {}",
            stats.total_memory_bytes,
            budget
        );
        assert!(stats.compaction_runs > 0);
        assert!(stats.total_evicted_slots > 0 || stats.total_evicted_glyphs > 0);
        assert!(stats.total_bytes_freed > 0);
        assert!(stats.peak_memory_bytes >= stats.total_memory_bytes);
        assert!(!cache.compaction_history().is_empty());
        assert!(cache.verify_invariants().is_ok());
    }

    #[test]
    fn stale_glyph_trimming_preserves_hot_and_fallback_glyphs() {
        let provider = SyntheticGlyphProvider::new();
        let cfg = CacheConfig {
            glyph_unused_ttl_frames: 10,
            baked_unused_ttl_frames: 1000,
            auto_compact_on_pressure: false,
            protect_fallback_glyphs: true,
            ..CacheConfig::default()
        };
        let mut cache = FontBakedCache::new(cfg);
        let key = cache.make_key(0, 16.0, 1.0, 0, 1, 1);

        // Frame 1: bake cold glyphs + fallback.
        cache.begin_frame();
        cache.get_or_bake(key, b'X' as u32, &provider);
        cache.get_or_bake(key, b'Y' as u32, &provider);
        cache.get_or_bake(key, UNICODE_FALLBACK_CHAR, &provider);

        // Keep 'X' hot on frame 15.
        for _ in 0..14 {
            cache.begin_frame();
        }
        cache.get_or_bake(key, b'X' as u32, &provider);

        let comp = cache.evict_stale_glyphs(10, true);
        assert_eq!(comp.glyphs_evicted, 1); // 'Y' evicted
        assert_eq!(comp.lookup_tables_rebuilt, 1);

        let slot = cache.get_baked(&key).expect("slot still alive");
        assert!(slot.is_glyph_loaded(b'X' as u32));
        assert!(!slot.is_glyph_loaded(b'Y' as u32));
        assert!(slot.is_glyph_loaded(UNICODE_FALLBACK_CHAR));
        assert!(cache.verify_invariants().is_ok());
    }

    #[test]
    fn measure_text_and_reset_stats_and_clear() {
        let provider = SyntheticGlyphProvider::new();
        let mut cache = FontBakedCache::with_defaults();
        let key = cache.make_key(0, 16.0, 1.0, 0, 1, 1);

        let width_line1 = cache.measure_text_width(key, "Cześć\nOK", &provider);
        let width_czech = cache.measure_text_width(key, "Cześć", &provider);
        assert!((width_line1 - width_czech).abs() < 1e-4);
        assert!(width_czech > 0.0);

        let slot_w = cache.get_baked(&key).unwrap().measure_text_width("Cześć");
        assert!((slot_w - width_czech).abs() < 1e-4);

        let before_reset = cache.stats();
        assert!(before_reset.cache_hits > 0);
        assert!(before_reset.cache_misses > 0);
        assert!(before_reset.hit_rate > 0.0 && before_reset.hit_rate <= 1.0);

        cache.reset_stats();
        let after_reset = cache.stats();
        assert_eq!(after_reset.cache_hits, 0);
        assert_eq!(after_reset.cache_misses, 0);
        assert_eq!(after_reset.total_bakes, 0);
        assert_eq!(after_reset.active_baked_slots, 1);

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.total_memory_bytes(), 0);
        assert!(cache.verify_invariants().is_ok());
    }

    #[test]
    fn manual_slot_eviction_and_config_sanitization() {
        let provider = SyntheticGlyphProvider::new();
        let bad_cfg = CacheConfig {
            max_baked_slots: 0,
            soft_memory_watermark_ratio: f32::NAN,
            size_quant_step: -1.0,
            density_quant_step: 0.0,
            fast_lookup_limit: 10,
            fallback_codepoints: Vec::new(),
            ..CacheConfig::default()
        };
        let mut cache = FontBakedCache::new(bad_cfg);
        assert_eq!(cache.config().max_baked_slots, 1);
        assert_eq!(
            cache.config().soft_memory_watermark_ratio,
            DEFAULT_SOFT_WATERMARK_RATIO
        );
        assert_eq!(cache.config().size_quant_step, DEFAULT_SIZE_QUANT_STEP);
        assert_eq!(cache.config().density_quant_step, DEFAULT_DENSITY_QUANT_STEP);
        assert!(cache.config().fast_lookup_limit > ASCII_PRINTABLE_END as usize);
        assert_eq!(cache.config().fallback_codepoints, vec![UNICODE_FALLBACK_CHAR]);

        let key = cache.make_key(0, 14.0, 1.0, 0, 1, 1);
        cache.prewarm_polish(key, &provider);
        assert_eq!(cache.slot_count(), 1);
        assert!(cache.evict_slot(&key).is_some());
        assert!(cache.evict_slot(&key).is_none());
        assert_eq!(cache.total_memory_bytes(), 0);
        assert!(cache.verify_invariants().is_ok());
    }
}
