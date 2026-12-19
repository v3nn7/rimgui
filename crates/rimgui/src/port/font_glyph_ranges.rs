// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Font configuration, glyph range builder, and official Unicode glyph range
//! tables ported 1:1 from Dear ImGui (`imgui.h` / `imgui_draw.cpp`).
//!
//! Includes:
//! - [`FontBuilderFlags`] and [`FontAtlasFlags`] bitflag types.
//! - [`FontConfig`] mirroring `ImFontConfig` with safe Rust ownership,
//!   builder methods, oversample resolution, and validation.
//! - [`GlyphRangesBuilder`] (aliased as [`ImFontGlyphRangesBuilder`]) backed
//!   by a compact `Vec<u32>` bit array with word-level range fills.
//! - Range-slice inspection, merging, and accumulative-offset unpacking helpers.
//! - Official sentinel-terminated glyph range tables: `default`, `latin_ext_a`
//!   (including Polish), `polish`, `greek`, `cyrillic`, `vietnamese`, `korean`,
//!   `japanese`, `chinese_simplified`, `chinese_full`, and `thai`.

use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::Vec2;

// ---------------------------------------------------------------------------
// Fundamental constants
// ---------------------------------------------------------------------------

/// Wide Unicode codepoint type matching Dear ImGui's `ImWchar32`.
pub type Wchar = u32;

/// Highest valid Unicode scalar codepoint (`IM_UNICODE_CODEPOINT_MAX` under
/// `IMGUI_USE_WCHAR32`).
pub const UNICODE_CODEPOINT_MAX: Wchar = 0x10_FFFF;

/// Highest Basic Multilingual Plane codepoint (`IM_UNICODE_CODEPOINT_MAX` under
/// default 16-bit `ImWchar16`).
pub const UNICODE_CODEPOINT_BMP_MAX: Wchar = 0xFFFF;

/// Unicode replacement character (`IM_UNICODE_CODEPOINT_INVALID`).
pub const UNICODE_CODEPOINT_INVALID: Wchar = 0xFFFD;

/// Sentinel value terminating every glyph range slice.
pub const GLYPH_RANGES_TERMINATOR: Wchar = 0;

/// Maximum debug name length matching `ImFontConfig::Name[40]`.
pub const FONT_CONFIG_MAX_NAME_LEN: usize = 40;

/// Default horizontal oversampling factor in Dear ImGui 1.80–1.91.
pub const DEFAULT_OVERSAMPLE_H: i32 = 2;

/// Default vertical oversampling factor in Dear ImGui 1.80–1.91.
pub const DEFAULT_OVERSAMPLE_V: i32 = 1;

// ---------------------------------------------------------------------------
// Flags (ImGuiFreeTypeBuilderFlags_ / ImFontAtlasFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Rasterizer/builder flags matching `ImFontConfig::FontBuilderFlags`
    /// (`ImGuiFreeTypeBuilderFlags_`).
    pub struct FontBuilderFlags(u32) {
        /// Default rasterizer settings.
        const NONE = 0;
        /// Disable hinting (usually produces smoother, softer outlines).
        const NO_HINTING = 1 << 0;
        /// Disable auto-hinter.
        const NO_AUTO_HINT = 1 << 1;
        /// Force usage of the auto-hinter over native font hints.
        const FORCE_AUTO_HINT = 1 << 2;
        /// Enable light hinting mode (smoother vertical metrics).
        const LIGHT_HINTING = 1 << 3;
        /// Strong monochrome hinting (1-bit target).
        const MONO_HINTING = 1 << 4;
        /// Synthesize bold weight.
        const BOLD = 1 << 5;
        /// Synthesize oblique/slanted style.
        const OBLIQUE = 1 << 6;
        /// Disable anti-aliasing (sharp 1-bit glyphs).
        const MONOCHROME = 1 << 7;
        /// Load embedded color glyphs (e.g., COLR/CBDT emoji).
        const LOAD_COLOR = 1 << 8;
        /// Enable bitmap glyph strikes inside TTF/OTF files.
        const BITMAP = 1 << 9;
    }
}

define_flags! {
    /// Atlas build flags matching Dear ImGui's `ImFontAtlasFlags_`.
    pub struct FontAtlasFlags(u32) {
        /// Default atlas build behavior.
        const NONE = 0;
        /// Do not round the texture height to a power of two.
        const NO_POWER_OF_TWO_HEIGHT = 1 << 0;
        /// Do not build software mouse cursor sprites into the atlas.
        const NO_MOUSE_CURSORS = 1 << 1;
        /// Do not build prebaked anti-aliased line textures into the atlas.
        const NO_BAKED_LINES = 1 << 2;
    }
}

// ---------------------------------------------------------------------------
// FontConfig (ImFontConfig)
// ---------------------------------------------------------------------------

/// Validation error returned by [`FontConfig::validate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontConfigError {
    /// `size_pixels` is negative or non-finite.
    InvalidSizePixels,
    /// `oversample_h` is negative.
    InvalidOversampleH,
    /// `oversample_v` is negative.
    InvalidOversampleV,
    /// `glyph_min_advance_x` or `glyph_max_advance_x` is invalid or inverted.
    InvalidAdvanceRange,
    /// `rasterizer_multiply` is non-finite or not strictly positive.
    InvalidRasterizerMultiply,
    /// `rasterizer_density` is non-finite or not strictly positive.
    InvalidRasterizerDensity,
    /// `font_no` is negative.
    InvalidFontNo,
    /// `glyph_ranges` is malformed (odd length before terminator or inverted pair).
    InvalidGlyphRanges,
}

impl fmt::Display for FontConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::InvalidSizePixels => "size_pixels must be finite and non-negative",
            Self::InvalidOversampleH => "oversample_h must be >= 0 (0 = auto)",
            Self::InvalidOversampleV => "oversample_v must be >= 0 (0 = auto)",
            Self::InvalidAdvanceRange => {
                "glyph advance bounds must be finite with min <= max and min >= 0"
            }
            Self::InvalidRasterizerMultiply => "rasterizer_multiply must be finite and > 0",
            Self::InvalidRasterizerDensity => "rasterizer_density must be finite and > 0",
            Self::InvalidFontNo => "font_no must be >= 0",
            Self::InvalidGlyphRanges => {
                "glyph_ranges must contain valid start <= end pairs terminated by 0"
            }
        };
        f.write_str(msg)
    }
}

/// Configuration for loading or merging a font source into a font atlas.
///
/// 1:1 safe-Rust port of Dear ImGui's `ImFontConfig`. Unlike C++, raw font
/// pointers and fixed `char Name[40]` buffers are omitted in favor of safe
/// Rust ownership (`Vec<Wchar>`, `String`, `Option<usize>`).
#[derive(Clone, Debug, PartialEq)]
pub struct FontConfig {
    /// Whether the atlas owns the supplied font byte buffer
    /// (`FontDataOwnedByAtlas`, default: `true`).
    pub font_data_owned_by_atlas: bool,
    /// Index of font face within a TTC/OTC font collection (`FontNo`, default: `0`).
    pub font_no: i32,
    /// Target size in pixels (`SizePixels`, default: `0.0`).
    pub size_pixels: f32,
    /// Horizontal oversampling factor (`OversampleH`, default: `2`; `0` = auto).
    pub oversample_h: i32,
    /// Vertical oversampling factor (`OversampleV`, default: `1`; `0` = auto).
    pub oversample_v: i32,
    /// Align rendered glyph positions to integer horizontal pixels
    /// (`PixelSnapH`, default: `false`).
    pub pixel_snap_h: bool,
    /// Extra horizontal/vertical spacing added between glyphs
    /// (`GlyphExtraSpacing`, default: `(0, 0)`).
    pub glyph_extra_spacing: Vec2,
    /// Pixel offset applied to every glyph in this source (`GlyphOffset`,
    /// default: `(0, 0)`).
    pub glyph_offset: Vec2,
    /// Optional sentinel-terminated glyph range pairs (`GlyphRanges`).
    /// Empty means "use default ranges".
    pub glyph_ranges: Vec<Wchar>,
    /// Minimum horizontal advance width in pixels (`GlyphMinAdvanceX`, default: `0.0`).
    pub glyph_min_advance_x: f32,
    /// Maximum horizontal advance width in pixels (`GlyphMaxAdvanceX`, default: `f32::MAX`).
    pub glyph_max_advance_x: f32,
    /// Merge this font source into the preceding font instead of creating a
    /// new font (`MergeMode`, default: `false`).
    pub merge_mode: bool,
    /// Backend-specific rasterizer/builder flags (`FontBuilderFlags`).
    pub font_builder_flags: FontBuilderFlags,
    /// Brighten (`> 1.0`) or darken (`< 1.0`) rasterized glyph alpha
    /// (`RasterizerMultiply`, default: `1.0`).
    pub rasterizer_multiply: f32,
    /// DPI rasterization density multiplier (`RasterizerDensity`, default: `1.0`).
    pub rasterizer_density: f32,
    /// Explicit ellipsis codepoint (`EllipsisChar`, default: `0` = auto-detect).
    pub ellipsis_char: Wchar,
    /// Human-readable font source name (`Name`).
    pub name: String,
    /// Optional destination font slot index (`DstFont`).
    pub dst_font_index: Option<usize>,
}

impl Default for FontConfig {
    #[inline]
    fn default() -> Self {
        Self {
            font_data_owned_by_atlas: true,
            font_no: 0,
            size_pixels: 0.0,
            oversample_h: DEFAULT_OVERSAMPLE_H,
            oversample_v: DEFAULT_OVERSAMPLE_V,
            pixel_snap_h: false,
            glyph_extra_spacing: Vec2::ZERO,
            glyph_offset: Vec2::ZERO,
            glyph_ranges: Vec::new(),
            glyph_min_advance_x: 0.0,
            glyph_max_advance_x: f32::MAX,
            merge_mode: false,
            font_builder_flags: FontBuilderFlags::NONE,
            rasterizer_multiply: 1.0,
            rasterizer_density: 1.0,
            ellipsis_char: 0,
            name: String::new(),
            dst_font_index: None,
        }
    }
}

impl FontConfig {
    /// Creates a new configuration initialized to Dear ImGui defaults.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `size_pixels`.
    #[inline]
    pub fn with_size(mut self, size_pixels: f32) -> Self {
        self.size_pixels = size_pixels;
        self
    }

    /// Sets `oversample_h` and `oversample_v`. Pass `0` for automatic selection.
    #[inline]
    pub fn with_oversample(mut self, h: i32, v: i32) -> Self {
        self.oversample_h = h;
        self.oversample_v = v;
        self
    }

    /// Sets `pixel_snap_h`.
    #[inline]
    pub fn with_pixel_snap_h(mut self, snap: bool) -> Self {
        self.pixel_snap_h = snap;
        self
    }

    /// Sets `merge_mode`.
    #[inline]
    pub fn with_merge_mode(mut self, merge: bool) -> Self {
        self.merge_mode = merge;
        self
    }

    /// Sets `glyph_offset`.
    #[inline]
    pub fn with_glyph_offset(mut self, offset: Vec2) -> Self {
        self.glyph_offset = offset;
        self
    }

    /// Sets `glyph_extra_spacing`.
    #[inline]
    pub fn with_glyph_extra_spacing(mut self, spacing: Vec2) -> Self {
        self.glyph_extra_spacing = spacing;
        self
    }

    /// Sets `glyph_min_advance_x` and `glyph_max_advance_x`.
    #[inline]
    pub fn with_advance_range(mut self, min_x: f32, max_x: f32) -> Self {
        self.glyph_min_advance_x = min_x;
        self.glyph_max_advance_x = max_x;
        self
    }

    /// Sets `rasterizer_multiply`.
    #[inline]
    pub fn with_rasterizer_multiply(mut self, factor: f32) -> Self {
        self.rasterizer_multiply = factor;
        self
    }

    /// Sets `rasterizer_density`.
    #[inline]
    pub fn with_rasterizer_density(mut self, density: f32) -> Self {
        self.rasterizer_density = density;
        self
    }

    /// Sets `ellipsis_char` from a Unicode scalar `char`.
    #[inline]
    pub fn with_ellipsis_char(mut self, ch: char) -> Self {
        self.ellipsis_char = ch as Wchar;
        self
    }

    /// Sets `font_builder_flags`.
    #[inline]
    pub fn with_builder_flags(mut self, flags: FontBuilderFlags) -> Self {
        self.font_builder_flags = flags;
        self
    }

    /// Sets `font_no` (face index inside a font collection).
    #[inline]
    pub fn with_font_no(mut self, font_no: i32) -> Self {
        self.font_no = font_no;
        self
    }

    /// Sets `font_data_owned_by_atlas`.
    #[inline]
    pub fn with_data_owned_by_atlas(mut self, owned: bool) -> Self {
        self.font_data_owned_by_atlas = owned;
        self
    }

    /// Sets `dst_font_index`.
    #[inline]
    pub fn with_dst_font_index(mut self, index: Option<usize>) -> Self {
        self.dst_font_index = index;
        self
    }

    /// Sets `name`, reusing the existing `String` capacity.
    #[inline]
    pub fn set_name(&mut self, name: &str) {
        self.name.clear();
        self.name.push_str(name);
    }

    /// Builder variant of [`Self::set_name`].
    #[inline]
    pub fn with_name(mut self, name: &str) -> Self {
        self.set_name(name);
        self
    }

    /// Returns `name` truncated on a UTF-8 char boundary to at most
    /// [`FONT_CONFIG_MAX_NAME_LEN`] bytes, matching `ImFontConfig::Name[40]`.
    pub fn short_name(&self) -> &str {
        if self.name.len() <= FONT_CONFIG_MAX_NAME_LEN {
            return &self.name;
        }
        let mut end = FONT_CONFIG_MAX_NAME_LEN;
        while end > 0 && !self.name.is_char_boundary(end) {
            end -= 1;
        }
        &self.name[..end]
    }

    /// Replaces `glyph_ranges` with a copy of `ranges`, appending a trailing
    /// `0` terminator if not already present.
    pub fn with_glyph_ranges(mut self, ranges: &[Wchar]) -> Self {
        self.glyph_ranges.clear();
        self.glyph_ranges.extend_from_slice(ranges);
        if self.glyph_ranges.last().copied() != Some(GLYPH_RANGES_TERMINATOR) {
            self.glyph_ranges.push(GLYPH_RANGES_TERMINATOR);
        }
        self
    }

    /// Returns `true` if explicit custom glyph ranges are configured.
    #[inline]
    pub fn has_custom_ranges(&self) -> bool {
        !self.glyph_ranges.is_empty() && self.glyph_ranges[0] != GLYPH_RANGES_TERMINATOR
    }

    /// Returns the configured glyph ranges, or [`GLYPH_RANGES_DEFAULT`] when empty.
    #[inline]
    pub fn glyph_ranges_or_default(&self) -> &[Wchar] {
        if self.has_custom_ranges() {
            &self.glyph_ranges
        } else {
            GLYPH_RANGES_DEFAULT
        }
    }

    /// Resolves effective `(oversample_h, oversample_v)` factors.
    ///
    /// When a field is `0` (automatic mode, as in Dear ImGui 1.92+), computes
    /// Dear ImGui's heuristic based on effective pixel size and `pixel_snap_h`.
    pub fn effective_oversample(&self) -> (i32, i32) {
        let eff_size = (self.size_pixels * self.rasterizer_density).max(0.0);
        let h = if self.oversample_h > 0 {
            self.oversample_h
        } else if self.pixel_snap_h && eff_size >= 16.0 {
            1
        } else if eff_size > 36.0 {
            1
        } else {
            DEFAULT_OVERSAMPLE_H
        };
        let v = if self.oversample_v > 0 {
            self.oversample_v
        } else {
            DEFAULT_OVERSAMPLE_V
        };
        (h, v)
    }

    /// Clamps a raw glyph horizontal advance width to
    /// `[glyph_min_advance_x, glyph_max_advance_x]`.
    #[inline]
    pub fn clamp_advance(&self, advance_x: f32) -> f32 {
        advance_x
            .max(self.glyph_min_advance_x)
            .min(self.glyph_max_advance_x)
    }

    /// Validates all fields of this configuration.
    pub fn validate(&self) -> Result<(), FontConfigError> {
        if !self.size_pixels.is_finite() || self.size_pixels < 0.0 {
            return Err(FontConfigError::InvalidSizePixels);
        }
        if self.oversample_h < 0 {
            return Err(FontConfigError::InvalidOversampleH);
        }
        if self.oversample_v < 0 {
            return Err(FontConfigError::InvalidOversampleV);
        }
        if !self.glyph_min_advance_x.is_finite()
            || !self.glyph_max_advance_x.is_finite()
            || self.glyph_min_advance_x < 0.0
            || self.glyph_min_advance_x > self.glyph_max_advance_x
        {
            return Err(FontConfigError::InvalidAdvanceRange);
        }
        if !self.rasterizer_multiply.is_finite() || self.rasterizer_multiply <= 0.0 {
            return Err(FontConfigError::InvalidRasterizerMultiply);
        }
        if !self.rasterizer_density.is_finite() || self.rasterizer_density <= 0.0 {
            return Err(FontConfigError::InvalidRasterizerDensity);
        }
        if self.font_no < 0 {
            return Err(FontConfigError::InvalidFontNo);
        }
        if !self.glyph_ranges.is_empty() && !is_valid_ranges(&self.glyph_ranges) {
            return Err(FontConfigError::InvalidGlyphRanges);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GlyphRangesBuilder (ImFontGlyphRangesBuilder)
// ---------------------------------------------------------------------------

/// Alias matching Dear ImGui's C++ class name.
pub type ImFontGlyphRangesBuilder = GlyphRangesBuilder;

/// Bit-array builder for combining glyph ranges from predefined tables, raw
/// ranges, individual characters, and UTF-8 strings.
///
/// 1:1 safe-Rust port of Dear ImGui's `ImFontGlyphRangesBuilder`. Bits are
/// packed 32 per `u32` word (`word = cp >> 5`, `mask = 1u32 << (cp & 31)`).
/// Backing storage grows lazily so BMP-only workloads never allocate memory
/// for supplementary Unicode planes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlyphRangesBuilder {
    /// Packed bitset storing one bit per Unicode codepoint (`UsedChars`).
    used_chars: Vec<u32>,
}

impl GlyphRangesBuilder {
    /// Creates an empty builder without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            used_chars: Vec::new(),
        }
    }

    /// Creates an empty builder pre-sized for the full BMP (`U+0000..=U+FFFF`,
    /// 2048 `u32` words / 8 KiB).
    #[inline]
    pub fn with_bmp_capacity() -> Self {
        let words = ((UNICODE_CODEPOINT_BMP_MAX as usize) >> 5) + 1;
        Self {
            used_chars: vec![0u32; words],
        }
    }

    /// Creates an empty builder pre-sized for all Unicode scalar values
    /// (`U+0000..=U+10FFFF`).
    #[inline]
    pub fn with_full_unicode_capacity() -> Self {
        let words = ((UNICODE_CODEPOINT_MAX as usize) >> 5) + 1;
        Self {
            used_chars: vec![0u32; words],
        }
    }

    /// Clears all set bits while preserving allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.used_chars.fill(0);
    }

    /// Returns `true` if no codepoints are currently marked.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.used_chars.iter().all(|&w| w == 0)
    }

    /// Returns the number of allocated `u32` words in the backing bit array.
    #[inline]
    pub fn word_count(&self) -> usize {
        self.used_chars.len()
    }

    /// Returns the number of codepoint bits currently allocated without resizing.
    #[inline]
    pub fn bit_capacity(&self) -> usize {
        self.used_chars.len() * 32
    }

    /// Returns `true` if codepoint `n` is marked (`GetBit`).
    #[inline]
    pub fn get_bit(&self, n: Wchar) -> bool {
        let word_idx = (n >> 5) as usize;
        self.used_chars
            .get(word_idx)
            .is_some_and(|&w| (w & (1u32 << (n & 31))) != 0)
    }

    /// Marks codepoint `n` (`SetBit`). Out-of-range values above
    /// [`UNICODE_CODEPOINT_MAX`] are ignored.
    #[inline]
    pub fn set_bit(&mut self, n: Wchar) {
        if n > UNICODE_CODEPOINT_MAX {
            return;
        }
        let word_idx = (n >> 5) as usize;
        if word_idx >= self.used_chars.len() {
            self.used_chars.resize(word_idx + 1, 0);
        }
        self.used_chars[word_idx] |= 1u32 << (n & 31);
    }

    /// Clears the bit for codepoint `n` if allocated.
    #[inline]
    pub fn clear_bit(&mut self, n: Wchar) {
        let word_idx = (n >> 5) as usize;
        if let Some(word) = self.used_chars.get_mut(word_idx) {
            *word &= !(1u32 << (n & 31));
        }
    }

    /// Adds a single Unicode scalar character (`AddChar`).
    #[inline]
    pub fn add_char(&mut self, c: char) {
        self.set_bit(c as Wchar);
    }

    /// Adds a raw codepoint (`AddChar`).
    #[inline]
    pub fn add_codepoint(&mut self, cp: Wchar) {
        self.set_bit(cp);
    }

    /// Removes a single Unicode scalar character.
    #[inline]
    pub fn remove_char(&mut self, c: char) {
        self.clear_bit(c as Wchar);
    }

    /// Adds every character in a UTF-8 string (`AddText`).
    #[inline]
    pub fn add_text(&mut self, text: &str) {
        for c in text.chars() {
            self.set_bit(c as Wchar);
        }
    }

    /// Decodes `bytes` as UTF-8 and adds every character, substituting
    /// [`UNICODE_CODEPOINT_INVALID`] (`U+FFFD`) for invalid byte sequences
    /// (matching `ImTextCharFromUtf8` in Dear ImGui).
    pub fn add_text_bytes(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            match core::str::from_utf8(bytes) {
                Ok(valid) => {
                    self.add_text(valid);
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) = core::str::from_utf8(&bytes[..valid_up_to]) {
                            self.add_text(valid);
                        }
                    }
                    self.set_bit(UNICODE_CODEPOINT_INVALID);
                    let skip = err.error_len().unwrap_or(bytes.len() - valid_up_to);
                    bytes = &bytes[valid_up_to + skip..];
                }
            }
        }
    }

    /// Marks every codepoint in the inclusive range `start..=end` using fast
    /// word-level bitmasks. Inverted ranges (`start > end`) are ignored, and
    /// `end` is clamped to [`UNICODE_CODEPOINT_MAX`].
    pub fn add_range_inclusive(&mut self, start: Wchar, end: Wchar) {
        let end = end.min(UNICODE_CODEPOINT_MAX);
        if start > end {
            return;
        }
        let start_word = (start >> 5) as usize;
        let end_word = (end >> 5) as usize;
        if end_word >= self.used_chars.len() {
            self.used_chars.resize(end_word + 1, 0);
        }
        let start_bit = start & 31;
        let end_bit = end & 31;
        if start_word == end_word {
            let mask = (!0u32 << start_bit) & (!0u32 >> (31 - end_bit));
            self.used_chars[start_word] |= mask;
        } else {
            self.used_chars[start_word] |= !0u32 << start_bit;
            self.used_chars[(start_word + 1)..end_word].fill(!0u32);
            self.used_chars[end_word] |= !0u32 >> (31 - end_bit);
        }
    }

    /// Clears every codepoint in the inclusive range `start..=end`.
    pub fn remove_range_inclusive(&mut self, start: Wchar, end: Wchar) {
        let end = end.min(UNICODE_CODEPOINT_MAX);
        if start > end || self.used_chars.is_empty() {
            return;
        }
        let max_word = self.used_chars.len() - 1;
        let start_word = (start >> 5) as usize;
        if start_word > max_word {
            return;
        }
        let end_word = ((end >> 5) as usize).min(max_word);
        let start_bit = start & 31;
        let end_bit = if (end >> 5) as usize > max_word {
            31
        } else {
            end & 31
        };
        if start_word == end_word {
            let mask = (!0u32 << start_bit) & (!0u32 >> (31 - end_bit));
            self.used_chars[start_word] &= !mask;
        } else {
            self.used_chars[start_word] &= !(!0u32 << start_bit);
            self.used_chars[(start_word + 1)..end_word].fill(0);
            self.used_chars[end_word] &= !(!0u32 >> (31 - end_bit));
        }
    }

    /// Adds all inclusive `(start, end)` pairs from a `0`-terminated range
    /// slice (`AddRanges`). Safely stops on either a `0` sentinel or end of
    /// slice (even if malformed/odd-length).
    pub fn add_ranges(&mut self, ranges: &[Wchar]) {
        for (start, end) in range_pairs(ranges) {
            self.add_range_inclusive(start, end);
        }
    }

    /// Removes all inclusive `(start, end)` pairs from a `0`-terminated range
    /// slice.
    pub fn remove_ranges(&mut self, ranges: &[Wchar]) {
        for (start, end) in range_pairs(ranges) {
            self.remove_range_inclusive(start, end);
        }
    }

    /// Sets every bit present in `other` (`self |= other`).
    pub fn union_with(&mut self, other: &Self) {
        if other.used_chars.len() > self.used_chars.len() {
            self.used_chars.resize(other.used_chars.len(), 0);
        }
        for (dst, &src) in self.used_chars.iter_mut().zip(other.used_chars.iter()) {
            *dst |= src;
        }
    }

    /// Keeps only bits present in both `self` and `other` (`self &= other`).
    pub fn intersect_with(&mut self, other: &Self) {
        let common = self.used_chars.len().min(other.used_chars.len());
        for i in 0..common {
            self.used_chars[i] &= other.used_chars[i];
        }
        self.used_chars[common..].fill(0);
    }

    /// Clears every bit present in `other` (`self &= !other`).
    pub fn subtract(&mut self, other: &Self) {
        for (dst, &src) in self.used_chars.iter_mut().zip(other.used_chars.iter()) {
            *dst &= !src;
        }
    }

    /// Returns the total number of marked codepoints.
    #[inline]
    pub fn count_glyphs(&self) -> usize {
        self.used_chars
            .iter()
            .map(|&w| w.count_ones() as usize)
            .sum()
    }

    /// Appends compacted, sorted, inclusive `(start, end)` pairs followed by a
    /// trailing `0` sentinel into `out_ranges` (`BuildRanges`).
    ///
    /// Codepoint `0` is skipped so it can never prematurely terminate the
    /// sentinel-terminated output list.
    pub fn build_ranges(&self, out_ranges: &mut Vec<Wchar>) {
        let mut current: Option<(Wchar, Wchar)> = None;

        'outer: for (word_idx, &word) in self.used_chars.iter().enumerate() {
            if word == 0 {
                continue;
            }
            let base = (word_idx as Wchar) << 5;
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros();
                w &= w - 1;
                let cp = base | bit;
                if cp == GLYPH_RANGES_TERMINATOR {
                    continue;
                }
                if cp > UNICODE_CODEPOINT_MAX {
                    break 'outer;
                }
                match current {
                    Some((start, end)) if cp == end + 1 => {
                        current = Some((start, cp));
                    }
                    Some((start, end)) => {
                        out_ranges.push(start);
                        out_ranges.push(end);
                        current = Some((cp, cp));
                    }
                    None => {
                        current = Some((cp, cp));
                    }
                }
            }
        }

        if let Some((start, end)) = current {
            out_ranges.push(start);
            out_ranges.push(end);
        }
        out_ranges.push(GLYPH_RANGES_TERMINATOR);
    }

    /// Convenience wrapper that builds and returns a fresh sentinel-terminated
    /// range vector.
    pub fn to_ranges(&self) -> Vec<Wchar> {
        let mut out = Vec::new();
        self.build_ranges(&mut out);
        out
    }
}

// ---------------------------------------------------------------------------
// Range-slice utilities
// ---------------------------------------------------------------------------

/// Iterator over valid `(start, end)` inclusive pairs in a `0`-terminated
/// glyph range slice.
pub struct RangePairs<'a> {
    ranges: &'a [Wchar],
    index: usize,
}

impl Iterator for RangePairs<'_> {
    type Item = (Wchar, Wchar);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let start = *self.ranges.get(self.index)?;
        if start == GLYPH_RANGES_TERMINATOR {
            return None;
        }
        let end = *self.ranges.get(self.index + 1)?;
        self.index += 2;
        Some((start, end))
    }
}

/// Returns an iterator over `(start, end)` inclusive pairs in `ranges`,
/// stopping at the first `0` terminator or the end of the slice.
#[inline]
pub fn range_pairs(ranges: &[Wchar]) -> RangePairs<'_> {
    RangePairs { ranges, index: 0 }
}

/// Returns the number of `(start, end)` pairs before the terminator.
#[inline]
pub fn range_pair_count(ranges: &[Wchar]) -> usize {
    range_pairs(ranges).count()
}

/// Returns `true` if `codepoint` lies inside any `(start, end)` pair in `ranges`.
#[inline]
pub fn range_contains(ranges: &[Wchar], codepoint: Wchar) -> bool {
    if codepoint == GLYPH_RANGES_TERMINATOR {
        return false;
    }
    range_pairs(ranges).any(|(start, end)| codepoint >= start && codepoint <= end)
}

/// Returns the sum of codepoint counts across pairs in `ranges` (does not
/// deduplicate overlapping pairs; use [`GlyphRangesBuilder::count_glyphs`]
/// for exact deduplicated counts).
pub fn range_count_codepoints(ranges: &[Wchar]) -> usize {
    let mut total = 0usize;
    for (start, end) in range_pairs(ranges) {
        if start <= end {
            total += (end - start) as usize + 1;
        }
    }
    total
}

/// Validates that `ranges` consists of zero or more valid `start <= end`
/// pairs (with `end <= UNICODE_CODEPOINT_MAX`) terminated by `0`.
pub fn is_valid_ranges(ranges: &[Wchar]) -> bool {
    let mut i = 0;
    while i < ranges.len() {
        let start = ranges[i];
        if start == GLYPH_RANGES_TERMINATOR {
            return true;
        }
        let Some(&end) = ranges.get(i + 1) else {
            return false;
        };
        if start > end || end > UNICODE_CODEPOINT_MAX {
            return false;
        }
        i += 2;
    }
    false
}

/// Merges multiple sentinel-terminated range slices into a single sorted,
/// coalesced, deduplicated, sentinel-terminated range vector.
pub fn merge_ranges(lists: &[&[Wchar]]) -> Vec<Wchar> {
    let mut builder = GlyphRangesBuilder::new();
    for list in lists {
        builder.add_ranges(list);
    }
    builder.to_ranges()
}

/// Unpacks Dear ImGui-style accumulative delta offsets starting at
/// `base_codepoint` into single-codepoint `(cp, cp)` pairs followed by `0`.
///
/// Mirrors `UnpackAccumulativeOffsetsIntoRanges` from `imgui_draw.cpp`.
pub fn unpack_accumulative_offsets(base_codepoint: Wchar, offsets: &[u16]) -> Vec<Wchar> {
    let mut out = Vec::with_capacity(offsets.len() * 2 + 1);
    let mut cp = base_codepoint;
    for &delta in offsets {
        cp = cp.saturating_add(delta as Wchar);
        if cp == GLYPH_RANGES_TERMINATOR || cp > UNICODE_CODEPOINT_MAX {
            continue;
        }
        out.push(cp);
        out.push(cp);
    }
    out.push(GLYPH_RANGES_TERMINATOR);
    out
}

/// Combines `base_ranges` with delta-encoded offsets anchored at
/// `base_codepoint`, returning a sorted, coalesced range list.
pub fn unpack_accumulative_offsets_with_base(
    base_ranges: &[Wchar],
    base_codepoint: Wchar,
    offsets: &[u16],
) -> Vec<Wchar> {
    let mut builder = GlyphRangesBuilder::new();
    builder.add_ranges(base_ranges);
    let mut cp = base_codepoint;
    for &delta in offsets {
        cp = cp.saturating_add(delta as Wchar);
        if cp != GLYPH_RANGES_TERMINATOR && cp <= UNICODE_CODEPOINT_MAX {
            builder.set_bit(cp);
        }
    }
    builder.to_ranges()
}

// ---------------------------------------------------------------------------
// Official Dear ImGui glyph range tables (imgui_draw.cpp)
// ---------------------------------------------------------------------------

/// Default glyph ranges (`GetGlyphRangesDefault`): Basic Latin + Latin-1 Supplement.
pub const GLYPH_RANGES_DEFAULT: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0,
];

/// Basic Latin + Latin-1 Supplement + full Latin Extended-A (`U+0100..=U+017F`),
/// covering Polish, Czech, Slovak, Hungarian, Turkish, Baltic, and Esperanto.
pub const GLYPH_RANGES_LATIN_EXT_A: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x0100, 0x017F, // Latin Extended-A (incl. Polish ĄąĆćĘęŁłŃńŚśŹźŻż)
    0,
];

/// Minimal Polish glyph ranges: Basic Latin + Latin-1 Supplement (which already
/// contains `Ó`/`ó`) plus the exact Polish Latin Extended-A letters
/// (`ĄąĆćĘęŁłŃńŚśŹźŻż`).
pub const GLYPH_RANGES_POLISH: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement (incl. Ó/ó)
    0x0104, 0x0107, // Ą ą Ć ć
    0x0118, 0x0119, // Ę ę
    0x0141, 0x0144, // Ł ł Ń ń
    0x015A, 0x015B, // Ś ś
    0x0179, 0x017C, // Ź ź Ż ż
    0,
];

/// Greek glyph ranges (`GetGlyphRangesGreek`).
pub const GLYPH_RANGES_GREEK: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x0370, 0x03FF, // Greek and Coptic
    0,
];

/// Cyrillic glyph ranges (`GetGlyphRangesCyrillic`).
pub const GLYPH_RANGES_CYRILLIC: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x0400, 0x052F, // Cyrillic + Cyrillic Supplement
    0x2DE0, 0x2DFF, // Cyrillic Extended-A
    0xA640, 0xA69F, // Cyrillic Extended-B
    0,
];

/// Vietnamese glyph ranges (`GetGlyphRangesVietnamese`).
pub const GLYPH_RANGES_VIETNAMESE: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x0102, 0x0103, // Ă ă
    0x0110, 0x0111, // Đ đ
    0x0128, 0x0129, // Ĩ ĩ
    0x0168, 0x0169, // Ũ ũ
    0x01A0, 0x01A1, // Ơ ơ
    0x01AF, 0x01B0, // Ư ư
    0x1EA0, 0x1EF9, // Latin Extended Additional (Vietnamese tone combinations)
    0,
];

/// Korean glyph ranges (`GetGlyphRangesKorean`).
pub const GLYPH_RANGES_KOREAN: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x3131, 0x3163, // Hangul Compatibility Jamo
    0xAC00, 0xD7A3, // Hangul Syllables (가..힣)
    0xFFFD, 0xFFFD, // Replacement character (invalid)
    0,
];

/// Japanese base ranges without CJK Unified Ideograms (kana + punctuation).
pub const GLYPH_RANGES_JAPANESE_BASE: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x3000, 0x30FF, // CJK Symbols & Punctuation, Hiragana, Katakana
    0x31F0, 0x31FF, // Katakana Phonetic Extensions
    0xFF00, 0xFFEF, // Halfwidth and Fullwidth Forms
    0xFFFD, 0xFFFD, // Replacement character (invalid)
    0,
];

/// Japanese glyph ranges (`GetGlyphRangesJapanese`).
///
/// Covers all base ranges from `imgui_draw.cpp` plus the complete CJK Unified
/// Ideographs block (`U+4E00..=U+9FAF`). To build a smaller JIS-only subset,
/// pair [`GLYPH_RANGES_JAPANESE_BASE`] with [`unpack_accumulative_offsets_with_base`].
pub const GLYPH_RANGES_JAPANESE: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x3000, 0x30FF, // CJK Symbols & Punctuation, Hiragana, Katakana
    0x31F0, 0x31FF, // Katakana Phonetic Extensions
    0x4E00, 0x9FAF, // CJK Unified Ideographs (Kanji)
    0xFF00, 0xFFEF, // Halfwidth and Fullwidth Forms
    0xFFFD, 0xFFFD, // Replacement character (invalid)
    0,
];

/// Chinese base ranges without CJK Unified Ideograms (punctuation + kana + fullwidth).
pub const GLYPH_RANGES_CHINESE_BASE: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x2000, 0x206F, // General Punctuation
    0x3000, 0x30FF, // CJK Symbols & Punctuation, Hiragana, Katakana
    0x31F0, 0x31FF, // Katakana Phonetic Extensions
    0xFF00, 0xFFEF, // Halfwidth and Fullwidth Forms
    0xFFFD, 0xFFFD, // Replacement character (invalid)
    0,
];

/// Simplified Chinese glyph ranges (`GetGlyphRangesChineseSimplifiedCommon` base
/// + core CJK Unified Ideographs `U+4E00..=U+9FA5`).
///
/// Note: Dear ImGui's `GetGlyphRangesChineseSimplifiedCommon()` filters
/// `U+4E00..=U+9FA5` through a ~2500-entry accumulative offset table; pass
/// custom delta offsets to [`unpack_accumulative_offsets_with_base`] with
/// [`GLYPH_RANGES_CHINESE_BASE`] when a compact atlas subset is desired.
pub const GLYPH_RANGES_CHINESE_SIMPLIFIED: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x2000, 0x206F, // General Punctuation
    0x3000, 0x30FF, // CJK Symbols & Punctuation, Hiragana, Katakana
    0x31F0, 0x31FF, // Katakana Phonetic Extensions
    0x4E00, 0x9FA5, // CJK Unified Ideographs (core block)
    0xFF00, 0xFFEF, // Halfwidth and Fullwidth Forms
    0xFFFD, 0xFFFD, // Replacement character (invalid)
    0,
];

/// Full Chinese glyph ranges (`GetGlyphRangesChineseFull`).
pub const GLYPH_RANGES_CHINESE_FULL: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x2000, 0x206F, // General Punctuation
    0x3000, 0x30FF, // CJK Symbols & Punctuation, Hiragana, Katakana
    0x31F0, 0x31FF, // Katakana Phonetic Extensions
    0x4E00, 0x9FAF, // CJK Unified Ideographs
    0xFF00, 0xFFEF, // Halfwidth and Fullwidth Forms
    0xFFFD, 0xFFFD, // Replacement character (invalid)
    0,
];

/// Thai glyph ranges (`GetGlyphRangesThai`).
pub const GLYPH_RANGES_THAI: &[Wchar] = &[
    0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement
    0x2010, 0x205E, // General Punctuation
    0x0E00, 0x0E7F, // Thai
    0,
];

/// Returns `ImFontAtlas::GetGlyphRangesDefault()`.
#[inline]
pub const fn glyph_ranges_default() -> &'static [Wchar] {
    GLYPH_RANGES_DEFAULT
}

/// Returns Basic Latin + Latin-1 Supplement + Latin Extended-A (incl. Polish).
#[inline]
pub const fn glyph_ranges_latin_ext_a() -> &'static [Wchar] {
    GLYPH_RANGES_LATIN_EXT_A
}

/// Returns Basic Latin + Latin-1 Supplement + minimal Polish diacritics.
#[inline]
pub const fn glyph_ranges_polish() -> &'static [Wchar] {
    GLYPH_RANGES_POLISH
}

/// Returns `ImFontAtlas::GetGlyphRangesGreek()`.
#[inline]
pub const fn glyph_ranges_greek() -> &'static [Wchar] {
    GLYPH_RANGES_GREEK
}

/// Returns `ImFontAtlas::GetGlyphRangesCyrillic()`.
#[inline]
pub const fn glyph_ranges_cyrillic() -> &'static [Wchar] {
    GLYPH_RANGES_CYRILLIC
}

/// Returns `ImFontAtlas::GetGlyphRangesVietnamese()`.
#[inline]
pub const fn glyph_ranges_vietnamese() -> &'static [Wchar] {
    GLYPH_RANGES_VIETNAMESE
}

/// Returns `ImFontAtlas::GetGlyphRangesKorean()`.
#[inline]
pub const fn glyph_ranges_korean() -> &'static [Wchar] {
    GLYPH_RANGES_KOREAN
}

/// Returns `ImFontAtlas::GetGlyphRangesJapanese()`.
#[inline]
pub const fn glyph_ranges_japanese() -> &'static [Wchar] {
    GLYPH_RANGES_JAPANESE
}

/// Returns Simplified Chinese glyph ranges (`GetGlyphRangesChineseSimplifiedCommon`
/// base + core CJK block).
#[inline]
pub const fn glyph_ranges_chinese_simplified() -> &'static [Wchar] {
    GLYPH_RANGES_CHINESE_SIMPLIFIED
}

/// Returns `ImFontAtlas::GetGlyphRangesChineseFull()`.
#[inline]
pub const fn glyph_ranges_chinese_full() -> &'static [Wchar] {
    GLYPH_RANGES_CHINESE_FULL
}

/// Returns `ImFontAtlas::GetGlyphRangesThai()`.
#[inline]
pub const fn glyph_ranges_thai() -> &'static [Wchar] {
    GLYPH_RANGES_THAI
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn font_config_defaults_and_builders() {
        let cfg = FontConfig::default();
        assert!(cfg.font_data_owned_by_atlas);
        assert_eq!(cfg.font_no, 0);
        assert_eq!(cfg.size_pixels, 0.0);
        assert_eq!(cfg.oversample_h, DEFAULT_OVERSAMPLE_H);
        assert_eq!(cfg.oversample_v, DEFAULT_OVERSAMPLE_V);
        assert!(!cfg.pixel_snap_h);
        assert_eq!(cfg.glyph_extra_spacing, Vec2::ZERO);
        assert_eq!(cfg.glyph_offset, Vec2::ZERO);
        assert!(!cfg.has_custom_ranges());
        assert_eq!(cfg.glyph_ranges_or_default(), GLYPH_RANGES_DEFAULT);
        assert_eq!(cfg.glyph_min_advance_x, 0.0);
        assert_eq!(cfg.glyph_max_advance_x, f32::MAX);
        assert!(!cfg.merge_mode);
        assert_eq!(cfg.font_builder_flags, FontBuilderFlags::NONE);
        assert_eq!(cfg.rasterizer_multiply, 1.0);
        assert_eq!(cfg.rasterizer_density, 1.0);
        assert_eq!(cfg.ellipsis_char, 0);
        assert!(cfg.name.is_empty());
        assert_eq!(cfg.dst_font_index, None);
        assert_eq!(cfg.validate(), Ok(()));

        let custom = FontConfig::new()
            .with_size(18.0)
            .with_oversample(0, 0)
            .with_pixel_snap_h(true)
            .with_merge_mode(true)
            .with_glyph_offset(Vec2::new(0.0, 1.0))
            .with_glyph_extra_spacing(Vec2::new(0.5, 0.0))
            .with_advance_range(8.0, 16.0)
            .with_rasterizer_multiply(1.15)
            .with_rasterizer_density(2.0)
            .with_ellipsis_char('\u{2026}')
            .with_builder_flags(FontBuilderFlags::LIGHT_HINTING | FontBuilderFlags::LOAD_COLOR)
            .with_font_no(1)
            .with_data_owned_by_atlas(false)
            .with_dst_font_index(Some(2))
            .with_name("Roboto-Regular.ttf")
            .with_glyph_ranges(&[0x0020, 0x007E]);

        assert_eq!(custom.validate(), Ok(()));
        assert!(custom.has_custom_ranges());
        assert_eq!(custom.glyph_ranges, vec![0x0020, 0x007E, 0]);
        assert_eq!(custom.ellipsis_char, 0x2026);
        assert_eq!(custom.effective_oversample(), (1, 1));
        assert_eq!(custom.clamp_advance(4.0), 8.0);
        assert_eq!(custom.clamp_advance(12.0), 12.0);
        assert_eq!(custom.clamp_advance(24.0), 16.0);
        assert!(custom.font_builder_flags.contains(FontBuilderFlags::LOAD_COLOR));
        assert!(!custom.font_builder_flags.contains(FontBuilderFlags::MONO_HINTING));
    }

    #[test]
    fn font_config_short_name_utf8_boundary() {
        let mut cfg = FontConfig::new();
        // 39 ASCII bytes + 2-byte 'é' = 41 bytes; truncation must stop at 39.
        let mut name = "a".repeat(39);
        name.push('é');
        cfg.set_name(&name);
        assert_eq!(cfg.short_name().len(), 39);
        assert_eq!(cfg.short_name(), "a".repeat(39).as_str());
    }

    #[test]
    fn font_config_validation_errors() {
        assert_eq!(
            FontConfig::new().with_size(-1.0).validate(),
            Err(FontConfigError::InvalidSizePixels)
        );
        assert_eq!(
            FontConfig::new().with_size(f32::NAN).validate(),
            Err(FontConfigError::InvalidSizePixels)
        );
        assert_eq!(
            FontConfig::new().with_oversample(-1, 1).validate(),
            Err(FontConfigError::InvalidOversampleH)
        );
        assert_eq!(
            FontConfig::new().with_oversample(1, -2).validate(),
            Err(FontConfigError::InvalidOversampleV)
        );
        assert_eq!(
            FontConfig::new().with_advance_range(12.0, 8.0).validate(),
            Err(FontConfigError::InvalidAdvanceRange)
        );
        assert_eq!(
            FontConfig::new().with_rasterizer_multiply(0.0).validate(),
            Err(FontConfigError::InvalidRasterizerMultiply)
        );
        assert_eq!(
            FontConfig::new().with_rasterizer_density(-1.0).validate(),
            Err(FontConfigError::InvalidRasterizerDensity)
        );
        assert_eq!(
            FontConfig::new().with_font_no(-1).validate(),
            Err(FontConfigError::InvalidFontNo)
        );
        assert_eq!(
            FontConfig::new()
                .with_glyph_ranges(&[0x0050, 0x0040, 0])
                .validate(),
            Err(FontConfigError::InvalidGlyphRanges)
        );
        let mut odd = FontConfig::new();
        odd.glyph_ranges = vec![0x0020, 0x007E, 0x0100, 0];
        assert_eq!(odd.validate(), Err(FontConfigError::InvalidGlyphRanges));
    }

    #[test]
    fn builder_bits_and_capacity() {
        let mut b = GlyphRangesBuilder::new();
        assert!(b.is_empty());
        assert_eq!(b.word_count(), 0);
        assert!(!b.get_bit(65));

        b.set_bit(65);
        b.set_bit(0x1F600);
        b.set_bit(UNICODE_CODEPOINT_MAX);
        b.set_bit(UNICODE_CODEPOINT_MAX + 1); // ignored safely

        assert!(!b.is_empty());
        assert!(b.get_bit(65));
        assert!(b.get_bit(0x1F600));
        assert!(b.get_bit(UNICODE_CODEPOINT_MAX));
        assert!(!b.get_bit(UNICODE_CODEPOINT_MAX + 1));
        assert_eq!(b.count_glyphs(), 3);

        b.clear_bit(0x1F600);
        assert!(!b.get_bit(0x1F600));
        assert_eq!(b.count_glyphs(), 2);

        let cap = b.bit_capacity();
        b.clear();
        assert!(b.is_empty());
        assert_eq!(b.bit_capacity(), cap);
        assert_eq!(b.to_ranges(), vec![0]);

        let bmp = GlyphRangesBuilder::with_bmp_capacity();
        assert_eq!(bmp.word_count(), 2048);
        assert_eq!(bmp.bit_capacity(), 65536);
    }

    #[test]
    fn builder_add_text_and_lossy_bytes() {
        let mut b = GlyphRangesBuilder::new();
        b.add_text("ABC€😀");
        assert!(b.get_bit('A' as Wchar));
        assert!(b.get_bit('C' as Wchar));
        assert!(b.get_bit('€' as Wchar));
        assert!(b.get_bit('😀' as Wchar));
        assert_eq!(b.to_ranges(), vec![65, 67, 0x20AC, 0x20AC, 0x1F600, 0x1F600, 0]);

        b.clear();
        b.add_text_bytes(b"Hi\xFF\xFE!");
        assert!(b.get_bit('H' as Wchar));
        assert!(b.get_bit('i' as Wchar));
        assert!(b.get_bit('!' as Wchar));
        assert!(b.get_bit(UNICODE_CODEPOINT_INVALID));
        assert_eq!(b.count_glyphs(), 4);
    }

    #[test]
    fn builder_word_level_range_ops_and_set_algebra() {
        let mut b = GlyphRangesBuilder::new();
        // Single-word range inside word 0.
        b.add_range_inclusive(5, 10);
        // Cross-word range spanning words 1..=4.
        b.add_range_inclusive(30, 140);
        // Inverted range ignored.
        b.add_range_inclusive(200, 100);
        assert_eq!(b.count_glyphs(), 6 + 111);
        assert_eq!(b.to_ranges(), vec![5, 10, 30, 140, 0]);

        // Remove middle cross-word slice.
        b.remove_range_inclusive(35, 130);
        assert_eq!(b.to_ranges(), vec![5, 10, 30, 34, 131, 140, 0]);

        // Codepoint 0 is skipped by build_ranges so it cannot truncate output.
        b.set_bit(0);
        b.set_bit(1);
        let built = b.to_ranges();
        assert_eq!(built[0], 1);
        assert!(is_valid_ranges(&built));

        let mut a = GlyphRangesBuilder::new();
        a.add_ranges(&[0x0041, 0x0045, 0]);
        let mut c = GlyphRangesBuilder::new();
        c.add_ranges(&[0x0043, 0x0047, 0]);

        let mut u = a.clone();
        u.union_with(&c);
        assert_eq!(u.to_ranges(), vec![0x0041, 0x0047, 0]);

        let mut inter = a.clone();
        inter.intersect_with(&c);
        assert_eq!(inter.to_ranges(), vec![0x0043, 0x0045, 0]);

        let mut diff = a.clone();
        diff.subtract(&c);
        assert_eq!(diff.to_ranges(), vec![0x0041, 0x0042, 0]);
    }

    #[test]
    fn range_helpers_and_accumulative_offsets() {
        let merged = merge_ranges(&[&[0x0020, 0x0040, 0], &[0x0030, 0x0050, 0], &[0x0051, 0x0055, 0]]);
        assert_eq!(merged, vec![0x0020, 0x0055, 0]);
        assert_eq!(range_pair_count(&merged), 1);
        assert_eq!(range_count_codepoints(&merged), 0x0055 - 0x0020 + 1);
        assert!(range_contains(&merged, 0x0041));
        assert!(!range_contains(&merged, 0x001F));
        assert!(!range_contains(&merged, 0));

        let unpacked = unpack_accumulative_offsets(0x4E00, &[0, 1, 5, 2]);
        assert_eq!(
            unpacked,
            vec![0x4E00, 0x4E00, 0x4E01, 0x4E01, 0x4E06, 0x4E06, 0x4E08, 0x4E08, 0]
        );

        let combined = unpack_accumulative_offsets_with_base(GLYPH_RANGES_DEFAULT, 0x4E00, &[0, 1, 2]);
        assert_eq!(combined, vec![0x0020, 0x00FF, 0x4E00, 0x4E01, 0x4E03, 0x4E03, 0]);
    }

    #[test]
    fn official_tables_valid_and_contain_expected_scripts() {
        let all_tables: &[&[Wchar]] = &[
            glyph_ranges_default(),
            glyph_ranges_latin_ext_a(),
            glyph_ranges_polish(),
            glyph_ranges_greek(),
            glyph_ranges_cyrillic(),
            glyph_ranges_vietnamese(),
            glyph_ranges_korean(),
            glyph_ranges_japanese(),
            glyph_ranges_chinese_simplified(),
            glyph_ranges_chinese_full(),
            glyph_ranges_thai(),
        ];

        for table in all_tables {
            assert!(is_valid_ranges(table));
            assert!(range_pair_count(table) >= 1);
            assert!(range_contains(table, 'A' as Wchar));
            assert!(range_contains(table, ' ' as Wchar));
        }

        // Polish diacritics present in both latin_ext_a and minimal polish table.
        for ch in "ĄąĆćĘęŁłŃńÓóŚśŹźŻż".chars() {
            assert!(range_contains(glyph_ranges_latin_ext_a(), ch as Wchar));
            assert!(range_contains(glyph_ranges_polish(), ch as Wchar));
        }
        // Greek, Cyrillic, Vietnamese, Korean, Japanese, Chinese, Thai spot checks.
        for ch in "ΩαΨω".chars() {
            assert!(range_contains(glyph_ranges_greek(), ch as Wchar));
        }
        for ch in "ЯёЀҁ".chars() {
            assert!(range_contains(glyph_ranges_cyrillic(), ch as Wchar));
        }
        for ch in "ĂăĐđĨĩŨũƠơƯưẠỹ".chars() {
            assert!(range_contains(glyph_ranges_vietnamese(), ch as Wchar));
        }
        for ch in "ㄱㅣ가힣".chars() {
            assert!(range_contains(glyph_ranges_korean(), ch as Wchar));
        }
        for ch in "あいうアイウ一龯".chars() {
            assert!(range_contains(glyph_ranges_japanese(), ch as Wchar));
        }
        for ch in "中文。！".chars() {
            assert!(range_contains(glyph_ranges_chinese_simplified(), ch as Wchar));
            assert!(range_contains(glyph_ranges_chinese_full(), ch as Wchar));
        }
        for ch in "ก๙฿".chars() {
            assert!(range_contains(glyph_ranges_thai(), ch as Wchar));
        }
        assert!(range_contains(glyph_ranges_korean(), UNICODE_CODEPOINT_INVALID));
        assert!(range_contains(glyph_ranges_japanese(), UNICODE_CODEPOINT_INVALID));
        assert!(range_contains(glyph_ranges_chinese_full(), UNICODE_CODEPOINT_INVALID));
    }

    #[test]
    fn builder_handles_large_korean_table_roundtrip() {
        let mut b = GlyphRangesBuilder::new();
        b.add_ranges(glyph_ranges_korean());
        let expected = range_count_codepoints(glyph_ranges_korean());
        assert_eq!(b.count_glyphs(), expected);
        assert_eq!(b.to_ranges(), glyph_ranges_korean());
    }
}
