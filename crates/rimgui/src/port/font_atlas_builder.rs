// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure safe-Rust 1:1 port of Dear ImGui's `ImFontAtlasBuildWithStbTruetype`
//! atlas layout, packing, pixel-stamping, border-extrusion, and verification
//! pipeline (`imgui_draw.cpp`).
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`. Interoperates directly with [`crate::draw::FontAtlas`],
//! [`crate::draw::FontGlyph`], and [`crate::types::MouseCursor`] so it compiles
//! standalone inside `rimgui::port`.
//!
//! Pipeline mapping to Dear ImGui:
//! - [`build_atlas_layout`] — `ImFontAtlasBuildInit` + surface-area heuristic
//!   + `ImFontAtlasBuildPackCustomRects` (flat-pool skyline packer)
//! - [`build_multiply_lookup_table`] / [`apply_multiply_lut_rect_alpha8`] —
//!   `ImFontAtlasBuildMultiplyCalcLookupTable` / `ImFontAtlasBuildMultiplyRectAlpha8`
//! - [`stamp_white_pixel_block`] — white pixel fallback in `ImFontAtlasBuildRenderDefaultTexData`
//! - [`stamp_mouse_cursor_rects`] — cursor masks in `ImFontAtlasBuildRenderDefaultTexData`
//! - [`stamp_baked_lines`] — `ImFontAtlasBuildRenderLinesTexData`
//! - [`extrude_glyph_borders`] — gutter clamp-extrusion preventing bilinear bleed
//! - [`convert_alpha8_to_rgba32`] — `ImFontAtlas::GetTexDataAsRGBA32`
//! - [`populate_font_atlas`] — end-to-end `ImFontAtlasBuildWithStbTruetype` + `ImFontAtlasBuildFinish`
//! - [`verify_atlas_invariants`] — structural, UV, pixel, and contract auditor

use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::draw::{FontAtlas, FontGlyph};
use crate::types::{MouseCursor, Vec2};

// ---------------------------------------------------------------------------
// Constants & flags
// ---------------------------------------------------------------------------

/// Sentinel value indicating an unpacked atlas coordinate.
pub const ATLAS_INVALID_POS: i32 = -1;

/// Reserved rectangle ID for the opaque white pixel block.
pub const ATLAS_WHITE_PIXEL_ID: u32 = 0xFFFF_0001;

/// Base reserved rectangle ID for stamped mouse cursor entries.
/// Individual cursor IDs are `ATLAS_MOUSE_CURSORS_ID + cursor as u32`.
pub const ATLAS_MOUSE_CURSORS_ID: u32 = 0xFFFF_0100;

/// Base reserved rectangle ID for anti-aliased baked line strips.
/// Individual line IDs are `ATLAS_BAKED_LINES_ID + width`.
pub const ATLAS_BAKED_LINES_ID: u32 = 0xFFFF_0200;

/// Default maximum atlas texture width in pixels.
pub const ATLAS_MAX_WIDTH_DEFAULT: u32 = 4096;

/// Default maximum atlas texture height in pixels.
pub const ATLAS_MAX_HEIGHT_DEFAULT: u32 = 4096;

/// Default inter-glyph padding in pixels (`ImFontAtlas::TexGlyphPadding`).
pub const ATLAS_DEFAULT_PADDING: u32 = 1;

/// Default solid white pixel block edge length in pixels.
pub const ATLAS_WHITE_PIXEL_SIZE: u32 = 2;

/// Maximum width of baked anti-aliased lines (`IM_DRAWLIST_TEX_LINES_WIDTH_MAX`).
pub const ATLAS_BAKED_LINES_WIDTH_MAX: u32 = 63;

/// Number of visible mouse cursor sprites (all variants except `MouseCursor::None`).
pub const ATLAS_VISIBLE_CURSOR_COUNT: usize = MouseCursor::COUNT - 1;

/// All visible [`MouseCursor`] variants in canonical Dear ImGui order.
pub const VISIBLE_MOUSE_CURSORS: [MouseCursor; ATLAS_VISIBLE_CURSOR_COUNT] = [
    MouseCursor::Arrow,
    MouseCursor::TextInput,
    MouseCursor::ResizeAll,
    MouseCursor::ResizeNS,
    MouseCursor::ResizeEW,
    MouseCursor::ResizeNESW,
    MouseCursor::ResizeNWSE,
    MouseCursor::Hand,
    MouseCursor::NotAllowed,
];

define_flags! {
    /// Atlas build behavior flags matching Dear ImGui's `ImFontAtlasFlags_`
    /// plus layout/sampling controls for this pipeline.
    pub struct AtlasBuildFlags(u32) {
        /// Default pipeline behavior.
        const NONE = 0;
        /// Do not round the final atlas height up to a power of two
        /// (`ImFontAtlasFlags_NoPowerOfTwoHeight`).
        const NO_POWER_OF_TWO_HEIGHT = 1 << 0;
        /// Do not reserve or stamp software mouse cursor sprites
        /// (`ImFontAtlasFlags_NoMouseCursors`).
        const NO_MOUSE_CURSORS = 1 << 1;
        /// Do not reserve or stamp anti-aliased line profiles
        /// (`ImFontAtlasFlags_NoBakedLines`).
        const NO_BAKED_LINES = 1 << 2;
        /// Extrude outer content texels into surrounding padding gutters to
        /// prevent GPU bilinear sampling bleed.
        const EXTRUDE_BORDERS = 1 << 3;
        /// Sort packing rectangles descending by height before skyline packing
        /// (`STBRP_HEURISTIC_Skyline_*_sortHeight`).
        const SORT_BY_HEIGHT = 1 << 4;
        /// Automatically grow texture height and/or double width when packing
        /// overflows the initial target bin.
        const ALLOW_HEIGHT_GROW = 1 << 5;
        /// Return [`AtlasBuildError::AtlasOverflow`] instead of packing a
        /// subset when the atlas cannot fit within `max_width x max_height`.
        const STRICT_MAX_SIZE = 1 << 6;
        /// Apply the `rasterizer_multiply` alpha lookup table to baked glyph
        /// bitmaps (`ImFontAtlasBuildMultiplyRectAlpha8`).
        const MULTIPLY_ALPHA_LUT = 1 << 7;
    }
}

impl AtlasBuildFlags {
    /// Recommended default flags matching Dear ImGui with border extrusion and
    /// height-sorted automatic growth enabled.
    pub const DEFAULT_PIPELINE: Self = Self(
        Self::EXTRUDE_BORDERS.bits()
            | Self::SORT_BY_HEIGHT.bits()
            | Self::ALLOW_HEIGHT_GROW.bits()
            | Self::STRICT_MAX_SIZE.bits(),
    );
}

// ---------------------------------------------------------------------------
// Pixel format & errors
// ---------------------------------------------------------------------------

/// Texture pixel storage format produced by the font atlas builder.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AtlasPixelFormat {
    /// Single-channel 8-bit coverage/alpha (`ImFontAtlas::GetTexDataAsAlpha8`).
    Alpha8,
    /// Four-channel 8-bit RGBA (`ImFontAtlas::GetTexDataAsRGBA32`).
    /// Standard glyphs store `[255, 255, 255, alpha]`.
    #[default]
    Rgba32,
}

impl AtlasPixelFormat {
    /// Number of bytes per texel for this format.
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Alpha8 => 1,
            Self::Rgba32 => 4,
        }
    }

    /// Returns `true` if the format stores full color channels (`Rgba32`).
    #[inline]
    pub const fn is_color(self) -> bool {
        matches!(self, Self::Rgba32)
    }

    /// Computes required buffer size in bytes for `width * height`, checking
    /// for arithmetic overflow.
    #[inline]
    pub fn buffer_len(self, width: u32, height: u32) -> Option<usize> {
        let pixels = (width as usize).checked_mul(height as usize)?;
        pixels.checked_mul(self.bytes_per_pixel())
    }
}

/// Errors produced during atlas validation, layout, blitting, or conversion.
#[derive(Clone, Debug, PartialEq)]
pub enum AtlasBuildError {
    /// [`AtlasBuildConfig`] failed validation.
    InvalidConfig(&'static str),
    /// A [`GlyphBakeInput`] at `index` had invalid dimensions, buffer size, or metrics.
    InvalidGlyph {
        index: usize,
        codepoint: char,
        reason: &'static str,
    },
    /// An [`AtlasCustomGlyph`] at `index` had invalid dimensions or buffer size.
    InvalidCustomGlyph {
        index: usize,
        id: u32,
        reason: &'static str,
    },
    /// Rectangles could not fit within the configured maximum atlas bounds.
    AtlasOverflow {
        max_width: u32,
        max_height: u32,
        failed_rects: usize,
        total_rects: usize,
    },
    /// A source or destination pixel buffer length did not match expectations.
    BufferSizeMismatch { expected: usize, actual: usize },
    /// A pixel buffer operation received an unsupported bytes-per-pixel value.
    PixelFormatMismatch { expected_bpp: usize, actual_bpp: usize },
    /// Post-build invariant check failed when strict verification was requested.
    InvariantViolation(String),
}

impl fmt::Display for AtlasBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid atlas build config: {msg}"),
            Self::InvalidGlyph {
                index,
                codepoint,
                reason,
            } => write!(
                f,
                "invalid glyph input at index {index} (U+{:04X}): {reason}",
                *codepoint as u32
            ),
            Self::InvalidCustomGlyph { index, id, reason } => {
                write!(f, "invalid custom glyph at index {index} (id={id}): {reason}")
            }
            Self::AtlasOverflow {
                max_width,
                max_height,
                failed_rects,
                total_rects,
            } => write!(
                f,
                "atlas overflow at max {max_width}x{max_height}: {failed_rects}/{total_rects} rects did not fit"
            ),
            Self::BufferSizeMismatch { expected, actual } => {
                write!(f, "pixel buffer size mismatch: expected {expected} bytes, got {actual}")
            }
            Self::PixelFormatMismatch {
                expected_bpp,
                actual_bpp,
            } => write!(
                f,
                "pixel format mismatch: expected {expected_bpp} bpp, got {actual_bpp}"
            ),
            Self::InvariantViolation(msg) => write!(f, "atlas invariant violation: {msg}"),
        }
    }
}

impl std::error::Error for AtlasBuildError {}

// ---------------------------------------------------------------------------
// Core layout & input types
// ---------------------------------------------------------------------------

/// Semantic classification of a rectangle packed inside the font atlas.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AtlasRectKind {
    /// Standard rasterized font glyph bitmap.
    #[default]
    Glyph,
    /// Caller-supplied custom monochrome or RGBA glyph/icon rectangle.
    CustomGlyph,
    /// Solid opaque white fallback block for untextured UI primitives.
    WhitePixel,
    /// Software mouse cursor sprite sheet entry (fill + border pair).
    MouseCursor,
    /// Anti-aliased baked line profile strip (`tex_uv_lines`).
    AntiAliasedLines,
}

/// A packed (or pending) rectangle inside an atlas texture.
///
/// Coordinates `(x, y)` and dimensions `(w, h)` cover the full reserved region
/// **including** `padding` pixels on every side when `padding > 0`. Use
/// [`AtlasRect::content_rect`] to obtain the inner bitmap area.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AtlasRect {
    /// Logical identifier (glyph index, custom ID, or reserved constant).
    pub id: u32,
    /// Category of content occupying this rectangle.
    pub kind: AtlasRectKind,
    /// Packed left X coordinate in pixels (`ATLAS_INVALID_POS` if unpacked).
    pub x: i32,
    /// Packed top Y coordinate in pixels (`ATLAS_INVALID_POS` if unpacked).
    pub y: i32,
    /// Total reserved width in pixels (content width + `2 * padding`).
    pub w: u32,
    /// Total reserved height in pixels (content height + `2 * padding`).
    pub h: u32,
    /// Symmetric gutter thickness reserved on each side inside `(w, h)`.
    pub padding: u32,
    /// Whether the rectangle was successfully placed in the atlas.
    pub was_packed: bool,
    /// Owning font index in the caller's font array.
    pub font_idx: usize,
    /// Index into the source `glyphs` or `custom_glyphs` slice.
    pub source_index: usize,
}

impl Default for AtlasRect {
    fn default() -> Self {
        Self::unpacked(0, AtlasRectKind::Glyph, 0, 0, 0)
    }
}

impl AtlasRect {
    /// Creates an unpacked rectangle with total reserved dimensions `(w, h)`.
    #[inline]
    pub const fn unpacked(id: u32, kind: AtlasRectKind, w: u32, h: u32, padding: u32) -> Self {
        Self {
            id,
            kind,
            x: ATLAS_INVALID_POS,
            y: ATLAS_INVALID_POS,
            w,
            h,
            padding,
            was_packed: false,
            font_idx: 0,
            source_index: 0,
        }
    }

    /// Creates an already-packed rectangle (primarily for stamping helpers and tests).
    #[inline]
    pub const fn new_packed(
        id: u32,
        kind: AtlasRectKind,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
        padding: u32,
    ) -> Self {
        Self {
            id,
            kind,
            x,
            y,
            w,
            h,
            padding,
            was_packed: true,
            font_idx: 0,
            source_index: 0,
        }
    }

    /// Attaches source slice metadata to this rectangle.
    #[inline]
    pub const fn with_source(mut self, font_idx: usize, source_index: usize) -> Self {
        self.font_idx = font_idx;
        self.source_index = source_index;
        self
    }

    /// Returns the exclusive right X coordinate (`x + w`).
    #[inline]
    pub const fn x1(&self) -> i32 {
        self.x.saturating_add(self.w as i32)
    }

    /// Returns the exclusive bottom Y coordinate (`y + h`).
    #[inline]
    pub const fn y1(&self) -> i32 {
        self.y.saturating_add(self.h as i32)
    }

    /// Returns the inner content rectangle `(cx, cy, cw, ch)` after stripping
    /// symmetric `padding` on all four sides.
    #[inline]
    pub const fn content_rect(&self) -> (i32, i32, u32, u32) {
        let p2 = self.padding.saturating_mul(2);
        if self.w <= p2 || self.h <= p2 {
            return (self.x, self.y, 0, 0);
        }
        (
            self.x.saturating_add(self.padding as i32),
            self.y.saturating_add(self.padding as i32),
            self.w - p2,
            self.h - p2,
        )
    }

    /// Total reserved area in square pixels.
    #[inline]
    pub const fn area(&self) -> u64 {
        (self.w as u64) * (self.h as u64)
    }

    /// Inner content area in square pixels (excluding padding gutters).
    #[inline]
    pub const fn content_area(&self) -> u64 {
        let (_, _, cw, ch) = self.content_rect();
        (cw as u64) * (ch as u64)
    }

    /// Returns `true` if the reserved rectangle has zero width or height.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Returns `true` if this packed rectangle lies completely within
    /// `[0, tex_w) x [0, tex_h)`.
    #[inline]
    pub const fn fits_within(&self, tex_w: u32, tex_h: u32) -> bool {
        if !self.was_packed || self.x < 0 || self.y < 0 {
            return false;
        }
        let x0 = self.x as u64;
        let y0 = self.y as u64;
        x0 + (self.w as u64) <= (tex_w as u64) && y0 + (self.h as u64) <= (tex_h as u64)
    }

    /// Returns `true` if two packed non-empty rectangles share positive area.
    #[inline]
    pub const fn overlaps(&self, other: &Self) -> bool {
        if !self.was_packed || !other.was_packed || self.is_empty() || other.is_empty() {
            return false;
        }
        let ax0 = self.x as i64;
        let ay0 = self.y as i64;
        let ax1 = ax0 + self.w as i64;
        let ay1 = ay0 + self.h as i64;
        let bx0 = other.x as i64;
        let by0 = other.y as i64;
        let bx1 = bx0 + other.w as i64;
        let by1 = by0 + other.h as i64;
        ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1
    }

    /// Converts the full outer rectangle bounds to normalized `[u0, v0, u1, v1]`.
    #[inline]
    pub fn to_uv(&self, tex_w: u32, tex_h: u32) -> [f32; 4] {
        if tex_w == 0 || tex_h == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let inv_w = 1.0 / tex_w as f32;
        let inv_h = 1.0 / tex_h as f32;
        [
            self.x as f32 * inv_w,
            self.y as f32 * inv_h,
            self.x1() as f32 * inv_w,
            self.y1() as f32 * inv_h,
        ]
    }

    /// Converts the inner content rectangle bounds (excluding padding) to
    /// normalized `[u0, v0, u1, v1]`.
    #[inline]
    pub fn content_uv(&self, tex_w: u32, tex_h: u32) -> [f32; 4] {
        if tex_w == 0 || tex_h == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let (cx, cy, cw, ch) = self.content_rect();
        let inv_w = 1.0 / tex_w as f32;
        let inv_h = 1.0 / tex_h as f32;
        [
            cx as f32 * inv_w,
            cy as f32 * inv_h,
            (cx + cw as i32) as f32 * inv_w,
            (cy + ch as i32) as f32 * inv_h,
        ]
    }
}

/// Caller-supplied custom rectangle / icon glyph (`ImFontAtlasCustomRect`).
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasCustomGlyph {
    /// Caller-defined unique identifier.
    pub id: u32,
    /// Optional Unicode codepoint to register inside `FontAtlas::glyphs`.
    pub codepoint: Option<char>,
    /// Content width in pixels (excluding atlas padding).
    pub width: u32,
    /// Content height in pixels (excluding atlas padding).
    pub height: u32,
    /// Horizontal advance when mapped to a glyph codepoint.
    pub advance_x: f32,
    /// Render offset `[x, y]` relative to the text cursor origin.
    pub offset: [f32; 2],
    /// Whether this custom glyph carries full RGBA32 color pixels.
    pub colored: bool,
    /// Alpha8 pixel payload (`width * height` bytes) when `!colored`.
    pub pixels_alpha8: Vec<u8>,
    /// RGBA32 pixel payload (`width * height * 4` bytes) when `colored`.
    pub pixels_rgba32: Vec<u8>,
    /// Packed content X coordinate after layout (invalid if unpacked).
    pub packed_x: i32,
    /// Packed content Y coordinate after layout (invalid if unpacked).
    pub packed_y: i32,
    /// Whether the custom glyph has been placed in an atlas layout.
    pub was_packed: bool,
}

impl Default for AtlasCustomGlyph {
    fn default() -> Self {
        Self {
            id: 0,
            codepoint: None,
            width: 0,
            height: 0,
            advance_x: 0.0,
            offset: [0.0, 0.0],
            colored: false,
            pixels_alpha8: Vec::new(),
            pixels_rgba32: Vec::new(),
            packed_x: ATLAS_INVALID_POS,
            packed_y: ATLAS_INVALID_POS,
            was_packed: false,
        }
    }
}

impl AtlasCustomGlyph {
    /// Creates a monochrome (`Alpha8`) custom glyph.
    pub fn new_alpha8(
        id: u32,
        width: u32,
        height: u32,
        pixels_alpha8: Vec<u8>,
    ) -> Self {
        Self {
            id,
            codepoint: None,
            width,
            height,
            advance_x: width as f32,
            offset: [0.0, 0.0],
            colored: false,
            pixels_alpha8,
            pixels_rgba32: Vec::new(),
            packed_x: ATLAS_INVALID_POS,
            packed_y: ATLAS_INVALID_POS,
            was_packed: false,
        }
    }

    /// Creates a full-color (`Rgba32`) custom glyph.
    pub fn new_rgba32(
        id: u32,
        width: u32,
        height: u32,
        pixels_rgba32: Vec<u8>,
    ) -> Self {
        Self {
            id,
            codepoint: None,
            width,
            height,
            advance_x: width as f32,
            offset: [0.0, 0.0],
            colored: true,
            pixels_alpha8: Vec::new(),
            pixels_rgba32,
            packed_x: ATLAS_INVALID_POS,
            packed_y: ATLAS_INVALID_POS,
            was_packed: false,
        }
    }

    /// Creates a placeholder custom rect with no pre-filled bitmap (leaves zeroed
    /// pixels reserved for caller drawing).
    pub fn new_placeholder(id: u32, width: u32, height: u32, colored: bool) -> Self {
        Self {
            id,
            codepoint: None,
            width,
            height,
            advance_x: width as f32,
            offset: [0.0, 0.0],
            colored,
            pixels_alpha8: Vec::new(),
            pixels_rgba32: Vec::new(),
            packed_x: ATLAS_INVALID_POS,
            packed_y: ATLAS_INVALID_POS,
            was_packed: false,
        }
    }

    /// Attaches a Unicode codepoint and glyph positioning metrics.
    #[inline]
    pub const fn with_glyph(mut self, ch: char, advance_x: f32, offset: [f32; 2]) -> Self {
        self.codepoint = Some(ch);
        self.advance_x = advance_x;
        self.offset = offset;
        self
    }

    /// Returns `true` if this custom glyph has been packed into an atlas.
    #[inline]
    pub const fn is_packed(&self) -> bool {
        self.was_packed && self.packed_x >= 0 && self.packed_y >= 0
    }

    /// Validates dimensions, pixel payload length, and finite metrics.
    pub fn validate(&self, index: usize) -> Result<(), AtlasBuildError> {
        if !self.advance_x.is_finite() || !self.offset[0].is_finite() || !self.offset[1].is_finite()
        {
            return Err(AtlasBuildError::InvalidCustomGlyph {
                index,
                id: self.id,
                reason: "advance_x or offset is non-finite",
            });
        }
        let pixels = (self.width as usize).checked_mul(self.height as usize).ok_or(
            AtlasBuildError::InvalidCustomGlyph {
                index,
                id: self.id,
                reason: "dimensions overflow usize",
            },
        )?;
        if self.colored {
            if !self.pixels_rgba32.is_empty() {
                let expected = pixels.checked_mul(4).ok_or(
                    AtlasBuildError::InvalidCustomGlyph {
                        index,
                        id: self.id,
                        reason: "RGBA32 size overflows usize",
                    },
                )?;
                if self.pixels_rgba32.len() != expected {
                    return Err(AtlasBuildError::InvalidCustomGlyph {
                        index,
                        id: self.id,
                        reason: "pixels_rgba32 length does not match width * height * 4",
                    });
                }
            }
        } else if !self.pixels_alpha8.is_empty() && self.pixels_alpha8.len() != pixels {
            return Err(AtlasBuildError::InvalidCustomGlyph {
                index,
                id: self.id,
                reason: "pixels_alpha8 length does not match width * height",
            });
        }
        Ok(())
    }
}

/// Pre-rasterized glyph bitmap and layout metrics fed into the atlas builder.
///
/// Mirrors the per-glyph staging data produced between `stbtt_GetCodepointBitmapBoxSubpixel`
/// and `stbtt_PackFontRangesRenderIntoRects` inside `ImFontAtlasBuildWithStbTruetype`.
#[derive(Clone, Debug, PartialEq)]
pub struct GlyphBakeInput {
    /// Unicode codepoint represented by this glyph.
    pub codepoint: char,
    /// Owning font index.
    pub font_idx: usize,
    /// Bitmap width in pixels (`0` for whitespace/invisible glyphs).
    pub width: u32,
    /// Bitmap height in pixels (`0` for whitespace/invisible glyphs).
    pub height: u32,
    /// Tightly packed 8-bit coverage bitmap (`width * height` bytes).
    pub bitmap_alpha8: Vec<u8>,
    /// Left quad offset relative to cursor baseline.
    pub x0: f32,
    /// Top quad offset relative to cursor baseline.
    pub y0: f32,
    /// Right quad offset relative to cursor baseline.
    pub x1: f32,
    /// Bottom quad offset relative to cursor baseline.
    pub y1: f32,
    /// Horizontal cursor advance after rendering this glyph.
    pub advance_x: f32,
    /// Horizontal oversampling factor used during rasterization (`>= 1`).
    pub oversample_h: u32,
    /// Vertical oversampling factor used during rasterization (`>= 1`).
    pub oversample_v: u32,
    /// Whether horizontal advance was snapped to integer pixels.
    pub pixel_snap_h: bool,
}

impl Default for GlyphBakeInput {
    fn default() -> Self {
        Self {
            codepoint: ' ',
            font_idx: 0,
            width: 0,
            height: 0,
            bitmap_alpha8: Vec::new(),
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            advance_x: 0.0,
            oversample_h: 1,
            oversample_v: 1,
            pixel_snap_h: false,
        }
    }
}

impl GlyphBakeInput {
    /// Creates a glyph bake input with default oversampling (`1x1`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        codepoint: char,
        width: u32,
        height: u32,
        bitmap_alpha8: Vec<u8>,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        advance_x: f32,
    ) -> Self {
        Self {
            codepoint,
            font_idx: 0,
            width,
            height,
            bitmap_alpha8,
            x0,
            y0,
            x1,
            y1,
            advance_x,
            oversample_h: 1,
            oversample_v: 1,
            pixel_snap_h: false,
        }
    }

    /// Creates a whitespace / invisible glyph carrying only horizontal advance.
    #[inline]
    pub fn empty_whitespace(codepoint: char, advance_x: f32) -> Self {
        Self {
            codepoint,
            advance_x,
            ..Self::default()
        }
    }

    /// Creates a glyph filled with a uniform alpha value (useful for tests and
    /// synthetic block/fallback glyphs).
    pub fn solid_alpha(
        codepoint: char,
        width: u32,
        height: u32,
        alpha: u8,
        y0: f32,
        advance_x: f32,
    ) -> Self {
        let len = (width as usize) * (height as usize);
        Self::new(
            codepoint,
            width,
            height,
            vec![alpha; len],
            0.0,
            y0,
            width as f32,
            y0 + height as f32,
            advance_x,
        )
    }

    /// Sets the owning font index.
    #[inline]
    pub const fn with_font_idx(mut self, font_idx: usize) -> Self {
        self.font_idx = font_idx;
        self
    }

    /// Sets horizontal and vertical oversampling metadata.
    #[inline]
    pub const fn with_oversample(mut self, h: u32, v: u32) -> Self {
        self.oversample_h = h;
        self.oversample_v = v;
        self
    }

    /// Returns `true` if the glyph carries no visible bitmap pixels.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Validates dimensions, bitmap buffer size, oversampling factors, and metrics.
    pub fn validate(&self, index: usize) -> Result<(), AtlasBuildError> {
        let metrics_ok = self.x0.is_finite()
            && self.y0.is_finite()
            && self.x1.is_finite()
            && self.y1.is_finite()
            && self.advance_x.is_finite();
        if !metrics_ok {
            return Err(AtlasBuildError::InvalidGlyph {
                index,
                codepoint: self.codepoint,
                reason: "glyph metrics contain NaN or infinity",
            });
        }
        if self.x1 < self.x0 || self.y1 < self.y0 {
            return Err(AtlasBuildError::InvalidGlyph {
                index,
                codepoint: self.codepoint,
                reason: "inverted glyph quad bounds (x1 < x0 or y1 < y0)",
            });
        }
        if self.oversample_h == 0 || self.oversample_v == 0 {
            return Err(AtlasBuildError::InvalidGlyph {
                index,
                codepoint: self.codepoint,
                reason: "oversample factor must be >= 1",
            });
        }
        let expected = (self.width as usize).checked_mul(self.height as usize).ok_or(
            AtlasBuildError::InvalidGlyph {
                index,
                codepoint: self.codepoint,
                reason: "bitmap dimensions overflow usize",
            },
        )?;
        if self.bitmap_alpha8.len() != expected {
            return Err(AtlasBuildError::InvalidGlyph {
                index,
                codepoint: self.codepoint,
                reason: "bitmap_alpha8 length does not match width * height",
            });
        }
        Ok(())
    }
}

/// Configuration driving atlas layout, stamping, and `FontAtlas` population.
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasBuildConfig {
    /// Desired texture width (`0` selects Dear ImGui's surface-area heuristic).
    pub desired_width: u32,
    /// Hard maximum texture width allowed during automatic growth.
    pub max_width: u32,
    /// Hard maximum texture height allowed during automatic growth.
    pub max_height: u32,
    /// Symmetric pixel gutter reserved around each packed rectangle.
    pub tex_glyph_padding: u32,
    /// Output texture format (`Alpha8` or `Rgba32`).
    pub pixel_format: AtlasPixelFormat,
    /// Pipeline behavior flags.
    pub flags: AtlasBuildFlags,
    /// Edge length of the solid white fallback pixel block (default `2`).
    pub white_pixel_size: u32,
    /// Integer scale applied when rasterizing default mouse cursors (default `1`).
    pub cursor_scale: u32,
    /// Backend texture ID assigned to `FontAtlas::tex_id` and `tex_id_white_pixel`.
    pub tex_id: u64,
    /// Logical font size in pixels written to `FontAtlas::font_size`.
    pub font_size: f32,
    /// Baseline ascent in pixels written to `FontAtlas::ascent`.
    pub ascent: f32,
    /// Baseline descent in pixels (typically negative) written to `FontAtlas::descent`.
    pub descent: f32,
    /// Fallback codepoint used when determining `fallback_advance_x`.
    pub fallback_codepoint: char,
    /// Default fallback advance if `fallback_codepoint` is not present.
    pub fallback_advance_x: f32,
    /// Gamma-like alpha multiplier (`ImFontConfig::RasterizerMultiply`).
    pub rasterizer_multiply: f32,
    /// Number of border pixels extruded into padding when `EXTRUDE_BORDERS` is set.
    pub border_extrude_pixels: u32,
    /// Maximum anti-aliased baked line width (default `63`).
    pub line_max_width: u32,
}

impl Default for AtlasBuildConfig {
    fn default() -> Self {
        Self {
            desired_width: 0,
            max_width: ATLAS_MAX_WIDTH_DEFAULT,
            max_height: ATLAS_MAX_HEIGHT_DEFAULT,
            tex_glyph_padding: ATLAS_DEFAULT_PADDING,
            pixel_format: AtlasPixelFormat::Rgba32,
            flags: AtlasBuildFlags::DEFAULT_PIPELINE,
            white_pixel_size: ATLAS_WHITE_PIXEL_SIZE,
            cursor_scale: 1,
            tex_id: 1,
            font_size: 13.0,
            ascent: 11.0,
            descent: -2.0,
            fallback_codepoint: '?',
            fallback_advance_x: 7.0,
            rasterizer_multiply: 1.0,
            border_extrude_pixels: 1,
            line_max_width: ATLAS_BAKED_LINES_WIDTH_MAX,
        }
    }
}

impl AtlasBuildConfig {
    /// Creates a new configuration with default Dear ImGui settings.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the fixed desired atlas width (`0` enables automatic selection).
    #[inline]
    pub const fn with_desired_width(mut self, width: u32) -> Self {
        self.desired_width = width;
        self
    }

    /// Sets hard maximum atlas dimensions.
    #[inline]
    pub const fn with_max_size(mut self, max_width: u32, max_height: u32) -> Self {
        self.max_width = max_width;
        self.max_height = max_height;
        self
    }

    /// Sets symmetric inter-glyph padding in pixels.
    #[inline]
    pub const fn with_padding(mut self, padding: u32) -> Self {
        self.tex_glyph_padding = padding;
        self
    }

    /// Sets the output texture pixel format.
    #[inline]
    pub const fn with_pixel_format(mut self, format: AtlasPixelFormat) -> Self {
        self.pixel_format = format;
        self
    }

    /// Replaces build flags.
    #[inline]
    pub const fn with_flags(mut self, flags: AtlasBuildFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Sets the backend texture ID written to [`FontAtlas`].
    #[inline]
    pub const fn with_tex_id(mut self, tex_id: u64) -> Self {
        self.tex_id = tex_id;
        self
    }

    /// Sets font vertical metrics (`font_size`, `ascent`, `descent`).
    #[inline]
    pub const fn with_font_metrics(mut self, font_size: f32, ascent: f32, descent: f32) -> Self {
        self.font_size = font_size;
        self.ascent = ascent;
        self.descent = descent;
        self
    }

    /// Sets the alpha multiply factor and automatically enables `MULTIPLY_ALPHA_LUT`
    /// when `multiply != 1.0`.
    #[inline]
    pub fn with_rasterizer_multiply(mut self, multiply: f32) -> Self {
        self.rasterizer_multiply = multiply;
        if (multiply - 1.0).abs() > f32::EPSILON {
            self.flags |= AtlasBuildFlags::MULTIPLY_ALPHA_LUT;
        }
        self
    }

    /// Sets the integer scale for default mouse cursor sprites.
    #[inline]
    pub const fn with_cursor_scale(mut self, scale: u32) -> Self {
        self.cursor_scale = scale;
        self
    }

    /// Validates all configuration parameters.
    pub fn validate(&self) -> Result<(), AtlasBuildError> {
        if self.max_width == 0 || self.max_height == 0 {
            return Err(AtlasBuildError::InvalidConfig(
                "max_width and max_height must be > 0",
            ));
        }
        if self.desired_width > self.max_width {
            return Err(AtlasBuildError::InvalidConfig(
                "desired_width must not exceed max_width",
            ));
        }
        if self.white_pixel_size == 0 {
            return Err(AtlasBuildError::InvalidConfig(
                "white_pixel_size must be >= 1",
            ));
        }
        if self.cursor_scale == 0 {
            return Err(AtlasBuildError::InvalidConfig("cursor_scale must be >= 1"));
        }
        if !self.font_size.is_finite() || self.font_size <= 0.0 {
            return Err(AtlasBuildError::InvalidConfig(
                "font_size must be finite and > 0",
            ));
        }
        if !self.ascent.is_finite() || !self.descent.is_finite() {
            return Err(AtlasBuildError::InvalidConfig(
                "ascent and descent must be finite",
            ));
        }
        if !self.fallback_advance_x.is_finite() || self.fallback_advance_x < 0.0 {
            return Err(AtlasBuildError::InvalidConfig(
                "fallback_advance_x must be finite and >= 0",
            ));
        }
        if !self.rasterizer_multiply.is_finite() || self.rasterizer_multiply <= 0.0 {
            return Err(AtlasBuildError::InvalidConfig(
                "rasterizer_multiply must be finite and > 0",
            ));
        }
        if self.line_max_width > ATLAS_BAKED_LINES_WIDTH_MAX {
            return Err(AtlasBuildError::InvalidConfig(
                "line_max_width exceeds ATLAS_BAKED_LINES_WIDTH_MAX (63)",
            ));
        }
        Ok(())
    }
}

/// Statistics describing packing efficiency, memory footprint, and pipeline passes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtlasBuildStats {
    pub tex_width: u32,
    pub tex_height: u32,
    pub pixel_format: AtlasPixelFormat,
    pub bytes_per_pixel: usize,
    pub total_buffer_bytes: usize,
    pub glyph_count: usize,
    pub empty_glyph_count: usize,
    pub custom_glyph_count: usize,
    pub cursor_count: usize,
    pub baked_line_count: usize,
    pub total_rects: usize,
    pub packed_rects: usize,
    pub failed_rects: usize,
    pub total_rect_area: u64,
    pub total_content_area: u64,
    pub atlas_area: u64,
    /// Ratio of `total_rect_area / atlas_area` in `[0.0, 1.0]`.
    pub utilization: f32,
    /// Unoccupied texels inside the final atlas texture.
    pub wasted_area: u64,
    /// Highest occupied Y coordinate across all packed rectangles.
    pub max_used_y: u32,
    /// Number of rectangles whose borders were extruded.
    pub extruded_glyphs: usize,
    /// Whether the `rasterizer_multiply` alpha LUT was applied.
    pub alpha_lut_applied: bool,
    /// Number of times the packer widened the atlas during retry.
    pub width_grows: u32,
    /// Number of times the packer raised the atlas height during retry.
    pub height_grows: u32,
    /// Number of overlapping pairs detected during verification.
    pub overlaps_detected: usize,
}

/// UV metadata for a stamped software mouse cursor (`ImFontAtlas::GetMouseCursorTexData`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MouseCursorAtlasEntry {
    pub cursor: MouseCursor,
    pub rect: AtlasRect,
    /// Outer cursor sprite bounds (covering both fill and border halves).
    pub uv_min: Vec2,
    pub uv_max: Vec2,
    /// UV bounds for the white fill mask (left half of sprite).
    pub uv_fill_min: Vec2,
    pub uv_fill_max: Vec2,
    /// UV bounds for the dark outline/border mask (right half of sprite).
    pub uv_border_min: Vec2,
    pub uv_border_max: Vec2,
    /// Cursor logical size in pixels.
    pub size: Vec2,
    /// Hotspot offset from top-left corner in pixels.
    pub offset: Vec2,
}

/// UV metadata for a single baked anti-aliased line width (`tex_uv_lines`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct BakedLineEntry {
    /// Line stroke width in pixels (`1..=line_max_width`).
    pub width: u32,
    /// Packed rectangle inside the atlas.
    pub rect: AtlasRect,
    /// Normalized `[u0, v0, u1, v1]` coordinates of the AA line profile.
    pub uv: [f32; 4],
}

/// Complete packed geometry layout produced by [`build_atlas_layout`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtlasLayout {
    pub tex_width: u32,
    pub tex_height: u32,
    pub padding: u32,
    pub glyph_rects: Vec<AtlasRect>,
    pub custom_rects: Vec<AtlasRect>,
    pub white_pixel_rect: AtlasRect,
    pub cursor_rects: Vec<AtlasRect>,
    pub baked_line_rects: Vec<AtlasRect>,
    pub stats: AtlasBuildStats,
}

impl AtlasLayout {
    /// Collects references to every rectangle managed by this layout.
    pub fn all_rects(&self) -> Vec<&AtlasRect> {
        let cap = self.glyph_rects.len()
            + self.custom_rects.len()
            + self.cursor_rects.len()
            + self.baked_line_rects.len()
            + 1;
        let mut out = Vec::with_capacity(cap);
        out.push(&self.white_pixel_rect);
        for r in &self.cursor_rects {
            out.push(r);
        }
        for r in &self.baked_line_rects {
            out.push(r);
        }
        for r in &self.custom_rects {
            out.push(r);
        }
        for r in &self.glyph_rects {
            out.push(r);
        }
        out
    }

    /// Finds the first rectangle matching `id`.
    pub fn find_rect_by_id(&self, id: u32) -> Option<&AtlasRect> {
        if self.white_pixel_rect.id == id {
            return Some(&self.white_pixel_rect);
        }
        self.cursor_rects
            .iter()
            .chain(self.baked_line_rects.iter())
            .chain(self.custom_rects.iter())
            .chain(self.glyph_rects.iter())
            .find(|r| r.id == id)
    }

    /// Computes the expected center UV coordinate of the white pixel block.
    #[inline]
    pub fn white_pixel_uv(&self) -> Vec2 {
        white_pixel_center_uv(&self.white_pixel_rect, self.tex_width, self.tex_height)
    }

    /// Looks up the packed rectangle for a specific [`MouseCursor`].
    pub fn cursor_rect(&self, cursor: MouseCursor) -> Option<&AtlasRect> {
        let id = ATLAS_MOUSE_CURSORS_ID + cursor as u32;
        self.cursor_rects.iter().find(|r| r.id == id)
    }
}

/// Output buffers and metadata produced by [`populate_font_atlas`].
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasBuildOutput {
    pub tex_width: u32,
    pub tex_height: u32,
    pub pixel_format: AtlasPixelFormat,
    /// Populated when `pixel_format == AtlasPixelFormat::Alpha8`.
    pub pixels_alpha8: Vec<u8>,
    /// Populated when `pixel_format == AtlasPixelFormat::Rgba32`.
    pub pixels_rgba32: Vec<u8>,
    pub tex_uv_white_pixel: Vec2,
    pub white_pixel_rect: AtlasRect,
    pub cursor_entries: Vec<MouseCursorAtlasEntry>,
    pub baked_lines: Vec<BakedLineEntry>,
    pub layout: AtlasLayout,
    pub stats: AtlasBuildStats,
}

impl AtlasBuildOutput {
    /// Returns the active pixel buffer matching `pixel_format`.
    #[inline]
    pub fn active_pixels(&self) -> &[u8] {
        match self.pixel_format {
            AtlasPixelFormat::Alpha8 => &self.pixels_alpha8,
            AtlasPixelFormat::Rgba32 => &self.pixels_rgba32,
        }
    }

    /// Returns an `Rgba32` view, converting on the fly if built as `Alpha8`.
    pub fn to_rgba32(&self) -> Vec<u8> {
        match self.pixel_format {
            AtlasPixelFormat::Alpha8 => convert_alpha8_to_rgba32(&self.pixels_alpha8),
            AtlasPixelFormat::Rgba32 => self.pixels_rgba32.clone(),
        }
    }

    /// Looks up cursor UV metadata for `cursor`.
    pub fn cursor_entry(&self, cursor: MouseCursor) -> Option<&MouseCursorAtlasEntry> {
        self.cursor_entries.iter().find(|e| e.cursor == cursor)
    }

    /// Looks up baked AA line UV metadata for `width`.
    pub fn baked_line(&self, width: u32) -> Option<&BakedLineEntry> {
        self.baked_lines.iter().find(|e| e.width == width)
    }
}

// ---------------------------------------------------------------------------
// Invariant verification types
// ---------------------------------------------------------------------------

/// Classification of an atlas invariant violation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AtlasInvariantKind {
    AtlasDimensionMismatch,
    BufferLengthMismatch,
    PowerOfTwoHeightViolation,
    WhitePixelOutOfBounds,
    WhitePixelNotOpaque,
    WhitePixelUvMismatch,
    RectUnpacked,
    RectOutOfBounds,
    RectOverlap,
    GlyphUvOutOfBounds,
    GlyphNanOrInf,
    GlyphNegativeSize,
    CursorOutOfBounds,
}

/// A single issue reported by [`verify_atlas_invariants`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtlasInvariantIssue {
    pub kind: AtlasInvariantKind,
    pub message: String,
}

impl AtlasInvariantIssue {
    #[inline]
    fn new(kind: AtlasInvariantKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

/// Complete audit result produced by [`verify_atlas_invariants`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AtlasInvariantReport {
    pub issues: Vec<AtlasInvariantIssue>,
    pub checked_rects: usize,
    pub checked_glyphs: usize,
    pub checked_cursors: usize,
    pub overlap_pairs: usize,
}

impl AtlasInvariantReport {
    /// Returns `true` when zero invariant violations were recorded.
    #[inline]
    pub fn is_ok(&self) -> bool {
        self.issues.is_empty()
    }

    /// Returns `true` if at least one issue of `kind` was recorded.
    #[inline]
    pub fn has_kind(&self, kind: AtlasInvariantKind) -> bool {
        self.issues.iter().any(|i| i.kind == kind)
    }

    /// Formats a concise multi-line summary of all findings.
    pub fn format_summary(&self) -> String {
        if self.is_ok() {
            return format!(
                "OK (rects={}, glyphs={}, cursors={}, overlaps=0)",
                self.checked_rects, self.checked_glyphs, self.checked_cursors
            );
        }
        let mut out = format!(
            "FAIL ({} issues; rects={}, glyphs={}, cursors={}, overlaps={}):",
            self.issues.len(),
            self.checked_rects,
            self.checked_glyphs,
            self.checked_cursors,
            self.overlap_pairs
        );
        for issue in &self.issues {
            out.push_str(&format!("\n  - [{:?}] {}", issue.kind, issue.message));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Internal flat-pool skyline packer (stbrp-equivalent, zero unsafe)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default)]
struct SkyNode {
    x: i32,
    y: i32,
    next: Option<usize>,
}

struct SkylinePacker {
    width: i32,
    height: i32,
    nodes: Vec<SkyNode>,
    active_head: Option<usize>,
    free_head: Option<usize>,
}

impl SkylinePacker {
    fn new(width: u32, height: u32) -> Self {
        let w = width.min(i32::MAX as u32) as i32;
        let h = height.min(i32::MAX as u32) as i32;
        let node_cap = (width as usize).saturating_add(4).min(65_536);
        let mut nodes = Vec::with_capacity(node_cap);
        // Reserve node 0 = start segment (x=0, y=0), node 1 = sentinel (x=w, y=0).
        nodes.push(SkyNode {
            x: 0,
            y: 0,
            next: Some(1),
        });
        nodes.push(SkyNode {
            x: w,
            y: 0,
            next: None,
        });
        Self {
            width: w,
            height: h,
            nodes,
            active_head: Some(0),
            free_head: None,
        }
    }

    fn alloc_node(&mut self, x: i32, y: i32, next: Option<usize>) -> usize {
        if let Some(idx) = self.free_head {
            self.free_head = self.nodes[idx].next;
            self.nodes[idx] = SkyNode { x, y, next };
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(SkyNode { x, y, next });
            idx
        }
    }

    fn free_node(&mut self, idx: usize) {
        self.nodes[idx].next = self.free_head;
        self.free_head = Some(idx);
    }

    /// Evaluates minimum skyline height when placing a span of `width` starting
    /// at node `start`. Returns `Some((y, waste))` if it fits horizontally and
    /// vertically.
    fn find_min_y(&self, start: usize, width: i32) -> Option<(i32, i64)> {
        let x0 = self.nodes[start].x;
        let x1 = x0.checked_add(width)?;
        if x1 > self.width {
            return None;
        }
        let mut min_y = 0_i32;
        let mut waste = 0_i64;
        let mut visited_area = 0_i64;
        let mut cur = Some(start);
        while let Some(idx) = cur {
            let node = self.nodes[idx];
            if node.x >= x1 {
                break;
            }
            let next_x = node
                .next
                .map_or(self.width, |n| self.nodes[n].x)
                .min(x1);
            let span = (next_x - node.x.max(x0)) as i64;
            if span > 0 {
                if node.y > min_y {
                    waste += visited_area * (node.y - min_y) as i64;
                    min_y = node.y;
                } else {
                    waste += span * (min_y - node.y) as i64;
                }
                visited_area += span;
            }
            cur = node.next;
        }
        Some((min_y, waste))
    }

    /// Finds the best bottom-left skyline placement (ties broken by waste then x).
    fn find_best_pos(&self, width: i32, height: i32) -> Option<(usize, i32, i32)> {
        if width <= 0 || height <= 0 || width > self.width || height > self.height {
            return None;
        }
        let mut best_prev: Option<usize> = None;
        let mut best_x = 0_i32;
        let mut best_y = i32::MAX;
        let mut best_waste = i64::MAX;

        let mut prev: Option<usize> = None;
        let mut cur = self.active_head;
        while let Some(idx) = cur {
            let node = self.nodes[idx];
            if node.x + width > self.width {
                break;
            }
            if let Some((y, waste)) = self.find_min_y(idx, width) {
                if y + height <= self.height {
                    let better = y < best_y
                        || (y == best_y && waste < best_waste)
                        || (y == best_y && waste == best_waste && node.x < best_x);
                    if better {
                        best_y = y;
                        best_waste = waste;
                        best_x = node.x;
                        best_prev = Some(prev.unwrap_or(usize::MAX));
                    }
                }
            }
            prev = Some(idx);
            cur = node.next;
        }

        best_prev.map(|p| (p, best_x, best_y))
    }

    /// Places a rectangle of size `(w, h)` and updates the skyline segments.
    fn pack(&mut self, w: u32, h: u32) -> Option<(i32, i32)> {
        if w == 0 || h == 0 {
            return Some((0, 0));
        }
        let wi = i32::try_from(w).ok()?;
        let hi = i32::try_from(h).ok()?;
        let (prev_marker, x, y) = self.find_best_pos(wi, hi)?;
        let new_top = y + hi;
        let x1 = x + wi;

        let prev_opt = if prev_marker == usize::MAX {
            None
        } else {
            Some(prev_marker)
        };
        let first = match prev_opt {
            None => self.active_head,
            Some(p) => self.nodes[p].next,
        };

        // Find the first existing segment strictly after x (or overlapping x1).
        let mut cur = first;
        let mut right_node_y = 0_i32;
        let mut next_after = first;
        while let Some(idx) = cur {
            let node = self.nodes[idx];
            if node.x >= self.width {
                next_after = Some(idx);
                break;
            }
            let next_idx = node.next;
            let next_x = next_idx.map_or(self.width, |n| self.nodes[n].x);
            if next_x <= x1 {
                right_node_y = node.y;
                next_after = next_idx;
                self.free_node(idx);
                cur = next_idx;
            } else {
                // This node extends beyond x1; trim its left edge to x1.
                if node.x < x1 {
                    right_node_y = node.y;
                    self.nodes[idx].x = x1;
                }
                next_after = Some(idx);
                break;
            }
        }
        let _ = right_node_y;

        let inserted = self.alloc_node(x, new_top, next_after);
        match prev_opt {
            None => self.active_head = Some(inserted),
            Some(p) => self.nodes[p].next = Some(inserted),
        }

        // Coalesce adjacent segments sharing identical y.
        let mut scan = self.active_head;
        while let Some(idx) = scan {
            let next_opt = self.nodes[idx].next;
            if let Some(nidx) = next_opt {
                if self.nodes[nidx].x < self.width && self.nodes[idx].y == self.nodes[nidx].y {
                    let after = self.nodes[nidx].next;
                    self.nodes[idx].next = after;
                    self.free_node(nidx);
                    continue;
                }
            }
            scan = next_opt;
        }

        Some((x, y))
    }
}

// ---------------------------------------------------------------------------
// Authentic mouse cursor pixel masks (1:1 Dear ImGui style)
// ---------------------------------------------------------------------------

struct CursorArt {
    cursor: MouseCursor,
    width: u32,
    height: u32,
    hotspot: [f32; 2],
    /// ASCII art rows: '.' = empty, 'B' = black border, 'W' = white fill.
    rows: &'static [&'static str],
}

const CURSOR_ARROW_ROWS: &[&str] = &[
    "B...........",
    "BB..........",
    "BWB.........",
    "BWWB........",
    "BWWWB.......",
    "BWWWWB......",
    "BWWWWWB.....",
    "BWWWWWWB....",
    "BWWWWWWWB...",
    "BWWWWWWWWB..",
    "BWWWWWBBBBB.",
    "BWWBWWB.....",
    "BWB.BWWB....",
    "BB..BWWB....",
    "B....BWWB...",
    ".....BWWB...",
    "......BB....",
];

const CURSOR_TEXT_INPUT_ROWS: &[&str] = &[
    "BBB.BBB",
    "BWB.BWB",
    ".BWBWB.",
    "..BWB..",
    "..BWB..",
    "..BWB..",
    "..BWB..",
    "..BWB..",
    "..BWB..",
    "..BWB..",
    "..BWB..",
    "..BWB..",
    ".BWBWB.",
    "BWB.BWB",
    "BBB.BBB",
];

const CURSOR_RESIZE_ALL_ROWS: &[&str] = &[
    ".......B.......",
    "......BWB......",
    ".....BWWWB.....",
    "....BWWWWWB....",
    "......BWB......",
    "..B...BWB...B..",
    ".BWB..BWB..BWB.",
    "BWWWWWWWWWWWWWB",
    ".BWB..BWB..BWB.",
    "..B...BWB...B..",
    "......BWB......",
    "....BWWWWWB....",
    ".....BWWWB.....",
    "......BWB......",
    ".......B.......",
];

const CURSOR_RESIZE_NS_ROWS: &[&str] = &[
    "....B....",
    "...BWB...",
    "..BWWWB..",
    ".BWWWWWB.",
    "BWWWWWWWB",
    "..BBWBB..",
    "...BWB...",
    "...BWB...",
    "...BWB...",
    "...BWB...",
    "..BBWBB..",
    "BWWWWWWWB",
    ".BWWWWWB.",
    "..BWWWB..",
    "...BWB...",
    "....B....",
];

const CURSOR_RESIZE_EW_ROWS: &[&str] = &[
    "....B......B....",
    "...BWB....BWB...",
    "..BWWBBBBBBWWB..",
    ".BWWWWWWWWWWWWB.",
    "BWWWWWWWWWWWWWWB",
    ".BWWWWWWWWWWWWB.",
    "..BWWBBBBBBWWB..",
    "...BWB....BWB...",
    "....B......B....",
];

const CURSOR_RESIZE_NESW_ROWS: &[&str] = &[
    ".......BBBBBB",
    ".......BWWWWB",
    "........BWWWB",
    ".......BWWWWB",
    "......BWWB.BB",
    ".....BWWB....",
    "....BWWB.....",
    "...BWWB......",
    "BB.BWWB......",
    "BWWWWB.......",
    "BWWWB........",
    "BWWWWB.......",
    "BBBBBB.......",
];

const CURSOR_RESIZE_NWSE_ROWS: &[&str] = &[
    "BBBBBB.......",
    "BWWWWB.......",
    "BWWWB........",
    "BWWWWB.......",
    "BB.BWWB......",
    "...BWWB......",
    "....BWWB.....",
    ".....BWWB....",
    "......BWWB.BB",
    ".......BWWWWB",
    "........BWWWB",
    ".......BWWWWB",
    ".......BBBBBB",
];

const CURSOR_HAND_ROWS: &[&str] = &[
    ".....BB........",
    "....BWWB.......",
    "....BWWB.......",
    "....BWWB.......",
    "....BWWB.......",
    "....BWWBBBBBB..",
    "....BWWBWBWBWB.",
    ".BB.BWWWWWWWWWB",
    "BWWBBWWWWWWWWWB",
    "BWWWBWWWWWWWWWB",
    ".BWWWWWWWWWWWWB",
    "..BWWWWWWWWWWWB",
    "..BWWWWWWWWWWB.",
    "...BWWWWWWWWB..",
    "...BWWWWWWWWB..",
    "....BWWWWWWB...",
    "....BBBBBBBB...",
];

const CURSOR_NOT_ALLOWED_ROWS: &[&str] = &[
    "....BBBBBBB....",
    "..BBWWWWWWWBB..",
    ".BWWBB...BBWWB.",
    ".BWWWB...BWWWB.",
    "BWWBWWB...BWWWB",
    "BWW.BWWB...BWWB",
    "BWW..BWWB..BWWB",
    "BWW...BWWB.BWWB",
    "BWWB...BWWBWWWB",
    ".BWWB...BWWWWB.",
    ".BWWBB...BBWWB.",
    "..BBWWWWWWWBB..",
    "....BBBBBBB....",
];

const DEFAULT_CURSOR_ART: [CursorArt; ATLAS_VISIBLE_CURSOR_COUNT] = [
    CursorArt {
        cursor: MouseCursor::Arrow,
        width: 12,
        height: 17,
        hotspot: [0.0, 0.0],
        rows: CURSOR_ARROW_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::TextInput,
        width: 7,
        height: 15,
        hotspot: [3.0, 7.0],
        rows: CURSOR_TEXT_INPUT_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::ResizeAll,
        width: 15,
        height: 15,
        hotspot: [7.0, 7.0],
        rows: CURSOR_RESIZE_ALL_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::ResizeNS,
        width: 9,
        height: 16,
        hotspot: [4.0, 8.0],
        rows: CURSOR_RESIZE_NS_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::ResizeEW,
        width: 16,
        height: 9,
        hotspot: [8.0, 4.0],
        rows: CURSOR_RESIZE_EW_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::ResizeNESW,
        width: 13,
        height: 13,
        hotspot: [6.0, 6.0],
        rows: CURSOR_RESIZE_NESW_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::ResizeNWSE,
        width: 13,
        height: 13,
        hotspot: [6.0, 6.0],
        rows: CURSOR_RESIZE_NWSE_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::Hand,
        width: 15,
        height: 17,
        hotspot: [5.0, 0.0],
        rows: CURSOR_HAND_ROWS,
    },
    CursorArt {
        cursor: MouseCursor::NotAllowed,
        width: 15,
        height: 13,
        hotspot: [7.0, 6.0],
        rows: CURSOR_NOT_ALLOWED_ROWS,
    },
];

#[inline]
fn find_cursor_art(cursor: MouseCursor) -> Option<&'static CursorArt> {
    DEFAULT_CURSOR_ART.iter().find(|a| a.cursor == cursor)
}

/// Content dimensions `(w, h)` reserved for a cursor sprite holding side-by-side
/// fill and border masks (matching Dear ImGui's two-half cursor texture layout).
#[inline]
fn cursor_content_size(art: &CursorArt, scale: u32) -> (u32, u32) {
    let s = scale.max(1);
    (art.width * 2 * s, art.height * s)
}

// ---------------------------------------------------------------------------
// Alpha multiply lookup table (ImFontAtlasBuildMultiplyCalcLookupTable)
// ---------------------------------------------------------------------------

/// Computes a 256-entry alpha boost lookup table matching Dear ImGui's
/// `ImFontAtlasBuildMultiplyCalcLookupTable`.
///
/// Values below `1.0` darken glyph strokes; values above `1.0` thicken/brighten
/// anti-aliased edges. Endpoints `0` and `255` stay pinned.
pub fn build_multiply_lookup_table(in_brighten_factor: f32) -> [u8; 256] {
    let mut table = [0u8; 256];
    let factor = if in_brighten_factor.is_finite() && in_brighten_factor > 0.0 {
        in_brighten_factor
    } else {
        1.0
    };
    for (i, slot) in table.iter_mut().enumerate() {
        let value = ((i as f32) * factor).round();
        *slot = value.clamp(0.0, 255.0) as u8;
    }
    table[0] = 0;
    table[255] = 255;
    table
}

/// Applies a lookup table generated by [`build_multiply_lookup_table`] to the
/// alpha channel of the content region inside `rect`
/// (`ImFontAtlasBuildMultiplyRectAlpha8`).
///
/// Supports both `Alpha8` (`bpp == 1`) and `Rgba32` (`bpp == 4`, mutating the
/// alpha byte of each texel).
pub fn apply_multiply_lut_rect_alpha8(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    rect: &AtlasRect,
    lut: &[u8; 256],
) {
    if !rect.was_packed || (bpp != 1 && bpp != 4) {
        return;
    }
    let (cx, cy, cw, ch) = rect.content_rect();
    if cx < 0 || cy < 0 || cw == 0 || ch == 0 {
        return;
    }
    let x0 = cx as u32;
    let y0 = cy as u32;
    let x1 = x0.saturating_add(cw).min(tex_w);
    let y1 = y0.saturating_add(ch).min(tex_h);
    let alpha_offset = bpp - 1;
    let stride = (tex_w as usize).saturating_mul(bpp);

    for y in y0..y1 {
        let row = (y as usize).saturating_mul(stride);
        for x in x0..x1 {
            let idx = row + (x as usize) * bpp + alpha_offset;
            if let Some(byte) = pixels.get_mut(idx) {
                *byte = lut[*byte as usize];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Width selection & layout helpers
// ---------------------------------------------------------------------------

/// Chooses the initial atlas width using Dear ImGui's surface-area thresholds
/// (`ImFontAtlasBuildWithStbTruetype`).
fn select_initial_atlas_width(total_surface: u64, config: &AtlasBuildConfig) -> u32 {
    if config.desired_width > 0 {
        return config.desired_width.min(config.max_width);
    }
    let raw = if total_surface > (4096 * 4096) / 2 {
        4096
    } else if total_surface > (2048 * 2048) / 2 {
        2048
    } else if total_surface > (1024 * 1024) / 2 {
        1024
    } else {
        512
    };
    raw.min(config.max_width).max(1)
}

#[inline]
fn next_pow2_clamped(value: u32, max_val: u32) -> u32 {
    let v = value.max(1);
    let p = if v.is_power_of_two() {
        v
    } else {
        v.checked_next_power_of_two().unwrap_or(max_val)
    };
    p.min(max_val)
}

#[inline]
fn white_pixel_center_uv(rect: &AtlasRect, tex_w: u32, tex_h: u32) -> Vec2 {
    if tex_w == 0 || tex_h == 0 || !rect.was_packed {
        return Vec2::new(0.5, 0.5);
    }
    let (cx, cy, cw, ch) = rect.content_rect();
    let fx = cx as f32 + cw as f32 * 0.5;
    let fy = cy as f32 + ch as f32 * 0.5;
    Vec2::new(fx / tex_w as f32, fy / tex_h as f32)
}

// ---------------------------------------------------------------------------
// Pipeline Stage 1: Layout & Skyline Packing (build_atlas_layout)
// ---------------------------------------------------------------------------

/// Computes a non-overlapping atlas rectangle layout for all glyphs, custom
/// glyphs, the white fallback pixel block, optional software mouse cursors,
/// and optional anti-aliased baked lines.
///
/// Mirrors the initialization, surface-area sizing heuristic, and packing
/// passes of `ImFontAtlasBuildWithStbTruetype`.
pub fn build_atlas_layout(
    glyphs: &[GlyphBakeInput],
    custom_glyphs: &[AtlasCustomGlyph],
    config: &AtlasBuildConfig,
) -> Result<AtlasLayout, AtlasBuildError> {
    config.validate()?;
    for (idx, glyph) in glyphs.iter().enumerate() {
        glyph.validate(idx)?;
    }
    for (idx, custom) in custom_glyphs.iter().enumerate() {
        custom.validate(idx)?;
    }

    let pad = config.tex_glyph_padding;
    let pad2 = pad.saturating_mul(2);

    // Build all candidate AtlasRects in deterministic slots.
    let white_rect_init = AtlasRect::unpacked(
        ATLAS_WHITE_PIXEL_ID,
        AtlasRectKind::WhitePixel,
        config.white_pixel_size.saturating_add(pad2),
        config.white_pixel_size.saturating_add(pad2),
        pad,
    );

    let mut cursor_rects = Vec::new();
    if !config.flags.contains(AtlasBuildFlags::NO_MOUSE_CURSORS) {
        cursor_rects.reserve(DEFAULT_CURSOR_ART.len());
        for art in &DEFAULT_CURSOR_ART {
            let (cw, ch) = cursor_content_size(art, config.cursor_scale);
            cursor_rects.push(AtlasRect::unpacked(
                ATLAS_MOUSE_CURSORS_ID + art.cursor as u32,
                AtlasRectKind::MouseCursor,
                cw.saturating_add(pad2),
                ch.saturating_add(pad2),
                pad,
            ));
        }
    }

    let mut baked_line_rects = Vec::new();
    if !config.flags.contains(AtlasBuildFlags::NO_BAKED_LINES) {
        let count = config.line_max_width as usize;
        baked_line_rects.reserve(count);
        for width in 1..=config.line_max_width {
            // Each AA line profile spans `width + 2` texels horizontally for
            // left/right fringe interpolation and is 1px tall.
            let cw = width.saturating_add(2);
            let ch = 1_u32;
            baked_line_rects.push(AtlasRect::unpacked(
                ATLAS_BAKED_LINES_ID + width,
                AtlasRectKind::AntiAliasedLines,
                cw.saturating_add(pad2),
                ch.saturating_add(pad2),
                pad,
            ));
        }
    }

    let mut custom_rects = Vec::with_capacity(custom_glyphs.len());
    for (idx, cg) in custom_glyphs.iter().enumerate() {
        let (rw, rh) = if cg.width == 0 || cg.height == 0 {
            (0, 0)
        } else {
            (
                cg.width.saturating_add(pad2),
                cg.height.saturating_add(pad2),
            )
        };
        custom_rects.push(
            AtlasRect::unpacked(cg.id, AtlasRectKind::CustomGlyph, rw, rh, pad)
                .with_source(0, idx),
        );
    }

    let mut glyph_rects = Vec::with_capacity(glyphs.len());
    let mut empty_glyph_count = 0_usize;
    for (idx, g) in glyphs.iter().enumerate() {
        if g.is_empty() {
            empty_glyph_count += 1;
            glyph_rects.push(
                AtlasRect::unpacked(g.codepoint as u32, AtlasRectKind::Glyph, 0, 0, pad)
                    .with_source(g.font_idx, idx),
            );
        } else {
            glyph_rects.push(
                AtlasRect::unpacked(
                    g.codepoint as u32,
                    AtlasRectKind::Glyph,
                    g.width.saturating_add(pad2),
                    g.height.saturating_add(pad2),
                    pad,
                )
                .with_source(g.font_idx, idx),
            );
        }
    }

    // Flatten references to packable rectangles (skip zero-area placeholders).
    #[derive(Copy, Clone)]
    enum Slot {
        White,
        Cursor(usize),
        Line(usize),
        Custom(usize),
        Glyph(usize),
    }

    let mut pack_slots = Vec::with_capacity(
        1 + cursor_rects.len()
            + baked_line_rects.len()
            + custom_rects.len()
            + glyph_rects.len(),
    );
    let mut total_surface = 0_u64;
    let mut min_required_w = 1_u32;
    let mut min_required_h = 1_u32;

    let mut push_slot = |slot: Slot, rect: &AtlasRect| {
        if !rect.is_empty() {
            total_surface = total_surface.saturating_add(rect.area());
            min_required_w = min_required_w.max(rect.w);
            min_required_h = min_required_h.max(rect.h);
            pack_slots.push((slot, rect.w, rect.h, rect.id, rect.kind));
        }
    };
    push_slot(Slot::White, &white_rect_init);
    for (i, r) in cursor_rects.iter().enumerate() {
        push_slot(Slot::Cursor(i), r);
    }
    for (i, r) in baked_line_rects.iter().enumerate() {
        push_slot(Slot::Line(i), r);
    }
    for (i, r) in custom_rects.iter().enumerate() {
        push_slot(Slot::Custom(i), r);
    }
    for (i, r) in glyph_rects.iter().enumerate() {
        push_slot(Slot::Glyph(i), r);
    }

    // Sort descending by height (tie-break width, priority kind, then id)
    // matching `STBRP_HEURISTIC_Skyline_*_sortHeight`.
    if config.flags.contains(AtlasBuildFlags::SORT_BY_HEIGHT) {
        pack_slots.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| (a.4 as u8).cmp(&(b.4 as u8)))
                .then_with(|| a.3.cmp(&b.3))
        });
    }

    if min_required_w > config.max_width || min_required_h > config.max_height {
        return Err(AtlasBuildError::AtlasOverflow {
            max_width: config.max_width,
            max_height: config.max_height,
            failed_rects: pack_slots.len(),
            total_rects: pack_slots.len(),
        });
    }

    let mut cur_w = select_initial_atlas_width(total_surface, config)
        .max(min_required_w)
        .min(config.max_width);
    let est_h = (total_surface.div_ceil(cur_w as u64).max(min_required_h as u64))
        .min(config.max_height as u64) as u32;
    let mut cur_h = if config.flags.contains(AtlasBuildFlags::NO_POWER_OF_TWO_HEIGHT) {
        est_h.max(min_required_h)
    } else {
        next_pow2_clamped(est_h.max(min_required_h), config.max_height)
    };

    let allow_grow = config.flags.contains(AtlasBuildFlags::ALLOW_HEIGHT_GROW);
    let strict_max = config.flags.contains(AtlasBuildFlags::STRICT_MAX_SIZE);
    let mut width_grows = 0_u32;
    let mut height_grows = 0_u32;

    let mut white_pixel_rect = white_rect_init;
    let (final_w, final_h, failed_rects, max_used_y) = loop {
        let mut packer = SkylinePacker::new(cur_w, cur_h);
        let mut placements: Vec<(Slot, Option<(i32, i32)>)> =
            Vec::with_capacity(pack_slots.len());
        let mut failures = 0_usize;
        let mut used_y = 0_u32;

        for &(slot, w, h, _, _) in &pack_slots {
            match packer.pack(w, h) {
                Some((px, py)) => {
                    let bottom = (py as u32).saturating_add(h);
                    used_y = used_y.max(bottom);
                    placements.push((slot, Some((px, py))));
                }
                None => {
                    failures += 1;
                    placements.push((slot, None));
                }
            }
        }

        if failures == 0 || !allow_grow || (cur_w >= config.max_width && cur_h >= config.max_height)
        {
            // Commit placements into output rect collections.
            for (slot, pos) in placements {
                let target = match slot {
                    Slot::White => &mut white_pixel_rect,
                    Slot::Cursor(i) => &mut cursor_rects[i],
                    Slot::Line(i) => &mut baked_line_rects[i],
                    Slot::Custom(i) => &mut custom_rects[i],
                    Slot::Glyph(i) => &mut glyph_rects[i],
                };
                if let Some((px, py)) = pos {
                    target.x = px;
                    target.y = py;
                    target.was_packed = true;
                } else {
                    target.x = ATLAS_INVALID_POS;
                    target.y = ATLAS_INVALID_POS;
                    target.was_packed = false;
                }
            }

            // Mark empty glyphs/custom glyphs as logically packed at (0, 0).
            for r in &mut glyph_rects {
                if r.is_empty() {
                    r.x = 0;
                    r.y = 0;
                    r.was_packed = true;
                }
            }
            for r in &mut custom_rects {
                if r.is_empty() {
                    r.x = 0;
                    r.y = 0;
                    r.was_packed = true;
                }
            }

            let tight_h = used_y.max(1);
            let out_h = if config.flags.contains(AtlasBuildFlags::NO_POWER_OF_TWO_HEIGHT) {
                tight_h.min(config.max_height)
            } else {
                next_pow2_clamped(tight_h, config.max_height)
            };
            break (cur_w, out_h, failures, used_y);
        }

        // Grow height first; once max_height is hit, widen up to max_width.
        if cur_h < config.max_height {
            let next_h = if config.flags.contains(AtlasBuildFlags::NO_POWER_OF_TWO_HEIGHT) {
                cur_h.saturating_add((cur_h / 2).max(16)).min(config.max_height)
            } else {
                cur_h.saturating_mul(2).min(config.max_height)
            };
            if next_h > cur_h {
                cur_h = next_h;
                height_grows += 1;
                continue;
            }
        }
        if cur_w < config.max_width {
            let next_w = if config.desired_width > 0 {
                cur_w.saturating_mul(2).min(config.max_width)
            } else {
                next_pow2_clamped(cur_w.saturating_add(1), config.max_width)
            };
            if next_w > cur_w {
                cur_w = next_w;
                width_grows += 1;
                // Reset height estimate for the wider bin.
                let new_est = (total_surface
                    .div_ceil(cur_w as u64)
                    .max(min_required_h as u64))
                .min(config.max_height as u64) as u32;
                cur_h = if config.flags.contains(AtlasBuildFlags::NO_POWER_OF_TWO_HEIGHT) {
                    new_est
                } else {
                    next_pow2_clamped(new_est, config.max_height)
                };
                continue;
            }
        }
    };

    if failed_rects > 0 && strict_max {
        return Err(AtlasBuildError::AtlasOverflow {
            max_width: config.max_width,
            max_height: config.max_height,
            failed_rects,
            total_rects: pack_slots.len(),
        });
    }

    let mut total_rect_area = 0_u64;
    let mut total_content_area = 0_u64;
    let mut packed_rects = 0_usize;
    let mut total_rects = 0_usize;

    let mut accum = |r: &AtlasRect| {
        if !r.is_empty() {
            total_rects += 1;
            if r.was_packed {
                packed_rects += 1;
                total_rect_area = total_rect_area.saturating_add(r.area());
                total_content_area = total_content_area.saturating_add(r.content_area());
            }
        }
    };
    accum(&white_pixel_rect);
    for r in &cursor_rects {
        accum(r);
    }
    for r in &baked_line_rects {
        accum(r);
    }
    for r in &custom_rects {
        accum(r);
    }
    for r in &glyph_rects {
        accum(r);
    }

    let atlas_area = (final_w as u64).saturating_mul(final_h as u64);
    let utilization = if atlas_area > 0 {
        (total_rect_area as f64 / atlas_area as f64).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let bpp = config.pixel_format.bytes_per_pixel();
    let total_buffer_bytes = config
        .pixel_format
        .buffer_len(final_w, final_h)
        .unwrap_or(usize::MAX);

    let stats = AtlasBuildStats {
        tex_width: final_w,
        tex_height: final_h,
        pixel_format: config.pixel_format,
        bytes_per_pixel: bpp,
        total_buffer_bytes,
        glyph_count: glyphs.len(),
        empty_glyph_count,
        custom_glyph_count: custom_glyphs.len(),
        cursor_count: cursor_rects.len(),
        baked_line_count: baked_line_rects.len(),
        total_rects,
        packed_rects,
        failed_rects,
        total_rect_area,
        total_content_area,
        atlas_area,
        utilization,
        wasted_area: atlas_area.saturating_sub(total_rect_area),
        max_used_y,
        extruded_glyphs: 0,
        alpha_lut_applied: false,
        width_grows,
        height_grows,
        overlaps_detected: 0,
    };

    Ok(AtlasLayout {
        tex_width: final_w,
        tex_height: final_h,
        padding: pad,
        glyph_rects,
        custom_rects,
        white_pixel_rect,
        cursor_rects,
        baked_line_rects,
        stats,
    })
}

// ---------------------------------------------------------------------------
// Pipeline Stage 2: Pixel stamping, blitting, extrusion, and format conversion
// ---------------------------------------------------------------------------

/// Copies a pixel texel of size `bpp` (1 or 4) from `(sx, sy)` to `(dx, dy)`
/// within `pixels`. Returns `true` when written.
#[inline]
fn copy_texel(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    sx: u32,
    sy: u32,
    dx: u32,
    dy: u32,
) -> bool {
    if sx >= tex_w || sy >= tex_h || dx >= tex_w || dy >= tex_h {
        return false;
    }
    let stride = (tex_w as usize) * bpp;
    let src = (sy as usize) * stride + (sx as usize) * bpp;
    let dst = (dy as usize) * stride + (dx as usize) * bpp;
    if src + bpp > pixels.len() || dst + bpp > pixels.len() {
        return false;
    }
    for c in 0..bpp {
        pixels[dst + c] = pixels[src + c];
    }
    true
}

/// Duplicates outer content texels of `rect` into its surrounding padding ring
/// (up to `border_pixels` thick) to prevent bilinear filtering from sampling
/// transparent gutter texels or neighboring glyphs.
///
/// Replicates left/right edges, top/bottom edges, and all four corner texels.
/// Returns the number of gutter texels written.
pub fn extrude_glyph_borders(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    rect: &AtlasRect,
    border_pixels: u32,
) -> usize {
    if !rect.was_packed || border_pixels == 0 || (bpp != 1 && bpp != 4) {
        return 0;
    }
    if tex_w == 0 || tex_h == 0 || rect.padding == 0 {
        return 0;
    }
    let (cx, cy, cw, ch) = rect.content_rect();
    if cx < 0 || cy < 0 || cw == 0 || ch == 0 {
        return 0;
    }
    let expected = (tex_w as usize)
        .saturating_mul(tex_h as usize)
        .saturating_mul(bpp);
    if pixels.len() < expected {
        return 0;
    }

    let x0 = cx as u32;
    let y0 = cy as u32;
    let x1 = x0.saturating_add(cw).min(tex_w);
    let y1 = y0.saturating_add(ch).min(tex_h);
    if x1 <= x0 || y1 <= y0 {
        return 0;
    }
    let right_src = x1 - 1;
    let bottom_src = y1 - 1;
    let ring = border_pixels.min(rect.padding);
    let mut written = 0_usize;

    for step in 1..=ring {
        // Left & right vertical edges.
        if let Some(lx) = x0.checked_sub(step) {
            for y in y0..y1 {
                if copy_texel(pixels, tex_w, tex_h, bpp, x0, y, lx, y) {
                    written += 1;
                }
            }
        }
        let rx = right_src.saturating_add(step);
        if rx < tex_w && rx != right_src {
            for y in y0..y1 {
                if copy_texel(pixels, tex_w, tex_h, bpp, right_src, y, rx, y) {
                    written += 1;
                }
            }
        }

        // Top & bottom horizontal edges.
        if let Some(ty) = y0.checked_sub(step) {
            for x in x0..x1 {
                if copy_texel(pixels, tex_w, tex_h, bpp, x, y0, x, ty) {
                    written += 1;
                }
            }
        }
        let by = bottom_src.saturating_add(step);
        if by < tex_h && by != bottom_src {
            for x in x0..x1 {
                if copy_texel(pixels, tex_w, tex_h, bpp, x, bottom_src, x, by) {
                    written += 1;
                }
            }
        }
    }

    // Fill the 4 corner squares (`ring x ring`) from the nearest content corner.
    for dy in 1..=ring {
        for dx in 1..=ring {
            if let (Some(lx), Some(ty)) = (x0.checked_sub(dx), y0.checked_sub(dy)) {
                if copy_texel(pixels, tex_w, tex_h, bpp, x0, y0, lx, ty) {
                    written += 1;
                }
            }
            let rx = right_src.saturating_add(dx);
            if let Some(ty) = y0.checked_sub(dy) {
                if rx < tex_w && rx != right_src {
                    if copy_texel(pixels, tex_w, tex_h, bpp, right_src, y0, rx, ty) {
                        written += 1;
                    }
                }
            }
            let by = bottom_src.saturating_add(dy);
            if let Some(lx) = x0.checked_sub(dx) {
                if by < tex_h && by != bottom_src {
                    if copy_texel(pixels, tex_w, tex_h, bpp, x0, bottom_src, lx, by) {
                        written += 1;
                    }
                }
            }
            if rx < tex_w && by < tex_h && rx != right_src && by != bottom_src {
                if copy_texel(pixels, tex_w, tex_h, bpp, right_src, bottom_src, rx, by) {
                    written += 1;
                }
            }
        }
    }

    written
}

/// Writes a solid opaque white block inside `rect`'s content region and returns
/// its centered UV coordinate (`tex_uv_white_pixel`).
///
/// Mirrors the white-pixel portion of `ImFontAtlasBuildRenderDefaultTexData`.
pub fn stamp_white_pixel_block(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    rect: &AtlasRect,
) -> Vec2 {
    if !rect.was_packed || (bpp != 1 && bpp != 4) || tex_w == 0 || tex_h == 0 {
        return Vec2::new(0.5, 0.5);
    }
    let (cx, cy, cw, ch) = rect.content_rect();
    if cx < 0 || cy < 0 || cw == 0 || ch == 0 {
        return white_pixel_center_uv(rect, tex_w, tex_h);
    }
    let x0 = cx as u32;
    let y0 = cy as u32;
    let x1 = x0.saturating_add(cw).min(tex_w);
    let y1 = y0.saturating_add(ch).min(tex_h);
    let stride = (tex_w as usize) * bpp;

    for y in y0..y1 {
        let row = (y as usize) * stride;
        for x in x0..x1 {
            let idx = row + (x as usize) * bpp;
            if idx + bpp <= pixels.len() {
                for c in 0..bpp {
                    pixels[idx + c] = 255;
                }
            }
        }
    }

    white_pixel_center_uv(rect, tex_w, tex_h)
}

/// Stamps all reserved software mouse cursor sprites into `pixels` and returns
/// their UV/hotspot metadata (`ImFontAtlasBuildRenderDefaultTexData` cursors).
///
/// Each cursor rect holds two side-by-side halves:
/// - Left half (`uv_fill_*`): white interior fill mask (`'W'` pixels).
/// - Right half (`uv_border_*`): dark outline/border mask (`'B'` pixels).
///
/// In `Alpha8`, both halves encode opacity in the single channel so Dear ImGui's
/// two-pass cursor renderer tints fill white and border black. In `Rgba32`, the
/// fill half stores `[255, 255, 255, 255]` and the border half stores
/// `[0, 0, 0, 255]` (with crisp alpha mask).
pub fn stamp_mouse_cursor_rects(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    cursor_rects: &[AtlasRect],
    scale: u32,
) -> Vec<MouseCursorAtlasEntry> {
    if (bpp != 1 && bpp != 4) || tex_w == 0 || tex_h == 0 {
        return Vec::new();
    }
    let s = scale.max(1);
    let stride = (tex_w as usize) * bpp;
    let inv_w = 1.0 / tex_w as f32;
    let inv_h = 1.0 / tex_h as f32;
    let mut entries = Vec::with_capacity(cursor_rects.len());

    for rect in cursor_rects {
        if !rect.was_packed || rect.id < ATLAS_MOUSE_CURSORS_ID {
            continue;
        }
        let cursor_idx = (rect.id - ATLAS_MOUSE_CURSORS_ID) as usize;
        let Some(&cursor) = VISIBLE_MOUSE_CURSORS
            .iter()
            .find(|&&c| c as usize == cursor_idx)
        else {
            continue;
        };
        let Some(art) = find_cursor_art(cursor) else {
            continue;
        };
        let (cx, cy, cw, ch) = rect.content_rect();
        if cx < 0 || cy < 0 || cw == 0 || ch == 0 {
            continue;
        }

        let base_x = cx as u32;
        let base_y = cy as u32;
        let half_w = art.width * s;

        for (ry, row_str) in art.rows.iter().enumerate() {
            for (rx, ch_byte) in row_str.bytes().enumerate() {
                let (is_fill, is_border) = match ch_byte {
                    b'W' => (true, false),
                    b'B' => (false, true),
                    _ => (false, false),
                };
                if !is_fill && !is_border {
                    continue;
                }
                for sy in 0..s {
                    let py = base_y + (ry as u32) * s + sy;
                    if py >= tex_h {
                        continue;
                    }
                    let row_off = (py as usize) * stride;
                    for sx in 0..s {
                        if is_fill {
                            let fx = base_x + (rx as u32) * s + sx;
                            if fx < tex_w {
                                let idx = row_off + (fx as usize) * bpp;
                                if idx + bpp <= pixels.len() {
                                    for c in 0..bpp {
                                        pixels[idx + c] = 255;
                                    }
                                }
                            }
                        }
                        if is_border {
                            let bx = base_x + half_w + (rx as u32) * s + sx;
                            if bx < tex_w {
                                let idx = row_off + (bx as usize) * bpp;
                                if idx + bpp <= pixels.len() {
                                    if bpp == 1 {
                                        pixels[idx] = 255;
                                    } else {
                                        pixels[idx] = 0;
                                        pixels[idx + 1] = 0;
                                        pixels[idx + 2] = 0;
                                        pixels[idx + 3] = 255;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let u0 = base_x as f32 * inv_w;
        let v0 = base_y as f32 * inv_h;
        let u_mid = (base_x + half_w) as f32 * inv_w;
        let u1 = (base_x + half_w * 2) as f32 * inv_w;
        let v1 = (base_y + art.height * s) as f32 * inv_h;

        entries.push(MouseCursorAtlasEntry {
            cursor,
            rect: *rect,
            uv_min: Vec2::new(u0, v0),
            uv_max: Vec2::new(u1, v1),
            uv_fill_min: Vec2::new(u0, v0),
            uv_fill_max: Vec2::new(u_mid, v1),
            uv_border_min: Vec2::new(u_mid, v0),
            uv_border_max: Vec2::new(u1, v1),
            size: Vec2::new((art.width * s) as f32, (art.height * s) as f32),
            offset: Vec2::new(art.hotspot[0] * s as f32, art.hotspot[1] * s as f32),
        });
    }

    entries
}

/// Renders anti-aliased horizontal line profiles into `line_rects`
/// (`ImFontAtlasBuildRenderLinesTexData`).
///
/// Each strip has width `line_width + 2`: the outer edge texels are `0` alpha
/// and the inner `line_width` texels are fully opaque (`255`) so GPU bilinear
/// sampling yields a crisp 1px AA ramp on both sides of the stroke.
pub fn stamp_baked_lines(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    line_rects: &[AtlasRect],
) -> Vec<BakedLineEntry> {
    if (bpp != 1 && bpp != 4) || tex_w == 0 || tex_h == 0 {
        return Vec::new();
    }
    let stride = (tex_w as usize) * bpp;
    let mut entries = Vec::with_capacity(line_rects.len());

    for rect in line_rects {
        if !rect.was_packed || rect.id < ATLAS_BAKED_LINES_ID {
            continue;
        }
        let width = rect.id - ATLAS_BAKED_LINES_ID;
        let (cx, cy, cw, ch) = rect.content_rect();
        if cx < 0 || cy < 0 || cw == 0 || ch == 0 {
            continue;
        }
        let x0 = cx as u32;
        let y0 = cy as u32;
        let y1 = y0.saturating_add(ch).min(tex_h);

        for y in y0..y1 {
            let row = (y as usize) * stride;
            for i in 0..cw {
                let px = x0 + i;
                if px >= tex_w {
                    break;
                }
                let alpha = if i == 0 || i + 1 == cw { 0_u8 } else { 255_u8 };
                let idx = row + (px as usize) * bpp;
                if idx + bpp <= pixels.len() {
                    if bpp == 1 {
                        pixels[idx] = alpha;
                    } else {
                        pixels[idx] = 255;
                        pixels[idx + 1] = 255;
                        pixels[idx + 2] = 255;
                        pixels[idx + 3] = alpha;
                    }
                }
            }
        }

        entries.push(BakedLineEntry {
            width,
            rect: *rect,
            uv: rect.content_uv(tex_w, tex_h),
        });
    }

    entries
}

/// Converts an `Alpha8` pixel buffer into Dear ImGui's canonical `Rgba32`
/// format where each pixel stores `[255, 255, 255, alpha]`
/// (`ImFontAtlas::GetTexDataAsRGBA32`).
pub fn convert_alpha8_to_rgba32(alpha8: &[u8]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(alpha8.len().saturating_mul(4));
    for &a in alpha8 {
        rgba.push(255);
        rgba.push(255);
        rgba.push(255);
        rgba.push(a);
    }
    rgba
}

/// Zero-allocation variant of [`convert_alpha8_to_rgba32`] writing into `out`.
pub fn convert_alpha8_to_rgba32_into(alpha8: &[u8], out: &mut [u8]) -> Result<(), AtlasBuildError> {
    let expected = alpha8.len().saturating_mul(4);
    if out.len() != expected {
        return Err(AtlasBuildError::BufferSizeMismatch {
            expected,
            actual: out.len(),
        });
    }
    for (i, &a) in alpha8.iter().enumerate() {
        let base = i * 4;
        out[base] = 255;
        out[base + 1] = 255;
        out[base + 2] = 255;
        out[base + 3] = a;
    }
    Ok(())
}

/// Extracts the alpha channel from a tightly packed `Rgba32` pixel buffer.
pub fn convert_rgba32_to_alpha8(rgba32: &[u8]) -> Result<Vec<u8>, AtlasBuildError> {
    if rgba32.len() % 4 != 0 {
        return Err(AtlasBuildError::BufferSizeMismatch {
            expected: rgba32.len().saturating_add(4 - (rgba32.len() % 4)),
            actual: rgba32.len(),
        });
    }
    let mut out = Vec::with_capacity(rgba32.len() / 4);
    for chunk in rgba32.chunks_exact(4) {
        out.push(chunk[3]);
    }
    Ok(out)
}

/// Blits an 8-bit coverage bitmap into the content rectangle of `rect`.
pub fn blit_glyph_alpha8(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    rect: &AtlasRect,
    src_alpha8: &[u8],
    src_w: u32,
    src_h: u32,
) -> Result<(), AtlasBuildError> {
    if bpp != 1 && bpp != 4 {
        return Err(AtlasBuildError::PixelFormatMismatch {
            expected_bpp: 4,
            actual_bpp: bpp,
        });
    }
    let src_expected = (src_w as usize).saturating_mul(src_h as usize);
    if src_alpha8.len() != src_expected {
        return Err(AtlasBuildError::BufferSizeMismatch {
            expected: src_expected,
            actual: src_alpha8.len(),
        });
    }
    let dst_expected = (tex_w as usize)
        .saturating_mul(tex_h as usize)
        .saturating_mul(bpp);
    if pixels.len() != dst_expected {
        return Err(AtlasBuildError::BufferSizeMismatch {
            expected: dst_expected,
            actual: pixels.len(),
        });
    }
    if !rect.was_packed || src_w == 0 || src_h == 0 {
        return Ok(());
    }
    let (cx, cy, cw, ch) = rect.content_rect();
    if cx < 0 || cy < 0 {
        return Ok(());
    }
    let copy_w = src_w.min(cw).min(tex_w.saturating_sub(cx as u32));
    let copy_h = src_h.min(ch).min(tex_h.saturating_sub(cy as u32));
    let dst_stride = (tex_w as usize) * bpp;

    for row in 0..copy_h {
        let src_row = (row as usize) * (src_w as usize);
        let dst_row = ((cy as u32 + row) as usize) * dst_stride + (cx as usize) * bpp;
        for col in 0..copy_w {
            let a = src_alpha8[src_row + col as usize];
            let di = dst_row + (col as usize) * bpp;
            if bpp == 1 {
                pixels[di] = a;
            } else {
                pixels[di] = 255;
                pixels[di + 1] = 255;
                pixels[di + 2] = 255;
                pixels[di + 3] = a;
            }
        }
    }
    Ok(())
}

/// Blits a custom glyph (either monochrome `Alpha8` or full-color `Rgba32`)
/// into its packed content region. When placing a colored custom glyph into an
/// `Alpha8` atlas, alpha is taken directly from the RGBA alpha channel.
pub fn blit_custom_glyph(
    pixels: &mut [u8],
    tex_w: u32,
    tex_h: u32,
    bpp: usize,
    rect: &AtlasRect,
    custom: &AtlasCustomGlyph,
) -> Result<(), AtlasBuildError> {
    if bpp != 1 && bpp != 4 {
        return Err(AtlasBuildError::PixelFormatMismatch {
            expected_bpp: 4,
            actual_bpp: bpp,
        });
    }
    if !rect.was_packed || custom.width == 0 || custom.height == 0 {
        return Ok(());
    }
    let dst_expected = (tex_w as usize)
        .saturating_mul(tex_h as usize)
        .saturating_mul(bpp);
    if pixels.len() != dst_expected {
        return Err(AtlasBuildError::BufferSizeMismatch {
            expected: dst_expected,
            actual: pixels.len(),
        });
    }
    let (cx, cy, cw, ch) = rect.content_rect();
    if cx < 0 || cy < 0 {
        return Ok(());
    }
    let copy_w = custom.width.min(cw).min(tex_w.saturating_sub(cx as u32));
    let copy_h = custom.height.min(ch).min(tex_h.saturating_sub(cy as u32));
    let dst_stride = (tex_w as usize) * bpp;

    if custom.colored {
        if custom.pixels_rgba32.is_empty() {
            return Ok(());
        }
        for row in 0..copy_h {
            let src_row = (row as usize) * (custom.width as usize) * 4;
            let dst_row = ((cy as u32 + row) as usize) * dst_stride + (cx as usize) * bpp;
            for col in 0..copy_w {
                let si = src_row + (col as usize) * 4;
                let di = dst_row + (col as usize) * bpp;
                if bpp == 1 {
                    pixels[di] = custom.pixels_rgba32[si + 3];
                } else {
                    pixels[di] = custom.pixels_rgba32[si];
                    pixels[di + 1] = custom.pixels_rgba32[si + 1];
                    pixels[di + 2] = custom.pixels_rgba32[si + 2];
                    pixels[di + 3] = custom.pixels_rgba32[si + 3];
                }
            }
        }
        Ok(())
    } else {
        if custom.pixels_alpha8.is_empty() {
            return Ok(());
        }
        blit_glyph_alpha8(
            pixels,
            tex_w,
            tex_h,
            bpp,
            rect,
            &custom.pixels_alpha8,
            custom.width,
            custom.height,
        )
    }
}

// ---------------------------------------------------------------------------
// Pipeline Stage 3: End-to-end FontAtlas population
// ---------------------------------------------------------------------------

/// Runs the complete 1:1 `ImFontAtlasBuildWithStbTruetype` pipeline and writes
/// texture dimensions, white pixel contract, font metrics, and all glyph UVs
/// into `atlas`.
pub fn populate_font_atlas(
    atlas: &mut FontAtlas,
    glyphs: &[GlyphBakeInput],
    custom_glyphs: &[AtlasCustomGlyph],
    config: &AtlasBuildConfig,
) -> Result<AtlasBuildOutput, AtlasBuildError> {
    let mut layout = build_atlas_layout(glyphs, custom_glyphs, config)?;
    let tex_w = layout.tex_width;
    let tex_h = layout.tex_height;
    let bpp = config.pixel_format.bytes_per_pixel();
    let buf_len = config
        .pixel_format
        .buffer_len(tex_w, tex_h)
        .ok_or(AtlasBuildError::InvalidConfig("atlas buffer size overflow"))?;

    let mut buffer = vec![0_u8; buf_len];

    // 1. Optional alpha multiply LUT (ImFontAtlasBuildMultiplyCalcLookupTable).
    let apply_lut = config.flags.contains(AtlasBuildFlags::MULTIPLY_ALPHA_LUT)
        && (config.rasterizer_multiply - 1.0).abs() > f32::EPSILON;
    let lut = if apply_lut {
        Some(build_multiply_lookup_table(config.rasterizer_multiply))
    } else {
        None
    };

    // 2. Blit rasterized font glyphs.
    for rect in &layout.glyph_rects {
        let Some(g) = glyphs.get(rect.source_index) else {
            continue;
        };
        if g.is_empty() || !rect.was_packed {
            continue;
        }
        blit_glyph_alpha8(&mut buffer, tex_w, tex_h, bpp, rect, &g.bitmap_alpha8, g.width, g.height)?;
        if let Some(ref table) = lut {
            apply_multiply_lut_rect_alpha8(&mut buffer, tex_w, tex_h, bpp, rect, table);
        }
    }

    // 3. Blit caller-provided custom glyphs/icons.
    for rect in &layout.custom_rects {
        let Some(cg) = custom_glyphs.get(rect.source_index) else {
            continue;
        };
        if !rect.was_packed || cg.width == 0 || cg.height == 0 {
            continue;
        }
        blit_custom_glyph(&mut buffer, tex_w, tex_h, bpp, rect, cg)?;
    }

    // 4. Stamp solid white pixel block, software mouse cursors, and AA lines.
    let white_uv = stamp_white_pixel_block(&mut buffer, tex_w, tex_h, bpp, &layout.white_pixel_rect);
    let cursor_entries = stamp_mouse_cursor_rects(
        &mut buffer,
        tex_w,
        tex_h,
        bpp,
        &layout.cursor_rects,
        config.cursor_scale,
    );
    let baked_lines = stamp_baked_lines(&mut buffer, tex_w, tex_h, bpp, &layout.baked_line_rects);

    // 5. Extrude outer content texels into padding rings to eliminate bleed.
    let mut extruded_glyphs = 0_usize;
    if config.flags.contains(AtlasBuildFlags::EXTRUDE_BORDERS) && config.border_extrude_pixels > 0 {
        let ring = config.border_extrude_pixels;
        if extrude_glyph_borders(
            &mut buffer,
            tex_w,
            tex_h,
            bpp,
            &layout.white_pixel_rect,
            ring,
        ) > 0
        {
            extruded_glyphs += 1;
        }
        for rect in &layout.glyph_rects {
            if !rect.is_empty()
                && extrude_glyph_borders(&mut buffer, tex_w, tex_h, bpp, rect, ring) > 0
            {
                extruded_glyphs += 1;
            }
        }
        for rect in &layout.custom_rects {
            if !rect.is_empty()
                && extrude_glyph_borders(&mut buffer, tex_w, tex_h, bpp, rect, ring) > 0
            {
                extruded_glyphs += 1;
            }
        }
    }

    // 6. Populate FontAtlas contract and glyph map.
    atlas.glyphs.clear();
    atlas.tex_id = config.tex_id;
    atlas.tex_id_white_pixel = config.tex_id;
    atlas.tex_uv_white_pixel = white_uv;
    atlas.tex_width = tex_w;
    atlas.tex_height = tex_h;
    atlas.font_size = config.font_size;
    atlas.ascent = config.ascent;
    atlas.descent = config.descent;

    let mut fallback_adv = config.fallback_advance_x;
    for rect in &layout.glyph_rects {
        let Some(g) = glyphs.get(rect.source_index) else {
            continue;
        };
        let [u0, v0, u1, v1] = if g.is_empty() || !rect.was_packed {
            [white_uv.x, white_uv.y, white_uv.x, white_uv.y]
        } else {
            rect.content_uv(tex_w, tex_h)
        };
        if g.codepoint == config.fallback_codepoint {
            fallback_adv = g.advance_x;
        }
        atlas.glyphs.insert(
            g.codepoint,
            FontGlyph {
                codepoint: g.codepoint,
                advance_x: g.advance_x,
                x0: g.x0,
                y0: g.y0,
                x1: g.x1,
                y1: g.y1,
                u0,
                v0,
                u1,
                v1,
            },
        );
    }

    for rect in &layout.custom_rects {
        let Some(cg) = custom_glyphs.get(rect.source_index) else {
            continue;
        };
        let Some(ch) = cg.codepoint else {
            continue;
        };
        let [u0, v0, u1, v1] = if cg.width == 0 || cg.height == 0 || !rect.was_packed {
            [white_uv.x, white_uv.y, white_uv.x, white_uv.y]
        } else {
            rect.content_uv(tex_w, tex_h)
        };
        atlas.glyphs.insert(
            ch,
            FontGlyph {
                codepoint: ch,
                advance_x: cg.advance_x,
                x0: cg.offset[0],
                y0: cg.offset[1],
                x1: cg.offset[0] + cg.width as f32,
                y1: cg.offset[1] + cg.height as f32,
                u0,
                v0,
                u1,
                v1,
            },
        );
    }
    atlas.fallback_advance_x = fallback_adv;

    layout.stats.extruded_glyphs = extruded_glyphs;
    layout.stats.alpha_lut_applied = apply_lut;
    layout.stats.total_buffer_bytes = buf_len;
    let final_stats = layout.stats.clone();

    let (pixels_alpha8, pixels_rgba32) = match config.pixel_format {
        AtlasPixelFormat::Alpha8 => (buffer, Vec::new()),
        AtlasPixelFormat::Rgba32 => (Vec::new(), buffer),
    };

    Ok(AtlasBuildOutput {
        tex_width: tex_w,
        tex_height: tex_h,
        pixel_format: config.pixel_format,
        pixels_alpha8,
        pixels_rgba32,
        tex_uv_white_pixel: white_uv,
        white_pixel_rect: layout.white_pixel_rect,
        cursor_entries,
        baked_lines,
        layout,
        stats: final_stats,
    })
}

// ---------------------------------------------------------------------------
// Pipeline Stage 4: Invariant verification
// ---------------------------------------------------------------------------

/// Audits structural, packing, UV, metric, and pixel-buffer invariants of a
/// built atlas.
///
/// Checks performed:
/// 1. `FontAtlas` dimensions match `layout`.
/// 2. Pixel buffer length matches `tex_w * tex_h * bpp`.
/// 3. Power-of-two height requirement (unless `NO_POWER_OF_TWO_HEIGHT` is set).
/// 4. White pixel block bounds, pixel opacity (`255`), and `tex_uv_white_pixel`
///    alignment with the block center.
/// 5. Every rect in `layout` is packed and fits inside `[0, tex_w) x [0, tex_h)`.
/// 6. No pair of non-empty packed rectangles overlaps.
/// 7. Every registered [`FontGlyph`] has finite metrics, non-negative size, and
///    normalized UVs within `[0.0, 1.0]`.
/// 8. Every cursor rect lies inside texture bounds.
pub fn verify_atlas_invariants(
    atlas: &FontAtlas,
    layout: &AtlasLayout,
    pixels: &[u8],
    format: AtlasPixelFormat,
    config: &AtlasBuildConfig,
) -> AtlasInvariantReport {
    let mut report = AtlasInvariantReport::default();
    let tex_w = layout.tex_width;
    let tex_h = layout.tex_height;
    let bpp = format.bytes_per_pixel();

    if atlas.tex_width != tex_w || atlas.tex_height != tex_h {
        report.issues.push(AtlasInvariantIssue::new(
            AtlasInvariantKind::AtlasDimensionMismatch,
            format!(
                "FontAtlas size {}x{} != layout size {}x{}",
                atlas.tex_width, atlas.tex_height, tex_w, tex_h
            ),
        ));
    }

    match format.buffer_len(tex_w, tex_h) {
        Some(expected) if pixels.len() == expected => {}
        Some(expected) => report.issues.push(AtlasInvariantIssue::new(
            AtlasInvariantKind::BufferLengthMismatch,
            format!("expected {expected} bytes, got {}", pixels.len()),
        )),
        None => report.issues.push(AtlasInvariantIssue::new(
            AtlasInvariantKind::BufferLengthMismatch,
            "atlas buffer dimensions overflow usize",
        )),
    }

    if !config.flags.contains(AtlasBuildFlags::NO_POWER_OF_TWO_HEIGHT)
        && tex_h > 0
        && !tex_h.is_power_of_two()
    {
        report.issues.push(AtlasInvariantIssue::new(
            AtlasInvariantKind::PowerOfTwoHeightViolation,
            format!("atlas height {tex_h} is not a power of two"),
        ));
    }

    // White pixel block checks.
    let wp = &layout.white_pixel_rect;
    if !wp.fits_within(tex_w, tex_h) || wp.is_empty() {
        report.issues.push(AtlasInvariantIssue::new(
            AtlasInvariantKind::WhitePixelOutOfBounds,
            format!("white pixel rect ({}, {}, {}x{}) out of {}x{}", wp.x, wp.y, wp.w, wp.h, tex_w, tex_h),
        ));
    } else {
        let (cx, cy, cw, ch) = wp.content_rect();
        let sample_x = (cx as u32).saturating_add(cw / 2).min(tex_w.saturating_sub(1));
        let sample_y = (cy as u32).saturating_add(ch / 2).min(tex_h.saturating_sub(1));
        let base = ((sample_y as usize) * (tex_w as usize) + (sample_x as usize)) * bpp;
        if base + bpp <= pixels.len() {
            let opaque = (0..bpp).all(|c| pixels[base + c] == 255);
            if !opaque {
                report.issues.push(AtlasInvariantIssue::new(
                    AtlasInvariantKind::WhitePixelNotOpaque,
                    format!("white pixel sample at ({sample_x}, {sample_y}) is not fully opaque 255"),
                ));
            }
        }
        let expected_uv = white_pixel_center_uv(wp, tex_w, tex_h);
        let eps = 1.0 / (tex_w.max(tex_h).max(1) as f32) + 1e-4;
        if (atlas.tex_uv_white_pixel.x - expected_uv.x).abs() > eps
            || (atlas.tex_uv_white_pixel.y - expected_uv.y).abs() > eps
        {
            report.issues.push(AtlasInvariantIssue::new(
                AtlasInvariantKind::WhitePixelUvMismatch,
                format!(
                    "tex_uv_white_pixel ({:.5}, {:.5}) != expected ({:.5}, {:.5})",
                    atlas.tex_uv_white_pixel.x,
                    atlas.tex_uv_white_pixel.y,
                    expected_uv.x,
                    expected_uv.y
                ),
            ));
        }
    }

    // Rect packing, bounds, and overlap checks.
    let all = layout.all_rects();
    report.checked_rects = all.len();
    for r in &all {
        if r.is_empty() {
            continue;
        }
        if !r.was_packed {
            report.issues.push(AtlasInvariantIssue::new(
                AtlasInvariantKind::RectUnpacked,
                format!("rect id={} ({:?}) was not packed", r.id, r.kind),
            ));
            continue;
        }
        if !r.fits_within(tex_w, tex_h) {
            report.issues.push(AtlasInvariantIssue::new(
                AtlasInvariantKind::RectOutOfBounds,
                format!(
                    "rect id={} ({}, {}, {}x{}) exceeds {}x{}",
                    r.id, r.x, r.y, r.w, r.h, tex_w, tex_h
                ),
            ));
        }
    }

    // Sweep-sorted O(n log n) overlap detection by X coordinate.
    let mut active: Vec<&AtlasRect> = all
        .into_iter()
        .filter(|r| r.was_packed && !r.is_empty())
        .collect();
    active.sort_unstable_by_key(|r| (r.x, r.y));
    for i in 0..active.len() {
        let a = active[i];
        let ax1 = a.x1();
        for b in &active[(i + 1)..] {
            if b.x >= ax1 {
                break;
            }
            if a.overlaps(b) {
                report.overlap_pairs += 1;
                report.issues.push(AtlasInvariantIssue::new(
                    AtlasInvariantKind::RectOverlap,
                    format!(
                        "rect id={} ({}, {}, {}x{}) overlaps id={} ({}, {}, {}x{})",
                        a.id, a.x, a.y, a.w, a.h, b.id, b.x, b.y, b.w, b.h
                    ),
                ));
            }
        }
    }

    // Cursor bounds check.
    report.checked_cursors = layout.cursor_rects.len();
    for cr in &layout.cursor_rects {
        if !cr.fits_within(tex_w, tex_h) {
            report.issues.push(AtlasInvariantIssue::new(
                AtlasInvariantKind::CursorOutOfBounds,
                format!("cursor rect id={} out of bounds", cr.id),
            ));
        }
    }

    // FontGlyph UV & metric checks.
    report.checked_glyphs = atlas.glyphs.len();
    for (&ch, g) in &atlas.glyphs {
        let finite = g.advance_x.is_finite()
            && g.x0.is_finite()
            && g.y0.is_finite()
            && g.x1.is_finite()
            && g.y1.is_finite()
            && g.u0.is_finite()
            && g.v0.is_finite()
            && g.u1.is_finite()
            && g.v1.is_finite();
        if !finite {
            report.issues.push(AtlasInvariantIssue::new(
                AtlasInvariantKind::GlyphNanOrInf,
                format!("glyph U+{:04X} has non-finite metric or UV", ch as u32),
            ));
            continue;
        }
        if g.x1 < g.x0 || g.y1 < g.y0 || g.advance_x < 0.0 {
            report.issues.push(AtlasInvariantIssue::new(
                AtlasInvariantKind::GlyphNegativeSize,
                format!("glyph U+{:04X} has negative dimension or advance", ch as u32),
            ));
        }
        let uv_ok = g.u0 >= 0.0
            && g.v0 >= 0.0
            && g.u1 <= 1.0 + 1e-5
            && g.v1 <= 1.0 + 1e-5
            && g.u0 <= g.u1
            && g.v0 <= g.v1;
        if !uv_ok {
            report.issues.push(AtlasInvariantIssue::new(
                AtlasInvariantKind::GlyphUvOutOfBounds,
                format!(
                    "glyph U+{:04X} UVs [{:.4}, {:.4}, {:.4}, {:.4}] invalid",
                    ch as u32, g.u0, g.v0, g.u1, g.v1
                ),
            ));
        }
    }

    report
}

/// Convenience wrapper auditing an [`AtlasBuildOutput`] against `atlas`.
pub fn verify_build_output_invariants(
    atlas: &FontAtlas,
    output: &AtlasBuildOutput,
    config: &AtlasBuildConfig,
) -> AtlasInvariantReport {
    verify_atlas_invariants(
        atlas,
        &output.layout,
        output.active_pixels(),
        output.pixel_format,
        config,
    )
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ascii_polish_glyphs() -> Vec<GlyphBakeInput> {
        let chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ?!.,:-+/ąćęłńóśźżĄĆĘŁŃÓŚŹŻ";
        let mut out = Vec::new();
        for (i, ch) in chars.chars().enumerate() {
            if ch == ' ' {
                out.push(GlyphBakeInput::empty_whitespace(ch, 5.0));
                continue;
            }
            let w = 5 + (i as u32 % 6);
            let h = 8 + (i as u32 % 7);
            let mut bmp = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let v = (((x * 37 + y * 53 + i as u32 * 13) % 200) + 55) as u8;
                    bmp.push(v);
                }
            }
            out.push(GlyphBakeInput::new(
                ch,
                w,
                h,
                bmp,
                0.0,
                -(h as f32),
                w as f32,
                0.0,
                w as f32 + 1.0,
            ));
        }
        out
    }

    fn read_pixel(pixels: &[u8], tex_w: u32, bpp: usize, x: u32, y: u32) -> &[u8] {
        let i = ((y as usize) * (tex_w as usize) + (x as usize)) * bpp;
        &pixels[i..i + bpp]
    }

    #[test]
    fn config_validation_catches_invalid_parameters() {
        assert!(AtlasBuildConfig::default().validate().is_ok());
        assert!(
            AtlasBuildConfig::default()
                .with_max_size(0, 512)
                .validate()
                .is_err()
        );
        assert!(
            AtlasBuildConfig::default()
                .with_desired_width(1024)
                .with_max_size(512, 512)
                .validate()
                .is_err()
        );
        assert!(
            AtlasBuildConfig::default()
                .with_cursor_scale(0)
                .validate()
                .is_err()
        );
        assert!(
            AtlasBuildConfig::default()
                .with_font_metrics(0.0, 10.0, -2.0)
                .validate()
                .is_err()
        );
        assert!(
            AtlasBuildConfig::default()
                .with_rasterizer_multiply(f32::NAN)
                .validate()
                .is_err()
        );
        let mut bad_lines = AtlasBuildConfig::default();
        bad_lines.line_max_width = ATLAS_BAKED_LINES_WIDTH_MAX + 1;
        assert!(bad_lines.validate().is_err());
    }

    #[test]
    fn rect_geometry_content_and_overlap_helpers() {
        let a = AtlasRect::new_packed(1, AtlasRectKind::Glyph, 10, 20, 12, 14, 1);
        assert_eq!(a.content_rect(), (11, 21, 10, 12));
        assert_eq!(a.area(), 168);
        assert_eq!(a.content_area(), 120);
        assert!(a.fits_within(64, 64));
        assert!(!a.fits_within(20, 64));

        let touching = AtlasRect::new_packed(2, AtlasRectKind::Glyph, 22, 20, 8, 14, 1);
        assert!(!a.overlaps(&touching));

        let overlapping = AtlasRect::new_packed(3, AtlasRectKind::Glyph, 21, 25, 8, 8, 1);
        assert!(a.overlaps(&overlapping));

        let uv = a.content_uv(100, 100);
        assert!((uv[0] - 0.11).abs() < 1e-6);
        assert!((uv[1] - 0.21).abs() < 1e-6);
        assert!((uv[2] - 0.21).abs() < 1e-6);
        assert!((uv[3] - 0.33).abs() < 1e-6);
    }

    #[test]
    fn layout_empty_inputs_still_packs_defaults() {
        let cfg = AtlasBuildConfig::default();
        let layout = build_atlas_layout(&[], &[], &cfg).expect("empty layout succeeds");
        assert!(layout.white_pixel_rect.was_packed);
        assert_eq!(layout.cursor_rects.len(), ATLAS_VISIBLE_CURSOR_COUNT);
        assert_eq!(layout.baked_line_rects.len(), ATLAS_BAKED_LINES_WIDTH_MAX as usize);
        assert!(layout.tex_height.is_power_of_two());
        assert_eq!(layout.stats.failed_rects, 0);
        assert_eq!(layout.stats.glyph_count, 0);
    }

    #[test]
    fn layout_no_power_of_two_height_and_no_extras() {
        let cfg = AtlasBuildConfig::default()
            .with_desired_width(64)
            .with_padding(1)
            .with_flags(
                AtlasBuildFlags::NO_POWER_OF_TWO_HEIGHT
                    | AtlasBuildFlags::NO_MOUSE_CURSORS
                    | AtlasBuildFlags::NO_BAKED_LINES
                    | AtlasBuildFlags::ALLOW_HEIGHT_GROW
                    | AtlasBuildFlags::STRICT_MAX_SIZE,
            );
        let glyphs = vec![
            GlyphBakeInput::solid_alpha('A', 8, 10, 255, -10.0, 9.0),
            GlyphBakeInput::solid_alpha('B', 8, 10, 255, -10.0, 9.0),
            GlyphBakeInput::solid_alpha('C', 8, 10, 255, -10.0, 9.0),
        ];
        let layout = build_atlas_layout(&glyphs, &[], &cfg).expect("tight layout succeeds");
        assert!(layout.cursor_rects.is_empty());
        assert!(layout.baked_line_rects.is_empty());
        assert_eq!(layout.tex_width, 64);
        assert_eq!(layout.tex_height, layout.stats.max_used_y);
        assert!(layout.tex_height <= 12);
    }

    #[test]
    fn layout_auto_grows_and_errors_on_strict_overflow() {
        let glyphs: Vec<_> = (0..20)
            .map(|i| GlyphBakeInput::solid_alpha(char::from(b'A' + i as u8), 14, 14, 200, -14.0, 15.0))
            .collect();

        // Grow automatically when starting narrow.
        let grow_cfg = AtlasBuildConfig::default()
            .with_desired_width(32)
            .with_max_size(256, 256)
            .with_flags(
                AtlasBuildFlags::SORT_BY_HEIGHT
                    | AtlasBuildFlags::ALLOW_HEIGHT_GROW
                    | AtlasBuildFlags::STRICT_MAX_SIZE
                    | AtlasBuildFlags::NO_MOUSE_CURSORS
                    | AtlasBuildFlags::NO_BAKED_LINES,
            );
        let layout = build_atlas_layout(&glyphs, &[], &grow_cfg).expect("grows to fit");
        assert_eq!(layout.stats.failed_rects, 0);
        assert!(layout.stats.height_grows > 0 || layout.stats.width_grows > 0);

        // Fail strictly when max size is too tiny.
        let tiny_cfg = AtlasBuildConfig::default()
            .with_desired_width(32)
            .with_max_size(32, 32)
            .with_flags(
                AtlasBuildFlags::ALLOW_HEIGHT_GROW
                    | AtlasBuildFlags::STRICT_MAX_SIZE
                    | AtlasBuildFlags::NO_MOUSE_CURSORS
                    | AtlasBuildFlags::NO_BAKED_LINES,
            );
        let err = build_atlas_layout(&glyphs, &[], &tiny_cfg).expect_err("must overflow");
        assert!(matches!(err, AtlasBuildError::AtlasOverflow { .. }));
    }

    #[test]
    fn extrude_glyph_borders_replicates_edges_and_corners_without_bleed() {
        let tex_w = 10_u32;
        let tex_h = 10_u32;
        let bpp = 4_usize;
        let mut pixels = vec![0_u8; (tex_w * tex_h) as usize * bpp];
        let rect = AtlasRect::new_packed(7, AtlasRectKind::Glyph, 2, 2, 6, 6, 2);
        // Content is (4,4) size 2x2: distinct color at every corner.
        let corners = [
            (4, 4, [10, 20, 30, 255]),
            (5, 4, [40, 50, 60, 255]),
            (4, 5, [70, 80, 90, 255]),
            (5, 5, [100, 110, 120, 255]),
        ];
        for (x, y, c) in corners {
            let i = ((y * tex_w + x) as usize) * bpp;
            pixels[i..i + 4].copy_from_slice(&c);
        }

        let written = extrude_glyph_borders(&mut pixels, tex_w, tex_h, bpp, &rect, 2);
        assert!(written > 0);
        // Edges at step=1 and step=2.
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 3, 4), &[10, 20, 30, 255]);
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 2, 4), &[10, 20, 30, 255]);
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 6, 5), &[100, 110, 120, 255]);
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 7, 5), &[100, 110, 120, 255]);
        // Outer corners (2,2), (7,2), (2,7), (7,7).
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 2, 2), &[10, 20, 30, 255]);
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 7, 2), &[40, 50, 60, 255]);
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 2, 7), &[70, 80, 90, 255]);
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 7, 7), &[100, 110, 120, 255]);
        // Untouched exterior texel at (0,0).
        assert_eq!(read_pixel(&pixels, tex_w, bpp, 0, 0), &[0, 0, 0, 0]);
    }

    #[test]
    fn extrude_glyph_borders_clips_at_texture_origin() {
        let tex_w = 5_u32;
        let tex_h = 5_u32;
        let mut pixels = vec![0_u8; (tex_w * tex_h) as usize];
        let rect = AtlasRect::new_packed(1, AtlasRectKind::Glyph, 0, 0, 4, 4, 1);
        pixels[tex_w as usize + 1] = 177;
        pixels[tex_w as usize + 2] = 188;
        pixels[2 * tex_w as usize + 1] = 199;
        pixels[2 * tex_w as usize + 2] = 211;
        let written = extrude_glyph_borders(&mut pixels, tex_w, tex_h, 1, &rect, 2);
        assert!(written > 0);
        assert_eq!(pixels[0], 177);
        assert_eq!(pixels[3], 188);
    }

    #[test]
    fn stamp_white_pixel_block_alpha8_and_rgba32() {
        let rect = AtlasRect::new_packed(ATLAS_WHITE_PIXEL_ID, AtlasRectKind::WhitePixel, 4, 6, 4, 4, 1);
        let mut a8 = vec![0_u8; 16 * 16];
        let uv_a8 = stamp_white_pixel_block(&mut a8, 16, 16, 1, &rect);
        assert_eq!(uv_a8, Vec2::new(6.0 / 16.0, 8.0 / 16.0));
        assert_eq!(a8[7 * 16 + 5], 255);
        assert_eq!(a8[8 * 16 + 6], 255);
        assert_eq!(a8[6 * 16 + 4], 0); // padding left untouched

        let mut rgba = vec![0_u8; 16 * 16 * 4];
        let uv_rgba = stamp_white_pixel_block(&mut rgba, 16, 16, 4, &rect);
        assert_eq!(uv_rgba, uv_a8);
        assert_eq!(read_pixel(&rgba, 16, 4, 5, 7), &[255, 255, 255, 255]);
        assert_eq!(read_pixel(&rgba, 16, 4, 6, 8), &[255, 255, 255, 255]);
    }

    #[test]
    fn stamp_mouse_cursor_rects_stamps_all_visible_cursors() {
        let cfg = AtlasBuildConfig::default().with_cursor_scale(2);
        let layout = build_atlas_layout(&[], &[], &cfg).expect("layout ok");
        let mut rgba = vec![0_u8; (layout.tex_width * layout.tex_height * 4) as usize];
        let entries = stamp_mouse_cursor_rects(
            &mut rgba,
            layout.tex_width,
            layout.tex_height,
            4,
            &layout.cursor_rects,
            2,
        );
        assert_eq!(entries.len(), ATLAS_VISIBLE_CURSOR_COUNT);
        for &cursor in &VISIBLE_MOUSE_CURSORS {
            let entry = entries
                .iter()
                .find(|e| e.cursor == cursor)
                .expect("cursor entry present");
            assert!(entry.uv_fill_min.x < entry.uv_fill_max.x);
            assert!(entry.uv_border_min.x < entry.uv_border_max.x);
            assert!((entry.uv_fill_max.x - entry.uv_border_min.x).abs() < 1e-6);
            assert!(entry.size.x > 0.0 && entry.size.y > 0.0);
        }
        // Verify at least some opaque white fill and black border texels exist.
        let arrow = entries.iter().find(|e| e.cursor == MouseCursor::Arrow).unwrap();
        let (cx, cy, cw, ch) = arrow.rect.content_rect();
        let mut found_fill = false;
        let mut found_border = false;
        for y in cy as u32..(cy as u32 + ch) {
            for x in cx as u32..(cx as u32 + cw) {
                let p = read_pixel(&rgba, layout.tex_width, 4, x, y);
                if p == [255, 255, 255, 255] {
                    found_fill = true;
                } else if p == [0, 0, 0, 255] {
                    found_border = true;
                }
            }
        }
        assert!(found_fill && found_border);
    }

    #[test]
    fn stamp_baked_lines_has_zero_edges_and_opaque_core() {
        let mut a8 = vec![0_u8; 32 * 4];
        let rect = AtlasRect::new_packed(ATLAS_BAKED_LINES_ID + 3, AtlasRectKind::AntiAliasedLines, 1, 1, 7, 3, 1);
        let entries = stamp_baked_lines(&mut a8, 32, 4, 1, &[rect]);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].width, 3);
        let row = &a8[2 * 32 + 2..2 * 32 + 7];
        assert_eq!(row, &[0, 255, 255, 255, 0]);
    }

    #[test]
    fn convert_alpha8_rgba32_round_trip() {
        let alpha8 = vec![0, 17, 128, 254, 255];
        let rgba = convert_alpha8_to_rgba32(&alpha8);
        assert_eq!(rgba.len(), alpha8.len() * 4);
        for (i, &a) in alpha8.iter().enumerate() {
            assert_eq!(&rgba[i * 4..i * 4 + 4], &[255, 255, 255, a]);
        }

        let mut dst = vec![0_u8; alpha8.len() * 4];
        convert_alpha8_to_rgba32_into(&alpha8, &mut dst).expect("exact slice ok");
        assert_eq!(dst, rgba);

        let back = convert_rgba32_to_alpha8(&rgba).expect("valid RGBA length");
        assert_eq!(back, alpha8);

        assert!(convert_alpha8_to_rgba32_into(&alpha8, &mut dst[..4]).is_err());
        assert!(convert_rgba32_to_alpha8(&[1, 2, 3]).is_err());
    }

    #[test]
    fn multiply_lookup_table_pins_endpoints_and_scales_midtones() {
        let identity = build_multiply_lookup_table(1.0);
        for i in 0..256 {
            assert_eq!(identity[i], i as u8);
        }
        let bright = build_multiply_lookup_table(1.5);
        assert_eq!(bright[0], 0);
        assert_eq!(bright[255], 255);
        assert_eq!(bright[100], 150);
        assert_eq!(bright[200], 255);

        let dark = build_multiply_lookup_table(0.5);
        assert_eq!(dark[0], 0);
        assert_eq!(dark[255], 255);
        assert_eq!(dark[100], 50);

        let mut a8 = vec![100_u8; 4 * 4];
        let rect = AtlasRect::new_packed(1, AtlasRectKind::Glyph, 0, 0, 4, 4, 1);
        apply_multiply_lut_rect_alpha8(&mut a8, 4, 4, 1, &rect, &bright);
        // Inner 2x2 boosted to 150; border untouched at 100.
        assert_eq!(a8[1 * 4 + 1], 150);
        assert_eq!(a8[2 * 4 + 2], 150);
        assert_eq!(a8[0], 100);
    }

    #[test]
    fn populate_font_atlas_rgba32_and_alpha8_pass_all_invariants() {
        let glyphs = sample_ascii_polish_glyphs();
        let icon_rgba: Vec<u8> = (0..16 * 4).flat_map(|i| [255, (i * 4) as u8, 0, 255]).collect();
        let custom = vec![
            AtlasCustomGlyph::new_rgba32(42, 8, 8, icon_rgba)
                .with_glyph('\u{E000}', 9.0, [0.0, -8.0]),
        ];

        for fmt in [AtlasPixelFormat::Rgba32, AtlasPixelFormat::Alpha8] {
            let cfg = AtlasBuildConfig::default()
                .with_pixel_format(fmt)
                .with_tex_id(99)
                .with_font_metrics(15.0, 12.0, -3.0)
                .with_rasterizer_multiply(1.15);
            let mut atlas = FontAtlas::new();
            let output = populate_font_atlas(&mut atlas, &glyphs, &custom, &cfg)
                .expect("full pipeline build succeeds");

            assert_eq!(atlas.tex_id, 99);
            assert_eq!(atlas.tex_id_white_pixel, 99);
            assert_eq!(atlas.font_size, 15.0);
            assert_eq!(atlas.glyphs.len(), glyphs.len() + 1);
            assert!(atlas.glyph('ł').is_some());
            assert!(atlas.glyph('Ż').is_some());
            assert!(atlas.glyph('\u{E000}').is_some());
            assert!(atlas.calc_text_size("Zażółć gęślą jaźń").x > 0.0);
            assert!(output.stats.extruded_glyphs > 0);
            assert!(output.stats.alpha_lut_applied);

            let report = verify_build_output_invariants(&atlas, &output, &cfg);
            assert!(report.is_ok(), "{}", report.format_summary());
        }
    }

    #[test]
    fn verify_atlas_invariants_detects_corrupted_states() {
        let glyphs = sample_ascii_polish_glyphs();
        let cfg = AtlasBuildConfig::default();
        let mut atlas = FontAtlas::new();
        let mut output = populate_font_atlas(&mut atlas, &glyphs, &[], &cfg).expect("build ok");

        // 1. Buffer length mismatch.
        let bad_buf = verify_atlas_invariants(
            &atlas,
            &output.layout,
            &output.active_pixels()[..10],
            output.pixel_format,
            &cfg,
        );
        assert!(bad_buf.has_kind(AtlasInvariantKind::BufferLengthMismatch));

        // 2. White pixel UV mismatch.
        let mut bad_atlas = atlas.clone();
        bad_atlas.tex_uv_white_pixel = Vec2::new(0.99, 0.99);
        let uv_rep = verify_build_output_invariants(&bad_atlas, &output, &cfg);
        assert!(uv_rep.has_kind(AtlasInvariantKind::WhitePixelUvMismatch));

        // 3. Corrupted glyph NaN & UV OOB.
        let mut nan_atlas = atlas.clone();
        if let Some(g) = nan_atlas.glyphs.get_mut(&'A') {
            g.advance_x = f32::NAN;
        }
        if let Some(g) = nan_atlas.glyphs.get_mut(&'B') {
            g.u1 = 1.5;
        }
        let nan_rep = verify_build_output_invariants(&nan_atlas, &output, &cfg);
        assert!(nan_rep.has_kind(AtlasInvariantKind::GlyphNanOrInf));
        assert!(nan_rep.has_kind(AtlasInvariantKind::GlyphUvOutOfBounds));

        // 4. Overlapping rectangles & unpacked rect & non-POT height.
        output.layout.glyph_rects[1].x = output.layout.glyph_rects[0].x;
        output.layout.glyph_rects[1].y = output.layout.glyph_rects[0].y;
        output.layout.glyph_rects[2].was_packed = false;
        output.layout.tex_height = 100;
        let overlap_rep = verify_atlas_invariants(
            &atlas,
            &output.layout,
            output.active_pixels(),
            output.pixel_format,
            &cfg,
        );
        assert!(overlap_rep.has_kind(AtlasInvariantKind::RectOverlap));
        assert!(overlap_rep.has_kind(AtlasInvariantKind::RectUnpacked));
        assert!(overlap_rep.has_kind(AtlasInvariantKind::PowerOfTwoHeightViolation));
        assert!(overlap_rep.has_kind(AtlasInvariantKind::AtlasDimensionMismatch));
    }

    #[test]
    fn pipeline_is_byte_deterministic() {
        let glyphs = sample_ascii_polish_glyphs();
        let cfg = AtlasBuildConfig::default().with_pixel_format(AtlasPixelFormat::Rgba32);
        let mut a1 = FontAtlas::new();
        let mut a2 = FontAtlas::new();
        let o1 = populate_font_atlas(&mut a1, &glyphs, &[], &cfg).expect("run 1");
        let o2 = populate_font_atlas(&mut a2, &glyphs, &[], &cfg).expect("run 2");
        assert_eq!(o1.layout, o2.layout);
        assert_eq!(o1.pixels_rgba32, o2.pixels_rgba32);
        assert_eq!(a1.tex_uv_white_pixel, a2.tex_uv_white_pixel);
        assert_eq!(a1.glyphs.len(), a2.glyphs.len());
    }
}
