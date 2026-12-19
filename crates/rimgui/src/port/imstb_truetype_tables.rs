// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Safe-Rust 1:1 port of the binary TrueType / OpenType / TTC table parser
//! from `imstb_truetype.h` (stb_truetype.h).
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`. All binary decoding performs explicit bounds-checked
//! big-endian reads over `&[u8]` slices with checked arithmetic so malformed
//! or truncated font data returns structured [`TtfError`] values or `None`
//! instead of panicking.
//!
//! Includes:
//! - Big-endian readers: [`ByteReader`] and `tt_*` slice helpers mirroring
//!   `ttBYTE`, `ttCHAR`, `ttUSHORT`, `ttSHORT`, `ttULONG`, `ttLONG`, `ttFIXED`
//! - [`TableTag`] and standard OpenType/TrueType tag constants
//! - [`FontDirectory`], [`TableRecord`], [`FontFormat`], TTC collection
//!   helpers, checksum calculation, and [`find_table`]
//! - [`HeadTable`], [`HheaTable`], [`MaxpTable`], [`FontBox`], [`FontVMetrics`]
//! - [`HmtxMetrics`], [`HmtxTable`], [`GlyphMetrics`], and [`get_glyph_metrics`]
//! - `cmap` parsing: [`CmapHeader`], [`CmapEncodingRecord`], [`CmapFormat0`],
//!   [`CmapFormat4`], [`CmapFormat6`], [`CmapFormat12`], [`CmapFormat13`], and
//!   zero-alloc [`get_glyph_index`]
//! - [`LocaTable`], [`LocaFormat`], [`GlyfHeader`], and
//!   [`CompoundGlyphComponent`] header decoding
//! - [`KernPair`], [`KernSubtableHeader`], [`KernFormat0`], [`KernTable`], and
//!   zero-alloc [`get_kern_advance`]
//! - [`FontInfo`] facade mirroring `stbtt_fontinfo`

use std::error::Error;
use std::fmt;
use std::ops::Range;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Magic value stored in `head.magicNumber` for all valid TrueType/OpenType fonts.
pub const HEAD_MAGIC_NUMBER: u32 = 0x5F0F_3CF5;

/// Constant used to compute `head.checkSumAdjustment`.
pub const HEAD_CHECKSUM_MAGIC: u32 = 0xB1B0_AFBA;

/// Byte length of the SFNT offset table header (`sfntVersion` through `rangeShift`).
pub const SFNT_HEADER_SIZE: usize = 12;

/// Byte length of a single SFNT table directory record.
pub const TABLE_RECORD_SIZE: usize = 16;

/// Byte length of the TrueType `head` table.
pub const HEAD_TABLE_SIZE: usize = 54;

/// Byte length of the TrueType `hhea` table.
pub const HHEA_TABLE_SIZE: usize = 36;

/// Byte length of the OpenType `maxp` v0.5 table (CFF fonts).
pub const MAXP_V05_SIZE: usize = 6;

/// Byte length of the TrueType `maxp` v1.0 table.
pub const MAXP_V10_SIZE: usize = 32;

/// Byte length of a simple or compound `glyf` header.
pub const GLYF_HEADER_SIZE: usize = 10;

/// Byte length of a `kern` table header (`version` + `nTables`).
pub const KERN_HEADER_SIZE: usize = 4;

/// Byte length of a `kern` subtable header (`version` + `length` + `coverage`).
pub const KERN_SUBTABLE_HEADER_SIZE: usize = 6;

/// Byte length of a single `kern` format 0 kerning pair record.
pub const KERN_PAIR_SIZE: usize = 6;

/// Platform ID constants matching `STBTT_PLATFORM_ID_*`.
pub mod platform_id {
    /// Unicode platform (`STBTT_PLATFORM_ID_UNICODE`).
    pub const UNICODE: u16 = 0;
    /// Apple Macintosh platform (`STBTT_PLATFORM_ID_MAC`).
    pub const MAC: u16 = 1;
    /// ISO platform (deprecated, `STBTT_PLATFORM_ID_ISO`).
    pub const ISO: u16 = 2;
    /// Microsoft platform (`STBTT_PLATFORM_ID_MICROSOFT`).
    pub const MICROSOFT: u16 = 3;
}

/// Unicode platform encoding IDs matching `STBTT_UNICODE_EID_*`.
pub mod unicode_eid {
    /// Unicode 1.0 semantics.
    pub const UNICODE_1_0: u16 = 0;
    /// Unicode 1.1 semantics.
    pub const UNICODE_1_1: u16 = 1;
    /// ISO/IEC 10646 semantics.
    pub const ISO_10646: u16 = 2;
    /// Unicode 2.0+ BMP only (`cmap` format 4).
    pub const UNICODE_2_0_BMP: u16 = 3;
    /// Unicode 2.0+ full repertoire (`cmap` format 12).
    pub const UNICODE_2_0_FULL: u16 = 4;
}

/// Microsoft platform encoding IDs matching `STBTT_MS_EID_*`.
pub mod ms_eid {
    /// Symbol encoding (`STBTT_MS_EID_SYMBOL`).
    pub const SYMBOL: u16 = 0;
    /// Unicode BMP UCS-2 (`STBTT_MS_EID_UNICODE_BMP`).
    pub const UNICODE_BMP: u16 = 1;
    /// Shift-JIS (`STBTT_MS_EID_SHIFTJIS`).
    pub const SHIFT_JIS: u16 = 2;
    /// Unicode full repertoire UTF-32 (`STBTT_MS_EID_UNICODE_FULL`).
    pub const UNICODE_FULL: u16 = 10;
}

/// Compound glyph component flag bits from the TrueType specification.
pub mod compound_flags {
    /// Arguments 1 and 2 are signed/unsigned 16-bit words; otherwise 8-bit bytes.
    pub const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
    /// Arguments are XY offsets; otherwise they are point indices.
    pub const ARGS_ARE_XY_VALUES: u16 = 0x0002;
    /// Round XY offsets to the grid when `ARGS_ARE_XY_VALUES` is set.
    pub const ROUND_XY_TO_GRID: u16 = 0x0004;
    /// A single F2Dot14 uniform scale follows the arguments.
    pub const WE_HAVE_A_SCALE: u16 = 0x0008;
    /// At least one more component record follows this one.
    pub const MORE_COMPONENTS: u16 = 0x0020;
    /// Separate X and Y F2Dot14 scales follow the arguments.
    pub const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
    /// A 2x2 F2Dot14 transform matrix follows the arguments.
    pub const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
    /// Hinting instructions follow the last component.
    pub const WE_HAVE_INSTRUCTIONS: u16 = 0x0100;
    /// Use this component's horizontal metrics for the whole glyph.
    pub const USE_MY_METRICS: u16 = 0x0200;
    /// Component outlines may overlap.
    pub const OVERLAP_COMPOUND: u16 = 0x0400;
    /// Component offset is scaled by the transformation matrix (Apple).
    pub const SCALED_COMPONENT_OFFSET: u16 = 0x0800;
    /// Component offset is not scaled by the transformation matrix (MS).
    pub const UNSCALED_COMPONENT_OFFSET: u16 = 0x1000;
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors produced when parsing TrueType / OpenType / TTC binary tables.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TtfError {
    /// Input buffer ended before the requested field or table completed.
    UnexpectedEof {
        /// Byte offset at which the failed read started.
        offset: usize,
        /// Number of bytes required.
        needed: usize,
        /// Total length of the input slice.
        available: usize,
    },
    /// Offset arithmetic overflowed `usize`.
    OffsetOverflow,
    /// Buffer does not start with a recognized SFNT or TTC signature.
    InvalidSignature(u32),
    /// Requested font index is outside the TTC collection.
    FontIndexOutOfRange {
        /// Requested index.
        index: usize,
        /// Number of fonts present in the file.
        count: usize,
    },
    /// A required SFNT table was missing from the font directory.
    MissingTable(TableTag),
    /// A table record extends past the end of the font buffer.
    TableOutOfBounds {
        /// Tag of the invalid table.
        tag: TableTag,
        /// Table start offset.
        offset: u32,
        /// Table byte length.
        length: u32,
    },
    /// Table header `magicNumber` did not equal [`HEAD_MAGIC_NUMBER`].
    InvalidHeadMagic(u32),
    /// `head.unitsPerEm` was zero.
    InvalidUnitsPerEm(u16),
    /// `head.indexToLocFormat` was neither `0` (short) nor `1` (long).
    InvalidLocaFormat(i16),
    /// `loca` table offsets were not monotonically non-decreasing.
    InvalidLocaOffset {
        /// Glyph index where the inversion occurred.
        glyph_index: u16,
        /// Offset of `glyph_index`.
        start: u32,
        /// Offset of `glyph_index + 1`.
        end: u32,
    },
    /// `hhea.numberOfHMetrics` was invalid (zero or greater than `numGlyphs`).
    InvalidHMetricsCount {
        /// Value of `hhea.numberOfHMetrics`.
        hmetrics: u16,
        /// Value of `maxp.numGlyphs`.
        num_glyphs: u16,
    },
    /// `maxp` table version was not v0.5 (`0x0000_5000`) or v1.0 (`0x0001_0000`).
    UnsupportedMaxpVersion(u32),
    /// `cmap` subtable format was not supported by the requested parser.
    UnsupportedCmapFormat(u16),
    /// No usable Unicode or Symbol `cmap` encoding subtable was found.
    NoSupportedCmap,
    /// `cmap` subtable fields were structurally inconsistent.
    InvalidCmapData,
    /// `kern` table version or subtable length was invalid.
    InvalidKernData,
    /// `glyf` compound component flags specified conflicting scale bits.
    InvalidCompoundFlags(u16),
    /// Glyph index exceeded `maxp.numGlyphs`.
    GlyphIndexOutOfRange {
        /// Requested glyph index.
        glyph_index: u16,
        /// Total glyphs in the font.
        num_glyphs: u16,
    },
}

impl fmt::Display for TtfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnexpectedEof {
                offset,
                needed,
                available,
            } => write!(
                f,
                "unexpected EOF at offset {offset} (needed {needed} bytes, buffer len {available})"
            ),
            Self::OffsetOverflow => f.write_str("binary offset arithmetic overflow"),
            Self::InvalidSignature(sig) => write!(f, "invalid SFNT/TTC signature 0x{sig:08X}"),
            Self::FontIndexOutOfRange { index, count } => {
                write!(f, "font index {index} out of range (count {count})")
            }
            Self::MissingTable(tag) => write!(f, "missing required table '{tag}'"),
            Self::TableOutOfBounds {
                tag,
                offset,
                length,
            } => write!(
                f,
                "table '{tag}' out of bounds (offset {offset}, length {length})"
            ),
            Self::InvalidHeadMagic(magic) => {
                write!(
                    f,
                    "invalid head magic 0x{magic:08X} (expected 0x{:08X})",
                    HEAD_MAGIC_NUMBER
                )
            }
            Self::InvalidUnitsPerEm(upem) => write!(f, "invalid head unitsPerEm {upem}"),
            Self::InvalidLocaFormat(fmt_id) => write!(f, "invalid indexToLocFormat {fmt_id}"),
            Self::InvalidLocaOffset {
                glyph_index,
                start,
                end,
            } => write!(
                f,
                "inverted loca offsets for glyph {glyph_index}: start {start} > end {end}"
            ),
            Self::InvalidHMetricsCount {
                hmetrics,
                num_glyphs,
            } => write!(
                f,
                "invalid numberOfHMetrics {hmetrics} for numGlyphs {num_glyphs}"
            ),
            Self::UnsupportedMaxpVersion(ver) => {
                write!(f, "unsupported maxp version 0x{ver:08X}")
            }
            Self::UnsupportedCmapFormat(fmt_id) => {
                write!(f, "unsupported cmap subtable format {fmt_id}")
            }
            Self::NoSupportedCmap => f.write_str("no supported cmap encoding subtable found"),
            Self::InvalidCmapData => f.write_str("malformed cmap subtable data"),
            Self::InvalidKernData => f.write_str("malformed kern table data"),
            Self::InvalidCompoundFlags(flags) => {
                write!(f, "invalid compound glyph flags 0x{flags:04X}")
            }
            Self::GlyphIndexOutOfRange {
                glyph_index,
                num_glyphs,
            } => write!(
                f,
                "glyph index {glyph_index} out of range (numGlyphs {num_glyphs})"
            ),
        }
    }
}

impl Error for TtfError {}

// ---------------------------------------------------------------------------
// TableTag
// ---------------------------------------------------------------------------

/// Four-byte OpenType/TrueType table or SFNT signature tag.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TableTag(pub [u8; 4]);

impl TableTag {
    /// Font header table (`head`).
    pub const HEAD: Self = Self(*b"head");
    /// Horizontal header table (`hhea`).
    pub const HHEA: Self = Self(*b"hhea");
    /// Maximum profile table (`maxp`).
    pub const MAXP: Self = Self(*b"maxp");
    /// Horizontal metrics table (`hmtx`).
    pub const HMTX: Self = Self(*b"hmtx");
    /// Character to glyph index mapping table (`cmap`).
    pub const CMAP: Self = Self(*b"cmap");
    /// Index to location table (`loca`).
    pub const LOCA: Self = Self(*b"loca");
    /// Glyph outline data table (`glyf`).
    pub const GLYF: Self = Self(*b"glyf");
    /// Legacy kerning table (`kern`).
    pub const KERN: Self = Self(*b"kern");
    /// Glyph positioning table (`GPOS`).
    pub const GPOS: Self = Self(*b"GPOS");
    /// Naming table (`name`).
    pub const NAME: Self = Self(*b"name");
    /// PostScript table (`post`).
    pub const POST: Self = Self(*b"post");
    /// OS/2 and Windows metrics table (`OS/2`).
    pub const OS2: Self = Self(*b"OS/2");
    /// Compact Font Format table (`CFF `).
    pub const CFF: Self = Self(*b"CFF ");
    /// Compact Font Format 2 table (`CFF2`).
    pub const CFF2: Self = Self(*b"CFF2");
    /// Vertical header table (`vhea`).
    pub const VHEA: Self = Self(*b"vhea");
    /// Vertical metrics table (`vmtx`).
    pub const VMTX: Self = Self(*b"vmtx");
    /// TrueType Collection header tag (`ttcf`).
    pub const TTCF: Self = Self(*b"ttcf");
    /// SFNT version for TrueType 1.0 (`0x00010000`).
    pub const SFNT_TRUETYPE: Self = Self([0x00, 0x01, 0x00, 0x00]);
    /// SFNT version for legacy TrueType (`'1', 0, 0, 0`).
    pub const SFNT_TRUETYPE_1: Self = Self([b'1', 0x00, 0x00, 0x00]);
    /// SFNT version for Apple TrueType (`true`).
    pub const SFNT_APPLE_TRUE: Self = Self(*b"true");
    /// SFNT version for OpenType CFF (`OTTO`).
    pub const SFNT_OPENTYPE_CFF: Self = Self(*b"OTTO");
    /// SFNT version for Type 1 (`typ1`).
    pub const SFNT_TYP1: Self = Self(*b"typ1");

    /// Creates a tag from four raw bytes.
    #[inline]
    pub const fn new(bytes: [u8; 4]) -> Self {
        Self(bytes)
    }

    /// Creates a tag from a big-endian `u32`.
    #[inline]
    pub const fn from_u32(val: u32) -> Self {
        Self(val.to_be_bytes())
    }

    /// Returns the raw four-byte representation.
    #[inline]
    pub const fn as_bytes(self) -> [u8; 4] {
        self.0
    }

    /// Returns the big-endian `u32` representation.
    #[inline]
    pub const fn as_u32(self) -> u32 {
        u32::from_be_bytes(self.0)
    }

    /// Returns `true` if the bytes at `offset` in `data` equal this tag.
    ///
    /// Mirrors `stbtt_tag`.
    #[inline]
    pub fn matches_slice(self, data: &[u8], offset: usize) -> bool {
        let Some(end) = offset.checked_add(4) else {
            return false;
        };
        data.get(offset..end) == Some(&self.0[..])
    }

    /// Returns `true` if all four bytes are printable ASCII (`0x20..=0x7E`).
    #[inline]
    pub const fn is_printable_ascii(self) -> bool {
        self.0[0] >= 0x20
            && self.0[0] <= 0x7E
            && self.0[1] >= 0x20
            && self.0[1] <= 0x7E
            && self.0[2] >= 0x20
            && self.0[2] <= 0x7E
            && self.0[3] >= 0x20
            && self.0[3] <= 0x7E
    }
}

impl fmt::Debug for TableTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_printable_ascii() {
            write!(
                f,
                "TableTag(\"{}{}{}{}\")",
                self.0[0] as char, self.0[1] as char, self.0[2] as char, self.0[3] as char
            )
        } else {
            write!(f, "TableTag(0x{:08X})", self.as_u32())
        }
    }
}

impl fmt::Display for TableTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_printable_ascii() {
            write!(
                f,
                "{}{}{}{}",
                self.0[0] as char, self.0[1] as char, self.0[2] as char, self.0[3] as char
            )
        } else {
            write!(f, "0x{:08X}", self.as_u32())
        }
    }
}

/// Checks whether four bytes at `offset` match `[b0, b1, b2, b3]`.
///
/// Mirrors `stbtt_tag4`.
#[inline]
pub fn tag4_match(data: &[u8], offset: usize, b0: u8, b1: u8, b2: u8, b3: u8) -> bool {
    TableTag::new([b0, b1, b2, b3]).matches_slice(data, offset)
}

// ---------------------------------------------------------------------------
// Big-endian binary readers
// ---------------------------------------------------------------------------

/// Reads a single unsigned byte (`ttBYTE`).
#[inline]
pub fn tt_byte(data: &[u8], offset: usize) -> Option<u8> {
    data.get(offset).copied()
}

/// Reads a single signed byte (`ttCHAR`).
#[inline]
pub fn tt_char(data: &[u8], offset: usize) -> Option<i8> {
    data.get(offset).map(|&b| b as i8)
}

/// Reads a big-endian unsigned 16-bit integer (`ttUSHORT`).
#[inline]
pub fn tt_ushort(data: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let slice = data.get(offset..end)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

/// Reads a big-endian signed 16-bit integer (`ttSHORT`).
#[inline]
pub fn tt_short(data: &[u8], offset: usize) -> Option<i16> {
    let end = offset.checked_add(2)?;
    let slice = data.get(offset..end)?;
    Some(i16::from_be_bytes([slice[0], slice[1]]))
}

/// Reads a big-endian unsigned 24-bit integer zero-extended to `u32`.
#[inline]
pub fn tt_u24(data: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(3)?;
    let slice = data.get(offset..end)?;
    Some(u32::from_be_bytes([0, slice[0], slice[1], slice[2]]))
}

/// Reads a big-endian unsigned 32-bit integer (`ttULONG`).
#[inline]
pub fn tt_ulong(data: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = data.get(offset..end)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Reads a big-endian signed 32-bit integer (`ttLONG`).
#[inline]
pub fn tt_long(data: &[u8], offset: usize) -> Option<i32> {
    let end = offset.checked_add(4)?;
    let slice = data.get(offset..end)?;
    Some(i32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Reads a big-endian 16.16 fixed-point number (`ttFIXED`).
#[inline]
pub fn tt_fixed(data: &[u8], offset: usize) -> Option<i32> {
    tt_long(data, offset)
}

/// Reads a big-endian signed 64-bit integer (`LONGDATETIME`).
#[inline]
pub fn tt_i64(data: &[u8], offset: usize) -> Option<i64> {
    let end = offset.checked_add(8)?;
    let slice = data.get(offset..end)?;
    Some(i64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Converts a 16.16 fixed-point value to `f32`.
#[inline]
pub fn fixed_16_16_to_f32(val: i32) -> f32 {
    val as f32 / 65536.0
}

/// Converts a signed 2.14 fixed-point value (`F2Dot14`) to `f32`.
#[inline]
pub fn f2dot14_to_f32(val: i16) -> f32 {
    val as f32 / 16384.0
}

/// Bounds-checked big-endian binary cursor over a byte slice.
#[derive(Copy, Clone, Debug)]
pub struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    /// Creates a new reader positioned at byte offset `0`.
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Creates a new reader positioned at `offset`.
    #[inline]
    pub fn at(data: &'a [u8], offset: usize) -> Result<Self, TtfError> {
        if offset > data.len() {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed: 0,
                available: data.len(),
            });
        }
        Ok(Self { data, pos: offset })
    }

    /// Returns the underlying slice.
    #[inline]
    pub const fn as_slice(&self) -> &'a [u8] {
        self.data
    }

    /// Returns the current cursor byte offset.
    #[inline]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Returns the number of unread bytes remaining.
    #[inline]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Advances the cursor by `count` bytes without reading them.
    #[inline]
    pub fn skip(&mut self, count: usize) -> Result<(), TtfError> {
        let next = self.pos.checked_add(count).ok_or(TtfError::OffsetOverflow)?;
        if next > self.data.len() {
            return Err(TtfError::UnexpectedEof {
                offset: self.pos,
                needed: count,
                available: self.data.len(),
            });
        }
        self.pos = next;
        Ok(())
    }

    /// Moves the cursor to an absolute byte offset.
    #[inline]
    pub fn seek(&mut self, offset: usize) -> Result<(), TtfError> {
        if offset > self.data.len() {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed: 0,
                available: self.data.len(),
            });
        }
        self.pos = offset;
        Ok(())
    }

    /// Reads an exact slice of `len` bytes and advances the cursor.
    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], TtfError> {
        let start = self.pos;
        let end = start.checked_add(len).ok_or(TtfError::OffsetOverflow)?;
        let slice = self.data.get(start..end).ok_or(TtfError::UnexpectedEof {
            offset: start,
            needed: len,
            available: self.data.len(),
        })?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads a `u8`.
    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, TtfError> {
        Ok(self.read_bytes(1)?[0])
    }

    /// Reads an `i8`.
    #[inline]
    pub fn read_i8(&mut self) -> Result<i8, TtfError> {
        Ok(self.read_u8()? as i8)
    }

    /// Reads a big-endian `u16`.
    #[inline]
    pub fn read_u16_be(&mut self) -> Result<u16, TtfError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    /// Reads a big-endian `i16`.
    #[inline]
    pub fn read_i16_be(&mut self) -> Result<i16, TtfError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    /// Reads a big-endian 24-bit unsigned integer zero-extended to `u32`.
    #[inline]
    pub fn read_u24_be(&mut self) -> Result<u32, TtfError> {
        let b = self.read_bytes(3)?;
        Ok(u32::from_be_bytes([0, b[0], b[1], b[2]]))
    }

    /// Reads a big-endian `u32`.
    #[inline]
    pub fn read_u32_be(&mut self) -> Result<u32, TtfError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads a big-endian `i32`.
    #[inline]
    pub fn read_i32_be(&mut self) -> Result<i32, TtfError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads a big-endian 16.16 fixed-point integer.
    #[inline]
    pub fn read_fixed_16_16(&mut self) -> Result<i32, TtfError> {
        self.read_i32_be()
    }

    /// Reads a big-endian 2.14 fixed-point integer (`F2Dot14`).
    #[inline]
    pub fn read_f2dot14(&mut self) -> Result<i16, TtfError> {
        self.read_i16_be()
    }

    /// Reads a big-endian `i64` (`LONGDATETIME`).
    #[inline]
    pub fn read_i64_be(&mut self) -> Result<i64, TtfError> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Reads a 4-byte [`TableTag`].
    #[inline]
    pub fn read_tag(&mut self) -> Result<TableTag, TtfError> {
        let b = self.read_bytes(4)?;
        Ok(TableTag::new([b[0], b[1], b[2], b[3]]))
    }
}

// ---------------------------------------------------------------------------
// Font format, TTC collections, directory & find_table
// ---------------------------------------------------------------------------

/// High-level classification of an SFNT font header signature.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FontFormat {
    /// TrueType outlines (`0x00010000`, `'1'\0\0\0`, or `true`).
    TrueType,
    /// OpenType with CFF/CFF2 outlines (`OTTO`).
    OpenTypeCff,
    /// Legacy Type 1 SFNT (`typ1`).
    Type1,
    /// Unrecognized signature.
    Unknown(u32),
}

impl FontFormat {
    /// Classifies a 4-byte SFNT signature.
    #[inline]
    pub const fn from_sfnt_version(version: u32) -> Self {
        match version {
            0x0001_0000 | 0x3100_0000 | 0x7472_7565 => Self::TrueType,
            0x4F54_544F => Self::OpenTypeCff,
            0x7479_7031 => Self::Type1,
            other => Self::Unknown(other),
        }
    }

    /// Returns `true` if the signature represents a recognized SFNT font.
    #[inline]
    pub const fn is_valid(self) -> bool {
        !matches!(self, Self::Unknown(_))
    }
}

/// Returns `true` if `data` starts with a recognized single-font SFNT header.
///
/// Mirrors `stbtt__isfont`.
#[inline]
pub fn is_font(data: &[u8]) -> bool {
    TableTag::SFNT_TRUETYPE_1.matches_slice(data, 0)
        || TableTag::SFNT_TYP1.matches_slice(data, 0)
        || TableTag::SFNT_OPENTYPE_CFF.matches_slice(data, 0)
        || TableTag::SFNT_TRUETYPE.matches_slice(data, 0)
        || TableTag::SFNT_APPLE_TRUE.matches_slice(data, 0)
}

/// Returns `true` if `data` starts with a TrueType Collection (`ttcf`) header.
#[inline]
pub fn is_collection(data: &[u8]) -> bool {
    TableTag::TTCF.matches_slice(data, 0)
}

/// Returns the number of fonts inside a single SFNT file or TTC collection.
///
/// Mirrors `stbtt_GetNumberOfFonts_internal`.
pub fn get_number_of_fonts(data: &[u8]) -> usize {
    if is_font(data) {
        return 1;
    }
    if is_collection(data) {
        return tt_ulong(data, 8).unwrap_or(0) as usize;
    }
    0
}

/// Returns the byte offset of the `index`-th font inside a single SFNT file or
/// TTC collection.
///
/// Mirrors `stbtt_GetFontOffsetForIndex_internal`.
pub fn get_font_offset_for_index(data: &[u8], index: usize) -> Option<usize> {
    if is_font(data) {
        return if index == 0 { Some(0) } else { None };
    }
    if is_collection(data) {
        let count = tt_ulong(data, 8)? as usize;
        if index >= count {
            return None;
        }
        let table_entry = 12usize.checked_add(index.checked_mul(4)?)?;
        let offset = tt_ulong(data, table_entry)? as usize;
        if offset >= data.len() {
            return None;
        }
        return Some(offset);
    }
    None
}

/// A single entry in an SFNT table directory.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TableRecord {
    /// Four-byte table identifier.
    pub tag: TableTag,
    /// OpenType checksum for the table bytes.
    pub checksum: u32,
    /// Byte offset from the start of the font file.
    pub offset: u32,
    /// Byte length of the table excluding trailing 4-byte padding.
    pub length: u32,
}

impl TableRecord {
    /// Returns the checked `start..end` byte range of this table inside a file
    /// of length `file_len`.
    pub fn byte_range(&self, file_len: usize) -> Option<Range<usize>> {
        let start = self.offset as usize;
        let len = self.length as usize;
        let end = start.checked_add(len)?;
        if end > file_len {
            return None;
        }
        Some(start..end)
    }

    /// Slices the table bytes out of `data`, or returns `None` if out of bounds.
    #[inline]
    pub fn slice<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        let range = self.byte_range(data.len())?;
        data.get(range)
    }
}

/// Parsed SFNT offset table and directory records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontDirectory {
    /// Raw SFNT version (`0x00010000` for TrueType, `OTTO` for CFF, etc.).
    pub sfnt_version: u32,
    /// Number of tables listed in the directory.
    pub num_tables: u16,
    /// `(maximum power of 2 <= num_tables) * 16`.
    pub search_range: u16,
    /// `log2(maximum power of 2 <= num_tables)`.
    pub entry_selector: u16,
    /// `num_tables * 16 - search_range`.
    pub range_shift: u16,
    /// Directory entries in file order.
    pub tables: Vec<TableRecord>,
}

impl FontDirectory {
    /// Parses the SFNT offset table and directory beginning at `font_offset`.
    pub fn parse(data: &[u8], font_offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, font_offset)?;
        let sfnt_version = r.read_u32_be()?;
        if !FontFormat::from_sfnt_version(sfnt_version).is_valid() {
            return Err(TtfError::InvalidSignature(sfnt_version));
        }
        let num_tables = r.read_u16_be()?;
        let search_range = r.read_u16_be()?;
        let entry_selector = r.read_u16_be()?;
        let range_shift = r.read_u16_be()?;

        let dir_bytes = (num_tables as usize)
            .checked_mul(TABLE_RECORD_SIZE)
            .ok_or(TtfError::OffsetOverflow)?;
        if r.remaining() < dir_bytes {
            return Err(TtfError::UnexpectedEof {
                offset: r.position(),
                needed: dir_bytes,
                available: data.len(),
            });
        }

        let mut tables = Vec::with_capacity(num_tables as usize);
        for _ in 0..num_tables {
            let tag = r.read_tag()?;
            let checksum = r.read_u32_be()?;
            let offset = r.read_u32_be()?;
            let length = r.read_u32_be()?;
            tables.push(TableRecord {
                tag,
                checksum,
                offset,
                length,
            });
        }

        Ok(Self {
            sfnt_version,
            num_tables,
            search_range,
            entry_selector,
            range_shift,
            tables,
        })
    }

    /// Parses the SFNT directory for font `font_index` (supports TTC files).
    pub fn parse_for_index(data: &[u8], font_index: usize) -> Result<Self, TtfError> {
        let count = get_number_of_fonts(data);
        if count == 0 {
            let sig = tt_ulong(data, 0).unwrap_or(0);
            return Err(TtfError::InvalidSignature(sig));
        }
        let offset = get_font_offset_for_index(data, font_index).ok_or(
            TtfError::FontIndexOutOfRange {
                index: font_index,
                count,
            },
        )?;
        Self::parse(data, offset)
    }

    /// Returns the classified [`FontFormat`].
    #[inline]
    pub const fn format(&self) -> FontFormat {
        FontFormat::from_sfnt_version(self.sfnt_version)
    }

    /// Finds a directory record by tag.
    #[inline]
    pub fn find(&self, tag: TableTag) -> Option<&TableRecord> {
        self.tables.iter().find(|rec| rec.tag == tag)
    }

    /// Finds a required directory record by tag and validates it fits in `data`.
    pub fn require(&self, data: &[u8], tag: TableTag) -> Result<TableRecord, TtfError> {
        let rec = *self.find(tag).ok_or(TtfError::MissingTable(tag))?;
        if rec.byte_range(data.len()).is_none() {
            return Err(TtfError::TableOutOfBounds {
                tag: rec.tag,
                offset: rec.offset,
                length: rec.length,
            });
        }
        Ok(rec)
    }

    /// Returns the raw byte slice for `tag`, or `None` if absent or out of bounds.
    #[inline]
    pub fn table_slice<'a>(&self, data: &'a [u8], tag: TableTag) -> Option<&'a [u8]> {
        self.find(tag)?.slice(data)
    }

    /// Verifies the stored checksum for `record` against `data`.
    ///
    /// For `head`, bytes `8..12` (`checkSumAdjustment`) are zeroed as required
    /// by the OpenType specification.
    pub fn verify_table_checksum(data: &[u8], record: &TableRecord) -> Result<bool, TtfError> {
        let bytes = record.slice(data).ok_or(TtfError::TableOutOfBounds {
            tag: record.tag,
            offset: record.offset,
            length: record.length,
        })?;
        let computed = if record.tag == TableTag::HEAD {
            calc_head_checksum(bytes)
        } else {
            calc_table_checksum(bytes)
        };
        Ok(computed == record.checksum)
    }
}

/// Computes the standard OpenType table checksum (big-endian `u32` wrapping sum
/// with zero-padding on a trailing partial word).
pub fn calc_table_checksum(bytes: &[u8]) -> u32 {
    let mut sum: u32 = 0;
    let mut chunks = bytes.chunks_exact(4);
    for chunk in &mut chunks {
        sum = sum.wrapping_add(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        sum = sum.wrapping_add(u32::from_be_bytes(tail));
    }
    sum
}

/// Computes the checksum of a `head` table with `checkSumAdjustment` (bytes
/// `8..12`) masked to zero per the OpenType specification.
pub fn calc_head_checksum(head_bytes: &[u8]) -> u32 {
    let mut sum: u32 = 0;
    let mut word_index: usize = 0;
    let mut chunks = head_bytes.chunks_exact(4);
    for chunk in &mut chunks {
        // Word index 2 corresponds to byte range 8..12 (`checkSumAdjustment`).
        if word_index != 2 {
            sum = sum.wrapping_add(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        word_index += 1;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        sum = sum.wrapping_add(u32::from_be_bytes(tail));
    }
    sum
}

/// Finds a table's byte offset in `data` starting from the SFNT header at `font_start`.
///
/// Direct 1:1 port of `stbtt__find_table`. Returns `None` if the tag is absent
/// or the directory is truncated.
pub fn find_table(data: &[u8], font_start: usize, tag: TableTag) -> Option<usize> {
    let num_tables = tt_ushort(data, font_start.checked_add(4)?)? as usize;
    let table_dir = font_start.checked_add(SFNT_HEADER_SIZE)?;
    for i in 0..num_tables {
        let loc = table_dir.checked_add(i.checked_mul(TABLE_RECORD_SIZE)?)?;
        // Ensure the full 16-byte record is readable before returning its offset.
        if loc.checked_add(TABLE_RECORD_SIZE)? > data.len() {
            return None;
        }
        if tag.matches_slice(data, loc) {
            return Some(tt_ulong(data, loc + 8)? as usize);
        }
    }
    None
}

/// Finds both `(offset, length)` for `tag` starting from `font_start`.
pub fn find_table_range(data: &[u8], font_start: usize, tag: TableTag) -> Option<(usize, usize)> {
    let num_tables = tt_ushort(data, font_start.checked_add(4)?)? as usize;
    let table_dir = font_start.checked_add(SFNT_HEADER_SIZE)?;
    for i in 0..num_tables {
        let loc = table_dir.checked_add(i.checked_mul(TABLE_RECORD_SIZE)?)?;
        if loc.checked_add(TABLE_RECORD_SIZE)? > data.len() {
            return None;
        }
        if tag.matches_slice(data, loc) {
            let offset = tt_ulong(data, loc + 8)? as usize;
            let length = tt_ulong(data, loc + 12)? as usize;
            let end = offset.checked_add(length)?;
            if end > data.len() {
                return None;
            }
            return Some((offset, length));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Shared geometry/metric types
// ---------------------------------------------------------------------------

/// Axis-aligned bounding box in font design units (FUnits).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FontBox {
    /// Minimum X coordinate (`xMin`).
    pub x0: i16,
    /// Minimum Y coordinate (`yMin`).
    pub y0: i16,
    /// Maximum X coordinate (`xMax`).
    pub x1: i16,
    /// Maximum Y coordinate (`yMax`).
    pub y1: i16,
}

impl FontBox {
    /// Bounding box width in FUnits.
    #[inline]
    pub const fn width(self) -> i32 {
        self.x1 as i32 - self.x0 as i32
    }

    /// Bounding box height in FUnits.
    #[inline]
    pub const fn height(self) -> i32 {
        self.y1 as i32 - self.y0 as i32
    }

    /// Returns `true` if `x1 <= x0` or `y1 <= y0`.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
}

/// Vertical font metrics returned by `hhea` / `stbtt_GetFontVMetrics`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FontVMetrics {
    /// Distance above the baseline (`ascender`).
    pub ascent: i16,
    /// Distance below the baseline, typically negative (`descender`).
    pub descent: i16,
    /// Spacing between adjacent line boxes (`lineGap`).
    pub line_gap: i16,
}

impl FontVMetrics {
    /// Unscaled line height: `ascent - descent + line_gap`.
    #[inline]
    pub const fn line_height(self) -> i32 {
        self.ascent as i32 - self.descent as i32 + self.line_gap as i32
    }
}

// ---------------------------------------------------------------------------
// head table
// ---------------------------------------------------------------------------

/// Parsed OpenType/TrueType `head` (Font Header) table (54 bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HeadTable {
    /// Major version (usually `1`).
    pub major_version: u16,
    /// Minor version (usually `0`).
    pub minor_version: u16,
    /// Font revision as 16.16 fixed-point.
    pub font_revision: i32,
    /// Global checksum adjustment constant.
    pub checksum_adjustment: u32,
    /// Magic constant; must equal [`HEAD_MAGIC_NUMBER`].
    pub magic_number: u32,
    /// Header flags bitmask.
    pub flags: u16,
    /// Font design units per em square.
    pub units_per_em: u16,
    /// Creation timestamp (seconds since 1904-01-01 00:00 UTC).
    pub created: i64,
    /// Modification timestamp (seconds since 1904-01-01 00:00 UTC).
    pub modified: i64,
    /// Global minimum X across all glyph bounding boxes.
    pub x_min: i16,
    /// Global minimum Y across all glyph bounding boxes.
    pub y_min: i16,
    /// Global maximum X across all glyph bounding boxes.
    pub x_max: i16,
    /// Global maximum Y across all glyph bounding boxes.
    pub y_max: i16,
    /// Macintosh style bitmask (bold, italic, underline, etc.).
    pub mac_style: u16,
    /// Smallest readable pixel size.
    pub lowest_rec_ppem: u16,
    /// Deprecated direction hint.
    pub font_direction_hint: i16,
    /// `0` for short (`u16 * 2`) `loca` offsets, `1` for long (`u32`) offsets.
    pub index_to_loc_format: i16,
    /// Glyph data format (must be `0`).
    pub glyph_data_format: i16,
}

impl HeadTable {
    /// Parses a `head` table starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, offset)?;
        if r.remaining() < HEAD_TABLE_SIZE {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed: HEAD_TABLE_SIZE,
                available: data.len(),
            });
        }
        let major_version = r.read_u16_be()?;
        let minor_version = r.read_u16_be()?;
        let font_revision = r.read_fixed_16_16()?;
        let checksum_adjustment = r.read_u32_be()?;
        let magic_number = r.read_u32_be()?;
        if magic_number != HEAD_MAGIC_NUMBER {
            return Err(TtfError::InvalidHeadMagic(magic_number));
        }
        let flags = r.read_u16_be()?;
        let units_per_em = r.read_u16_be()?;
        if units_per_em == 0 {
            return Err(TtfError::InvalidUnitsPerEm(units_per_em));
        }
        let created = r.read_i64_be()?;
        let modified = r.read_i64_be()?;
        let x_min = r.read_i16_be()?;
        let y_min = r.read_i16_be()?;
        let x_max = r.read_i16_be()?;
        let y_max = r.read_i16_be()?;
        let mac_style = r.read_u16_be()?;
        let lowest_rec_ppem = r.read_u16_be()?;
        let font_direction_hint = r.read_i16_be()?;
        let index_to_loc_format = r.read_i16_be()?;
        if index_to_loc_format != 0 && index_to_loc_format != 1 {
            return Err(TtfError::InvalidLocaFormat(index_to_loc_format));
        }
        let glyph_data_format = r.read_i16_be()?;

        Ok(Self {
            major_version,
            minor_version,
            font_revision,
            checksum_adjustment,
            magic_number,
            flags,
            units_per_em,
            created,
            modified,
            x_min,
            y_min,
            x_max,
            y_max,
            mac_style,
            lowest_rec_ppem,
            font_direction_hint,
            index_to_loc_format,
            glyph_data_format,
        })
    }

    /// Finds and parses the `head` table from the SFNT font starting at `font_offset`.
    pub fn parse_from_font(data: &[u8], font_offset: usize) -> Result<Self, TtfError> {
        let offset = find_table(data, font_offset, TableTag::HEAD)
            .ok_or(TtfError::MissingTable(TableTag::HEAD))?;
        Self::parse(data, offset)
    }

    /// Returns `true` if `magic_number` equals [`HEAD_MAGIC_NUMBER`].
    #[inline]
    pub const fn has_valid_magic(&self) -> bool {
        self.magic_number == HEAD_MAGIC_NUMBER
    }

    /// Returns `true` if the `loca` table uses 32-bit offsets (`indexToLocFormat == 1`).
    #[inline]
    pub const fn uses_long_loca(&self) -> bool {
        self.index_to_loc_format == 1
    }

    /// Returns the font-wide bounding box.
    #[inline]
    pub const fn bounding_box(&self) -> FontBox {
        FontBox {
            x0: self.x_min,
            y0: self.y_min,
            x1: self.x_max,
            y1: self.y_max,
        }
    }

    /// Returns `font_revision` converted to `f32`.
    #[inline]
    pub fn revision_f32(&self) -> f32 {
        fixed_16_16_to_f32(self.font_revision)
    }

    /// Scale factor matching `stbtt_ScaleForMappingEmToPixels`.
    #[inline]
    pub fn scale_for_mapping_em_to_pixels(&self, pixels: f32) -> f32 {
        pixels / self.units_per_em as f32
    }
}

// ---------------------------------------------------------------------------
// hhea table
// ---------------------------------------------------------------------------

/// Parsed OpenType/TrueType `hhea` (Horizontal Header) table (36 bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HheaTable {
    /// Major version (usually `1`).
    pub major_version: u16,
    /// Minor version (usually `0`).
    pub minor_version: u16,
    /// Typographic ascent in FUnits.
    pub ascender: i16,
    /// Typographic descent in FUnits (typically negative).
    pub descender: i16,
    /// Typographic line gap in FUnits.
    pub line_gap: i16,
    /// Maximum advance width in `hmtx`.
    pub advance_width_max: u16,
    /// Minimum left side bearing in `hmtx`.
    pub min_left_side_bearing: i16,
    /// Minimum right side bearing (`advanceWidth - lsb - (xMax - xMin)`).
    pub min_right_side_bearing: i16,
    /// Maximum `lsb + (xMax - xMin)`.
    pub x_max_extent: i16,
    /// Slope numerator for the caret.
    pub caret_slope_rise: i16,
    /// Slope denominator for the caret.
    pub caret_slope_run: i16,
    /// Caret offset amount.
    pub caret_offset: i16,
    /// Metric data format (0 for current format).
    pub metric_data_format: i16,
    /// Number of full `(advanceWidth, lsb)` entries in `hmtx`.
    pub number_of_hmetrics: u16,
}

impl HheaTable {
    /// Parses an `hhea` table starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, offset)?;
        if r.remaining() < HHEA_TABLE_SIZE {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed: HHEA_TABLE_SIZE,
                available: data.len(),
            });
        }
        let major_version = r.read_u16_be()?;
        let minor_version = r.read_u16_be()?;
        let ascender = r.read_i16_be()?;
        let descender = r.read_i16_be()?;
        let line_gap = r.read_i16_be()?;
        let advance_width_max = r.read_u16_be()?;
        let min_left_side_bearing = r.read_i16_be()?;
        let min_right_side_bearing = r.read_i16_be()?;
        let x_max_extent = r.read_i16_be()?;
        let caret_slope_rise = r.read_i16_be()?;
        let caret_slope_run = r.read_i16_be()?;
        let caret_offset = r.read_i16_be()?;
        // Skip four reserved i16 fields (8 bytes).
        r.skip(8)?;
        let metric_data_format = r.read_i16_be()?;
        let number_of_hmetrics = r.read_u16_be()?;

        Ok(Self {
            major_version,
            minor_version,
            ascender,
            descender,
            line_gap,
            advance_width_max,
            min_left_side_bearing,
            min_right_side_bearing,
            x_max_extent,
            caret_slope_rise,
            caret_slope_run,
            caret_offset,
            metric_data_format,
            number_of_hmetrics,
        })
    }

    /// Finds and parses the `hhea` table from the SFNT font starting at `font_offset`.
    pub fn parse_from_font(data: &[u8], font_offset: usize) -> Result<Self, TtfError> {
        let offset = find_table(data, font_offset, TableTag::HHEA)
            .ok_or(TtfError::MissingTable(TableTag::HHEA))?;
        Self::parse(data, offset)
    }

    /// Returns vertical metrics matching `stbtt_GetFontVMetrics`.
    #[inline]
    pub const fn v_metrics(&self) -> FontVMetrics {
        FontVMetrics {
            ascent: self.ascender,
            descent: self.descender,
            line_gap: self.line_gap,
        }
    }

    /// Scale factor matching `stbtt_ScaleForPixelHeight`.
    #[inline]
    pub fn scale_for_pixel_height(&self, height: f32) -> f32 {
        let denom = self.ascender as i32 - self.descender as i32;
        if denom == 0 {
            0.0
        } else {
            height / denom as f32
        }
    }
}

// ---------------------------------------------------------------------------
// maxp table
// ---------------------------------------------------------------------------

/// Extended fields present in `maxp` version 1.0 (TrueType outlines).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MaxpV1Details {
    /// Maximum points in a non-composite glyph.
    pub max_points: u16,
    /// Maximum contours in a non-composite glyph.
    pub max_contours: u16,
    /// Maximum points in a composite glyph.
    pub max_composite_points: u16,
    /// Maximum contours in a composite glyph.
    pub max_composite_contours: u16,
    /// Number of zones (`1` or `2`).
    pub max_zones: u16,
    /// Maximum points in twilight zone Z0.
    pub max_twilight_points: u16,
    /// Number of Storage Area locations.
    pub max_storage: u16,
    /// Number of FDEFs.
    pub max_function_defs: u16,
    /// Number of IDEFs.
    pub max_instruction_defs: u16,
    /// Maximum stack depth.
    pub max_stack_elements: u16,
    /// Maximum byte count for glyph instructions.
    pub max_size_of_instructions: u16,
    /// Maximum components at top level of a composite glyph.
    pub max_component_elements: u16,
    /// Maximum nesting depth of composite glyphs.
    pub max_component_depth: u16,
}

/// Parsed OpenType/TrueType `maxp` (Maximum Profile) table.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MaxpTable {
    /// Raw 16.16 version (`0x00005000` for v0.5, `0x00010000` for v1.0).
    pub version: u32,
    /// Total number of glyphs in the font.
    pub num_glyphs: u16,
    /// Extended TrueType metrics when `version == 0x00010000`.
    pub v1: Option<MaxpV1Details>,
}

impl MaxpTable {
    /// `maxp` version 0.5 constant (CFF/OpenType).
    pub const VERSION_0_5: u32 = 0x0000_5000;
    /// `maxp` version 1.0 constant (TrueType outlines).
    pub const VERSION_1_0: u32 = 0x0001_0000;

    /// Parses a `maxp` table starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, offset)?;
        if r.remaining() < MAXP_V05_SIZE {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed: MAXP_V05_SIZE,
                available: data.len(),
            });
        }
        let version = r.read_u32_be()?;
        let num_glyphs = r.read_u16_be()?;

        let v1 = match version {
            Self::VERSION_0_5 => None,
            Self::VERSION_1_0 => {
                if r.remaining() < MAXP_V10_SIZE - MAXP_V05_SIZE {
                    return Err(TtfError::UnexpectedEof {
                        offset: r.position(),
                        needed: MAXP_V10_SIZE - MAXP_V05_SIZE,
                        available: data.len(),
                    });
                }
                Some(MaxpV1Details {
                    max_points: r.read_u16_be()?,
                    max_contours: r.read_u16_be()?,
                    max_composite_points: r.read_u16_be()?,
                    max_composite_contours: r.read_u16_be()?,
                    max_zones: r.read_u16_be()?,
                    max_twilight_points: r.read_u16_be()?,
                    max_storage: r.read_u16_be()?,
                    max_function_defs: r.read_u16_be()?,
                    max_instruction_defs: r.read_u16_be()?,
                    max_stack_elements: r.read_u16_be()?,
                    max_size_of_instructions: r.read_u16_be()?,
                    max_component_elements: r.read_u16_be()?,
                    max_component_depth: r.read_u16_be()?,
                })
            }
            other => return Err(TtfError::UnsupportedMaxpVersion(other)),
        };

        Ok(Self {
            version,
            num_glyphs,
            v1,
        })
    }

    /// Finds and parses the `maxp` table from the SFNT font starting at `font_offset`.
    pub fn parse_from_font(data: &[u8], font_offset: usize) -> Result<Self, TtfError> {
        let offset = find_table(data, font_offset, TableTag::MAXP)
            .ok_or(TtfError::MissingTable(TableTag::MAXP))?;
        Self::parse(data, offset)
    }

    /// Returns `true` if this is a version 1.0 TrueType `maxp` table.
    #[inline]
    pub const fn is_version_1(&self) -> bool {
        self.version == Self::VERSION_1_0
    }
}

// ---------------------------------------------------------------------------
// hmtx table & glyph metrics
// ---------------------------------------------------------------------------

/// Horizontal metrics for a single glyph (`stbtt_GetGlyphHMetrics`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HmtxMetrics {
    /// Horizontal advance width in FUnits.
    pub advance_width: u16,
    /// Left side bearing in FUnits.
    pub left_side_bearing: i16,
}

/// Combined horizontal metrics and outline bounding box for a glyph.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GlyphMetrics {
    /// Horizontal advance width in FUnits.
    pub advance_width: u16,
    /// Left side bearing in FUnits.
    pub left_side_bearing: i16,
    /// Glyph bounding box (zeroed when the glyph has no outline).
    pub bounds: FontBox,
    /// `true` if the glyph has outline data in `glyf`.
    pub has_outline: bool,
    /// `true` if the glyph is a compound glyph (`numberOfContours < 0`).
    pub is_compound: bool,
    /// Contour count from `glyf` header (`0` if empty).
    pub number_of_contours: i16,
}

/// Parsed `hmtx` (Horizontal Metrics) table expanded to every glyph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HmtxTable {
    /// Number of full `(advanceWidth, lsb)` entries stored in the table.
    pub number_of_hmetrics: u16,
    /// One metric entry per glyph (`len == num_glyphs`).
    pub metrics: Vec<HmtxMetrics>,
}

impl HmtxTable {
    /// Parses an `hmtx` table starting at `offset` within `data`.
    pub fn parse(
        data: &[u8],
        offset: usize,
        number_of_hmetrics: u16,
        num_glyphs: u16,
    ) -> Result<Self, TtfError> {
        if number_of_hmetrics == 0 || number_of_hmetrics > num_glyphs {
            return Err(TtfError::InvalidHMetricsCount {
                hmetrics: number_of_hmetrics,
                num_glyphs,
            });
        }

        let mut r = ByteReader::at(data, offset)?;
        let tail_count = (num_glyphs - number_of_hmetrics) as usize;
        let needed = (number_of_hmetrics as usize)
            .checked_mul(4)
            .and_then(|n| n.checked_add(tail_count.checked_mul(2)?))
            .ok_or(TtfError::OffsetOverflow)?;
        if r.remaining() < needed {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed,
                available: data.len(),
            });
        }

        let mut metrics = Vec::with_capacity(num_glyphs as usize);
        let mut last_advance = 0u16;
        for _ in 0..number_of_hmetrics {
            let advance_width = r.read_u16_be()?;
            let left_side_bearing = r.read_i16_be()?;
            last_advance = advance_width;
            metrics.push(HmtxMetrics {
                advance_width,
                left_side_bearing,
            });
        }
        for _ in 0..tail_count {
            let left_side_bearing = r.read_i16_be()?;
            metrics.push(HmtxMetrics {
                advance_width: last_advance,
                left_side_bearing,
            });
        }

        Ok(Self {
            number_of_hmetrics,
            metrics,
        })
    }

    /// Returns the horizontal metrics for `glyph_index`, if in range.
    #[inline]
    pub fn get(&self, glyph_index: u16) -> Option<HmtxMetrics> {
        self.metrics.get(glyph_index as usize).copied()
    }
}

/// Zero-alloc lookup of horizontal metrics for `glyph_index`.
///
/// Mirrors `stbtt_GetGlyphHMetrics`.
pub fn get_glyph_h_metrics(data: &[u8], font: &FontInfo, glyph_index: u16) -> Option<HmtxMetrics> {
    if glyph_index >= font.num_glyphs {
        return None;
    }
    let num_long = font.num_hmetrics;
    if num_long == 0 {
        return None;
    }
    if glyph_index < num_long {
        let off = font.hmtx_offset.checked_add((glyph_index as usize) * 4)?;
        Some(HmtxMetrics {
            advance_width: tt_ushort(data, off)?,
            left_side_bearing: tt_short(data, off + 2)?,
        })
    } else {
        let last_adv_off = font.hmtx_offset.checked_add(((num_long - 1) as usize) * 4)?;
        let lsb_base = font.hmtx_offset.checked_add((num_long as usize) * 4)?;
        let lsb_off = lsb_base.checked_add(((glyph_index - num_long) as usize) * 2)?;
        Some(HmtxMetrics {
            advance_width: tt_ushort(data, last_adv_off)?,
            left_side_bearing: tt_short(data, lsb_off)?,
        })
    }
}

// ---------------------------------------------------------------------------
// cmap table & subtables (format 0, 4, 6, 12, 13)
// ---------------------------------------------------------------------------

/// A single encoding record inside a `cmap` table directory.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmapEncodingRecord {
    /// Platform ID (`0` Unicode, `1` Mac, `3` Microsoft, ...).
    pub platform_id: u16,
    /// Platform-specific encoding ID.
    pub encoding_id: u16,
    /// Byte offset of the subtable relative to the start of the `cmap` table.
    pub subtable_offset: u32,
}

impl CmapEncodingRecord {
    /// Preference score for choosing a default Unicode mapping subtable.
    /// Higher values are preferred; `None` indicates an unsupported mapping.
    pub const fn unicode_priority(self) -> Option<u8> {
        match (self.platform_id, self.encoding_id) {
            (platform_id::MICROSOFT, ms_eid::UNICODE_FULL) => Some(5),
            (platform_id::UNICODE, unicode_eid::UNICODE_2_0_FULL) => Some(4),
            (platform_id::MICROSOFT, ms_eid::UNICODE_BMP) => Some(3),
            (platform_id::UNICODE, _) => Some(2),
            (platform_id::MICROSOFT, ms_eid::SYMBOL) => Some(1),
            _ => None,
        }
    }
}

/// Parsed `cmap` table header and encoding records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmapHeader {
    /// `cmap` table version (usually `0`).
    pub version: u16,
    /// Number of encoding records following the header.
    pub num_tables: u16,
    /// Encoding directory entries.
    pub encodings: Vec<CmapEncodingRecord>,
}

impl CmapHeader {
    /// Parses the `cmap` header starting at `cmap_offset` within `data`.
    pub fn parse(data: &[u8], cmap_offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, cmap_offset)?;
        let version = r.read_u16_be()?;
        let num_tables = r.read_u16_be()?;
        let needed = (num_tables as usize)
            .checked_mul(8)
            .ok_or(TtfError::OffsetOverflow)?;
        if r.remaining() < needed {
            return Err(TtfError::UnexpectedEof {
                offset: r.position(),
                needed,
                available: data.len(),
            });
        }

        let mut encodings = Vec::with_capacity(num_tables as usize);
        for _ in 0..num_tables {
            let platform_id = r.read_u16_be()?;
            let encoding_id = r.read_u16_be()?;
            let subtable_offset = r.read_u32_be()?;
            encodings.push(CmapEncodingRecord {
                platform_id,
                encoding_id,
                subtable_offset,
            });
        }

        Ok(Self {
            version,
            num_tables,
            encodings,
        })
    }

    /// Selects the highest-priority Unicode/Symbol encoding record.
    pub fn best_encoding(&self) -> Option<CmapEncodingRecord> {
        let mut best: Option<(u8, CmapEncodingRecord)> = None;
        for &rec in &self.encodings {
            if let Some(prio) = rec.unicode_priority() {
                if best.is_none_or(|(b_prio, _)| prio > b_prio) {
                    best = Some((prio, rec));
                }
            }
        }
        best.map(|(_, rec)| rec)
    }

    /// Returns the absolute file offset of the best supported `cmap` subtable.
    pub fn best_subtable_offset(&self, cmap_offset: usize) -> Option<usize> {
        let rec = self.best_encoding()?;
        cmap_offset.checked_add(rec.subtable_offset as usize)
    }
}

/// Parsed `cmap` format 0 (Byte Encoding Table, 256 single-byte codepoints).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmapFormat0 {
    /// Subtable length in bytes (usually `262`).
    pub length: u16,
    /// Language field.
    pub language: u16,
    /// Mapping from byte codepoint `0..=255` to glyph index.
    pub glyph_id_array: [u8; 256],
}

impl CmapFormat0 {
    /// Parses a `cmap` format 0 subtable at `offset`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, offset)?;
        let format = r.read_u16_be()?;
        if format != 0 {
            return Err(TtfError::UnsupportedCmapFormat(format));
        }
        let length = r.read_u16_be()?;
        let language = r.read_u16_be()?;
        let bytes = r.read_bytes(256)?;
        let mut glyph_id_array = [0u8; 256];
        glyph_id_array.copy_from_slice(bytes);
        Ok(Self {
            length,
            language,
            glyph_id_array,
        })
    }

    /// Looks up a glyph index for `codepoint`.
    #[inline]
    pub fn lookup(&self, codepoint: u32) -> u16 {
        if codepoint < 256 {
            self.glyph_id_array[codepoint as usize] as u16
        } else {
            0
        }
    }
}

/// Parsed `cmap` format 4 (Segment Mapping to Delta Values, BMP `0..=0xFFFF`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmapFormat4 {
    /// Total subtable length in bytes.
    pub length: u16,
    /// Language field.
    pub language: u16,
    /// Number of contiguous codepoint segments (`segCountX2 / 2`).
    pub seg_count: u16,
    /// Binary search range hint.
    pub search_range: u16,
    /// Binary search selector hint.
    pub entry_selector: u16,
    /// Binary search shift hint.
    pub range_shift: u16,
    /// Inclusive end codepoint for each segment.
    pub end_codes: Vec<u16>,
    /// Padding word (should be `0`).
    pub reserved_pad: u16,
    /// Inclusive start codepoint for each segment.
    pub start_codes: Vec<u16>,
    /// Delta added modulo 65536 to mapped glyph indices.
    pub id_deltas: Vec<i16>,
    /// Byte offset from the entry's own address into `glyph_id_array`, or `0`.
    pub id_range_offsets: Vec<u16>,
    /// Variable-length glyph index array referenced when `id_range_offset != 0`.
    pub glyph_id_array: Vec<u16>,
}

impl CmapFormat4 {
    /// Parses a `cmap` format 4 subtable starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, offset)?;
        let format = r.read_u16_be()?;
        if format != 4 {
            return Err(TtfError::UnsupportedCmapFormat(format));
        }
        let length = r.read_u16_be()?;
        let language = r.read_u16_be()?;
        let seg_count_x2 = r.read_u16_be()?;
        if seg_count_x2 == 0 || seg_count_x2 % 2 != 0 {
            return Err(TtfError::InvalidCmapData);
        }
        let seg_count = seg_count_x2 / 2;
        let search_range = r.read_u16_be()?;
        let entry_selector = r.read_u16_be()?;
        let range_shift = r.read_u16_be()?;

        let header_and_arrays = 16usize
            .checked_add((seg_count_x2 as usize).checked_mul(4).ok_or(TtfError::OffsetOverflow)?)
            .ok_or(TtfError::OffsetOverflow)?;
        if (length as usize) < header_and_arrays {
            return Err(TtfError::InvalidCmapData);
        }
        let subtable_end = offset
            .checked_add(length as usize)
            .ok_or(TtfError::OffsetOverflow)?;
        if subtable_end > data.len() {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed: length as usize,
                available: data.len(),
            });
        }

        let sc = seg_count as usize;
        let mut end_codes = Vec::with_capacity(sc);
        for _ in 0..sc {
            end_codes.push(r.read_u16_be()?);
        }
        let reserved_pad = r.read_u16_be()?;
        let mut start_codes = Vec::with_capacity(sc);
        for _ in 0..sc {
            start_codes.push(r.read_u16_be()?);
        }
        let mut id_deltas = Vec::with_capacity(sc);
        for _ in 0..sc {
            id_deltas.push(r.read_i16_be()?);
        }
        let mut id_range_offsets = Vec::with_capacity(sc);
        for _ in 0..sc {
            id_range_offsets.push(r.read_u16_be()?);
        }

        let glyph_array_bytes = (length as usize) - header_and_arrays;
        let glyph_count = glyph_array_bytes / 2;
        let mut glyph_id_array = Vec::with_capacity(glyph_count);
        for _ in 0..glyph_count {
            glyph_id_array.push(r.read_u16_be()?);
        }

        Ok(Self {
            length,
            language,
            seg_count,
            search_range,
            entry_selector,
            range_shift,
            end_codes,
            reserved_pad,
            start_codes,
            id_deltas,
            id_range_offsets,
            glyph_id_array,
        })
    }

    /// Looks up the glyph index for a Unicode codepoint using binary search.
    ///
    /// Returns `0` for missing glyphs or codepoints above `U+FFFF`.
    pub fn lookup(&self, codepoint: u32) -> u16 {
        if codepoint > 0xFFFF || self.end_codes.is_empty() {
            return 0;
        }
        let cp = codepoint as u16;
        // Binary search for the first segment with end_code >= cp.
        let mut low = 0usize;
        let mut high = self.end_codes.len();
        while low < high {
            let mid = low + (high - low) / 2;
            if self.end_codes[mid] < cp {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let i = low;
        if i >= self.end_codes.len() {
            return 0;
        }
        let start = self.start_codes[i];
        if cp < start {
            return 0;
        }
        let delta = self.id_deltas[i] as u16;
        let range_offset = self.id_range_offsets[i];
        if range_offset == 0 {
            cp.wrapping_add(delta)
        } else {
            if range_offset % 2 != 0 {
                return 0;
            }
            let words_from_entry = (range_offset / 2) as isize;
            let offset_in_seg = (cp - start) as isize;
            let dist_to_array = (self.seg_count as usize - i) as isize;
            let idx = words_from_entry + offset_in_seg - dist_to_array;
            if idx < 0 {
                return 0;
            }
            let Some(&glyph) = self.glyph_id_array.get(idx as usize) else {
                return 0;
            };
            if glyph == 0 {
                0
            } else {
                glyph.wrapping_add(delta)
            }
        }
    }

    /// Zero-allocation format 4 lookup operating directly on raw font bytes.
    ///
    /// Mirrors the `format == 4` path of `stbtt_FindGlyphIndex`.
    pub fn lookup_in_slice(data: &[u8], index_map: usize, codepoint: u32) -> u16 {
        if codepoint > 0xFFFF {
            return 0;
        }
        let Some(segcount_x2) = tt_ushort(data, index_map.saturating_add(6)) else {
            return 0;
        };
        if segcount_x2 == 0 || segcount_x2 % 2 != 0 {
            return 0;
        }
        let segcount = (segcount_x2 / 2) as usize;
        let end_count = match index_map.checked_add(14) {
            Some(v) => v,
            None => return 0,
        };
        let cp = codepoint as u16;

        // Binary search on endCount array directly in raw bytes.
        let mut low = 0usize;
        let mut high = segcount;
        while low < high {
            let mid = low + (high - low) / 2;
            let Some(end_val) = tt_ushort(data, end_count + mid * 2) else {
                return 0;
            };
            if end_val < cp {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let item = low;
        if item >= segcount {
            return 0;
        }

        let sc_x2 = segcount_x2 as usize;
        let start_base = match end_count.checked_add(sc_x2 + 2) {
            Some(v) => v,
            None => return 0,
        };
        let delta_base = match start_base.checked_add(sc_x2) {
            Some(v) => v,
            None => return 0,
        };
        let range_base = match delta_base.checked_add(sc_x2) {
            Some(v) => v,
            None => return 0,
        };

        let Some(start) = tt_ushort(data, start_base + item * 2) else {
            return 0;
        };
        if cp < start {
            return 0;
        }
        let Some(delta) = tt_short(data, delta_base + item * 2) else {
            return 0;
        };
        let range_entry_off = range_base + item * 2;
        let Some(range_offset) = tt_ushort(data, range_entry_off) else {
            return 0;
        };
        if range_offset == 0 {
            cp.wrapping_add(delta as u16)
        } else {
            let glyph_off = match range_entry_off
                .checked_add(range_offset as usize)
                .and_then(|o| o.checked_add((cp - start) as usize * 2))
            {
                Some(v) => v,
                None => return 0,
            };
            let Some(glyph) = tt_ushort(data, glyph_off) else {
                return 0;
            };
            if glyph == 0 {
                0
            } else {
                glyph.wrapping_add(delta as u16)
            }
        }
    }

    /// Collects all non-zero `(codepoint, glyph_index)` mappings in ascending order.
    pub fn collect_mappings(&self) -> Vec<(u32, u16)> {
        let mut out = Vec::new();
        for i in 0..self.end_codes.len() {
            let start = self.start_codes[i];
            let end = self.end_codes[i];
            if start == 0xFFFF && end == 0xFFFF {
                continue;
            }
            for cp in start..=end {
                let gid = self.lookup(cp as u32);
                if gid != 0 {
                    out.push((cp as u32, gid));
                }
            }
        }
        out
    }
}

/// Parsed `cmap` format 6 (Trimmed Table Mapping).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmapFormat6 {
    /// Subtable length in bytes.
    pub length: u16,
    /// Language field.
    pub language: u16,
    /// First mapped codepoint.
    pub first_code: u16,
    /// Number of consecutive codepoints in `glyph_id_array`.
    pub entry_count: u16,
    /// Contiguous glyph indices starting at `first_code`.
    pub glyph_id_array: Vec<u16>,
}

impl CmapFormat6 {
    /// Parses a `cmap` format 6 subtable starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, offset)?;
        let format = r.read_u16_be()?;
        if format != 6 {
            return Err(TtfError::UnsupportedCmapFormat(format));
        }
        let length = r.read_u16_be()?;
        let language = r.read_u16_be()?;
        let first_code = r.read_u16_be()?;
        let entry_count = r.read_u16_be()?;
        let needed = (entry_count as usize)
            .checked_mul(2)
            .ok_or(TtfError::OffsetOverflow)?;
        if r.remaining() < needed {
            return Err(TtfError::UnexpectedEof {
                offset: r.position(),
                needed,
                available: data.len(),
            });
        }
        let mut glyph_id_array = Vec::with_capacity(entry_count as usize);
        for _ in 0..entry_count {
            glyph_id_array.push(r.read_u16_be()?);
        }
        Ok(Self {
            length,
            language,
            first_code,
            entry_count,
            glyph_id_array,
        })
    }

    /// Looks up a glyph index for `codepoint`.
    #[inline]
    pub fn lookup(&self, codepoint: u32) -> u16 {
        let first = self.first_code as u32;
        if codepoint < first {
            return 0;
        }
        let idx = codepoint - first;
        if idx >= self.entry_count as u32 {
            return 0;
        }
        self.glyph_id_array.get(idx as usize).copied().unwrap_or(0)
    }
}

/// Sequential map group record shared by `cmap` formats 12 and 13.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CmapGroup {
    /// First Unicode codepoint in this group (inclusive).
    pub start_char_code: u32,
    /// Last Unicode codepoint in this group (inclusive).
    pub end_char_code: u32,
    /// Starting glyph index (format 12) or constant glyph index (format 13).
    pub start_glyph_id: u32,
}

/// Parsed `cmap` format 12 (Segmented Coverage, full Unicode repertoire).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmapFormat12 {
    /// Reserved field (must be `0`).
    pub reserved: u16,
    /// Total subtable length in bytes.
    pub length: u32,
    /// Language field.
    pub language: u32,
    /// Number of sequential map groups.
    pub num_groups: u32,
    /// Sorted, non-overlapping mapping groups.
    pub groups: Vec<CmapGroup>,
}

impl CmapFormat12 {
    /// Parses a `cmap` format 12 subtable starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let (reserved, length, language, num_groups, groups) = parse_grouped_cmap(data, offset, 12)?;
        Ok(Self {
            reserved,
            length,
            language,
            num_groups,
            groups,
        })
    }

    /// Looks up the glyph index for any Unicode codepoint using binary search.
    pub fn lookup(&self, codepoint: u32) -> u16 {
        let mut low = 0usize;
        let mut high = self.groups.len();
        while low < high {
            let mid = low + (high - low) / 2;
            let g = self.groups[mid];
            if codepoint < g.start_char_code {
                high = mid;
            } else if codepoint > g.end_char_code {
                low = mid + 1;
            } else {
                let gid = g.start_glyph_id.saturating_add(codepoint - g.start_char_code);
                return u16::try_from(gid).unwrap_or(0);
            }
        }
        0
    }

    /// Zero-allocation format 12 lookup operating directly on raw font bytes.
    ///
    /// Mirrors the `format == 12` path of `stbtt_FindGlyphIndex`.
    #[inline]
    pub fn lookup_in_slice(data: &[u8], index_map: usize, codepoint: u32) -> u16 {
        lookup_grouped_cmap_in_slice(data, index_map, codepoint, false)
    }
}

/// Parsed `cmap` format 13 (Many-to-One Range Mappings).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmapFormat13 {
    /// Reserved field (must be `0`).
    pub reserved: u16,
    /// Total subtable length in bytes.
    pub length: u32,
    /// Language field.
    pub language: u32,
    /// Number of constant map groups.
    pub num_groups: u32,
    /// Sorted, non-overlapping constant mapping groups.
    pub groups: Vec<CmapGroup>,
}

impl CmapFormat13 {
    /// Parses a `cmap` format 13 subtable starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let (reserved, length, language, num_groups, groups) = parse_grouped_cmap(data, offset, 13)?;
        Ok(Self {
            reserved,
            length,
            language,
            num_groups,
            groups,
        })
    }

    /// Looks up the glyph index for any Unicode codepoint using binary search.
    pub fn lookup(&self, codepoint: u32) -> u16 {
        let mut low = 0usize;
        let mut high = self.groups.len();
        while low < high {
            let mid = low + (high - low) / 2;
            let g = self.groups[mid];
            if codepoint < g.start_char_code {
                high = mid;
            } else if codepoint > g.end_char_code {
                low = mid + 1;
            } else {
                return u16::try_from(g.start_glyph_id).unwrap_or(0);
            }
        }
        0
    }

    /// Zero-allocation format 13 lookup operating directly on raw font bytes.
    #[inline]
    pub fn lookup_in_slice(data: &[u8], index_map: usize, codepoint: u32) -> u16 {
        lookup_grouped_cmap_in_slice(data, index_map, codepoint, true)
    }
}

fn parse_grouped_cmap(
    data: &[u8],
    offset: usize,
    expected_format: u16,
) -> Result<(u16, u32, u32, u32, Vec<CmapGroup>), TtfError> {
    let mut r = ByteReader::at(data, offset)?;
    let format = r.read_u16_be()?;
    if format != expected_format {
        return Err(TtfError::UnsupportedCmapFormat(format));
    }
    let reserved = r.read_u16_be()?;
    let length = r.read_u32_be()?;
    let language = r.read_u32_be()?;
    let num_groups = r.read_u32_be()?;
    let groups_bytes = (num_groups as usize)
        .checked_mul(12)
        .ok_or(TtfError::OffsetOverflow)?;
    if r.remaining() < groups_bytes {
        return Err(TtfError::UnexpectedEof {
            offset: r.position(),
            needed: groups_bytes,
            available: data.len(),
        });
    }
    let mut groups = Vec::with_capacity(num_groups as usize);
    for _ in 0..num_groups {
        let start_char_code = r.read_u32_be()?;
        let end_char_code = r.read_u32_be()?;
        let start_glyph_id = r.read_u32_be()?;
        if end_char_code < start_char_code {
            return Err(TtfError::InvalidCmapData);
        }
        groups.push(CmapGroup {
            start_char_code,
            end_char_code,
            start_glyph_id,
        });
    }
    Ok((reserved, length, language, num_groups, groups))
}

fn lookup_grouped_cmap_in_slice(
    data: &[u8],
    index_map: usize,
    codepoint: u32,
    many_to_one: bool,
) -> u16 {
    let Some(ngroups) = tt_ulong(data, index_map.saturating_add(12)) else {
        return 0;
    };
    let mut low = 0u32;
    let mut high = ngroups;
    let groups_base = match index_map.checked_add(16) {
        Some(v) => v,
        None => return 0,
    };
    while low < high {
        let mid = low + ((high - low) >> 1);
        let Some(rec) = groups_base.checked_add((mid as usize).saturating_mul(12)) else {
            return 0;
        };
        let (Some(start_char), Some(end_char)) = (tt_ulong(data, rec), tt_ulong(data, rec + 4))
        else {
            return 0;
        };
        if codepoint < start_char {
            high = mid;
        } else if codepoint > end_char {
            low = mid + 1;
        } else {
            let Some(start_glyph) = tt_ulong(data, rec + 8) else {
                return 0;
            };
            let gid = if many_to_one {
                start_glyph
            } else {
                start_glyph.saturating_add(codepoint - start_char)
            };
            return u16::try_from(gid).unwrap_or(0);
        }
    }
    0
}

/// Owned representation of any supported `cmap` subtable format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CmapSubtable {
    /// Format 0 byte encoding table.
    Format0(CmapFormat0),
    /// Format 4 segment mapping table (BMP).
    Format4(CmapFormat4),
    /// Format 6 trimmed table mapping.
    Format6(CmapFormat6),
    /// Format 12 segmented coverage table (full Unicode).
    Format12(CmapFormat12),
    /// Format 13 many-to-one range table.
    Format13(CmapFormat13),
}

impl CmapSubtable {
    /// Parses a `cmap` subtable at `offset`, dispatching on its format field.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let format = tt_ushort(data, offset).ok_or(TtfError::UnexpectedEof {
            offset,
            needed: 2,
            available: data.len(),
        })?;
        match format {
            0 => Ok(Self::Format0(CmapFormat0::parse(data, offset)?)),
            4 => Ok(Self::Format4(CmapFormat4::parse(data, offset)?)),
            6 => Ok(Self::Format6(CmapFormat6::parse(data, offset)?)),
            12 => Ok(Self::Format12(CmapFormat12::parse(data, offset)?)),
            13 => Ok(Self::Format13(CmapFormat13::parse(data, offset)?)),
            other => Err(TtfError::UnsupportedCmapFormat(other)),
        }
    }

    /// Looks up a glyph index for `codepoint`.
    pub fn lookup(&self, codepoint: u32) -> u16 {
        match self {
            Self::Format0(t) => t.lookup(codepoint),
            Self::Format4(t) => t.lookup(codepoint),
            Self::Format6(t) => t.lookup(codepoint),
            Self::Format12(t) => t.lookup(codepoint),
            Self::Format13(t) => t.lookup(codepoint),
        }
    }
}

/// Zero-allocation glyph index lookup matching `stbtt_FindGlyphIndex`.
///
/// Dispatches across `cmap` formats 0, 4, 6, 12, and 13. Returns `0` (`.notdef`)
/// if the codepoint is unmapped or the subtable is malformed.
pub fn get_glyph_index(data: &[u8], font: &FontInfo, codepoint: u32) -> u16 {
    let index_map = font.index_map;
    let Some(format) = tt_ushort(data, index_map) else {
        return 0;
    };
    match format {
        0 => {
            if codepoint < 256 {
                let Some(bytes) = tt_ushort(data, index_map + 2) else {
                    return 0;
                };
                if codepoint < bytes as u32 {
                    return tt_byte(data, index_map + 6 + codepoint as usize).unwrap_or(0) as u16;
                }
            }
            0
        }
        6 => {
            let Some(first) = tt_ushort(data, index_map + 6) else {
                return 0;
            };
            let Some(count) = tt_ushort(data, index_map + 8) else {
                return 0;
            };
            if codepoint >= first as u32 && codepoint < (first as u32 + count as u32) {
                tt_ushort(data, index_map + 10 + (codepoint - first as u32) as usize * 2)
                    .unwrap_or(0)
            } else {
                0
            }
        }
        4 => CmapFormat4::lookup_in_slice(data, index_map, codepoint),
        12 => CmapFormat12::lookup_in_slice(data, index_map, codepoint),
        13 => CmapFormat13::lookup_in_slice(data, index_map, codepoint),
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// loca table
// ---------------------------------------------------------------------------

/// Offset encoding used by the `loca` table (`head.indexToLocFormat`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LocaFormat {
    /// 16-bit offsets stored divided by 2 (`indexToLocFormat == 0`).
    Short,
    /// 32-bit byte offsets (`indexToLocFormat == 1`).
    Long,
}

impl LocaFormat {
    /// Converts `head.indexToLocFormat` into a [`LocaFormat`].
    #[inline]
    pub const fn from_head(index_to_loc_format: i16) -> Result<Self, TtfError> {
        match index_to_loc_format {
            0 => Ok(Self::Short),
            1 => Ok(Self::Long),
            other => Err(TtfError::InvalidLocaFormat(other)),
        }
    }

    /// Byte size of each `loca` offset entry.
    #[inline]
    pub const fn entry_size(self) -> usize {
        match self {
            Self::Short => 2,
            Self::Long => 4,
        }
    }
}

/// Parsed `loca` (Index to Location) table mapping glyph indices to `glyf` byte ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocaTable {
    /// Encoding format used in the source file.
    pub format: LocaFormat,
    /// Number of glyphs (`offsets.len() == num_glyphs + 1`).
    pub num_glyphs: u16,
    /// Byte offsets relative to the beginning of the `glyf` table.
    pub offsets: Vec<u32>,
}

impl LocaTable {
    /// Parses a `loca` table starting at `loca_offset` within `data`.
    pub fn parse(
        data: &[u8],
        loca_offset: usize,
        num_glyphs: u16,
        index_to_loc_format: i16,
    ) -> Result<Self, TtfError> {
        let format = LocaFormat::from_head(index_to_loc_format)?;
        let count = (num_glyphs as usize)
            .checked_add(1)
            .ok_or(TtfError::OffsetOverflow)?;
        let needed = count
            .checked_mul(format.entry_size())
            .ok_or(TtfError::OffsetOverflow)?;
        let mut r = ByteReader::at(data, loca_offset)?;
        if r.remaining() < needed {
            return Err(TtfError::UnexpectedEof {
                offset: loca_offset,
                needed,
                available: data.len(),
            });
        }

        let mut offsets = Vec::with_capacity(count);
        match format {
            LocaFormat::Short => {
                for _ in 0..count {
                    offsets.push((r.read_u16_be()? as u32) * 2);
                }
            }
            LocaFormat::Long => {
                for _ in 0..count {
                    offsets.push(r.read_u32_be()?);
                }
            }
        }

        for glyph_index in 0..num_glyphs {
            let start = offsets[glyph_index as usize];
            let end = offsets[glyph_index as usize + 1];
            if start > end {
                return Err(TtfError::InvalidLocaOffset {
                    glyph_index,
                    start,
                    end,
                });
            }
        }

        Ok(Self {
            format,
            num_glyphs,
            offsets,
        })
    }

    /// Returns the `glyf`-relative `(start, end)` byte offsets for `glyph_index`.
    #[inline]
    pub fn glyph_offsets(&self, glyph_index: u16) -> Option<(u32, u32)> {
        if glyph_index >= self.num_glyphs {
            return None;
        }
        let i = glyph_index as usize;
        Some((self.offsets[i], self.offsets[i + 1]))
    }

    /// Returns the `glyf`-relative byte range for a non-empty glyph, or `None`
    /// if the glyph is empty or out of range.
    #[inline]
    pub fn glyph_range(&self, glyph_index: u16) -> Option<Range<usize>> {
        let (start, end) = self.glyph_offsets(glyph_index)?;
        if start >= end {
            return None;
        }
        Some(start as usize..end as usize)
    }

    /// Returns `true` if `glyph_index` has zero outline bytes in `glyf`.
    #[inline]
    pub fn is_empty_glyph(&self, glyph_index: u16) -> bool {
        match self.glyph_offsets(glyph_index) {
            Some((start, end)) => start == end,
            None => true,
        }
    }
}

/// Zero-alloc lookup of a glyph's absolute file offset inside `glyf`.
///
/// Mirrors `stbtt__GetGlyfOffset`. Returns `None` for out-of-range glyph
/// indices, empty glyphs (`g1 == g2`), or fonts without a `glyf` table.
pub fn get_glyf_offset(data: &[u8], font: &FontInfo, glyph_index: u16) -> Option<usize> {
    if glyph_index >= font.num_glyphs || font.glyf_offset.is_none() || font.loca_offset.is_none() {
        return None;
    }
    let loca = font.loca_offset?;
    let glyf = font.glyf_offset?;
    let idx = glyph_index as usize;

    let (g1, g2) = if font.index_to_loc_format == 0 {
        let off = loca.checked_add(idx.checked_mul(2)?)?;
        let a = (tt_ushort(data, off)? as usize) * 2;
        let b = (tt_ushort(data, off + 2)? as usize) * 2;
        (a, b)
    } else if font.index_to_loc_format == 1 {
        let off = loca.checked_add(idx.checked_mul(4)?)?;
        let a = tt_ulong(data, off)? as usize;
        let b = tt_ulong(data, off + 4)? as usize;
        (a, b)
    } else {
        return None;
    };

    if g1 == g2 || g1 > g2 {
        return None;
    }
    let abs_start = glyf.checked_add(g1)?;
    let abs_end = glyf.checked_add(g2)?;
    if abs_end > data.len() {
        return None;
    }
    Some(abs_start)
}

// ---------------------------------------------------------------------------
// glyf header & compound component header
// ---------------------------------------------------------------------------

/// Ten-byte header at the start of every non-empty glyph in the `glyf` table.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GlyfHeader {
    /// Positive or zero for simple glyphs; negative (`-1`) for compound glyphs.
    pub number_of_contours: i16,
    /// Minimum X coordinate in FUnits.
    pub x_min: i16,
    /// Minimum Y coordinate in FUnits.
    pub y_min: i16,
    /// Maximum X coordinate in FUnits.
    pub x_max: i16,
    /// Maximum Y coordinate in FUnits.
    pub y_max: i16,
}

impl GlyfHeader {
    /// Parses a `glyf` header starting at `offset` within `data`.
    pub fn parse(data: &[u8], offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, offset)?;
        if r.remaining() < GLYF_HEADER_SIZE {
            return Err(TtfError::UnexpectedEof {
                offset,
                needed: GLYF_HEADER_SIZE,
                available: data.len(),
            });
        }
        Ok(Self {
            number_of_contours: r.read_i16_be()?,
            x_min: r.read_i16_be()?,
            y_min: r.read_i16_be()?,
            x_max: r.read_i16_be()?,
            y_max: r.read_i16_be()?,
        })
    }

    /// Returns `true` if this glyph is a simple outline glyph (`>= 0` contours).
    #[inline]
    pub const fn is_simple(&self) -> bool {
        self.number_of_contours >= 0
    }

    /// Returns `true` if this glyph is a compound glyph (`< 0` contours).
    #[inline]
    pub const fn is_compound(&self) -> bool {
        self.number_of_contours < 0
    }

    /// Returns `true` if the glyph contains zero contours.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.number_of_contours == 0
    }

    /// Returns the glyph bounding box in FUnits.
    #[inline]
    pub const fn bounding_box(&self) -> FontBox {
        FontBox {
            x0: self.x_min,
            y0: self.y_min,
            x1: self.x_max,
            y1: self.y_max,
        }
    }

    /// Glyph width in FUnits (`x_max - x_min`).
    #[inline]
    pub const fn width(&self) -> i32 {
        self.x_max as i32 - self.x_min as i32
    }

    /// Glyph height in FUnits (`y_max - y_min`).
    #[inline]
    pub const fn height(&self) -> i32 {
        self.y_max as i32 - self.y_min as i32
    }
}

/// Decoded component header from a compound `glyf` entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CompoundGlyphComponent {
    /// Raw component flag bits (see [`compound_flags`]).
    pub flags: u16,
    /// Glyph index of the referenced component.
    pub glyph_index: u16,
    /// First argument (X offset or parent point index).
    pub arg1: i16,
    /// Second argument (Y offset or component point index).
    pub arg2: i16,
    /// 2x2 transformation matrix in F2Dot14 `[a, b, c, d]` (identity is `[16384, 0, 0, 16384]`).
    pub matrix_f2dot14: [i16; 4],
}

impl CompoundGlyphComponent {
    /// Returns `true` if `MORE_COMPONENTS` is set.
    #[inline]
    pub const fn has_more(&self) -> bool {
        (self.flags & compound_flags::MORE_COMPONENTS) != 0
    }

    /// Returns `true` if `arg1` and `arg2` are XY translation offsets.
    #[inline]
    pub const fn args_are_xy(&self) -> bool {
        (self.flags & compound_flags::ARGS_ARE_XY_VALUES) != 0
    }

    /// Returns the transformation matrix converted to `f32`.
    #[inline]
    pub fn matrix_f32(&self) -> [f32; 4] {
        [
            f2dot14_to_f32(self.matrix_f2dot14[0]),
            f2dot14_to_f32(self.matrix_f2dot14[1]),
            f2dot14_to_f32(self.matrix_f2dot14[2]),
            f2dot14_to_f32(self.matrix_f2dot14[3]),
        ]
    }
}

/// Parses all component headers from a compound glyph starting at `glyf_entry_offset`.
pub fn parse_compound_components(
    data: &[u8],
    glyf_entry_offset: usize,
) -> Result<Vec<CompoundGlyphComponent>, TtfError> {
    let header = GlyfHeader::parse(data, glyf_entry_offset)?;
    if !header.is_compound() {
        return Ok(Vec::new());
    }
    let mut r = ByteReader::at(data, glyf_entry_offset + GLYF_HEADER_SIZE)?;
    let mut components = Vec::new();
    loop {
        let flags = r.read_u16_be()?;
        let glyph_index = r.read_u16_be()?;

        let (arg1, arg2) = if (flags & compound_flags::ARG_1_AND_2_ARE_WORDS) != 0 {
            if (flags & compound_flags::ARGS_ARE_XY_VALUES) != 0 {
                (r.read_i16_be()?, r.read_i16_be()?)
            } else {
                (r.read_u16_be()? as i16, r.read_u16_be()? as i16)
            }
        } else if (flags & compound_flags::ARGS_ARE_XY_VALUES) != 0 {
            (r.read_i8()? as i16, r.read_i8()? as i16)
        } else {
            (r.read_u8()? as i16, r.read_u8()? as i16)
        };

        let scale_bits = flags
            & (compound_flags::WE_HAVE_A_SCALE
                | compound_flags::WE_HAVE_AN_X_AND_Y_SCALE
                | compound_flags::WE_HAVE_A_TWO_BY_TWO);
        let matrix_f2dot14 = match scale_bits {
            0 => [16384, 0, 0, 16384],
            compound_flags::WE_HAVE_A_SCALE => {
                let s = r.read_f2dot14()?;
                [s, 0, 0, s]
            }
            compound_flags::WE_HAVE_AN_X_AND_Y_SCALE => {
                let sx = r.read_f2dot14()?;
                let sy = r.read_f2dot14()?;
                [sx, 0, 0, sy]
            }
            compound_flags::WE_HAVE_A_TWO_BY_TWO => {
                let a = r.read_f2dot14()?;
                let b = r.read_f2dot14()?;
                let c = r.read_f2dot14()?;
                let d = r.read_f2dot14()?;
                [a, b, c, d]
            }
            _ => return Err(TtfError::InvalidCompoundFlags(flags)),
        };

        let more = (flags & compound_flags::MORE_COMPONENTS) != 0;
        components.push(CompoundGlyphComponent {
            flags,
            glyph_index,
            arg1,
            arg2,
            matrix_f2dot14,
        });
        if !more {
            break;
        }
    }
    Ok(components)
}

/// Returns the bounding box of `glyph_index`, mirroring `stbtt_GetGlyphBox`.
pub fn get_glyph_box(data: &[u8], font: &FontInfo, glyph_index: u16) -> Option<FontBox> {
    let off = get_glyf_offset(data, font, glyph_index)?;
    GlyfHeader::parse(data, off).ok().map(|h| h.bounding_box())
}

/// Returns `true` if `glyph_index` has no contours in `glyf`.
///
/// Mirrors `stbtt_IsGlyphEmpty`.
pub fn is_glyph_empty(data: &[u8], font: &FontInfo, glyph_index: u16) -> bool {
    let Some(off) = get_glyf_offset(data, font, glyph_index) else {
        return true;
    };
    match tt_short(data, off) {
        Some(contours) => contours == 0,
        None => true,
    }
}

/// Returns combined horizontal metrics and outline box for `glyph_index`.
pub fn get_glyph_metrics(data: &[u8], font: &FontInfo, glyph_index: u16) -> Option<GlyphMetrics> {
    let h = get_glyph_h_metrics(data, font, glyph_index)?;
    if let Some(off) = get_glyf_offset(data, font, glyph_index) {
        if let Ok(hdr) = GlyfHeader::parse(data, off) {
            return Some(GlyphMetrics {
                advance_width: h.advance_width,
                left_side_bearing: h.left_side_bearing,
                bounds: hdr.bounding_box(),
                has_outline: !hdr.is_empty(),
                is_compound: hdr.is_compound(),
                number_of_contours: hdr.number_of_contours,
            });
        }
    }
    Some(GlyphMetrics {
        advance_width: h.advance_width,
        left_side_bearing: h.left_side_bearing,
        bounds: FontBox::default(),
        has_outline: false,
        is_compound: false,
        number_of_contours: 0,
    })
}

// ---------------------------------------------------------------------------
// kern table
// ---------------------------------------------------------------------------

/// A single format 0 kerning pair record (`left`, `right`, `value`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KernPair {
    /// Left glyph index.
    pub left: u16,
    /// Right glyph index.
    pub right: u16,
    /// Kerning adjustment in FUnits (negative pulls glyphs closer).
    pub value: i16,
}

impl KernPair {
    /// Packs `(left, right)` into a sortable `u32` key matching `imstb_truetype.h`.
    #[inline]
    pub const fn key(self) -> u32 {
        ((self.left as u32) << 16) | (self.right as u32)
    }
}

/// Header of a `kern` subtable (6 bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KernSubtableHeader {
    /// Subtable version (usually `0`).
    pub version: u16,
    /// Total length of the subtable in bytes, including this 6-byte header.
    pub length: u16,
    /// Coverage bitfield (format in high byte, flags in low byte).
    pub coverage: u16,
}

impl KernSubtableHeader {
    /// Returns the subtable format number (`coverage >> 8`).
    #[inline]
    pub const fn format(&self) -> u8 {
        (self.coverage >> 8) as u8
    }

    /// Returns `true` if the subtable contains horizontal kerning values.
    #[inline]
    pub const fn is_horizontal(&self) -> bool {
        (self.coverage & 0x0001) != 0
    }

    /// Returns `true` if the subtable stores minimum values instead of adjustments.
    #[inline]
    pub const fn is_minimum(&self) -> bool {
        (self.coverage & 0x0002) != 0
    }

    /// Returns `true` if the subtable is cross-stream kerning.
    #[inline]
    pub const fn is_cross_stream(&self) -> bool {
        (self.coverage & 0x0004) != 0
    }

    /// Returns `true` if the subtable overrides accumulated kerning values.
    #[inline]
    pub const fn is_override(&self) -> bool {
        (self.coverage & 0x0008) != 0
    }

    /// Returns `true` if this is a standard horizontal format 0 kerning subtable.
    #[inline]
    pub const fn is_format0_horizontal(&self) -> bool {
        self.format() == 0 && self.is_horizontal() && !self.is_minimum() && !self.is_cross_stream()
    }
}

/// Parsed `kern` format 0 subtable (ordered list of glyph pairs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernFormat0 {
    /// Raw subtable header.
    pub header: KernSubtableHeader,
    /// Number of kerning pairs.
    pub n_pairs: u16,
    /// Binary search range hint.
    pub search_range: u16,
    /// Binary search selector hint.
    pub entry_selector: u16,
    /// Binary search shift hint.
    pub range_shift: u16,
    /// Sorted kerning pairs.
    pub pairs: Vec<KernPair>,
}

impl KernFormat0 {
    /// Binary-searches the sorted pairs for `(left, right)`.
    pub fn lookup(&self, left: u16, right: u16) -> Option<i16> {
        let needle = ((left as u32) << 16) | (right as u32);
        let mut l = 0usize;
        let mut r = self.pairs.len();
        while l < r {
            let m = l + (r - l) / 2;
            let straw = self.pairs[m].key();
            if needle < straw {
                r = m;
            } else if needle > straw {
                l = m + 1;
            } else {
                return Some(self.pairs[m].value);
            }
        }
        None
    }
}

/// Parsed legacy `kern` table containing all horizontal format 0 subtables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernTable {
    /// Table version (usually `0`).
    pub version: u16,
    /// Total number of subtables reported in the header.
    pub n_tables: u16,
    /// Parsed horizontal format 0 subtables.
    pub subtables: Vec<KernFormat0>,
}

impl KernTable {
    /// Parses a `kern` table starting at `kern_offset` within `data`.
    pub fn parse(data: &[u8], kern_offset: usize) -> Result<Self, TtfError> {
        let mut r = ByteReader::at(data, kern_offset)?;
        if r.remaining() < KERN_HEADER_SIZE {
            return Err(TtfError::UnexpectedEof {
                offset: kern_offset,
                needed: KERN_HEADER_SIZE,
                available: data.len(),
            });
        }
        let version = r.read_u16_be()?;
        let n_tables = r.read_u16_be()?;

        let mut subtables = Vec::new();
        for _ in 0..n_tables {
            let sub_start = r.position();
            if r.remaining() < KERN_SUBTABLE_HEADER_SIZE {
                return Err(TtfError::UnexpectedEof {
                    offset: sub_start,
                    needed: KERN_SUBTABLE_HEADER_SIZE,
                    available: data.len(),
                });
            }
            let header = KernSubtableHeader {
                version: r.read_u16_be()?,
                length: r.read_u16_be()?,
                coverage: r.read_u16_be()?,
            };
            if (header.length as usize) < KERN_SUBTABLE_HEADER_SIZE {
                return Err(TtfError::InvalidKernData);
            }
            let next_sub = sub_start
                .checked_add(header.length as usize)
                .ok_or(TtfError::OffsetOverflow)?;
            if next_sub > data.len() {
                return Err(TtfError::UnexpectedEof {
                    offset: sub_start,
                    needed: header.length as usize,
                    available: data.len(),
                });
            }

            if header.is_format0_horizontal() {
                if (header.length as usize) < KERN_SUBTABLE_HEADER_SIZE + 8 {
                    return Err(TtfError::InvalidKernData);
                }
                let n_pairs = r.read_u16_be()?;
                let search_range = r.read_u16_be()?;
                let entry_selector = r.read_u16_be()?;
                let range_shift = r.read_u16_be()?;
                let pairs_bytes = (n_pairs as usize)
                    .checked_mul(KERN_PAIR_SIZE)
                    .ok_or(TtfError::OffsetOverflow)?;
                if r.position()
                    .checked_add(pairs_bytes)
                    .is_none_or(|end| end > next_sub)
                {
                    return Err(TtfError::InvalidKernData);
                }
                let mut pairs = Vec::with_capacity(n_pairs as usize);
                for _ in 0..n_pairs {
                    pairs.push(KernPair {
                        left: r.read_u16_be()?,
                        right: r.read_u16_be()?,
                        value: r.read_i16_be()?,
                    });
                }
                subtables.push(KernFormat0 {
                    header,
                    n_pairs,
                    search_range,
                    entry_selector,
                    range_shift,
                    pairs,
                });
            }

            r.seek(next_sub)?;
        }

        Ok(Self {
            version,
            n_tables,
            subtables,
        })
    }

    /// Computes the accumulated kerning advance for `(left, right)`.
    pub fn lookup(&self, left: u16, right: u16) -> i32 {
        let mut total: i32 = 0;
        for sub in &self.subtables {
            if let Some(val) = sub.lookup(left, right) {
                if sub.header.is_override() {
                    total = val as i32;
                } else {
                    total += val as i32;
                }
            }
        }
        total
    }
}

/// Zero-allocation kerning lookup matching `stbtt__GetGlyphKernInfoAdvance`.
///
/// Searches the font's `kern` table (format 0 horizontal subtables). Returns
/// `0` when the font has no `kern` table or no matching pair exists.
pub fn get_kern_advance(data: &[u8], font: &FontInfo, glyph1: u16, glyph2: u16) -> i32 {
    let Some(kern) = font.kern_offset else {
        return 0;
    };
    let Some(n_tables) = tt_ushort(data, kern.saturating_add(2)) else {
        return 0;
    };
    if n_tables == 0 {
        return 0;
    }

    let needle = ((glyph1 as u32) << 16) | (glyph2 as u32);
    let mut sub = match kern.checked_add(KERN_HEADER_SIZE) {
        Some(v) => v,
        None => return 0,
    };
    let mut total: i32 = 0;

    for _ in 0..n_tables {
        let (Some(length), Some(coverage)) = (tt_ushort(data, sub + 2), tt_ushort(data, sub + 4))
        else {
            break;
        };
        if (length as usize) < KERN_SUBTABLE_HEADER_SIZE {
            break;
        }
        let next_sub = match sub.checked_add(length as usize) {
            Some(v) if v <= data.len() => v,
            _ => break,
        };
        let header = KernSubtableHeader {
            version: tt_ushort(data, sub).unwrap_or(0),
            length,
            coverage,
        };
        if header.is_format0_horizontal() && (length as usize) >= KERN_SUBTABLE_HEADER_SIZE + 8 {
            let n_pairs = tt_ushort(data, sub + 6).unwrap_or(0) as usize;
            let pairs_base = sub + 14;
            if pairs_base
                .checked_add(n_pairs.saturating_mul(KERN_PAIR_SIZE))
                .is_some_and(|end| end <= next_sub)
            {
                let mut l = 0usize;
                let mut r = n_pairs;
                while l < r {
                    let m = l + (r - l) / 2;
                    let entry = pairs_base + m * KERN_PAIR_SIZE;
                    let Some(straw) = tt_ulong(data, entry) else {
                        break;
                    };
                    if needle < straw {
                        r = m;
                    } else if needle > straw {
                        l = m + 1;
                    } else {
                        let val = tt_short(data, entry + 4).unwrap_or(0) as i32;
                        if header.is_override() {
                            total = val;
                        } else {
                            total += val;
                        }
                        break;
                    }
                }
            }
        }
        sub = next_sub;
    }

    total
}

// ---------------------------------------------------------------------------
// FontInfo facade (mirrors stbtt_fontinfo)
// ---------------------------------------------------------------------------

/// Cached table offsets and header parameters mirroring `stbtt_fontinfo`.
///
/// Holds no borrowed reference to the font byte slice; pass the original
/// `&[u8]` to query methods for zero-allocation table lookups.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FontInfo {
    /// Byte offset of the SFNT offset table inside the font buffer.
    pub font_start: usize,
    /// Total number of glyphs from `maxp.numGlyphs`.
    pub num_glyphs: u16,
    /// Units per em from `head.unitsPerEm`.
    pub units_per_em: u16,
    /// Number of full horizontal metric entries from `hhea.numberOfHMetrics`.
    pub num_hmetrics: u16,
    /// Offset encoding format from `head.indexToLocFormat` (`0` = short, `1` = long).
    pub index_to_loc_format: i16,
    /// Byte offset of the `head` table.
    pub head_offset: usize,
    /// Byte offset of the `hhea` table.
    pub hhea_offset: usize,
    /// Byte offset of the `hmtx` table.
    pub hmtx_offset: usize,
    /// Byte offset of the `cmap` table.
    pub cmap_offset: usize,
    /// Byte offset of the selected `cmap` encoding subtable.
    pub index_map: usize,
    /// Byte offset of the `loca` table (absent in CFF fonts).
    pub loca_offset: Option<usize>,
    /// Byte offset of the `glyf` table (absent in CFF fonts).
    pub glyf_offset: Option<usize>,
    /// Byte offset of the optional `kern` table.
    pub kern_offset: Option<usize>,
    /// Byte offset of the optional `GPOS` table.
    pub gpos_offset: Option<usize>,
}

impl FontInfo {
    /// Initializes a [`FontInfo`] for the SFNT font starting at `font_offset`.
    ///
    /// Mirrors `stbtt_InitFont_internal`.
    pub fn init(data: &[u8], font_offset: usize) -> Result<Self, TtfError> {
        let dir = FontDirectory::parse(data, font_offset)?;

        let head_rec = dir.require(data, TableTag::HEAD)?;
        let hhea_rec = dir.require(data, TableTag::HHEA)?;
        let maxp_rec = dir.require(data, TableTag::MAXP)?;
        let hmtx_rec = dir.require(data, TableTag::HMTX)?;
        let cmap_rec = dir.require(data, TableTag::CMAP)?;

        let head_offset = head_rec.offset as usize;
        let hhea_offset = hhea_rec.offset as usize;
        let maxp_offset = maxp_rec.offset as usize;
        let hmtx_offset = hmtx_rec.offset as usize;
        let cmap_offset = cmap_rec.offset as usize;

        let head = HeadTable::parse(data, head_offset)?;
        let hhea = HheaTable::parse(data, hhea_offset)?;
        let maxp = MaxpTable::parse(data, maxp_offset)?;

        if hhea.number_of_hmetrics == 0 || hhea.number_of_hmetrics > maxp.num_glyphs {
            return Err(TtfError::InvalidHMetricsCount {
                hmetrics: hhea.number_of_hmetrics,
                num_glyphs: maxp.num_glyphs,
            });
        }

        let cmap_header = CmapHeader::parse(data, cmap_offset)?;
        let index_map = cmap_header
            .best_subtable_offset(cmap_offset)
            .ok_or(TtfError::NoSupportedCmap)?;
        if index_map.checked_add(2).is_none_or(|end| end > data.len()) {
            return Err(TtfError::InvalidCmapData);
        }

        let loca_offset = dir
            .find(TableTag::LOCA)
            .filter(|rec| rec.byte_range(data.len()).is_some())
            .map(|rec| rec.offset as usize);
        let glyf_offset = dir
            .find(TableTag::GLYF)
            .filter(|rec| rec.byte_range(data.len()).is_some())
            .map(|rec| rec.offset as usize);
        let kern_offset = dir
            .find(TableTag::KERN)
            .filter(|rec| rec.byte_range(data.len()).is_some())
            .map(|rec| rec.offset as usize);
        let gpos_offset = dir
            .find(TableTag::GPOS)
            .filter(|rec| rec.byte_range(data.len()).is_some())
            .map(|rec| rec.offset as usize);

        Ok(Self {
            font_start: font_offset,
            num_glyphs: maxp.num_glyphs,
            units_per_em: head.units_per_em,
            num_hmetrics: hhea.number_of_hmetrics,
            index_to_loc_format: head.index_to_loc_format,
            head_offset,
            hhea_offset,
            hmtx_offset,
            cmap_offset,
            index_map,
            loca_offset,
            glyf_offset,
            kern_offset,
            gpos_offset,
        })
    }

    /// Initializes a [`FontInfo`] for font `font_index` inside a single font or TTC.
    pub fn init_for_index(data: &[u8], font_index: usize) -> Result<Self, TtfError> {
        let count = get_number_of_fonts(data);
        if count == 0 {
            let sig = tt_ulong(data, 0).unwrap_or(0);
            return Err(TtfError::InvalidSignature(sig));
        }
        let offset = get_font_offset_for_index(data, font_index).ok_or(
            TtfError::FontIndexOutOfRange {
                index: font_index,
                count,
            },
        )?;
        Self::init(data, offset)
    }

    /// Parses and returns the `head` table.
    #[inline]
    pub fn head(&self, data: &[u8]) -> Result<HeadTable, TtfError> {
        HeadTable::parse(data, self.head_offset)
    }

    /// Parses and returns the `hhea` table.
    #[inline]
    pub fn hhea(&self, data: &[u8]) -> Result<HheaTable, TtfError> {
        HheaTable::parse(data, self.hhea_offset)
    }

    /// Returns vertical metrics (`ascent`, `descent`, `line_gap`).
    #[inline]
    pub fn get_font_v_metrics(&self, data: &[u8]) -> Option<FontVMetrics> {
        Some(FontVMetrics {
            ascent: tt_short(data, self.hhea_offset + 4)?,
            descent: tt_short(data, self.hhea_offset + 6)?,
            line_gap: tt_short(data, self.hhea_offset + 8)?,
        })
    }

    /// Returns the font-wide bounding box from `head`.
    #[inline]
    pub fn get_font_bounding_box(&self, data: &[u8]) -> Option<FontBox> {
        Some(FontBox {
            x0: tt_short(data, self.head_offset + 36)?,
            y0: tt_short(data, self.head_offset + 38)?,
            x1: tt_short(data, self.head_offset + 40)?,
            y1: tt_short(data, self.head_offset + 42)?,
        })
    }

    /// Computes scale factor matching `stbtt_ScaleForPixelHeight`.
    pub fn scale_for_pixel_height(&self, data: &[u8], height: f32) -> f32 {
        let Some(vm) = self.get_font_v_metrics(data) else {
            return 0.0;
        };
        let fheight = vm.ascent as i32 - vm.descent as i32;
        if fheight == 0 {
            0.0
        } else {
            height / fheight as f32
        }
    }

    /// Computes scale factor matching `stbtt_ScaleForMappingEmToPixels`.
    #[inline]
    pub fn scale_for_mapping_em_to_pixels(&self, pixels: f32) -> f32 {
        if self.units_per_em == 0 {
            0.0
        } else {
            pixels / self.units_per_em as f32
        }
    }

    /// Maps a Unicode codepoint to its glyph index (`0` if unmapped).
    #[inline]
    pub fn find_glyph_index(&self, data: &[u8], codepoint: u32) -> u16 {
        get_glyph_index(data, self, codepoint)
    }

    /// Returns horizontal advance and left side bearing for `glyph_index`.
    #[inline]
    pub fn glyph_h_metrics(&self, data: &[u8], glyph_index: u16) -> Option<HmtxMetrics> {
        get_glyph_h_metrics(data, self, glyph_index)
    }

    /// Returns combined horizontal metrics and outline bounding box for `glyph_index`.
    #[inline]
    pub fn glyph_metrics(&self, data: &[u8], glyph_index: u16) -> Option<GlyphMetrics> {
        get_glyph_metrics(data, self, glyph_index)
    }

    /// Returns the kerning advance in FUnits between two glyph indices.
    #[inline]
    pub fn glyph_kern_advance(&self, data: &[u8], glyph1: u16, glyph2: u16) -> i32 {
        get_kern_advance(data, self, glyph1, glyph2)
    }

    /// Returns the kerning advance in FUnits between two Unicode codepoints.
    #[inline]
    pub fn codepoint_kern_advance(&self, data: &[u8], cp1: u32, cp2: u32) -> i32 {
        let g1 = self.find_glyph_index(data, cp1);
        let g2 = self.find_glyph_index(data, cp2);
        get_kern_advance(data, self, g1, g2)
    }

    /// Returns the outline bounding box of `glyph_index`, if non-empty.
    #[inline]
    pub fn glyph_box(&self, data: &[u8], glyph_index: u16) -> Option<FontBox> {
        get_glyph_box(data, self, glyph_index)
    }

    /// Returns `true` if `glyph_index` has no outline contours.
    #[inline]
    pub fn is_glyph_empty(&self, data: &[u8], glyph_index: u16) -> bool {
        is_glyph_empty(data, self, glyph_index)
    }

    /// Parses the full `loca` table, if present.
    pub fn parse_loca(&self, data: &[u8]) -> Result<LocaTable, TtfError> {
        let off = self
            .loca_offset
            .ok_or(TtfError::MissingTable(TableTag::LOCA))?;
        LocaTable::parse(data, off, self.num_glyphs, self.index_to_loc_format)
    }

    /// Parses the full `hmtx` table.
    pub fn parse_hmtx(&self, data: &[u8]) -> Result<HmtxTable, TtfError> {
        HmtxTable::parse(data, self.hmtx_offset, self.num_hmetrics, self.num_glyphs)
    }

    /// Parses the full `kern` table, if present.
    pub fn parse_kern(&self, data: &[u8]) -> Result<KernTable, TtfError> {
        let off = self
            .kern_offset
            .ok_or(TtfError::MissingTable(TableTag::KERN))?;
        KernTable::parse(data, off)
    }
}

// ---------------------------------------------------------------------------
// Unit tests + synthetic minimal TTF/TTC builder
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Big-endian byte writer used only by unit tests to assemble valid TTFs.
    #[derive(Default)]
    struct BeWriter {
        buf: Vec<u8>,
    }

    impl BeWriter {
        fn u8(&mut self, v: u8) {
            self.buf.push(v);
        }
        fn u16(&mut self, v: u16) {
            self.buf.extend_from_slice(&v.to_be_bytes());
        }
        fn i16(&mut self, v: i16) {
            self.buf.extend_from_slice(&v.to_be_bytes());
        }
        fn u32(&mut self, v: u32) {
            self.buf.extend_from_slice(&v.to_be_bytes());
        }
        fn i32(&mut self, v: i32) {
            self.buf.extend_from_slice(&v.to_be_bytes());
        }
        fn i64(&mut self, v: i64) {
            self.buf.extend_from_slice(&v.to_be_bytes());
        }
        fn bytes(&mut self, b: &[u8]) {
            self.buf.extend_from_slice(b);
        }
        fn into_vec(self) -> Vec<u8> {
            self.buf
        }
    }

    /// Minimal synthetic TrueType font builder for exhaustive unit testing.
    struct TtfBuilder {
        sfnt_version: u32,
        tables: Vec<(TableTag, Vec<u8>)>,
    }

    impl TtfBuilder {
        fn new() -> Self {
            Self {
                sfnt_version: TableTag::SFNT_TRUETYPE.as_u32(),
                tables: Vec::new(),
            }
        }

        fn add_table(&mut self, tag: TableTag, data: Vec<u8>) {
            self.tables.retain(|(t, _)| *t != tag);
            self.tables.push((tag, data));
        }

        fn build(self) -> Vec<u8> {
            self.build_at(0)
        }

        fn build_at(mut self, base_offset: usize) -> Vec<u8> {
            // Sort directory records alphabetically by tag per OpenType spec.
            self.tables.sort_by_key(|(tag, _)| *tag);

            let num_tables = self.tables.len() as u16;
            let mut max_pow2 = 1u16;
            let mut entry_selector = 0u16;
            while max_pow2.saturating_mul(2) <= num_tables {
                max_pow2 *= 2;
                entry_selector += 1;
            }
            let search_range = max_pow2 * 16;
            let range_shift = num_tables * 16 - search_range;

            let dir_end = SFNT_HEADER_SIZE + self.tables.len() * TABLE_RECORD_SIZE;
            let mut offsets = Vec::with_capacity(self.tables.len());
            let mut cursor = dir_end;
            for (_, body) in &self.tables {
                offsets.push(cursor);
                let padded = (body.len() + 3) & !3;
                cursor += padded;
            }

            let mut w = BeWriter::default();
            w.u32(self.sfnt_version);
            w.u16(num_tables);
            w.u16(search_range);
            w.u16(entry_selector);
            w.u16(range_shift);

            for (idx, (tag, body)) in self.tables.iter().enumerate() {
                let checksum = if *tag == TableTag::HEAD {
                    calc_head_checksum(body)
                } else {
                    calc_table_checksum(body)
                };
                w.bytes(&tag.as_bytes());
                w.u32(checksum);
                w.u32((base_offset + offsets[idx]) as u32);
                w.u32(body.len() as u32);
            }

            let mut head_file_offset = None;
            for (idx, (tag, body)) in self.tables.iter().enumerate() {
                if *tag == TableTag::HEAD {
                    head_file_offset = Some(offsets[idx]);
                }
                w.bytes(body);
                let pad = ((body.len() + 3) & !3) - body.len();
                for _ in 0..pad {
                    w.u8(0);
                }
            }

            let mut out = w.into_vec();
            if let Some(head_off) = head_file_offset {
                if out.len() >= head_off + 12 {
                    let whole_sum = calc_table_checksum(&out);
                    let adj = HEAD_CHECKSUM_MAGIC.wrapping_sub(whole_sum);
                    out[head_off + 8..head_off + 12].copy_from_slice(&adj.to_be_bytes());
                }
            }
            out
        }
    }

    fn build_head(upem: u16, bbox: FontBox, loca_format: i16) -> Vec<u8> {
        let mut w = BeWriter::default();
        w.u16(1); // major
        w.u16(0); // minor
        w.i32(0x0001_8000); // revision 1.5
        w.u32(0); // checkSumAdjustment placeholder
        w.u32(HEAD_MAGIC_NUMBER);
        w.u16(0x000B); // flags
        w.u16(upem);
        w.i64(3_500_000_000); // created
        w.i64(3_600_000_000); // modified
        w.i16(bbox.x0);
        w.i16(bbox.y0);
        w.i16(bbox.x1);
        w.i16(bbox.y1);
        w.u16(0); // macStyle
        w.u16(8); // lowestRecPPEM
        w.i16(2); // fontDirectionHint
        w.i16(loca_format);
        w.i16(0); // glyphDataFormat
        w.into_vec()
    }

    fn build_hhea(ascent: i16, descent: i16, line_gap: i16, num_hmetrics: u16) -> Vec<u8> {
        let mut w = BeWriter::default();
        w.u16(1); // major
        w.u16(0); // minor
        w.i16(ascent);
        w.i16(descent);
        w.i16(line_gap);
        w.u16(1200); // advanceWidthMax
        w.i16(-10); // minLeftSideBearing
        w.i16(5); // minRightSideBearing
        w.i16(1100); // xMaxExtent
        w.i16(1); // caretSlopeRise
        w.i16(0); // caretSlopeRun
        w.i16(0); // caretOffset
        w.i16(0);
        w.i16(0);
        w.i16(0);
        w.i16(0);
        w.i16(0); // metricDataFormat
        w.u16(num_hmetrics);
        w.into_vec()
    }

    fn build_maxp_v1(num_glyphs: u16) -> Vec<u8> {
        let mut w = BeWriter::default();
        w.u32(MaxpTable::VERSION_1_0);
        w.u16(num_glyphs);
        w.u16(16); // maxPoints
        w.u16(2); // maxContours
        w.u16(32); // maxCompositePoints
        w.u16(4); // maxCompositeContours
        w.u16(2); // maxZones
        w.u16(0); // maxTwilightPoints
        w.u16(0); // maxStorage
        w.u16(0); // maxFunctionDefs
        w.u16(0); // maxInstructionDefs
        w.u16(64); // maxStackElements
        w.u16(0); // maxSizeOfInstructions
        w.u16(2); // maxComponentElements
        w.u16(1); // maxComponentDepth
        w.into_vec()
    }

    fn build_hmtx(full: &[(u16, i16)], extra_lsb: &[i16]) -> Vec<u8> {
        let mut w = BeWriter::default();
        for &(adv, lsb) in full {
            w.u16(adv);
            w.i16(lsb);
        }
        for &lsb in extra_lsb {
            w.i16(lsb);
        }
        w.into_vec()
    }

    fn build_simple_glyf_entry(contours: i16, bbox: FontBox, payload: &[u8]) -> Vec<u8> {
        let mut w = BeWriter::default();
        w.i16(contours);
        w.i16(bbox.x0);
        w.i16(bbox.y0);
        w.i16(bbox.x1);
        w.i16(bbox.y1);
        w.bytes(payload);
        // Keep 2-byte aligned for short loca compatibility.
        if w.buf.len() % 2 != 0 {
            w.u8(0);
        }
        w.into_vec()
    }

    fn build_glyf_and_loca(entries: &[Vec<u8>], long_loca: bool) -> (Vec<u8>, Vec<u8>) {
        let mut glyf = Vec::new();
        let mut offsets = Vec::with_capacity(entries.len() + 1);
        for entry in entries {
            offsets.push(glyf.len() as u32);
            glyf.extend_from_slice(entry);
        }
        offsets.push(glyf.len() as u32);

        let mut lw = BeWriter::default();
        if long_loca {
            for off in offsets {
                lw.u32(off);
            }
        } else {
            for off in offsets {
                assert_eq!(off % 2, 0);
                lw.u16((off / 2) as u16);
            }
        }
        (glyf, lw.into_vec())
    }

    fn build_cmap_wrapper(records: &[(u16, u16, Vec<u8>)]) -> Vec<u8> {
        let mut w = BeWriter::default();
        w.u16(0); // version
        w.u16(records.len() as u16);
        let mut cur = 4 + records.len() * 8;
        for (pid, eid, sub) in records {
            w.u16(*pid);
            w.u16(*eid);
            w.u32(cur as u32);
            cur += sub.len();
        }
        for (_, _, sub) in records {
            w.bytes(sub);
        }
        w.into_vec()
    }

    fn build_cmap_format4(
        segments: &[(u16, u16, i16, u16)],
        glyph_id_array: &[u16],
    ) -> Vec<u8> {
        let seg_count = segments.len() as u16;
        let seg_count_x2 = seg_count * 2;
        let length = 16 + seg_count_x2 * 4 + (glyph_id_array.len() as u16) * 2;
        let mut w = BeWriter::default();
        w.u16(4);
        w.u16(length);
        w.u16(0); // language
        w.u16(seg_count_x2);
        w.u16(seg_count_x2); // searchRange placeholder
        w.u16(1); // entrySelector placeholder
        w.u16(0); // rangeShift placeholder
        for &(_, end, _, _) in segments {
            w.u16(end);
        }
        w.u16(0); // reservedPad
        for &(start, _, _, _) in segments {
            w.u16(start);
        }
        for &(_, _, delta, _) in segments {
            w.i16(delta);
        }
        for &(_, _, _, range_off) in segments {
            w.u16(range_off);
        }
        for &gid in glyph_id_array {
            w.u16(gid);
        }
        w.into_vec()
    }

    fn build_cmap_format12(groups: &[(u32, u32, u32)]) -> Vec<u8> {
        let length = 16 + (groups.len() as u32) * 12;
        let mut w = BeWriter::default();
        w.u16(12);
        w.u16(0);
        w.u32(length);
        w.u32(0);
        w.u32(groups.len() as u32);
        for &(s, e, g) in groups {
            w.u32(s);
            w.u32(e);
            w.u32(g);
        }
        w.into_vec()
    }

    fn build_cmap_format13(groups: &[(u32, u32, u32)]) -> Vec<u8> {
        let length = 16 + (groups.len() as u32) * 12;
        let mut w = BeWriter::default();
        w.u16(13);
        w.u16(0);
        w.u32(length);
        w.u32(0);
        w.u32(groups.len() as u32);
        for &(s, e, g) in groups {
            w.u32(s);
            w.u32(e);
            w.u32(g);
        }
        w.into_vec()
    }

    fn build_cmap_format0(entries: &[(u8, u8)]) -> Vec<u8> {
        let mut arr = [0u8; 256];
        for &(cp, gid) in entries {
            arr[cp as usize] = gid;
        }
        let mut w = BeWriter::default();
        w.u16(0);
        w.u16(262);
        w.u16(0);
        w.bytes(&arr);
        w.into_vec()
    }

    fn build_cmap_format6(first_code: u16, gids: &[u16]) -> Vec<u8> {
        let length = 10 + (gids.len() as u16) * 2;
        let mut w = BeWriter::default();
        w.u16(6);
        w.u16(length);
        w.u16(0);
        w.u16(first_code);
        w.u16(gids.len() as u16);
        for &g in gids {
            w.u16(g);
        }
        w.into_vec()
    }

    fn build_kern(subtables: &[(u16, &[(u16, u16, i16)])]) -> Vec<u8> {
        let mut w = BeWriter::default();
        w.u16(0); // version
        w.u16(subtables.len() as u16);
        for &(coverage, pairs) in subtables {
            let sub_len = (KERN_SUBTABLE_HEADER_SIZE + 8 + pairs.len() * KERN_PAIR_SIZE) as u16;
            w.u16(0); // subtable version
            w.u16(sub_len);
            w.u16(coverage);
            w.u16(pairs.len() as u16);
            w.u16(0); // searchRange
            w.u16(0); // entrySelector
            w.u16(0); // rangeShift
            for &(l, r, v) in pairs {
                w.u16(l);
                w.u16(r);
                w.i16(v);
            }
        }
        w.into_vec()
    }

    /// Builds a realistic minimal font containing:
    /// - 0: .notdef (non-empty box)
    /// - 1: ' ' (empty glyph)
    /// - 2: 'A' (simple box)
    /// - 3: 'V' (simple box)
    /// - 4: 'ą' (U+0105, mapped via idRangeOffset indirection!)
    /// - 5: 'Ą' (U+0104, compound glyph referencing glyph 2)
    /// - 6: U+1F600 emoji (mapped in format 12)
    fn build_sample_font(long_loca: bool, include_format12: bool) -> Vec<u8> {
        build_sample_font_at(long_loca, include_format12, 0)
    }

    fn build_sample_font_at(
        long_loca: bool,
        include_format12: bool,
        base_offset: usize,
    ) -> Vec<u8> {
        let mut compound = BeWriter::default();
        compound.i16(-1); // compound glyph
        compound.i16(10);
        compound.i16(-200);
        compound.i16(610);
        compound.i16(720);
        // Component: glyph 2 ('A'), word XY offsets (15, -5), uniform scale 1.0 (16384)
        compound.u16(
            compound_flags::ARG_1_AND_2_ARE_WORDS
                | compound_flags::ARGS_ARE_XY_VALUES
                | compound_flags::WE_HAVE_A_SCALE,
        );
        compound.u16(2);
        compound.i16(15);
        compound.i16(-5);
        compound.i16(16384);

        let glyphs = vec![
            build_simple_glyf_entry(
                1,
                FontBox {
                    x0: 0,
                    y0: 0,
                    x1: 400,
                    y1: 700,
                },
                &[0, 1],
            ),
            Vec::new(), // glyph 1 (' ') is empty
            build_simple_glyf_entry(
                1,
                FontBox {
                    x0: 20,
                    y0: 0,
                    x1: 580,
                    y1: 700,
                },
                &[0, 1, 2, 3],
            ),
            build_simple_glyf_entry(
                1,
                FontBox {
                    x0: 10,
                    y0: 0,
                    x1: 590,
                    y1: 700,
                },
                &[0, 1, 2, 3],
            ),
            build_simple_glyf_entry(
                2,
                FontBox {
                    x0: 25,
                    y0: -180,
                    x1: 500,
                    y1: 520,
                },
                &[0, 1],
            ),
            compound.into_vec(),
            build_simple_glyf_entry(
                1,
                FontBox {
                    x0: 0,
                    y0: -100,
                    x1: 900,
                    y1: 800,
                },
                &[0, 1],
            ),
        ];

        let (glyf, loca) = build_glyf_and_loca(&glyphs, long_loca);
        // 5 full hmetrics + 2 trailing LSB-only entries reusing advance 550.
        let hmtx = build_hmtx(
            &[(500, 0), (280, 0), (600, 20), (610, 10), (550, 25)],
            &[12, 30],
        );

        // Format 4 segments:
        // 0: ' '..=' ' -> glyph 1 via delta: 32 + (-31) = 1
        // 1: 'A'..='A' -> glyph 2 via delta: 65 + (-63) = 2
        // 2: 'V'..='V' -> glyph 3 via delta: 86 + (-83) = 3
        // 3: U+0104..=U+0105 via idRangeOffset pointing to [5, 4] (dist = 2 segments => offset = 4 bytes)
        // 4: 0xFFFF sentinel
        let fmt4 = build_cmap_format4(
            &[
                (0x0020, 0x0020, -31, 0),
                (0x0041, 0x0041, -63, 0),
                (0x0056, 0x0056, -83, 0),
                (0x0104, 0x0105, 0, 4),
                (0xFFFF, 0xFFFF, 1, 0),
            ],
            &[5, 4],
        );

        let mut records = vec![(platform_id::MICROSOFT, ms_eid::UNICODE_BMP, fmt4)];
        if include_format12 {
            let fmt12 = build_cmap_format12(&[
                (0x0020, 0x0020, 1),
                (0x0041, 0x0041, 2),
                (0x0056, 0x0056, 3),
                (0x0104, 0x0104, 5),
                (0x0105, 0x0105, 4),
                (0x1F600, 0x1F600, 6),
            ]);
            records.push((platform_id::MICROSOFT, ms_eid::UNICODE_FULL, fmt12));
        }
        let cmap = build_cmap_wrapper(&records);

        let kern = build_kern(&[(
            0x0001,
            &[
                (2, 3, -85), // 'A' + 'V'
                (3, 2, -70), // 'V' + 'A'
                (3, 4, -40), // 'V' + 'ą'
            ],
        )]);

        let mut builder = TtfBuilder::new();
        builder.add_table(
            TableTag::HEAD,
            build_head(
                1000,
                FontBox {
                    x0: 0,
                    y0: -200,
                    x1: 900,
                    y1: 800,
                },
                if long_loca { 1 } else { 0 },
            ),
        );
        builder.add_table(TableTag::HHEA, build_hhea(800, -200, 100, 5));
        builder.add_table(TableTag::MAXP, build_maxp_v1(7));
        builder.add_table(TableTag::HMTX, hmtx);
        builder.add_table(TableTag::CMAP, cmap);
        builder.add_table(TableTag::LOCA, loca);
        builder.add_table(TableTag::GLYF, glyf);
        builder.add_table(TableTag::KERN, kern);
        builder.build_at(base_offset)
    }

    #[test]
    fn big_endian_readers_and_cursor() {
        let data = [
            0x80, 0xFE, 0x12, 0x34, 0xFF, 0xFE, 0x01, 0x02, 0x03, 0xDE, 0xAD, 0xBE, 0xEF, 0xFF,
            0xFF, 0xFF, 0xFC, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x2A, b'h', b'e', b'a', b'd',
        ];
        assert_eq!(tt_byte(&data, 0), Some(0x80));
        assert_eq!(tt_char(&data, 1), Some(-2));
        assert_eq!(tt_ushort(&data, 2), Some(0x1234));
        assert_eq!(tt_short(&data, 4), Some(-2));
        assert_eq!(tt_u24(&data, 6), Some(0x010203));
        assert_eq!(tt_ulong(&data, 9), Some(0xDEAD_BEEF));
        assert_eq!(tt_long(&data, 13), Some(-4));
        assert_eq!(tt_fixed(&data, 17), Some(0x0001_0000));
        assert_eq!(tt_i64(&data, 21), Some(42));
        assert_eq!(tt_ulong(&data, data.len() - 2), None);
        assert!((fixed_16_16_to_f32(0x0001_8000) - 1.5).abs() < 1e-6);
        assert!((f2dot14_to_f32(8192) - 0.5).abs() < 1e-6);

        let mut r = ByteReader::new(&data);
        assert_eq!(r.read_u8().unwrap(), 0x80);
        assert_eq!(r.read_i8().unwrap(), -2);
        assert_eq!(r.read_u16_be().unwrap(), 0x1234);
        assert_eq!(r.read_i16_be().unwrap(), -2);
        assert_eq!(r.read_u24_be().unwrap(), 0x010203);
        assert_eq!(r.read_u32_be().unwrap(), 0xDEAD_BEEF);
        assert_eq!(r.read_i32_be().unwrap(), -4);
        assert_eq!(r.read_fixed_16_16().unwrap(), 0x0001_0000);
        assert_eq!(r.read_i64_be().unwrap(), 42);
        assert_eq!(r.read_tag().unwrap(), TableTag::HEAD);
        assert_eq!(r.remaining(), 0);
        assert!(matches!(r.read_u8(), Err(TtfError::UnexpectedEof { .. })));
    }

    #[test]
    fn table_tag_and_directory_checksums() {
        assert_eq!(format!("{}", TableTag::CMAP), "cmap");
        assert_eq!(format!("{:?}", TableTag::SFNT_TRUETYPE), "TableTag(0x00010000)");
        assert!(tag4_match(b"OTTO____", 0, b'O', b'T', b'T', b'O'));

        let font = build_sample_font(false, false);
        assert!(is_font(&font));
        assert!(!is_collection(&font));
        assert_eq!(get_number_of_fonts(&font), 1);
        assert_eq!(get_font_offset_for_index(&font, 0), Some(0));
        assert_eq!(get_font_offset_for_index(&font, 1), None);

        let dir = FontDirectory::parse(&font, 0).unwrap();
        assert_eq!(dir.format(), FontFormat::TrueType);
        assert_eq!(dir.num_tables, 8);
        for rec in &dir.tables {
            assert!(
                FontDirectory::verify_table_checksum(&font, rec).unwrap(),
                "checksum failed for {}",
                rec.tag
            );
        }
        assert_eq!(calc_table_checksum(&font), HEAD_CHECKSUM_MAGIC);
        assert!(find_table(&font, 0, TableTag::HEAD).is_some());
        assert!(find_table_range(&font, 0, TableTag::GLYF).is_some());
        assert_eq!(find_table(&font, 0, TableTag::GPOS), None);
    }

    #[test]
    fn head_hhea_maxp_hmtx_parsing() {
        let font = build_sample_font(false, false);
        let info = FontInfo::init(&font, 0).unwrap();

        let head = info.head(&font).unwrap();
        assert!(head.has_valid_magic());
        assert!(!head.uses_long_loca());
        assert_eq!(head.units_per_em, 1000);
        assert!((head.revision_f32() - 1.5).abs() < 1e-6);
        assert_eq!(info.get_font_bounding_box(&font), Some(head.bounding_box()));
        assert!((info.scale_for_mapping_em_to_pixels(16.0) - 0.016).abs() < 1e-6);

        let hhea = info.hhea(&font).unwrap();
        assert_eq!(hhea.v_metrics().line_height(), 1100);
        assert!((info.scale_for_pixel_height(&font, 20.0) - 0.02).abs() < 1e-6);

        let maxp_off = find_table(&font, 0, TableTag::MAXP).unwrap();
        let maxp = MaxpTable::parse(&font, maxp_off).unwrap();
        assert!(maxp.is_version_1());
        assert_eq!(maxp.num_glyphs, 7);
        assert_eq!(maxp.v1.unwrap().max_component_depth, 1);

        // Monospace tail reuse in hmtx for glyphs 5 and 6.
        let hmtx = info.parse_hmtx(&font).unwrap();
        assert_eq!(hmtx.get(2), Some(HmtxMetrics { advance_width: 600, left_side_bearing: 20 }));
        assert_eq!(hmtx.get(5), Some(HmtxMetrics { advance_width: 550, left_side_bearing: 12 }));
        assert_eq!(hmtx.get(6), Some(HmtxMetrics { advance_width: 550, left_side_bearing: 30 }));
        assert_eq!(info.glyph_h_metrics(&font, 5), hmtx.get(5));
        assert_eq!(info.glyph_h_metrics(&font, 6), hmtx.get(6));
        assert_eq!(info.glyph_h_metrics(&font, 7), None);
    }

    #[test]
    fn cmap_format_0_4_6_12_13_lookups() {
        // Format 4 + Polish diacritics via idRangeOffset indirection.
        let font_bmp = build_sample_font(false, false);
        let info_bmp = FontInfo::init(&font_bmp, 0).unwrap();
        let cmap4 = CmapFormat4::parse(&font_bmp, info_bmp.index_map).unwrap();
        assert_eq!(cmap4.lookup(' ' as u32), 1);
        assert_eq!(cmap4.lookup('A' as u32), 2);
        assert_eq!(cmap4.lookup('V' as u32), 3);
        assert_eq!(cmap4.lookup('Ą' as u32), 5);
        assert_eq!(cmap4.lookup('ą' as u32), 4);
        assert_eq!(cmap4.lookup('Z' as u32), 0);
        assert_eq!(cmap4.lookup(0x1F600), 0);
        assert_eq!(info_bmp.find_glyph_index(&font_bmp, 'ą' as u32), 4);
        assert_eq!(info_bmp.find_glyph_index(&font_bmp, 'Ą' as u32), 5);
        assert_eq!(cmap4.collect_mappings().len(), 5);

        // Format 12 takes priority over Format 4 and handles non-BMP emoji.
        let font_full = build_sample_font(true, true);
        let info_full = FontInfo::init(&font_full, 0).unwrap();
        assert_eq!(tt_ushort(&font_full, info_full.index_map), Some(12));
        let cmap12 = CmapFormat12::parse(&font_full, info_full.index_map).unwrap();
        assert_eq!(cmap12.lookup('A' as u32), 2);
        assert_eq!(cmap12.lookup(0x1F600), 6);
        assert_eq!(info_full.find_glyph_index(&font_full, 0x1F600), 6);
        assert_eq!(info_full.find_glyph_index(&font_full, 0x1F601), 0);

        // Format 0, 6, and 13 standalone tests via CmapSubtable dispatcher.
        let f0 = build_cmap_format0(&[(b'A', 11), (b'z', 42)]);
        let sub0 = CmapSubtable::parse(&f0, 0).unwrap();
        assert_eq!(sub0.lookup(b'A' as u32), 11);
        assert_eq!(sub0.lookup(b'z' as u32), 42);
        assert_eq!(sub0.lookup(300), 0);

        let f6 = build_cmap_format6(0x0041, &[7, 8, 9]);
        let sub6 = CmapSubtable::parse(&f6, 0).unwrap();
        assert_eq!(sub6.lookup(0x0040), 0);
        assert_eq!(sub6.lookup(0x0041), 7);
        assert_eq!(sub6.lookup(0x0043), 9);
        assert_eq!(sub6.lookup(0x0044), 0);

        let f13 = build_cmap_format13(&[(0x2000, 0x2005, 99)]);
        let sub13 = CmapSubtable::parse(&f13, 0).unwrap();
        assert_eq!(sub13.lookup(0x2000), 99);
        assert_eq!(sub13.lookup(0x2003), 99);
        assert_eq!(sub13.lookup(0x2005), 99);
        assert_eq!(sub13.lookup(0x2006), 0);
        assert_eq!(CmapFormat13::lookup_in_slice(&f13, 0, 0x2004), 99);
    }

    #[test]
    fn loca_short_and_long_glyf_and_compound() {
        for long_loca in [false, true] {
            let font = build_sample_font(long_loca, false);
            let info = FontInfo::init(&font, 0).unwrap();
            let loca = info.parse_loca(&font).unwrap();
            assert_eq!(
                loca.format,
                if long_loca {
                    LocaFormat::Long
                } else {
                    LocaFormat::Short
                }
            );
            assert!(loca.is_empty_glyph(1));
            assert!(info.is_glyph_empty(&font, 1));
            assert_eq!(info.glyph_box(&font, 1), None);
            assert!(!loca.is_empty_glyph(2));
            assert_eq!(
                info.glyph_box(&font, 2),
                Some(FontBox {
                    x0: 20,
                    y0: 0,
                    x1: 580,
                    y1: 700
                })
            );

            let m_a = info.glyph_metrics(&font, 2).unwrap();
            assert!(m_a.has_outline);
            assert!(!m_a.is_compound);
            assert_eq!(m_a.advance_width, 600);
            assert_eq!(m_a.bounds.width(), 560);
            assert_eq!(m_a.bounds.height(), 700);

            let m_space = info.glyph_metrics(&font, 1).unwrap();
            assert!(!m_space.has_outline);
            assert_eq!(m_space.advance_width, 280);

            let m_comp = info.glyph_metrics(&font, 5).unwrap();
            assert!(m_comp.is_compound);
            let comp_off = get_glyf_offset(&font, &info, 5).unwrap();
            let comps = parse_compound_components(&font, comp_off).unwrap();
            assert_eq!(comps.len(), 1);
            assert_eq!(comps[0].glyph_index, 2);
            assert_eq!((comps[0].arg1, comps[0].arg2), (15, -5));
            assert!(!comps[0].has_more());
            assert!(comps[0].args_are_xy());
            assert!((comps[0].matrix_f32()[0] - 1.0).abs() < 1e-6);
            assert!((comps[0].matrix_f32()[3] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn kern_table_lookup_and_override() {
        let font = build_sample_font(false, false);
        let info = FontInfo::init(&font, 0).unwrap();
        let kern = info.parse_kern(&font).unwrap();
        assert_eq!(kern.subtables.len(), 1);
        assert_eq!(kern.lookup(2, 3), -85);
        assert_eq!(kern.lookup(3, 2), -70);
        assert_eq!(kern.lookup(3, 4), -40);
        assert_eq!(kern.lookup(2, 2), 0);

        assert_eq!(info.codepoint_kern_advance(&font, 'A' as u32, 'V' as u32), -85);
        assert_eq!(info.codepoint_kern_advance(&font, 'V' as u32, 'ą' as u32), -40);
        assert_eq!(info.codepoint_kern_advance(&font, 'A' as u32, 'A' as u32), 0);

        // Multi-subtable override + cross-stream skip test.
        let multi = build_kern(&[
            (0x0001, &[(2, 3, -50)]),
            (0x0005, &[(2, 3, 999)]), // cross-stream, must be ignored
            (0x0009, &[(2, 3, -120)]), // horizontal format 0 override
        ]);
        let parsed = KernTable::parse(&multi, 0).unwrap();
        assert_eq!(parsed.subtables.len(), 2);
        assert_eq!(parsed.lookup(2, 3), -120);
    }

    #[test]
    fn ttc_collection_multi_font_offsets() {
        let off0 = 12 + 8;
        let f0 = build_sample_font_at(false, false, off0);
        let off1 = off0 + f0.len();
        let f1 = build_sample_font_at(true, true, off1);

        let mut ttc = BeWriter::default();
        ttc.bytes(b"ttcf");
        ttc.u16(1); // major
        ttc.u16(0); // minor
        ttc.u32(2); // numFonts
        ttc.u32(off0 as u32);
        ttc.u32(off1 as u32);
        ttc.bytes(&f0);
        ttc.bytes(&f1);
        let bytes = ttc.into_vec();

        assert!(is_collection(&bytes));
        assert!(!is_font(&bytes));
        assert_eq!(get_number_of_fonts(&bytes), 2);
        assert_eq!(get_font_offset_for_index(&bytes, 0), Some(off0));
        assert_eq!(get_font_offset_for_index(&bytes, 1), Some(off1));
        assert_eq!(get_font_offset_for_index(&bytes, 2), None);

        let info0 = FontInfo::init_for_index(&bytes, 0).unwrap();
        let info1 = FontInfo::init_for_index(&bytes, 1).unwrap();
        assert_eq!(info0.index_to_loc_format, 0);
        assert_eq!(info1.index_to_loc_format, 1);
        assert_eq!(info0.find_glyph_index(&bytes, 'ą' as u32), 4);
        assert_eq!(info1.find_glyph_index(&bytes, 'ą' as u32), 4);
        assert_eq!(info0.find_glyph_index(&bytes, 0x1F600), 0);
        assert_eq!(info1.find_glyph_index(&bytes, 0x1F600), 6);
        assert!(matches!(
            FontInfo::init_for_index(&bytes, 3),
            Err(TtfError::FontIndexOutOfRange { index: 3, count: 2 })
        ));
    }

    #[test]
    fn rejects_malformed_and_truncated_tables() {
        assert!(matches!(
            FontDirectory::parse(b"NOPE0123456789", 0),
            Err(TtfError::InvalidSignature(_))
        ));

        let mut bad_head = build_head(1000, FontBox::default(), 0);
        bad_head[12] = 0xDE;
        assert!(matches!(
            HeadTable::parse(&bad_head, 0),
            Err(TtfError::InvalidHeadMagic(_))
        ));

        let bad_upem = build_head(0, FontBox::default(), 0);
        assert_eq!(
            HeadTable::parse(&bad_upem, 0),
            Err(TtfError::InvalidUnitsPerEm(0))
        );

        let bad_loca_fmt = build_head(1000, FontBox::default(), 2);
        assert_eq!(
            HeadTable::parse(&bad_loca_fmt, 0),
            Err(TtfError::InvalidLocaFormat(2))
        );

        let inverted_loca = [0u8, 0, 0, 10, 0, 4];
        assert_eq!(
            LocaTable::parse(&inverted_loca, 0, 2, 0),
            Err(TtfError::InvalidLocaOffset {
                glyph_index: 1,
                start: 20,
                end: 8
            })
        );

        let font_missing_cmap = {
            let mut b = TtfBuilder::new();
            b.add_table(TableTag::HEAD, build_head(1000, FontBox::default(), 0));
            b.add_table(TableTag::HHEA, build_hhea(800, -200, 0, 1));
            b.add_table(TableTag::MAXP, build_maxp_v1(1));
            b.add_table(TableTag::HMTX, build_hmtx(&[(500, 0)], &[]));
            b.build()
        };
        assert_eq!(
            FontInfo::init(&font_missing_cmap, 0),
            Err(TtfError::MissingTable(TableTag::CMAP))
        );

        // Truncated maxp v0.5 is valid (6 bytes) while bad version fails.
        let maxp_v05 = [0x00, 0x00, 0x50, 0x00, 0x00, 0x0A];
        let parsed = MaxpTable::parse(&maxp_v05, 0).unwrap();
        assert!(!parsed.is_version_1());
        assert_eq!(parsed.num_glyphs, 10);
        assert!(parsed.v1.is_none());

        let maxp_bad = [0x00, 0x02, 0x00, 0x00, 0x00, 0x01];
        assert_eq!(
            MaxpTable::parse(&maxp_bad, 0),
            Err(TtfError::UnsupportedMaxpVersion(0x0002_0000))
        );
    }
}
