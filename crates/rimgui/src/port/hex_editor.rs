// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure-Rust Dear ImGui `imgui_memory_editor` port (`MemoryEditor`).
//!
//! Provides a configurable, interactive hexadecimal and ASCII memory editor
//! supporting:
//! - Configurable column count (`1..=64`, default `16`) and mid-column spacing
//! - Address jump (`goto`) parsing and automatic scroll alignment
//! - Byte highlight ranges (`[start, end)`)
//! - Hex byte-pattern search (with optional `??` wildcards) and ASCII search
//!   (case-sensitive or case-insensitive) with wrap-around next/prev cycling
//! - Read-only viewer mode
//! - In-place nibble editing (high/low nibble cursor, keyboard navigation,
//!   backspace, and direct byte writes)
//! - Little-endian and big-endian data preview for `i8..i64`, `u8..u64`, `f32`,
//!   `f64`, and 8-bit `binary`
//! - Optional HexII rendering, zero-byte greying, uppercase/lowercase hex,
//!   column header, context menu copy helpers, and virtual row clipping
//!
//! Zero external dependencies, zero `unsafe`, zero global statics, and zero
//! `Rc<RefCell<_>>`.

use core::fmt::{self, Write as _};

use crate::context::Context;
use crate::types::{
    Col, Cond, FocusedFlags, HoveredFlags, InputTextFlags, Key, MouseButton, Rect, StackFmt,
    StyleVar, Vec2, WindowFlags, im_col32,
};
use crate::widgets::{
    begin_combo, button, checkbox, end_combo, input_text_hint_ex, selectable, separator,
    small_button, text, text_colored, text_disabled, text_unformatted,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default number of byte columns per row (`MemoryEditor::Cols`).
pub const DEFAULT_HEX_COLS: usize = 16;

/// Minimum allowed byte columns per row.
pub const MIN_HEX_COLS: usize = 1;

/// Maximum allowed byte columns per row.
pub const MAX_HEX_COLS: usize = 64;

/// Default mid-column grouping spacing count (`MemoryEditor::OptMidColsCount`).
pub const DEFAULT_HEX_MID_COLS_COUNT: usize = 8;

/// Default address digit count (`0` means auto-compute from buffer size).
pub const DEFAULT_HEX_OPT_ADDR_DIGITS: usize = 0;

/// Default extra footer height reserved below the scrolling view.
pub const DEFAULT_HEX_OPT_FOOTER_EXTRA_HEIGHT: f32 = 0.0;

/// Default max UTF-8 byte length for the goto address input field.
pub const DEFAULT_MAX_GOTO_INPUT_LEN: usize = 32;

/// Default max UTF-8 byte length for the search pattern input field.
pub const DEFAULT_MAX_SEARCH_INPUT_LEN: usize = 256;

/// Default highlight range background color (`MemoryEditor::HighlightColor`).
pub const DEFAULT_HEX_HIGHLIGHT_COLOR: u32 = im_col32(255, 255, 255, 50);

/// Default text color for `0x00` bytes when zero greying is enabled.
pub const DEFAULT_HEX_GRAY_OUT_ZERO_COLOR: u32 = im_col32(255, 255, 255, 130);

/// Default background color for non-active search matches.
pub const DEFAULT_HEX_SEARCH_MATCH_COLOR: u32 = im_col32(255, 210, 64, 96);

/// Default background color for the active/current search match.
pub const DEFAULT_HEX_SEARCH_CURRENT_COLOR: u32 = im_col32(255, 140, 32, 160);

/// Default background color for the active editing cursor byte.
pub const DEFAULT_HEX_EDIT_CURSOR_COLOR: u32 = im_col32(66, 150, 250, 140);

/// Default subtle hover highlight color.
pub const DEFAULT_HEX_HOVER_COLOR: u32 = im_col32(255, 255, 255, 28);

/// Default active nibble underline/cursor bar color.
pub const DEFAULT_HEX_NIBBLE_CARET_COLOR: u32 = im_col32(255, 255, 255, 230);

const HEX_DIGITS_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const HEX_DIGITS_LOWER: &[u8; 16] = b"0123456789abcdef";

// ---------------------------------------------------------------------------
// Enums: HexDataPreviewType, HexEndianness, HexSearchMode
// ---------------------------------------------------------------------------

/// Scalar / representation types supported by the data preview inspector.
///
/// Mirrors `ImGuiDataType` plus binary byte display as exposed in
/// `MemoryEditor::PreviewDataType`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HexDataPreviewType {
    /// Signed 8-bit integer (`i8`).
    I8 = 0,
    /// Unsigned 8-bit integer (`u8`).
    U8 = 1,
    /// Signed 16-bit integer (`i16`).
    I16 = 2,
    /// Unsigned 16-bit integer (`u16`).
    U16 = 3,
    /// Signed 32-bit integer (`i32`).
    #[default]
    I32 = 4,
    /// Unsigned 32-bit integer (`u32`).
    U32 = 5,
    /// Signed 64-bit integer (`i64`).
    I64 = 6,
    /// Unsigned 64-bit integer (`u64`).
    U64 = 7,
    /// IEEE-754 32-bit floating-point (`f32`).
    F32 = 8,
    /// IEEE-754 64-bit floating-point (`f64`).
    F64 = 9,
    /// 8-bit binary representation (`01010101`).
    Binary = 10,
}

impl HexDataPreviewType {
    /// Total number of preview type variants.
    pub const COUNT: usize = 11;

    /// Ordered list of every [`HexDataPreviewType`] variant.
    pub const ALL: [Self; Self::COUNT] = [
        Self::I8,
        Self::U8,
        Self::I16,
        Self::U16,
        Self::I32,
        Self::U32,
        Self::I64,
        Self::U64,
        Self::F32,
        Self::F64,
        Self::Binary,
    ];

    /// Short human-readable label used in preview combo boxes and diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Binary => "binary",
        }
    }

    /// Number of bytes consumed from memory to decode a value of this type.
    #[inline]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Binary => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    /// Returns `true` for signed integer preview types (`i8..=i64`).
    #[inline]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Returns `true` for unsigned integer preview types (`u8..=u64`).
    #[inline]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    /// Returns `true` for floating-point preview types (`f32`, `f64`).
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// Returns `true` for [`HexDataPreviewType::Binary`].
    #[inline]
    pub const fn is_binary(self) -> bool {
        matches!(self, Self::Binary)
    }

    /// Zero-based discriminant index matching [`Self::ALL`].
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts an index in `0..Self::COUNT` back into a [`HexDataPreviewType`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::I8),
            1 => Some(Self::U8),
            2 => Some(Self::I16),
            3 => Some(Self::U16),
            4 => Some(Self::I32),
            5 => Some(Self::U32),
            6 => Some(Self::I64),
            7 => Some(Self::U64),
            8 => Some(Self::F32),
            9 => Some(Self::F64),
            10 => Some(Self::Binary),
            _ => None,
        }
    }
}

impl fmt::Display for HexDataPreviewType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Byte order used when decoding multi-byte data preview values.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HexEndianness {
    /// Least-significant byte first (`from_le_bytes`).
    #[default]
    Little = 0,
    /// Most-significant byte first (`from_be_bytes`).
    Big = 1,
}

impl HexEndianness {
    /// Compact label displayed on the endianness toggle control.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Little => "LE",
            Self::Big => "BE",
        }
    }

    /// Descriptive name for tooltips and diagnostics.
    #[inline]
    pub const fn full_name(self) -> &'static str {
        match self {
            Self::Little => "Little Endian",
            Self::Big => "Big Endian",
        }
    }

    /// Returns `true` when big-endian byte order is active.
    #[inline]
    pub const fn is_big_endian(self) -> bool {
        matches!(self, Self::Big)
    }

    /// Returns `true` when little-endian byte order is active.
    #[inline]
    pub const fn is_little_endian(self) -> bool {
        matches!(self, Self::Little)
    }

    /// Returns the opposite byte order.
    #[inline]
    pub const fn toggle(self) -> Self {
        match self {
            Self::Little => Self::Big,
            Self::Big => Self::Little,
        }
    }
}

impl fmt::Display for HexEndianness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Search interpretation mode for the hex editor search bar.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HexSearchMode {
    /// Parse query as hexadecimal byte pairs (with optional `??` wildcards).
    #[default]
    Hex = 0,
    /// Match query as literal ASCII/UTF-8 bytes.
    Ascii = 1,
}

impl HexSearchMode {
    /// Compact label shown on the search mode selector.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hex => "Hex",
            Self::Ascii => "ASCII",
        }
    }

    /// Toggles between [`HexSearchMode::Hex`] and [`HexSearchMode::Ascii`].
    #[inline]
    pub const fn toggle(self) -> Self {
        match self {
            Self::Hex => Self::Ascii,
            Self::Ascii => Self::Hex,
        }
    }
}

impl fmt::Display for HexSearchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

// ---------------------------------------------------------------------------
// HexByteRange
// ---------------------------------------------------------------------------

/// Half-open byte offset range `[start, end)` inside the inspected buffer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct HexByteRange {
    /// Inclusive starting byte offset.
    pub start: usize,
    /// Exclusive ending byte offset.
    pub end: usize,
}

impl HexByteRange {
    /// Creates a new half-open byte range `[start, end)`.
    #[inline]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Creates a single-byte range `[addr, addr + 1)`.
    #[inline]
    pub const fn single(addr: usize) -> Self {
        Self {
            start: addr,
            end: addr.saturating_add(1),
        }
    }

    /// Creates an empty range `[0, 0)`.
    #[inline]
    pub const fn empty() -> Self {
        Self { start: 0, end: 0 }
    }

    /// Returns `true` if `start >= end`.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Number of bytes covered by the range (saturating at `0`).
    #[inline]
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if `addr` lies in `[start, end)`.
    #[inline]
    pub const fn contains(self, addr: usize) -> bool {
        addr >= self.start && addr < self.end
    }

    /// Returns a range with `start <= end` by swapping endpoints if inverted.
    #[inline]
    pub const fn normalized(self) -> Self {
        if self.start <= self.end {
            self
        } else {
            Self {
                start: self.end,
                end: self.start,
            }
        }
    }

    /// Clamps both endpoints to `0..=mem_size` after normalizing.
    #[inline]
    pub const fn clamp(self, mem_size: usize) -> Self {
        let norm = self.normalized();
        let start = if norm.start > mem_size {
            mem_size
        } else {
            norm.start
        };
        let end = if norm.end > mem_size {
            mem_size
        } else {
            norm.end
        };
        Self { start, end }
    }

    /// Returns the intersection of two ranges, or `None` if disjoint.
    #[inline]
    pub const fn intersection(self, other: Self) -> Option<Self> {
        let a = self.normalized();
        let b = other.normalized();
        let start = if a.start > b.start { a.start } else { b.start };
        let end = if a.end < b.end { a.end } else { b.end };
        if start < end {
            Some(Self { start, end })
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// HexEditorConfig (MemoryEditor options)
// ---------------------------------------------------------------------------

/// Configuration options mirroring `MemoryEditor` fields in `imgui_memory_editor`.
#[derive(Clone, Debug, PartialEq)]
pub struct HexEditorConfig {
    /// Disable editing of byte contents (`MemoryEditor::ReadOnly`).
    pub read_only: bool,
    /// Number of bytes displayed per row (`MemoryEditor::Cols`).
    pub cols: usize,
    /// Display the options button/popup in the footer (`OptShowOptions`).
    pub show_options: bool,
    /// Display the typed scalar data preview footer (`OptShowDataPreview`).
    pub show_data_preview: bool,
    /// Render bytes using HexII notation (`OptShowHexII`).
    pub show_hex_ii: bool,
    /// Display the printable ASCII column on the right (`OptShowAscii`).
    pub show_ascii: bool,
    /// Dim `0x00` bytes with [`Self::grey_out_zero_color`] (`OptGreyOutZeroes`).
    pub grey_out_zeroes: bool,
    /// Display hex digits in uppercase (`A-F`) instead of lowercase (`a-f`)
    /// (`OptUpperCaseHex`).
    pub uppercase_hex: bool,
    /// Insert extra horizontal spacing every `mid_cols_count` bytes (`0` disables)
    /// (`OptMidColsCount`).
    pub mid_cols_count: usize,
    /// Fixed number of address hex digits (`0` auto-computes from buffer size)
    /// (`OptAddrDigitsCount`).
    pub addr_digits_count: usize,
    /// Extra footer height reserved below the scrollable hex child region
    /// (`OptFooterExtraHeight`).
    pub footer_extra_height: f32,
    /// Display the hex/ASCII search bar above the scrolling region.
    pub show_search_bar: bool,
    /// Display the goto-address input in the footer bar.
    pub show_goto_bar: bool,
    /// Display the pinned column offset header row (`00 01 02 ...`).
    pub show_column_header: bool,
    /// Display the selection/size/status summary line in the footer.
    pub show_selection_status: bool,
    /// Background color for highlighted byte ranges (`HighlightColor`).
    pub highlight_color: u32,
    /// Foreground color for `0x00` bytes when [`Self::grey_out_zeroes`] is `true`.
    pub grey_out_zero_color: u32,
    /// Background color for non-active search matches.
    pub search_match_color: u32,
    /// Background color for the active/current search match.
    pub search_current_color: u32,
    /// Background color for the active editing cursor byte.
    pub edit_cursor_color: u32,
    /// Background color for the currently hovered byte cell.
    pub hover_color: u32,
    /// Base address added to buffer offsets when displaying addresses.
    pub base_display_addr: usize,
    /// Active scalar type displayed in the data preview panel.
    pub preview_data_type: HexDataPreviewType,
    /// Byte order used by the data preview panel.
    pub preview_endianness: HexEndianness,
    /// Maximum UTF-8 byte length for the goto input buffer.
    pub max_goto_input_len: usize,
    /// Maximum UTF-8 byte length for the search input buffer.
    pub max_search_input_len: usize,
}

impl Default for HexEditorConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl HexEditorConfig {
    /// Creates a default editable 16-column hex editor configuration.
    #[inline]
    pub const fn new() -> Self {
        Self {
            read_only: false,
            cols: DEFAULT_HEX_COLS,
            show_options: true,
            show_data_preview: false,
            show_hex_ii: false,
            show_ascii: true,
            grey_out_zeroes: true,
            uppercase_hex: true,
            mid_cols_count: DEFAULT_HEX_MID_COLS_COUNT,
            addr_digits_count: DEFAULT_HEX_OPT_ADDR_DIGITS,
            footer_extra_height: DEFAULT_HEX_OPT_FOOTER_EXTRA_HEIGHT,
            show_search_bar: true,
            show_goto_bar: true,
            show_column_header: true,
            show_selection_status: true,
            highlight_color: DEFAULT_HEX_HIGHLIGHT_COLOR,
            grey_out_zero_color: DEFAULT_HEX_GRAY_OUT_ZERO_COLOR,
            search_match_color: DEFAULT_HEX_SEARCH_MATCH_COLOR,
            search_current_color: DEFAULT_HEX_SEARCH_CURRENT_COLOR,
            edit_cursor_color: DEFAULT_HEX_EDIT_CURSOR_COLOR,
            hover_color: DEFAULT_HEX_HOVER_COLOR,
            base_display_addr: 0,
            preview_data_type: HexDataPreviewType::I32,
            preview_endianness: HexEndianness::Little,
            max_goto_input_len: DEFAULT_MAX_GOTO_INPUT_LEN,
            max_search_input_len: DEFAULT_MAX_SEARCH_INPUT_LEN,
        }
    }

    /// Creates a read-only viewer configuration with data preview enabled.
    #[inline]
    pub const fn read_only_viewer() -> Self {
        let mut cfg = Self::new();
        cfg.read_only = true;
        cfg.show_data_preview = true;
        cfg
    }

    /// Builder: sets `cols` (clamped to [`MIN_HEX_COLS`]..=[`MAX_HEX_COLS`]).
    #[inline]
    pub const fn with_cols(mut self, cols: usize) -> Self {
        self.cols = clamp_cols(cols);
        self
    }

    /// Builder: sets `read_only`.
    #[inline]
    pub const fn with_read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    /// Builder: sets `base_display_addr`.
    #[inline]
    pub const fn with_base_addr(mut self, base_display_addr: usize) -> Self {
        self.base_display_addr = base_display_addr;
        self
    }

    /// Builder: sets `show_data_preview`.
    #[inline]
    pub const fn with_data_preview(mut self, show: bool) -> Self {
        self.show_data_preview = show;
        self
    }

    /// Builder: sets `preview_data_type`.
    #[inline]
    pub const fn with_preview_type(mut self, ty: HexDataPreviewType) -> Self {
        self.preview_data_type = ty;
        self
    }

    /// Builder: sets `preview_endianness`.
    #[inline]
    pub const fn with_endianness(mut self, endianness: HexEndianness) -> Self {
        self.preview_endianness = endianness;
        self
    }

    /// Returns `self.cols` clamped to `[MIN_HEX_COLS, MAX_HEX_COLS]`.
    #[inline]
    pub const fn sanitized_cols(&self) -> usize {
        clamp_cols(self.cols)
    }

    /// Computes the number of hex address digits required for `mem_size` bytes.
    ///
    /// When [`Self::addr_digits_count`] is non-zero, returns that fixed width.
    /// Otherwise computes the minimum width >= 4 (rounded up to at least 4 hex
    /// digits) to display `base_display_addr + mem_size - 1`.
    pub const fn compute_addr_digits(&self, mem_size: usize) -> usize {
        if self.addr_digits_count != 0 {
            return self.addr_digits_count;
        }
        let max_addr = if mem_size == 0 {
            self.base_display_addr
        } else {
            self.base_display_addr.saturating_add(mem_size - 1)
        };
        let mut digits = 0usize;
        let mut v = max_addr;
        while v != 0 {
            digits += 1;
            v >>= 4;
        }
        if digits < 4 { 4 } else { digits }
    }
}

#[inline]
const fn clamp_cols(cols: usize) -> usize {
    if cols < MIN_HEX_COLS {
        MIN_HEX_COLS
    } else if cols > MAX_HEX_COLS {
        MAX_HEX_COLS
    } else {
        cols
    }
}

// ---------------------------------------------------------------------------
// HexEditorMetrics (MemoryEditor::Sizes) & HexEditorResponse
// ---------------------------------------------------------------------------

/// Precomputed column geometry and virtual scrolling dimensions matching
/// `MemoryEditor::Sizes`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HexEditorMetrics {
    /// Hex digits displayed in the address gutter.
    pub addr_digits_count: usize,
    /// Pixel height of a single row.
    pub line_height: f32,
    /// Advance width of a single monospace character (`F`).
    pub glyph_width: f32,
    /// Pixel width of a single hex byte cell (`XX `).
    pub hex_cell_width: f32,
    /// Extra pixel spacing inserted after every `mid_cols_count` bytes.
    pub spacing_between_mid_cols: f32,
    /// Local X offset where the first hex byte begins.
    pub pos_hex_start: f32,
    /// Local X offset immediately after the last hex byte.
    pub pos_hex_end: f32,
    /// Local X offset where the ASCII column begins (after separator).
    pub pos_ascii_start: f32,
    /// Local X offset immediately after the ASCII column.
    pub pos_ascii_end: f32,
    /// Recommended minimum window width to fit all columns without clipping.
    pub window_width: f32,
    /// Total number of rows needed for `mem_size` bytes.
    pub total_lines: usize,
    /// Total virtual pixel height of all rows.
    pub total_height: f32,
}

impl HexEditorMetrics {
    /// Computes layout metrics for the given configuration and font dimensions.
    pub fn calc(
        config: &HexEditorConfig,
        mem_size: usize,
        font_size: f32,
        glyph_width: f32,
        item_spacing_y: f32,
        scrollbar_size: f32,
    ) -> Self {
        let cols = config.sanitized_cols();
        let glyph_w = glyph_width.max(1.0);
        let line_h = (font_size + item_spacing_y.max(0.0)).max(1.0);
        let addr_digits = config.compute_addr_digits(mem_size);

        // `0000: ` gutter width: digits + 2 characters padding
        let pos_hex_start = (addr_digits + 2) as f32 * glyph_w;
        // Each hex byte cell occupies 2 digits + 1 space (2.6 * glyph_w compact)
        let hex_cell_width = (glyph_w * 2.5).floor().max(glyph_w * 2.0);

        let mid_cols = config.mid_cols_count;
        let spacing_between_mid_cols = if mid_cols > 0 {
            (hex_cell_width * 0.25).floor().max(2.0)
        } else {
            0.0
        };
        let num_mid_gaps = if mid_cols > 0 && cols > 1 {
            (cols - 1) / mid_cols
        } else {
            0
        };

        let pos_hex_end =
            pos_hex_start + cols as f32 * hex_cell_width + num_mid_gaps as f32 * spacing_between_mid_cols;

        let pos_ascii_start = pos_hex_end + glyph_w * 2.0;
        let pos_ascii_end = if config.show_ascii {
            pos_ascii_start + cols as f32 * glyph_w
        } else {
            pos_hex_end
        };

        let window_width = pos_ascii_end + scrollbar_size + glyph_w * 2.0;
        let total_lines = mem_size.div_ceil(cols);
        let total_height = total_lines as f32 * line_h;

        Self {
            addr_digits_count: addr_digits,
            line_height: line_h,
            glyph_width: glyph_w,
            hex_cell_width,
            spacing_between_mid_cols,
            pos_hex_start,
            pos_hex_end,
            pos_ascii_start,
            pos_ascii_end,
            window_width,
            total_lines,
            total_height,
        }
    }

    /// Returns the local X offset of hex byte column `col`.
    #[inline]
    pub fn hex_col_x(&self, col: usize, mid_cols_count: usize) -> f32 {
        let mid_gaps = if mid_cols_count > 0 {
            col / mid_cols_count
        } else {
            0
        };
        self.pos_hex_start
            + col as f32 * self.hex_cell_width
            + mid_gaps as f32 * self.spacing_between_mid_cols
    }

    /// Returns the local X offset of ASCII character column `col`.
    #[inline]
    pub fn ascii_col_x(&self, col: usize) -> f32 {
        self.pos_ascii_start + col as f32 * self.glyph_width
    }

    /// Hit-tests a local coordinate `(local_x, local_y)` against hex cells.
    pub fn hit_test_hex_byte(
        &self,
        local_x: f32,
        local_y: f32,
        config: &HexEditorConfig,
        mem_size: usize,
    ) -> Option<usize> {
        if local_y < 0.0 || local_x < self.pos_hex_start || local_x >= self.pos_hex_end {
            return None;
        }
        let cols = config.sanitized_cols();
        let row = (local_y / self.line_height).floor() as usize;
        if row >= self.total_lines {
            return None;
        }
        for col in 0..cols {
            let x0 = self.hex_col_x(col, config.mid_cols_count);
            let x1 = x0 + self.hex_cell_width;
            if local_x >= x0 && local_x < x1 {
                let addr = row * cols + col;
                return if addr < mem_size { Some(addr) } else { None };
            }
        }
        None
    }

    /// Hit-tests a local coordinate `(local_x, local_y)` against ASCII cells.
    pub fn hit_test_ascii_byte(
        &self,
        local_x: f32,
        local_y: f32,
        config: &HexEditorConfig,
        mem_size: usize,
    ) -> Option<usize> {
        if !config.show_ascii
            || local_y < 0.0
            || local_x < self.pos_ascii_start
            || local_x >= self.pos_ascii_end
        {
            return None;
        }
        let cols = config.sanitized_cols();
        let row = (local_y / self.line_height).floor() as usize;
        if row >= self.total_lines {
            return None;
        }
        let col = ((local_x - self.pos_ascii_start) / self.glyph_width).floor() as usize;
        if col < cols {
            let addr = row * cols + col;
            if addr < mem_size {
                return Some(addr);
            }
        }
        None
    }
}

/// Summary of events produced by a single [`draw_hex_editor`] frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HexEditorResponse {
    /// `true` if at least one byte in `data` was modified this frame.
    pub data_modified: bool,
    /// Address of the byte modified this frame, if any.
    pub edited_addr: Option<usize>,
    /// Currently selected byte address at frame end.
    pub selected_addr: Option<usize>,
    /// `true` if a `goto` address jump was executed this frame.
    pub goto_applied: bool,
    /// Active search match start offset if a search action occurred.
    pub search_found: Option<usize>,
    /// Total number of search matches currently tracked.
    pub search_count: usize,
    /// `true` if `config.cols` was changed via the UI this frame.
    pub cols_changed: bool,
    /// `true` if `config.read_only` was toggled via the UI this frame.
    pub read_only_toggled: bool,
}

// ---------------------------------------------------------------------------
// Pure parsing, searching, formatting & clipping helpers
// ---------------------------------------------------------------------------

/// Parses a single ASCII hex digit (`0-9`, `a-f`, `A-F`) into `0..=15`.
#[inline]
pub const fn parse_hex_nibble(ch: char) -> Option<u8> {
    match ch {
        '0'..='9' => Some(ch as u8 - b'0'),
        'a'..='f' => Some(ch as u8 - b'a' + 10),
        'A'..='F' => Some(ch as u8 - b'A' + 10),
        _ => None,
    }
}

/// Parses a hexadecimal address string (optional `0x`/`0X` prefix, whitespace,
/// and `_` separators allowed).
pub fn parse_hex_address(input: &str) -> Option<usize> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() {
        return None;
    }
    let mut acc: usize = 0;
    let mut saw_digit = false;
    for ch in hex.chars() {
        if ch == '_' || ch == ' ' {
            continue;
        }
        let digit = parse_hex_nibble(ch)? as usize;
        acc = acc.checked_mul(16)?.checked_add(digit)?;
        saw_digit = true;
    }
    if saw_digit { Some(acc) } else { None }
}

/// Parses a hex search pattern into parallel `(bytes, mask)` vectors.
///
/// - Separators (`' '`, `'\t'`, `','`, `':'`, `'-'`, `'_'`) are ignored.
/// - Optional `0x` / `0X` prefixes are stripped inside tokens.
/// - `??` represents a wildcard byte that matches any value (`mask[i] == false`).
/// - Rejects odd nibble counts and invalid characters.
pub fn parse_hex_search_pattern(input: &str) -> Result<(Vec<u8>, Vec<bool>), String> {
    let mut bytes = Vec::new();
    let mut mask = Vec::new();
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok((bytes, mask));
    }

    for token in trimmed.split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ':' | '-' | '_')) {
        if token.is_empty() {
            continue;
        }
        let tok = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
            .unwrap_or(token);
        if tok.is_empty() {
            return Err("Empty hex token after '0x' prefix".to_owned());
        }
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() % 2 != 0 {
            return Err(format!("Odd number of hex digits in token '{token}'"));
        }
        let mut i = 0;
        while i < chars.len() {
            let c0 = chars[i];
            let c1 = chars[i + 1];
            if c0 == '?' && c1 == '?' {
                bytes.push(0);
                mask.push(false);
            } else if c0 == '?' || c1 == '?' {
                return Err(format!("Half-wildcard '{c0}{c1}' is not supported; use '??'"));
            } else {
                let hi = parse_hex_nibble(c0)
                    .ok_or_else(|| format!("Invalid hex digit '{c0}' in '{token}'"))?;
                let lo = parse_hex_nibble(c1)
                    .ok_or_else(|| format!("Invalid hex digit '{c1}' in '{token}'"))?;
                bytes.push((hi << 4) | lo);
                mask.push(true);
            }
            i += 2;
        }
    }

    Ok((bytes, mask))
}

/// Finds all (possibly overlapping) byte-pattern matches with wildcard mask.
///
/// For each index `i`, `mask[i] == true` requires `data[pos + i] == pattern[i]`,
/// while `mask[i] == false` matches any byte.
pub fn find_pattern_matches(data: &[u8], pattern: &[u8], mask: &[bool]) -> Vec<HexByteRange> {
    let mut matches = Vec::new();
    let pat_len = pattern.len();
    if pat_len == 0 || pat_len != mask.len() || pat_len > data.len() {
        return matches;
    }
    let last_start = data.len() - pat_len;
    let mut start = 0;
    while start <= last_start {
        let mut ok = true;
        for i in 0..pat_len {
            if mask[i] && data[start + i] != pattern[i] {
                ok = false;
                break;
            }
        }
        if ok {
            matches.push(HexByteRange::new(start, start + pat_len));
        }
        start += 1;
    }
    matches
}

/// Finds all (possibly overlapping) ASCII/UTF-8 substring matches in `data`.
pub fn find_ascii_matches(data: &[u8], needle: &str, case_sensitive: bool) -> Vec<HexByteRange> {
    let mut matches = Vec::new();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > data.len() {
        return matches;
    }
    let last_start = data.len() - nb.len();
    let mut start = 0;
    if case_sensitive {
        while start <= last_start {
            if &data[start..start + nb.len()] == nb {
                matches.push(HexByteRange::new(start, start + nb.len()));
            }
            start += 1;
        }
    } else {
        while start <= last_start {
            if data[start..start + nb.len()].eq_ignore_ascii_case(nb) {
                matches.push(HexByteRange::new(start, start + nb.len()));
            }
            start += 1;
        }
    }
    matches
}

/// Formats a single byte as 2 ASCII hex digits (zero heap allocation).
#[inline]
pub const fn format_hex_byte(byte: u8, uppercase: bool) -> [u8; 2] {
    let table = if uppercase {
        HEX_DIGITS_UPPER
    } else {
        HEX_DIGITS_LOWER
    };
    [table[(byte >> 4) as usize], table[(byte & 0x0F) as usize]]
}

/// Formats a byte using Dear ImGui `MemoryEditor`'s HexII representation:
/// - `0x00` -> `"  "` (two spaces)
/// - printable ASCII (`0x20..0x7F`) -> `".c"`
/// - `0xFF` -> `"##"`
/// - otherwise -> two hex digits
#[inline]
pub const fn format_hex_ii(byte: u8, uppercase: bool) -> [u8; 2] {
    if byte == 0x00 {
        [b' ', b' ']
    } else if byte >= 0x20 && byte < 0x7F {
        [b'.', byte]
    } else if byte == 0xFF {
        [b'#', b'#']
    } else {
        format_hex_byte(byte, uppercase)
    }
}

/// Formats a byte for the ASCII gutter (printable `0x20..0x7F` or `'.'`).
#[inline]
pub const fn format_ascii_byte(byte: u8) -> char {
    if byte >= 0x20 && byte < 0x7F {
        byte as char
    } else {
        '.'
    }
}

/// Formats a byte as 8 ASCII binary digits (`'0'` / `'1'`).
#[inline]
pub const fn format_binary_u8(byte: u8) -> [u8; 8] {
    let mut out = [b'0'; 8];
    let mut i = 0;
    while i < 8 {
        if (byte & (1 << (7 - i))) != 0 {
            out[i] = b'1';
        }
        i += 1;
    }
    out
}

/// Formats a zero-padded hexadecimal address into a stack buffer.
pub fn format_address(addr: usize, digits: usize, uppercase: bool, out: &mut StackFmt<32>) {
    out.clear();
    let table = if uppercase {
        HEX_DIGITS_UPPER
    } else {
        HEX_DIGITS_LOWER
    };
    let max_digits = (usize::BITS / 4) as usize;
    let mut tmp = [b'0'; 16];
    let mut v = addr;
    let mut used = 0usize;
    while v != 0 && used < max_digits && used < 16 {
        tmp[used] = table[v & 0x0F];
        v >>= 4;
        used += 1;
    }
    let width = digits.clamp(1, 16).max(used);
    for i in (0..width).rev() {
        out.push_char(tmp[i] as char);
    }
}

/// Formats a float cleanly for the data preview readout.
fn format_f32_preview(v: f32, out: &mut String) {
    if v.is_nan() {
        out.push_str("NaN");
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            out.push_str("-inf");
        } else {
            out.push_str("inf");
        }
    } else if v == 0.0 {
        if v.is_sign_negative() {
            out.push_str("-0");
        } else {
            out.push('0');
        }
    } else if v.abs() >= 1.0e7 || v.abs() < 1.0e-4 {
        let _ = write!(out, "{v:e}");
    } else {
        let _ = write!(out, "{v}");
    }
}

/// Formats an `f64` cleanly for the data preview readout.
fn format_f64_preview(v: f64, out: &mut String) {
    if v.is_nan() {
        out.push_str("NaN");
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            out.push_str("-inf");
        } else {
            out.push_str("inf");
        }
    } else if v == 0.0 {
        if v.is_sign_negative() {
            out.push_str("-0");
        } else {
            out.push('0');
        }
    } else if v.abs() >= 1.0e12 || v.abs() < 1.0e-5 {
        let _ = write!(out, "{v:e}");
    } else {
        let _ = write!(out, "{v}");
    }
}

/// Decodes `bytes` (length == `data_type.byte_width()`) using `endianness`
/// and appends the formatted text to `out`.
fn write_decoded_value(
    bytes: &[u8],
    data_type: HexDataPreviewType,
    endianness: HexEndianness,
    out: &mut String,
) {
    match data_type {
        HexDataPreviewType::I8 => {
            let _ = write!(out, "{}", bytes[0] as i8);
        }
        HexDataPreviewType::U8 => {
            let _ = write!(out, "{}", bytes[0]);
        }
        HexDataPreviewType::I16 => {
            let arr = [bytes[0], bytes[1]];
            let val = match endianness {
                HexEndianness::Little => i16::from_le_bytes(arr),
                HexEndianness::Big => i16::from_be_bytes(arr),
            };
            let _ = write!(out, "{val}");
        }
        HexDataPreviewType::U16 => {
            let arr = [bytes[0], bytes[1]];
            let val = match endianness {
                HexEndianness::Little => u16::from_le_bytes(arr),
                HexEndianness::Big => u16::from_be_bytes(arr),
            };
            let _ = write!(out, "{val}");
        }
        HexDataPreviewType::I32 => {
            let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
            let val = match endianness {
                HexEndianness::Little => i32::from_le_bytes(arr),
                HexEndianness::Big => i32::from_be_bytes(arr),
            };
            let _ = write!(out, "{val}");
        }
        HexDataPreviewType::U32 => {
            let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
            let val = match endianness {
                HexEndianness::Little => u32::from_le_bytes(arr),
                HexEndianness::Big => u32::from_be_bytes(arr),
            };
            let _ = write!(out, "{val}");
        }
        HexDataPreviewType::I64 => {
            let arr = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            let val = match endianness {
                HexEndianness::Little => i64::from_le_bytes(arr),
                HexEndianness::Big => i64::from_be_bytes(arr),
            };
            let _ = write!(out, "{val}");
        }
        HexDataPreviewType::U64 => {
            let arr = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            let val = match endianness {
                HexEndianness::Little => u64::from_le_bytes(arr),
                HexEndianness::Big => u64::from_be_bytes(arr),
            };
            let _ = write!(out, "{val}");
        }
        HexDataPreviewType::F32 => {
            let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
            let val = match endianness {
                HexEndianness::Little => f32::from_le_bytes(arr),
                HexEndianness::Big => f32::from_be_bytes(arr),
            };
            format_f32_preview(val, out);
        }
        HexDataPreviewType::F64 => {
            let arr = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            let val = match endianness {
                HexEndianness::Little => f64::from_le_bytes(arr),
                HexEndianness::Big => f64::from_be_bytes(arr),
            };
            format_f64_preview(val, out);
        }
        HexDataPreviewType::Binary => {
            let bits = format_binary_u8(bytes[0]);
            if let Ok(s) = core::str::from_utf8(&bits) {
                out.push_str(s);
            }
        }
    }
}

/// Formats the value at `addr` in `data` as `data_type` using `endianness`.
///
/// Returns `"N/A"` if `addr` is out of bounds or fewer than
/// `data_type.byte_width()` bytes remain in `data`.
pub fn format_data_preview(
    data: &[u8],
    addr: usize,
    data_type: HexDataPreviewType,
    endianness: HexEndianness,
) -> String {
    let mut out = String::new();
    format_data_preview_into(data, addr, data_type, endianness, &mut out);
    out
}

/// Zero-allocation-after-warmup variant of [`format_data_preview`].
pub fn format_data_preview_into(
    data: &[u8],
    addr: usize,
    data_type: HexDataPreviewType,
    endianness: HexEndianness,
    out: &mut String,
) {
    out.clear();
    let width = data_type.byte_width();
    if addr >= data.len() || data.len() - addr < width {
        out.push_str("N/A");
        return;
    }
    write_decoded_value(&data[addr..addr + width], data_type, endianness, out);
}

/// Matches `imgui_memory_editor`'s `DataPreviewData` behavior by zero-padding
/// trailing bytes past the end of `data`.
///
/// Returns `"N/A"` only when `addr >= data.len()`.
pub fn format_data_preview_zero_padded(
    data: &[u8],
    addr: usize,
    data_type: HexDataPreviewType,
    endianness: HexEndianness,
) -> String {
    let mut out = String::new();
    if addr >= data.len() {
        out.push_str("N/A");
        return out;
    }
    let width = data_type.byte_width();
    let mut buf = [0u8; 8];
    let avail = (data.len() - addr).min(width);
    buf[..avail].copy_from_slice(&data[addr..addr + avail]);
    write_decoded_value(&buf[..width], data_type, endianness, &mut out);
    out
}

/// Formats `data[addr..]` as every [`HexDataPreviewType`] variant.
pub fn format_data_preview_all(
    data: &[u8],
    addr: usize,
    endianness: HexEndianness,
) -> [(HexDataPreviewType, String); HexDataPreviewType::COUNT] {
    HexDataPreviewType::ALL.map(|ty| (ty, format_data_preview(data, addr, ty, endianness)))
}

/// Parses a preview-formatted scalar string back into raw bytes using
/// `endianness` (inverse helper of [`format_data_preview`]).
pub fn parse_data_preview_value(
    data_type: HexDataPreviewType,
    endianness: HexEndianness,
    input: &str,
) -> Option<Vec<u8>> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }
    let bytes = match data_type {
        HexDataPreviewType::I8 => vec![s.parse::<i8>().ok()? as u8],
        HexDataPreviewType::U8 => vec![s.parse::<u8>().ok()?],
        HexDataPreviewType::I16 => {
            let v = s.parse::<i16>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::U16 => {
            let v = s.parse::<u16>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::I32 => {
            let v = s.parse::<i32>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::U32 => {
            let v = s.parse::<u32>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::I64 => {
            let v = s.parse::<i64>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::U64 => {
            let v = s.parse::<u64>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::F32 => {
            let v = s.parse::<f32>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::F64 => {
            let v = s.parse::<f64>().ok()?;
            match endianness {
                HexEndianness::Little => v.to_le_bytes().to_vec(),
                HexEndianness::Big => v.to_be_bytes().to_vec(),
            }
        }
        HexDataPreviewType::Binary => {
            let stripped = s
                .strip_prefix("0b")
                .or_else(|| s.strip_prefix("0B"))
                .unwrap_or(s);
            if stripped.is_empty() || stripped.len() > 8 {
                return None;
            }
            let mut val = 0u8;
            for ch in stripped.chars() {
                val = (val << 1)
                    | match ch {
                        '0' => 0,
                        '1' => 1,
                        _ => return None,
                    };
            }
            vec![val]
        }
    };
    Some(bytes)
}

/// Formats a byte subrange as hexadecimal text (optionally space-separated).
pub fn copy_range_as_hex(
    data: &[u8],
    range: HexByteRange,
    uppercase: bool,
    spaced: bool,
) -> String {
    let r = range.clamp(data.len());
    if r.is_empty() {
        return String::new();
    }
    let cap = r.len() * if spaced { 3 } else { 2 };
    let mut out = String::with_capacity(cap);
    for (i, &b) in data[r.start..r.end].iter().enumerate() {
        if spaced && i > 0 {
            out.push(' ');
        }
        let pair = format_hex_byte(b, uppercase);
        out.push(pair[0] as char);
        out.push(pair[1] as char);
    }
    out
}

/// Formats a byte subrange as printable ASCII (non-printable bytes become `'.'`).
pub fn copy_range_as_ascii(data: &[u8], range: HexByteRange) -> String {
    let r = range.clamp(data.len());
    if r.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(r.len());
    for &b in &data[r.start..r.end] {
        out.push(format_ascii_byte(b));
    }
    out
}

/// Formats a full hex dump row into `out` (useful for export, tooltips, and tests).
pub fn compute_hex_line_text(
    data: &[u8],
    row_addr: usize,
    config: &HexEditorConfig,
    out: &mut String,
) {
    out.clear();
    let cols = config.sanitized_cols();
    let digits = config.compute_addr_digits(data.len());
    let mut addr_fmt = StackFmt::<32>::new();
    let display_addr = config.base_display_addr.saturating_add(row_addr);
    format_address(display_addr, digits, config.uppercase_hex, &mut addr_fmt);
    out.push_str(addr_fmt.as_str());
    out.push_str(": ");

    for col in 0..cols {
        if config.mid_cols_count > 0 && col > 0 && col % config.mid_cols_count == 0 {
            out.push(' ');
        }
        let addr = row_addr + col;
        if addr < data.len() {
            let b = data[addr];
            let pair = if config.show_hex_ii {
                format_hex_ii(b, config.uppercase_hex)
            } else {
                format_hex_byte(b, config.uppercase_hex)
            };
            out.push(pair[0] as char);
            out.push(pair[1] as char);
        } else {
            out.push_str("  ");
        }
        if col + 1 < cols {
            out.push(' ');
        }
    }

    if config.show_ascii {
        out.push_str("  |");
        for col in 0..cols {
            let addr = row_addr + col;
            if addr < data.len() {
                out.push(format_ascii_byte(data[addr]));
            } else {
                out.push(' ');
            }
        }
        out.push('|');
    }
}

/// Computes the visible half-open row range `[start_row, end_row)` for virtual
/// clipping of large buffers.
pub fn compute_visible_row_range(
    scroll_y: f32,
    viewport_h: f32,
    line_height: f32,
    total_lines: usize,
) -> (usize, usize) {
    if total_lines == 0 || line_height <= 0.0 || !line_height.is_finite() {
        return (0, 0);
    }
    let sy = scroll_y.max(0.0);
    let vh = viewport_h.max(0.0);
    let first = (sy / line_height).floor() as usize;
    let last = ((sy + vh) / line_height).ceil() as usize + 1;
    let start = first.min(total_lines);
    let end = last.min(total_lines).max(start);
    (start, end)
}

/// Computes a clamped `scroll.y` value that brings `addr`'s row into the center
/// of the viewport.
pub fn compute_scroll_y_for_addr(
    addr: usize,
    cols: usize,
    line_height: f32,
    viewport_h: f32,
    total_lines: usize,
) -> f32 {
    if total_lines == 0 || line_height <= 0.0 {
        return 0.0;
    }
    let c = clamp_cols(cols);
    let row = (addr / c).min(total_lines.saturating_sub(1));
    let total_h = total_lines as f32 * line_height;
    let max_scroll = (total_h - viewport_h).max(0.0);
    let target = row as f32 * line_height - (viewport_h - line_height).max(0.0) * 0.5;
    target.clamp(0.0, max_scroll)
}

// ---------------------------------------------------------------------------
// HexEditorState
// ---------------------------------------------------------------------------

/// Persistent per-instance state for an interactive hex editor widget.
///
/// Zero global statics or `Rc<RefCell<_>>` are used; callers store one
/// [`HexEditorState`] per editor instance.
#[derive(Clone, Debug)]
pub struct HexEditorState {
    /// Editor configuration and visual options.
    pub config: HexEditorConfig,

    /// Currently selected byte offset being edited (or inspected if read-only).
    pub data_editing_addr: Option<usize>,
    /// Active nibble index inside [`Self::data_editing_addr`] (`0` = high, `1` = low).
    pub data_editing_nibble: u8,
    /// One-shot flag requesting focus return to the editing cursor.
    pub data_editing_take_focus: bool,
    /// Two-character hex representation of the byte currently under edit.
    pub data_input_buf: String,

    /// Byte offset currently inspected in the data preview panel.
    pub data_preview_addr: Option<usize>,

    /// Editable goto address input string (`GotoAddrAndHighlight`).
    pub goto_addr_buf: String,
    /// Pending byte offset jump consumed on the next frame (or explicitly).
    pub goto_addr: Option<usize>,

    /// Optional half-open byte highlight range `[start, end)`.
    pub highlight_range: Option<HexByteRange>,

    /// Editable search query text.
    pub search_buf: String,
    /// Active search query mode (hex byte pattern or ASCII text).
    pub search_mode: HexSearchMode,
    /// Case sensitivity for ASCII search mode.
    pub search_case_sensitive: bool,
    /// Cached byte ranges matching the last executed search.
    pub search_matches: Vec<HexByteRange>,
    /// Index into [`Self::search_matches`] of the currently focused match.
    pub search_current_idx: Option<usize>,
    /// Parse error from the last hex search attempt, if any.
    pub search_error: Option<String>,
    /// Reusable parsed hex pattern bytes buffer.
    pub search_pattern_bytes: Vec<u8>,
    /// Reusable wildcard mask parallel to [`Self::search_pattern_bytes`].
    pub search_pattern_mask: Vec<bool>,

    /// Last transient status message displayed in the footer.
    pub status_message: String,
    /// Pending explicit vertical scroll offset applied at next child begin.
    pub pending_scroll_y: Option<f32>,
    /// Vertical scroll position observed on the most recent frame.
    pub last_scroll_y: f32,
    /// Horizontal scroll position observed on the most recent frame.
    pub last_scroll_x: f32,
    /// Last rendered visible row range `[start_row, end_row)`.
    pub last_visible_rows: (usize, usize),
    /// Byte offset hovered on the most recent frame.
    pub last_hovered_addr: Option<usize>,
    /// Cumulative number of nibble/byte edits performed through this state.
    pub total_edits: usize,
    /// Context menu target byte offset when right-clicked inside the hex view.
    context_menu_addr: Option<usize>,
    /// Reusable scratch buffer for preview value formatting.
    preview_scratch: String,
}

impl Default for HexEditorState {
    fn default() -> Self {
        Self::new()
    }
}

impl HexEditorState {
    /// Creates a new [`HexEditorState`] with default [`HexEditorConfig`].
    pub fn new() -> Self {
        Self::with_config(HexEditorConfig::new())
    }

    /// Creates a new [`HexEditorState`] using a custom [`HexEditorConfig`].
    pub fn with_config(config: HexEditorConfig) -> Self {
        let goto_cap = config.max_goto_input_len;
        let search_cap = config.max_search_input_len;
        Self {
            config,
            data_editing_addr: None,
            data_editing_nibble: 0,
            data_editing_take_focus: false,
            data_input_buf: String::with_capacity(4),
            data_preview_addr: None,
            goto_addr_buf: String::with_capacity(goto_cap),
            goto_addr: None,
            highlight_range: None,
            search_buf: String::with_capacity(search_cap),
            search_mode: HexSearchMode::Hex,
            search_case_sensitive: false,
            search_matches: Vec::new(),
            search_current_idx: None,
            search_error: None,
            search_pattern_bytes: Vec::new(),
            search_pattern_mask: Vec::new(),
            status_message: String::new(),
            pending_scroll_y: None,
            last_scroll_y: 0.0,
            last_scroll_x: 0.0,
            last_visible_rows: (0, 0),
            last_hovered_addr: None,
            total_edits: 0,
            context_menu_addr: None,
            preview_scratch: String::with_capacity(64),
        }
    }

    /// Creates a new state configured with `cols` bytes per row.
    #[inline]
    pub fn with_cols(cols: usize) -> Self {
        Self::with_config(HexEditorConfig::new().with_cols(cols))
    }

    // -- Config convenience getters / setters --

    /// Returns the clamped number of columns per row.
    #[inline]
    pub const fn cols(&self) -> usize {
        self.config.sanitized_cols()
    }

    /// Sets the number of columns per row (clamped to `[MIN_HEX_COLS, MAX_HEX_COLS]`).
    #[inline]
    pub fn set_cols(&mut self, cols: usize) {
        self.config.cols = clamp_cols(cols);
    }

    /// Returns `true` when read-only mode is enabled.
    #[inline]
    pub const fn is_read_only(&self) -> bool {
        self.config.read_only
    }

    /// Enables or disables read-only mode.
    #[inline]
    pub fn set_read_only(&mut self, read_only: bool) {
        self.config.read_only = read_only;
    }

    /// Returns the active data preview type.
    #[inline]
    pub const fn preview_type(&self) -> HexDataPreviewType {
        self.config.preview_data_type
    }

    /// Sets the active data preview type.
    #[inline]
    pub fn set_preview_type(&mut self, ty: HexDataPreviewType) {
        self.config.preview_data_type = ty;
    }

    /// Returns the active preview endianness.
    #[inline]
    pub const fn endianness(&self) -> HexEndianness {
        self.config.preview_endianness
    }

    /// Sets the active preview endianness.
    #[inline]
    pub fn set_endianness(&mut self, endianness: HexEndianness) {
        self.config.preview_endianness = endianness;
    }

    /// Toggles preview endianness between little and big endian.
    #[inline]
    pub fn toggle_endianness(&mut self) -> HexEndianness {
        self.config.preview_endianness = self.config.preview_endianness.toggle();
        self.config.preview_endianness
    }

    // -- Goto address --

    /// Requests jumping to buffer offset `addr` on the next draw frame.
    #[inline]
    pub fn request_goto_addr(&mut self, addr: usize) {
        self.goto_addr = Some(addr);
        self.data_editing_addr = Some(addr);
        self.data_editing_nibble = 0;
        self.data_preview_addr = Some(addr);
    }

    /// Requests jumping to a displayed address (subtracts `base_display_addr`).
    #[inline]
    pub fn request_goto_display_addr(&mut self, display_addr: usize) -> Option<usize> {
        let rel = display_addr.checked_sub(self.config.base_display_addr)?;
        self.request_goto_addr(rel);
        Some(rel)
    }

    /// Parses `text` as a hexadecimal address (relative offset if
    /// `base_display_addr == 0`, or display address converted relative when in
    /// range) and schedules a jump if valid.
    pub fn parse_and_goto(&mut self, text: &str, mem_len: usize) -> Option<usize> {
        if mem_len == 0 {
            self.status_message = "Buffer is empty".to_owned();
            return None;
        }
        let parsed = parse_hex_address(text)?;
        let offset = if self.config.base_display_addr != 0
            && parsed >= self.config.base_display_addr
        {
            parsed - self.config.base_display_addr
        } else {
            parsed
        };
        if offset >= mem_len {
            self.status_message = format!("Address 0x{parsed:X} out of range");
            return None;
        }
        self.request_goto_addr(offset);
        self.set_highlight_byte(offset);
        self.status_message = format!(
            "Jumped to 0x{:X}",
            self.config.base_display_addr.saturating_add(offset)
        );
        Some(offset)
    }

    /// Consumes and returns any pending goto address.
    #[inline]
    pub fn consume_goto_addr(&mut self) -> Option<usize> {
        self.goto_addr.take()
    }

    // -- Byte highlight range --

    /// Sets the highlighted half-open byte range `[start, end)`.
    ///
    /// Inverted endpoints are normalized automatically; empty ranges clear the
    /// highlight.
    #[inline]
    pub fn set_highlight_range(&mut self, start: usize, end: usize) {
        let r = HexByteRange::new(start, end).normalized();
        self.highlight_range = if r.is_empty() { None } else { Some(r) };
    }

    /// Highlights a single byte `[addr, addr + 1)`.
    #[inline]
    pub fn set_highlight_byte(&mut self, addr: usize) {
        self.highlight_range = Some(HexByteRange::single(addr));
    }

    /// Clears the current byte highlight range.
    #[inline]
    pub fn clear_highlight(&mut self) {
        self.highlight_range = None;
    }

    /// Returns the active highlight range, if any.
    #[inline]
    pub const fn highlight_range(&self) -> Option<HexByteRange> {
        self.highlight_range
    }

    /// Returns `true` if `addr` is inside the active highlight range.
    #[inline]
    pub const fn is_byte_highlighted(&self, addr: usize) -> bool {
        match self.highlight_range {
            Some(r) => r.contains(addr),
            None => false,
        }
    }

    // -- Selection & nibble editing --

    /// Selects `addr` as the active editing and preview cursor.
    pub fn select_byte(&mut self, addr: usize, mem_len: usize) {
        if mem_len == 0 {
            self.clear_selection();
            return;
        }
        let clamped = addr.min(mem_len - 1);
        self.data_editing_addr = Some(clamped);
        self.data_editing_nibble = 0;
        self.data_preview_addr = Some(clamped);
        self.data_editing_take_focus = true;
    }

    /// Clears the active editing cursor selection.
    #[inline]
    pub fn clear_selection(&mut self) {
        self.data_editing_addr = None;
        self.data_editing_nibble = 0;
        self.data_editing_take_focus = false;
        self.data_input_buf.clear();
    }

    /// Returns the currently selected byte offset, if any.
    #[inline]
    pub const fn selected_addr(&self) -> Option<usize> {
        self.data_editing_addr
    }

    /// Moves the editing cursor by `delta` bytes, clamping within `0..mem_len`.
    pub fn move_cursor(&mut self, delta: isize, mem_len: usize) -> Option<usize> {
        if mem_len == 0 {
            self.clear_selection();
            return None;
        }
        let cur = self.data_editing_addr.unwrap_or(0) as isize;
        let next = (cur + delta).clamp(0, (mem_len - 1) as isize) as usize;
        self.data_editing_addr = Some(next);
        self.data_editing_nibble = 0;
        self.data_preview_addr = Some(next);
        Some(next)
    }

    /// Moves the editing cursor vertically by `delta_rows` rows.
    #[inline]
    pub fn move_cursor_row(&mut self, delta_rows: isize, mem_len: usize) -> Option<usize> {
        let delta = delta_rows.saturating_mul(self.cols() as isize);
        self.move_cursor(delta, mem_len)
    }

    /// Synchronizes [`Self::data_input_buf`] with the byte at
    /// [`Self::data_editing_addr`].
    pub fn sync_data_input_buf(&mut self, data: &[u8]) {
        self.data_input_buf.clear();
        if let Some(addr) = self.data_editing_addr
            && addr < data.len()
        {
            let pair = format_hex_byte(data[addr], self.config.uppercase_hex);
            self.data_input_buf.push(pair[0] as char);
            self.data_input_buf.push(pair[1] as char);
        }
    }

    /// Writes a hex nibble (`0..=15`) at the current editing cursor and nibble
    /// position, advancing the cursor when the low nibble completes.
    ///
    /// Returns `Some(edited_addr)` when a byte was written, or `None` when
    /// read-only, no byte is selected, out of bounds, or `nibble > 15`.
    pub fn apply_nibble_digit(&mut self, data: &mut [u8], nibble: u8) -> Option<usize> {
        if self.config.read_only || nibble > 0x0F || data.is_empty() {
            return None;
        }
        let addr = self.data_editing_addr?;
        if addr >= data.len() {
            return None;
        }
        let old = data[addr];
        let new_byte = if self.data_editing_nibble == 0 {
            (old & 0x0F) | (nibble << 4)
        } else {
            (old & 0xF0) | nibble
        };
        data[addr] = new_byte;
        self.total_edits = self.total_edits.saturating_add(1);
        self.data_preview_addr = Some(addr);

        if self.data_editing_nibble == 0 {
            self.data_editing_nibble = 1;
        } else if addr + 1 < data.len() {
            self.data_editing_addr = Some(addr + 1);
            self.data_editing_nibble = 0;
            self.data_preview_addr = Some(addr + 1);
        } else {
            self.data_editing_nibble = 1;
        }
        self.sync_data_input_buf(data);
        Some(addr)
    }

    /// Parses `ch` as a hex nibble and applies it via [`Self::apply_nibble_digit`].
    #[inline]
    pub fn apply_nibble_char(&mut self, data: &mut [u8], ch: char) -> Option<usize> {
        let nibble = parse_hex_nibble(ch)?;
        self.apply_nibble_digit(data, nibble)
    }

    /// Writes a complete byte at the active cursor and advances to the next byte.
    pub fn write_byte_at_cursor(&mut self, data: &mut [u8], byte: u8) -> Option<usize> {
        if self.config.read_only || data.is_empty() {
            return None;
        }
        let addr = self.data_editing_addr?;
        if addr >= data.len() {
            return None;
        }
        data[addr] = byte;
        self.total_edits = self.total_edits.saturating_add(1);
        if addr + 1 < data.len() {
            self.data_editing_addr = Some(addr + 1);
            self.data_preview_addr = Some(addr + 1);
        }
        self.data_editing_nibble = 0;
        self.sync_data_input_buf(data);
        Some(addr)
    }

    /// Moves the nibble cursor backward one position (and zeroes the stepped-back
    /// nibble when editable). Returns `true` if the cursor moved or edited.
    pub fn backspace_nibble(&mut self, data: &mut [u8]) -> bool {
        if self.config.read_only || data.is_empty() {
            return false;
        }
        let Some(addr) = self.data_editing_addr else {
            return false;
        };
        if addr >= data.len() {
            return false;
        }
        if self.data_editing_nibble == 1 {
            self.data_editing_nibble = 0;
            data[addr] &= 0xF0;
            self.total_edits = self.total_edits.saturating_add(1);
            self.sync_data_input_buf(data);
            true
        } else if addr > 0 {
            let prev = addr - 1;
            self.data_editing_addr = Some(prev);
            self.data_editing_nibble = 1;
            self.data_preview_addr = Some(prev);
            data[prev] &= 0xF0;
            self.total_edits = self.total_edits.saturating_add(1);
            self.sync_data_input_buf(data);
            true
        } else {
            data[0] &= 0x0F;
            self.total_edits = self.total_edits.saturating_add(1);
            self.sync_data_input_buf(data);
            true
        }
    }

    // -- Search (Hex & ASCII) --

    /// Executes the search query in [`Self::search_buf`] against `data`.
    ///
    /// Populates [`Self::search_matches`], focuses the first match (if any),
    /// schedules a jump to it, and returns the total number of matches.
    pub fn execute_search(&mut self, data: &[u8]) -> usize {
        self.search_matches.clear();
        self.search_current_idx = None;
        self.search_error = None;
        self.search_pattern_bytes.clear();
        self.search_pattern_mask.clear();

        if self.search_buf.trim().is_empty() && matches!(self.search_mode, HexSearchMode::Hex) {
            self.status_message.clear();
            return 0;
        }
        if self.search_buf.is_empty() {
            self.status_message.clear();
            return 0;
        }

        match self.search_mode {
            HexSearchMode::Hex => match parse_hex_search_pattern(&self.search_buf) {
                Ok((pat, mask)) => {
                    self.search_matches = find_pattern_matches(data, &pat, &mask);
                    self.search_pattern_bytes = pat;
                    self.search_pattern_mask = mask;
                }
                Err(err) => {
                    self.status_message = err.clone();
                    self.search_error = Some(err);
                    return 0;
                }
            },
            HexSearchMode::Ascii => {
                self.search_matches =
                    find_ascii_matches(data, &self.search_buf, self.search_case_sensitive);
            }
        }

        let count = self.search_matches.len();
        if count > 0 {
            self.search_current_idx = Some(0);
            let first = self.search_matches[0];
            self.request_goto_addr(first.start);
            self.status_message = format!("Match 1/{count} at 0x{:X}", first.start);
        } else {
            self.status_message = "No matches found".to_owned();
        }
        count
    }

    /// Advances to the next cached search match (wrapping to index `0`).
    pub fn search_next(&mut self, mem_len: usize) -> Option<HexByteRange> {
        let len = self.search_matches.len();
        if len == 0 {
            return None;
        }
        let next = match self.search_current_idx {
            Some(i) => (i + 1) % len,
            None => 0,
        };
        self.search_current_idx = Some(next);
        let m = self.search_matches[next];
        if m.start < mem_len {
            self.request_goto_addr(m.start);
        }
        self.status_message = format!("Match {}/{} at 0x{:X}", next + 1, len, m.start);
        Some(m)
    }

    /// Moves to the previous cached search match (wrapping to the last match).
    pub fn search_prev(&mut self, mem_len: usize) -> Option<HexByteRange> {
        let len = self.search_matches.len();
        if len == 0 {
            return None;
        }
        let prev = match self.search_current_idx {
            Some(0) | None => len - 1,
            Some(i) => i - 1,
        };
        self.search_current_idx = Some(prev);
        let m = self.search_matches[prev];
        if m.start < mem_len {
            self.request_goto_addr(m.start);
        }
        self.status_message = format!("Match {}/{} at 0x{:X}", prev + 1, len, m.start);
        Some(m)
    }

    /// Clears the current search query, matches, and error state.
    pub fn clear_search(&mut self) {
        self.search_buf.clear();
        self.search_matches.clear();
        self.search_current_idx = None;
        self.search_error = None;
        self.search_pattern_bytes.clear();
        self.search_pattern_mask.clear();
        self.status_message.clear();
    }

    /// Returns the currently focused search match range, if any.
    #[inline]
    pub fn current_search_match(&self) -> Option<HexByteRange> {
        let idx = self.search_current_idx?;
        self.search_matches.get(idx).copied()
    }

    /// Checks whether `addr` lies in any search match and whether it belongs
    /// to the active/current search match.
    ///
    /// Returns `(is_any_match, is_current_match)`.
    pub fn is_byte_in_search_match(&self, addr: usize) -> (bool, bool) {
        if self.search_matches.is_empty() {
            return (false, false);
        }
        let mut any = false;
        let current = self.search_current_idx;
        let mut is_curr = false;
        for (i, r) in self.search_matches.iter().enumerate() {
            if r.contains(addr) {
                any = true;
                if Some(i) == current {
                    is_curr = true;
                    break;
                }
            }
        }
        (any, is_curr)
    }

    // -- Data preview helpers --

    /// Formats the preview value at [`Self::data_preview_addr`] (falling back
    /// to [`Self::data_editing_addr`] or `0`).
    pub fn preview_value(&self, data: &[u8]) -> String {
        let addr = self
            .data_preview_addr
            .or(self.data_editing_addr)
            .unwrap_or(0);
        format_data_preview(
            data,
            addr,
            self.config.preview_data_type,
            self.config.preview_endianness,
        )
    }
}

// ---------------------------------------------------------------------------
// Interactive Dear ImGui rendering
// ---------------------------------------------------------------------------

enum DataBuf<'a> {
    ReadOnly(&'a [u8]),
    ReadWrite(&'a mut [u8]),
}

impl<'a> DataBuf<'a> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::ReadOnly(s) => s,
            Self::ReadWrite(s) => s,
        }
    }
}

/// Draws an interactive hex editor inside the current window
/// (`MemoryEditor::DrawContents`).
pub fn draw_hex_editor(
    ctx: &mut Context,
    state: &mut HexEditorState,
    data: &mut [u8],
) -> HexEditorResponse {
    draw_hex_editor_core(ctx, state, DataBuf::ReadWrite(data))
}

/// Draws a read-only hex viewer for an immutable slice.
///
/// Temporarily enforces `read_only = true` for the duration of the frame and
/// restores the caller's configured flag afterward.
pub fn draw_hex_editor_readonly(
    ctx: &mut Context,
    state: &mut HexEditorState,
    data: &[u8],
) -> HexEditorResponse {
    let saved_ro = state.config.read_only;
    state.config.read_only = true;
    let res = draw_hex_editor_core(ctx, state, DataBuf::ReadOnly(data));
    state.config.read_only = saved_ro;
    res
}

/// Draws a standalone hex editor window (`MemoryEditor::DrawWindow`).
///
/// When `open` is `Some(&mut flag)`, a close button is rendered in the window
/// title bar.
pub fn draw_hex_editor_window(
    ctx: &mut Context,
    title: &str,
    open: Option<&mut bool>,
    state: &mut HexEditorState,
    data: &mut [u8],
) -> HexEditorResponse {
    let glyph_w = measure_mono_glyph_width(ctx);
    let metrics = HexEditorMetrics::calc(
        &state.config,
        data.len(),
        ctx.fonts.font_size,
        glyph_w,
        ctx.style.item_spacing.y,
        ctx.style.scrollbar_size,
    );
    let initial_h = (metrics.line_height * 22.0 + 120.0).max(260.0);
    ctx.set_next_window_size(
        Vec2::new(metrics.window_width.max(420.0), initial_h),
        Cond::FIRST_USE_EVER,
    );
    let mut response = HexEditorResponse::default();
    if ctx.begin_ex(title, open, WindowFlags::NO_SCROLLBAR) {
        response = draw_hex_editor(ctx, state, data);
    }
    ctx.end();
    response
}

fn measure_mono_glyph_width(ctx: &Context) -> f32 {
    ctx.calc_text_size("F", false)
        .x
        .max(ctx.fonts.fallback_advance_x)
        .max(1.0)
}

fn draw_hex_editor_core(
    ctx: &mut Context,
    state: &mut HexEditorState,
    mut data: DataBuf<'_>,
) -> HexEditorResponse {
    let mut response = HexEditorResponse::default();
    if !ctx.current_window_idx.is_valid() || ctx.current_window().skip_items {
        return response;
    }

    let push_id = match data {
        DataBuf::ReadOnly(_) => "##HexEditorRO",
        DataBuf::ReadWrite(_) => "##HexEditor",
    };
    ctx.push_id_str(push_id);
    let frame_h = ctx.get_frame_height_with_spacing();
    let glyph_w = measure_mono_glyph_width(ctx);
    let metrics = HexEditorMetrics::calc(
        &state.config,
        data.as_slice().len(),
        ctx.fonts.font_size,
        glyph_w,
        ctx.style.item_spacing.y,
        ctx.style.scrollbar_size,
    );

    if state.config.show_search_bar {
        draw_search_bar(ctx, state, data.as_slice(), &mut response);
    }

    if state.config.show_column_header {
        draw_column_header(ctx, &state.config, &metrics);
    }

    let footer_h = compute_footer_height(&state.config, frame_h);
    let viewport_est = (ctx.get_content_region_avail().y - footer_h).max(metrics.line_height);
    apply_pending_scroll(ctx, state, &metrics, viewport_est, &mut response);

    let child_flags = WindowFlags::NO_MOVE | WindowFlags::HORIZONTAL_SCROLLBAR;
    if ctx.begin_child_ex("##scrolling", Vec2::new(0.0, -footer_h), true, child_flags) {
        draw_scrolling_rows(ctx, state, data.as_slice(), &metrics, &mut response);
        let mem_len = data.as_slice().len();
        match &mut data {
            DataBuf::ReadWrite(rw) if !state.config.read_only => {
                handle_keyboard_input(ctx, state, rw, &metrics, &mut response);
            }
            _ => {
                handle_readonly_navigation(ctx, state, mem_len, &metrics);
            }
        }
        draw_context_menu(ctx, state, data.as_slice());
    }
    ctx.end_child();

    draw_footer(ctx, state, data.as_slice(), &mut response);
    ctx.pop_id();

    response.selected_addr = state.data_editing_addr;
    response.search_count = state.search_matches.len();
    response
}

fn compute_footer_height(config: &HexEditorConfig, frame_h: f32) -> f32 {
    let mut h = ctx_separator_pad() + config.footer_extra_height.max(0.0);
    if config.show_options || config.show_goto_bar {
        h += frame_h;
    }
    if config.show_data_preview {
        h += frame_h;
    }
    if config.show_selection_status {
        h += frame_h * 0.85;
    }
    h
}

#[inline]
const fn ctx_separator_pad() -> f32 {
    6.0
}

fn apply_pending_scroll(
    ctx: &mut Context,
    state: &mut HexEditorState,
    metrics: &HexEditorMetrics,
    viewport_h: f32,
    response: &mut HexEditorResponse,
) {
    if let Some(addr) = state.goto_addr.take() {
        let target_y = compute_scroll_y_for_addr(
            addr,
            state.cols(),
            metrics.line_height,
            viewport_h,
            metrics.total_lines,
        );
        state.pending_scroll_y = Some(target_y);
        response.goto_applied = true;
    }
    if let Some(target_y) = state.pending_scroll_y.take() {
        ctx.set_next_window_scroll(Vec2::new(state.last_scroll_x, target_y.max(0.0)));
    }
}

fn draw_search_bar(
    ctx: &mut Context,
    state: &mut HexEditorState,
    data: &[u8],
    response: &mut HexEditorResponse,
) {
    let mode_label = state.search_mode.label();
    if small_button(ctx, mode_label) {
        state.search_mode = state.search_mode.toggle();
        state.execute_search(data);
        response.search_found = state.current_search_match().map(|r| r.start);
    }
    ctx.same_line();

    if state.search_mode == HexSearchMode::Ascii {
        let mut cs = state.search_case_sensitive;
        if checkbox(ctx, "Aa", &mut cs) {
            state.search_case_sensitive = cs;
            state.execute_search(data);
            response.search_found = state.current_search_match().map(|r| r.start);
        }
        ctx.same_line();
    }

    let hint = match state.search_mode {
        HexSearchMode::Hex => "Search hex (e.g. DE AD ?? EF)",
        HexSearchMode::Ascii => "Search ASCII",
    };
    let avail_w = ctx.get_content_region_avail().x;
    let input_w = (avail_w - 190.0).max(80.0);
    ctx.set_next_item_width(input_w);
    let flags = InputTextFlags::ENTER_RETURNS_TRUE;
    let max_len = state.config.max_search_input_len.max(1);
    let enter = input_text_hint_ex(ctx, "##search", hint, &mut state.search_buf, max_len, flags);
    ctx.same_line();

    let find_clicked = button(ctx, "Find");
    if enter || find_clicked {
        state.execute_search(data);
        response.search_found = state.current_search_match().map(|r| r.start);
    }
    ctx.same_line();

    if small_button(ctx, "<##prev")
        && let Some(m) = state.search_prev(data.len())
    {
        response.search_found = Some(m.start);
    }
    ctx.same_line();

    if small_button(ctx, ">##next")
        && let Some(m) = state.search_next(data.len())
    {
        response.search_found = Some(m.start);
    }
    ctx.same_line();

    if small_button(ctx, "X##clear_search") {
        state.clear_search();
    }

    if !state.search_matches.is_empty() {
        ctx.same_line();
        let cur = state.search_current_idx.map_or(0, |i| i + 1);
        let mut badge = StackFmt::<32>::new();
        let _ = write!(badge, "{cur}/{}", state.search_matches.len());
        text_disabled(ctx, badge.as_str());
    } else if state.search_error.is_some() {
        ctx.same_line();
        text_colored(ctx, im_col32(255, 110, 96, 255), "!");
    }
}

fn draw_column_header(ctx: &mut Context, config: &HexEditorConfig, metrics: &HexEditorMetrics) {
    let win = ctx.current_window();
    let origin = win.dc.cursor_pos;
    let dl_idx = win.draw_list_idx;
    let dim_col = ctx.get_color_u32(Col::TextDisabled);
    let cols = config.sanitized_cols();

    let mut pair_str = StackFmt::<8>::new();
    for col in 0..cols {
        pair_str.clear();
        let pair = format_hex_byte(col as u8, config.uppercase_hex);
        pair_str.push_char(pair[0] as char);
        pair_str.push_char(pair[1] as char);
        let x = origin.x + metrics.hex_col_x(col, config.mid_cols_count);
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            Vec2::new(x, origin.y),
            dim_col,
            pair_str.as_str(),
        );
    }

    if config.show_ascii {
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            Vec2::new(origin.x + metrics.pos_ascii_start, origin.y),
            dim_col,
            "ASCII",
        );
    }

    ctx.dummy(Vec2::new(metrics.pos_ascii_end, metrics.line_height));
}

fn draw_scrolling_rows(
    ctx: &mut Context,
    state: &mut HexEditorState,
    data: &[u8],
    metrics: &HexEditorMetrics,
    response: &mut HexEditorResponse,
) {
    let scroll_x = ctx.current_window().scroll.x;
    let scroll_y = ctx.current_window().scroll.y;
    state.last_scroll_x = scroll_x;
    state.last_scroll_y = scroll_y;

    let viewport_h = ctx
        .current_window()
        .inner_clip_rect
        .height()
        .max(metrics.line_height);
    let (row_start, row_end) =
        compute_visible_row_range(scroll_y, viewport_h, metrics.line_height, metrics.total_lines);
    state.last_visible_rows = (row_start, row_end);
    state.last_hovered_addr = None;

    let content_origin = ctx.get_cursor_screen_pos();
    let cols = state.cols();
    let dl_idx = ctx.current_window().draw_list_idx;

    let text_col = ctx.get_color_u32(Col::Text);
    let addr_col = ctx.get_color_u32(Col::TextDisabled);
    let sep_col = ctx.get_color_u32(Col::Separator);
    let zero_col = state.config.grey_out_zero_color;

    if data.is_empty() {
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            content_origin,
            addr_col,
            "(empty buffer)",
        );
        ctx.dummy(Vec2::new(metrics.window_width, metrics.line_height));
        return;
    }

    // Separator line between hex and ASCII columns spanning the visible region.
    if state.config.show_ascii {
        let sep_x = (content_origin.x + metrics.pos_hex_end + metrics.glyph_width).floor();
        let y0 = content_origin.y + row_start as f32 * metrics.line_height;
        let y1 = content_origin.y + row_end as f32 * metrics.line_height;
        ctx.draw_lists[dl_idx].add_line(Vec2::new(sep_x, y0), Vec2::new(sep_x, y1), sep_col, 1.0);
    }

    let mouse_pos = ctx.io.mouse_pos;
    let mouse_valid = ctx.io.is_mouse_pos_valid(mouse_pos);
    let window_hovered = ctx.is_window_hovered(HoveredFlags::NONE);
    let left_clicked = ctx.io.mouse_clicked[MouseButton::Left.index()];
    let right_clicked = ctx.io.mouse_clicked[MouseButton::Right.index()];

    let mut addr_fmt = StackFmt::<32>::new();
    let mut cell_fmt = StackFmt::<4>::new();
    let mut ascii_fmt = StackFmt::<4>::new();

    for row in row_start..row_end {
        let row_addr = row * cols;
        let row_y = content_origin.y + row as f32 * metrics.line_height;

        // Draw address label (`0000:`).
        let display_addr = state.config.base_display_addr.saturating_add(row_addr);
        format_address(
            display_addr,
            metrics.addr_digits_count,
            state.config.uppercase_hex,
            &mut addr_fmt,
        );
        addr_fmt.push_char(':');
        ctx.draw_lists[dl_idx].add_text_with_atlas(
            &ctx.fonts,
            Vec2::new(content_origin.x, row_y),
            addr_col,
            addr_fmt.as_str(),
        );

        for col in 0..cols {
            let byte_addr = row_addr + col;
            if byte_addr >= data.len() {
                break;
            }
            let b = data[byte_addr];
            let hex_x = content_origin.x + metrics.hex_col_x(col, state.config.mid_cols_count);
            let hex_bb = Rect::from_coords(
                hex_x - 1.0,
                row_y,
                hex_x + metrics.hex_cell_width - 1.0,
                row_y + metrics.line_height,
            );
            let ascii_x = content_origin.x + metrics.ascii_col_x(col);
            let ascii_bb = Rect::from_coords(
                ascii_x,
                row_y,
                ascii_x + metrics.glyph_width,
                row_y + metrics.line_height,
            );

            let hex_hovered = window_hovered && mouse_valid && hex_bb.contains(mouse_pos);
            let ascii_hovered = window_hovered
                && state.config.show_ascii
                && mouse_valid
                && ascii_bb.contains(mouse_pos);
            let cell_hovered = hex_hovered || ascii_hovered;

            if cell_hovered {
                state.last_hovered_addr = Some(byte_addr);
                if left_clicked {
                    state.select_byte(byte_addr, data.len());
                    state.sync_data_input_buf(data);
                    response.selected_addr = Some(byte_addr);
                } else if right_clicked {
                    state.context_menu_addr = Some(byte_addr);
                    state.data_preview_addr = Some(byte_addr);
                }
            }

            let is_editing = state.data_editing_addr == Some(byte_addr);
            let (is_match, is_curr_match) = state.is_byte_in_search_match(byte_addr);
            let is_highlighted = state.is_byte_highlighted(byte_addr);

            let bg_col = if is_editing {
                Some(state.config.edit_cursor_color)
            } else if is_curr_match {
                Some(state.config.search_current_color)
            } else if is_match {
                Some(state.config.search_match_color)
            } else if is_highlighted {
                Some(state.config.highlight_color)
            } else if cell_hovered {
                Some(state.config.hover_color)
            } else {
                None
            };

            if let Some(bg) = bg_col {
                ctx.draw_lists[dl_idx].add_rect_filled(hex_bb.min, hex_bb.max, bg);
                if state.config.show_ascii {
                    ctx.draw_lists[dl_idx].add_rect_filled(ascii_bb.min, ascii_bb.max, bg);
                }
            }

            // Show high/low nibble underline indicator when editing.
            if is_editing && !state.config.read_only {
                let nib_x0 = hex_x + state.data_editing_nibble as f32 * metrics.glyph_width;
                let nib_x1 = nib_x0 + metrics.glyph_width;
                let bar_y = row_y + metrics.line_height - 2.0;
                ctx.draw_lists[dl_idx].add_line(
                    Vec2::new(nib_x0, bar_y),
                    Vec2::new(nib_x1, bar_y),
                    DEFAULT_HEX_NIBBLE_CARET_COLOR,
                    2.0,
                );
            }

            // Format and draw hex byte (or HexII).
            let pair = if state.config.show_hex_ii {
                format_hex_ii(b, state.config.uppercase_hex)
            } else {
                format_hex_byte(b, state.config.uppercase_hex)
            };
            cell_fmt.clear();
            cell_fmt.push_char(pair[0] as char);
            cell_fmt.push_char(pair[1] as char);

            let fg = if b == 0 && state.config.grey_out_zeroes && !is_editing {
                zero_col
            } else {
                text_col
            };
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(hex_x, row_y),
                fg,
                cell_fmt.as_str(),
            );

            // Draw corresponding ASCII character.
            if state.config.show_ascii {
                ascii_fmt.clear();
                let ch = format_ascii_byte(b);
                ascii_fmt.push_char(ch);
                let ascii_fg = if ch == '.' && b != b'.' && !is_editing {
                    addr_col
                } else {
                    fg
                };
                ctx.draw_lists[dl_idx].add_text_with_atlas(
                    &ctx.fonts,
                    Vec2::new(ascii_x, row_y),
                    ascii_fg,
                    ascii_fmt.as_str(),
                );
            }
        }
    }

    // Reserve exact virtual content dimensions so scrollbars track full buffer size.
    ctx.set_cursor_screen_pos(content_origin);
    ctx.dummy(Vec2::new(metrics.pos_ascii_end, metrics.total_height.max(metrics.line_height)));
}

fn handle_readonly_navigation(
    ctx: &mut Context,
    state: &mut HexEditorState,
    mem_len: usize,
    metrics: &HexEditorMetrics,
) {
    if mem_len == 0 || ctx.active_id.is_valid() {
        return;
    }
    if !ctx.is_window_focused(FocusedFlags::ROOT_AND_CHILD_WINDOWS) {
        return;
    }
    if state.data_editing_addr.is_none() {
        return;
    }
    let page_rows = (ctx.current_window().inner_clip_rect.height() / metrics.line_height)
        .floor()
        .max(1.0) as isize;
    let mut moved = false;
    if ctx.io.is_key_pressed(Key::LeftArrow, true) {
        state.move_cursor(-1, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::RightArrow, true) {
        state.move_cursor(1, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::UpArrow, true) {
        state.move_cursor_row(-1, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::DownArrow, true) {
        state.move_cursor_row(1, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::PageUp, true) {
        state.move_cursor_row(-page_rows, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::PageDown, true) {
        state.move_cursor_row(page_rows, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::Home, false) {
        state.select_byte(0, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::End, false) {
        state.select_byte(mem_len - 1, mem_len);
        moved = true;
    }
    if ctx.io.is_key_pressed(Key::Escape, false) {
        state.clear_selection();
    }
    if moved && let Some(addr) = state.data_editing_addr {
        ensure_cursor_visible(ctx, state, addr, metrics);
    }
}

fn handle_keyboard_input(
    ctx: &mut Context,
    state: &mut HexEditorState,
    data: &mut [u8],
    metrics: &HexEditorMetrics,
    response: &mut HexEditorResponse,
) {
    let mem_len = data.len();
    if mem_len == 0 || ctx.active_id.is_valid() {
        return;
    }
    if !ctx.is_window_focused(FocusedFlags::ROOT_AND_CHILD_WINDOWS) {
        return;
    }
    if state.data_editing_addr.is_none() {
        return;
    }

    handle_readonly_navigation(ctx, state, mem_len, metrics);
    if state.data_editing_addr.is_none() {
        return;
    }

    if ctx.io.is_key_pressed(Key::Tab, true) {
        let delta = if ctx.io.key_shift { -1 } else { 1 };
        state.move_cursor(delta, mem_len);
        if let Some(addr) = state.data_editing_addr {
            ensure_cursor_visible(ctx, state, addr, metrics);
        }
    }

    if ctx.io.is_key_pressed(Key::Backspace, true) && state.backspace_nibble(data) {
        response.data_modified = true;
        response.edited_addr = state.data_editing_addr;
        if let Some(addr) = state.data_editing_addr {
            ensure_cursor_visible(ctx, state, addr, metrics);
        }
    }

    // Drain hex characters from the input queue for direct nibble editing.
    let chars_len = ctx.io.input_queue_characters.len();
    for i in 0..chars_len {
        let ch = ctx.io.input_queue_characters[i];
        if let Some(edited) = state.apply_nibble_char(data, ch) {
            response.data_modified = true;
            response.edited_addr = Some(edited);
            if let Some(next_addr) = state.data_editing_addr {
                ensure_cursor_visible(ctx, state, next_addr, metrics);
            }
        }
    }
}

fn ensure_cursor_visible(
    ctx: &Context,
    state: &mut HexEditorState,
    addr: usize,
    metrics: &HexEditorMetrics,
) {
    let row = addr / state.cols();
    let row_top = row as f32 * metrics.line_height;
    let row_bottom = row_top + metrics.line_height;
    let scroll_y = ctx.current_window().scroll.y;
    let vh = ctx
        .current_window()
        .inner_clip_rect
        .height()
        .max(metrics.line_height);
    if row_top < scroll_y {
        state.pending_scroll_y = Some(row_top);
    } else if row_bottom > scroll_y + vh {
        state.pending_scroll_y = Some((row_bottom - vh).max(0.0));
    }
}

fn draw_context_menu(ctx: &mut Context, state: &mut HexEditorState, data: &[u8]) {
    if !ctx.begin_popup_context_window(Some("##hex_ctx")) {
        return;
    }
    if let Some(addr) = state.context_menu_addr
        && addr < data.len()
    {
        let mut hdr = StackFmt::<48>::new();
        let disp = state.config.base_display_addr.saturating_add(addr);
        let _ = write!(hdr, "Offset 0x{disp:X} (0x{:02X})", data[addr]);
        text_disabled(ctx, hdr.as_str());
        separator(ctx);

        if selectable(ctx, "Copy byte (hex)", false) {
            let s = copy_range_as_hex(
                data,
                HexByteRange::single(addr),
                state.config.uppercase_hex,
                false,
            );
            ctx.set_clipboard_text(&s);
            state.status_message = format!("Copied {s}");
        }
        if selectable(ctx, "Set highlight start", false) {
            let end = state
                .highlight_range
                .map_or(addr + 1, |r| r.end.max(addr + 1));
            state.set_highlight_range(addr, end);
        }
        if selectable(ctx, "Set highlight end", false) {
            let start = state.highlight_range.map_or(addr, |r| r.start.min(addr));
            state.set_highlight_range(start, addr + 1);
        }
    }

    if let Some(r) = state.highlight_range {
        separator(ctx);
        if selectable(ctx, "Copy highlight as hex", false) {
            let s = copy_range_as_hex(data, r, state.config.uppercase_hex, true);
            ctx.set_clipboard_text(&s);
            state.status_message = format!("Copied {} bytes (hex)", r.len());
        }
        if selectable(ctx, "Copy highlight as ASCII", false) {
            let s = copy_range_as_ascii(data, r);
            ctx.set_clipboard_text(&s);
            state.status_message = format!("Copied {} bytes (ASCII)", r.len());
        }
        if selectable(ctx, "Clear highlight", false) {
            state.clear_highlight();
        }
    }
    ctx.end_popup();
}

fn draw_footer(
    ctx: &mut Context,
    state: &mut HexEditorState,
    data: &[u8],
    response: &mut HexEditorResponse,
) {
    separator(ctx);

    if state.config.show_options || state.config.show_goto_bar {
        draw_options_and_goto_bar(ctx, state, data.len(), response);
    }
    if state.config.show_data_preview {
        draw_data_preview_bar(ctx, state, data);
    }
    if state.config.show_selection_status {
        draw_status_bar(ctx, state, data);
    }
}

fn draw_options_and_goto_bar(
    ctx: &mut Context,
    state: &mut HexEditorState,
    mem_len: usize,
    response: &mut HexEditorResponse,
) {
    if state.config.show_options {
        if button(ctx, "Options") {
            ctx.open_popup("##hex_options");
        }
        draw_options_popup(ctx, state, response);
        ctx.same_line();
    }

    let mut range_fmt = StackFmt::<64>::new();
    let base = state.config.base_display_addr;
    if mem_len == 0 {
        let _ = write!(range_fmt, "Empty");
    } else {
        let _ = write!(
            range_fmt,
            "Range {:X}..{:X}",
            base,
            base.saturating_add(mem_len)
        );
    }
    text(ctx, range_fmt.as_str());

    if state.config.show_goto_bar {
        ctx.same_line();
        ctx.set_next_item_width(96.0);
        let flags = InputTextFlags::CHARS_HEXADECIMAL | InputTextFlags::ENTER_RETURNS_TRUE;
        let max_len = state.config.max_goto_input_len.max(1);
        let buf = &mut state.goto_addr_buf;
        let submitted = input_text_hint_ex(ctx, "##goto_addr", "Goto hex", buf, max_len, flags);
        if submitted {
            let text_copy = state.goto_addr_buf.clone();
            if state.parse_and_goto(&text_copy, mem_len).is_some() {
                response.goto_applied = true;
            }
        }
    }
}

fn draw_options_popup(
    ctx: &mut Context,
    state: &mut HexEditorState,
    response: &mut HexEditorResponse,
) {
    if !ctx.begin_popup("##hex_options") {
        return;
    }

    ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(6.0, 4.0));
    let cols = state.cols();
    let mut cols_label = StackFmt::<32>::new();
    let _ = write!(cols_label, "Cols: {cols}");
    text(ctx, cols_label.as_str());
    ctx.same_line();
    if small_button(ctx, "-##cols_dec") && cols > MIN_HEX_COLS {
        state.set_cols(cols - 1);
        response.cols_changed = true;
    }
    ctx.same_line();
    if small_button(ctx, "+##cols_inc") && cols < MAX_HEX_COLS {
        state.set_cols(cols + 1);
        response.cols_changed = true;
    }

    checkbox(ctx, "Show Data Preview", &mut state.config.show_data_preview);
    checkbox(ctx, "Show HexII", &mut state.config.show_hex_ii);
    checkbox(ctx, "Show ASCII", &mut state.config.show_ascii);
    checkbox(ctx, "Grey out zeroes", &mut state.config.grey_out_zeroes);
    checkbox(ctx, "Uppercase Hex", &mut state.config.uppercase_hex);
    checkbox(ctx, "Column Header", &mut state.config.show_column_header);
    checkbox(ctx, "Search Bar", &mut state.config.show_search_bar);

    let prev_ro = state.config.read_only;
    if checkbox(ctx, "Read Only", &mut state.config.read_only) && state.config.read_only != prev_ro
    {
        response.read_only_toggled = true;
    }

    let mut is_be = state.config.preview_endianness.is_big_endian();
    if checkbox(ctx, "Big Endian Preview", &mut is_be) {
        state.config.preview_endianness = if is_be {
            HexEndianness::Big
        } else {
            HexEndianness::Little
        };
    }

    ctx.pop_style_var(1);
    ctx.end_popup();
}

fn draw_data_preview_bar(ctx: &mut Context, state: &mut HexEditorState, data: &[u8]) {
    text_disabled(ctx, "Preview as:");
    ctx.same_line();

    ctx.set_next_item_width(84.0);
    let current = state.config.preview_data_type;
    if begin_combo(ctx, "##preview_type", current.name()) {
        for ty in HexDataPreviewType::ALL {
            if selectable(ctx, ty.name(), ty == current) {
                state.config.preview_data_type = ty;
            }
        }
        end_combo(ctx);
    }
    ctx.same_line();

    let endian_btn = state.config.preview_endianness.label();
    if small_button(ctx, endian_btn) {
        state.toggle_endianness();
    }
    ctx.same_line();

    let addr = state
        .data_preview_addr
        .or(state.data_editing_addr)
        .unwrap_or(0);
    format_data_preview_into(
        data,
        addr,
        state.config.preview_data_type,
        state.config.preview_endianness,
        &mut state.preview_scratch,
    );
    text_unformatted(ctx, state.preview_scratch.as_str());
}

fn draw_status_bar(ctx: &mut Context, state: &HexEditorState, data: &[u8]) {
    let mut line = StackFmt::<128>::new();
    if let Some(addr) = state.data_editing_addr {
        let disp = state.config.base_display_addr.saturating_add(addr);
        if addr < data.len() {
            let _ = write!(
                line,
                "Sel: 0x{disp:X} [{}] = 0x{:02X} ({})",
                state.data_editing_nibble, data[addr], data[addr]
            );
        } else {
            let _ = write!(line, "Sel: 0x{disp:X}");
        }
    } else {
        let _ = write!(line, "Size: {} B", data.len());
    }
    if state.config.read_only {
        let _ = write!(line, " | RO");
    } else if state.total_edits > 0 {
        let _ = write!(line, " | Edits: {}", state.total_edits);
    }
    if !state.status_message.is_empty() {
        let _ = write!(line, " | {}", state.status_message);
    }
    text_disabled(ctx, line.as_str());
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bytes() -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);
        for i in 0..64u8 {
            buf.push(i.wrapping_mul(3).wrapping_add(1));
        }
        buf
    }

    fn run_frame(ctx: &mut Context, state: &mut HexEditorState, data: &mut [u8]) -> HexEditorResponse {
        ctx.new_frame();
        ctx.set_next_window_size(Vec2::new(720.0, 480.0), Cond::ALWAYS);
        let mut resp = HexEditorResponse::default();
        if ctx.begin("HexTest") {
            resp = draw_hex_editor(ctx, state, data);
        }
        ctx.end();
        let _ = ctx.render();
        resp
    }

    #[test]
    fn preview_type_metadata_and_roundtrip_index() {
        assert_eq!(HexDataPreviewType::ALL.len(), HexDataPreviewType::COUNT);
        for (idx, ty) in HexDataPreviewType::ALL.iter().enumerate() {
            assert_eq!(ty.index(), idx);
            assert_eq!(HexDataPreviewType::from_index(idx), Some(*ty));
            assert!(!ty.name().is_empty());
            assert_eq!(ty.to_string(), ty.name());
            assert!(matches!(ty.byte_width(), 1 | 2 | 4 | 8));
        }
        assert_eq!(HexDataPreviewType::from_index(HexDataPreviewType::COUNT), None);

        assert!(HexDataPreviewType::I8.is_signed_int());
        assert!(HexDataPreviewType::I64.is_signed_int());
        assert!(!HexDataPreviewType::U8.is_signed_int());
        assert!(HexDataPreviewType::U16.is_unsigned_int());
        assert!(HexDataPreviewType::U64.is_unsigned_int());
        assert!(HexDataPreviewType::F32.is_float());
        assert!(HexDataPreviewType::F64.is_float());
        assert!(HexDataPreviewType::Binary.is_binary());
    }

    #[test]
    fn endianness_and_search_mode_helpers() {
        assert_eq!(HexEndianness::Little.label(), "LE");
        assert_eq!(HexEndianness::Big.label(), "BE");
        assert!(HexEndianness::Little.is_little_endian());
        assert!(!HexEndianness::Little.is_big_endian());
        assert!(HexEndianness::Big.is_big_endian());
        assert_eq!(HexEndianness::Little.toggle(), HexEndianness::Big);
        assert_eq!(HexEndianness::Big.toggle(), HexEndianness::Little);

        assert_eq!(HexSearchMode::Hex.label(), "Hex");
        assert_eq!(HexSearchMode::Ascii.label(), "ASCII");
        assert_eq!(HexSearchMode::Hex.toggle(), HexSearchMode::Ascii);
        assert_eq!(HexSearchMode::Ascii.toggle(), HexSearchMode::Hex);
    }

    #[test]
    fn byte_range_normalization_clamp_and_intersection() {
        let inv = HexByteRange::new(10, 4);
        assert!(inv.is_empty());
        assert_eq!(inv.len(), 0);
        assert_eq!(inv.normalized(), HexByteRange::new(4, 10));
        assert_eq!(inv.normalized().len(), 6);
        assert!(inv.normalized().contains(4));
        assert!(inv.normalized().contains(9));
        assert!(!inv.normalized().contains(10));

        assert_eq!(HexByteRange::new(8, 20).clamp(12), HexByteRange::new(8, 12));
        assert_eq!(HexByteRange::new(30, 40).clamp(12), HexByteRange::new(12, 12));

        assert_eq!(
            HexByteRange::new(2, 8).intersection(HexByteRange::new(5, 12)),
            Some(HexByteRange::new(5, 8))
        );
        assert_eq!(
            HexByteRange::new(0, 4).intersection(HexByteRange::new(4, 8)),
            None
        );
        assert_eq!(HexByteRange::single(7), HexByteRange::new(7, 8));
        assert!(HexByteRange::empty().is_empty());
    }

    #[test]
    fn config_builders_and_addr_digits() {
        let cfg = HexEditorConfig::new()
            .with_cols(0)
            .with_read_only(true)
            .with_base_addr(0x1000)
            .with_data_preview(true)
            .with_preview_type(HexDataPreviewType::U64)
            .with_endianness(HexEndianness::Big);
        assert_eq!(cfg.sanitized_cols(), MIN_HEX_COLS);
        assert!(cfg.read_only);
        assert!(cfg.show_data_preview);
        assert_eq!(cfg.preview_data_type, HexDataPreviewType::U64);
        assert_eq!(cfg.preview_endianness, HexEndianness::Big);
        assert_eq!(cfg.compute_addr_digits(0), 4);
        assert_eq!(cfg.compute_addr_digits(0x10000), 5);

        let huge_cols = HexEditorConfig::new().with_cols(999);
        assert_eq!(huge_cols.sanitized_cols(), MAX_HEX_COLS);

        let mut fixed = HexEditorConfig::new();
        fixed.addr_digits_count = 8;
        assert_eq!(fixed.compute_addr_digits(16), 8);

        let viewer = HexEditorConfig::read_only_viewer();
        assert!(viewer.read_only);
        assert!(viewer.show_data_preview);
    }

    #[test]
    fn format_data_preview_all_integer_types_both_endians() {
        let data = [0x80, 0xFF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC];

        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I8, HexEndianness::Little),
            "-128"
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::U8, HexEndianness::Little),
            "128"
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I8, HexEndianness::Big),
            "-128"
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::Binary, HexEndianness::Little),
            "10000000"
        );

        let le_i16 = i16::from_le_bytes([0x80, 0xFF]);
        let be_i16 = i16::from_be_bytes([0x80, 0xFF]);
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I16, HexEndianness::Little),
            le_i16.to_string()
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I16, HexEndianness::Big),
            be_i16.to_string()
        );

        let le_u16 = u16::from_le_bytes([0x80, 0xFF]);
        let be_u16 = u16::from_be_bytes([0x80, 0xFF]);
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::U16, HexEndianness::Little),
            le_u16.to_string()
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::U16, HexEndianness::Big),
            be_u16.to_string()
        );

        let le_i32 = i32::from_le_bytes([0x80, 0xFF, 0x12, 0x34]);
        let be_i32 = i32::from_be_bytes([0x80, 0xFF, 0x12, 0x34]);
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I32, HexEndianness::Little),
            le_i32.to_string()
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I32, HexEndianness::Big),
            be_i32.to_string()
        );

        let le_u32 = u32::from_le_bytes([0x80, 0xFF, 0x12, 0x34]);
        let be_u32 = u32::from_be_bytes([0x80, 0xFF, 0x12, 0x34]);
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::U32, HexEndianness::Little),
            le_u32.to_string()
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::U32, HexEndianness::Big),
            be_u32.to_string()
        );

        let le_i64 = i64::from_le_bytes(data);
        let be_i64 = i64::from_be_bytes(data);
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I64, HexEndianness::Little),
            le_i64.to_string()
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::I64, HexEndianness::Big),
            be_i64.to_string()
        );

        let le_u64 = u64::from_le_bytes(data);
        let be_u64 = u64::from_be_bytes(data);
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::U64, HexEndianness::Little),
            le_u64.to_string()
        );
        assert_eq!(
            format_data_preview(&data, 0, HexDataPreviewType::U64, HexEndianness::Big),
            be_u64.to_string()
        );
    }

    #[test]
    fn format_data_preview_floats_and_special_values() {
        let f32_val = 3.25f32;
        assert_eq!(
            format_data_preview(
                &f32_val.to_le_bytes(),
                0,
                HexDataPreviewType::F32,
                HexEndianness::Little
            ),
            "3.25"
        );
        assert_eq!(
            format_data_preview(
                &f32_val.to_be_bytes(),
                0,
                HexDataPreviewType::F32,
                HexEndianness::Big
            ),
            "3.25"
        );
        assert_eq!(
            format_data_preview(
                &f32::NAN.to_le_bytes(),
                0,
                HexDataPreviewType::F32,
                HexEndianness::Little
            ),
            "NaN"
        );
        assert_eq!(
            format_data_preview(
                &f32::INFINITY.to_le_bytes(),
                0,
                HexDataPreviewType::F32,
                HexEndianness::Little
            ),
            "inf"
        );
        assert_eq!(
            format_data_preview(
                &f32::NEG_INFINITY.to_le_bytes(),
                0,
                HexDataPreviewType::F32,
                HexEndianness::Little
            ),
            "-inf"
        );
        assert_eq!(
            format_data_preview(
                &(-0.0f32).to_le_bytes(),
                0,
                HexDataPreviewType::F32,
                HexEndianness::Little
            ),
            "-0"
        );

        let f64_val = -123.5f64;
        assert_eq!(
            format_data_preview(
                &f64_val.to_le_bytes(),
                0,
                HexDataPreviewType::F64,
                HexEndianness::Little
            ),
            "-123.5"
        );
        assert_eq!(
            format_data_preview(
                &f64_val.to_be_bytes(),
                0,
                HexDataPreviewType::F64,
                HexEndianness::Big
            ),
            "-123.5"
        );
        assert_eq!(
            format_data_preview(
                &f64::NAN.to_be_bytes(),
                0,
                HexDataPreviewType::F64,
                HexEndianness::Big
            ),
            "NaN"
        );
    }

    #[test]
    fn format_data_preview_truncation_and_zero_pad() {
        let short = [0x01u8, 0x02u8];
        assert_eq!(
            format_data_preview(&short, 0, HexDataPreviewType::U32, HexEndianness::Little),
            "N/A"
        );
        assert_eq!(
            format_data_preview(&short, 5, HexDataPreviewType::U8, HexEndianness::Little),
            "N/A"
        );
        assert_eq!(
            format_data_preview_zero_padded(
                &short,
                0,
                HexDataPreviewType::U32,
                HexEndianness::Little
            ),
            u32::from_le_bytes([0x01, 0x02, 0x00, 0x00]).to_string()
        );
        assert_eq!(
            format_data_preview_zero_padded(
                &short,
                2,
                HexDataPreviewType::U8,
                HexEndianness::Little
            ),
            "N/A"
        );
        let all = format_data_preview_all(&short, 0, HexEndianness::Little);
        assert_eq!(all.len(), HexDataPreviewType::COUNT);
        assert_eq!(all[1].1, "1"); // u8
        assert_eq!(all[4].1, "N/A"); // i32 truncated
    }

    #[test]
    fn parse_data_preview_value_roundtrip() {
        let cases: &[(HexDataPreviewType, HexEndianness, &str)] = &[
            (HexDataPreviewType::I8, HexEndianness::Little, "-42"),
            (HexDataPreviewType::U8, HexEndianness::Little, "200"),
            (HexDataPreviewType::I16, HexEndianness::Big, "-1234"),
            (HexDataPreviewType::U16, HexEndianness::Little, "65000"),
            (HexDataPreviewType::I32, HexEndianness::Big, "-100000"),
            (HexDataPreviewType::U32, HexEndianness::Little, "305419896"),
            (HexDataPreviewType::I64, HexEndianness::Little, "-9999999999"),
            (HexDataPreviewType::U64, HexEndianness::Big, "1234567890123"),
            (HexDataPreviewType::F32, HexEndianness::Little, "2.5"),
            (HexDataPreviewType::F64, HexEndianness::Big, "-0.25"),
            (HexDataPreviewType::Binary, HexEndianness::Little, "10100101"),
        ];
        for &(ty, endian, text) in cases {
            let bytes = parse_data_preview_value(ty, endian, text).expect("should parse");
            assert_eq!(bytes.len(), ty.byte_width());
            assert_eq!(format_data_preview(&bytes, 0, ty, endian), text);
        }
        assert!(parse_data_preview_value(HexDataPreviewType::Binary, HexEndianness::Little, "0b1010").is_some());
        assert!(parse_data_preview_value(HexDataPreviewType::Binary, HexEndianness::Little, "102").is_none());
        assert!(parse_data_preview_value(HexDataPreviewType::Binary, HexEndianness::Little, "111111111").is_none());
        assert!(parse_data_preview_value(HexDataPreviewType::U8, HexEndianness::Little, "256").is_none());
    }

    #[test]
    fn parse_hex_address_variants() {
        assert_eq!(parse_hex_address("0"), Some(0));
        assert_eq!(parse_hex_address("1a"), Some(0x1A));
        assert_eq!(parse_hex_address("0xDEAD_BEEF"), Some(0xDEAD_BEEF));
        assert_eq!(parse_hex_address("  0X00ff  "), Some(0xFF));
        assert_eq!(parse_hex_address(""), None);
        assert_eq!(parse_hex_address("0x"), None);
        assert_eq!(parse_hex_address("GHIJ"), None);
    }

    #[test]
    fn hex_search_with_wildcards_and_errors() {
        let (pat, mask) = parse_hex_search_pattern("DE AD ?? EF").unwrap();
        assert_eq!(pat, vec![0xDE, 0xAD, 0x00, 0xEF]);
        assert_eq!(mask, vec![true, true, false, true]);

        let (pat2, mask2) = parse_hex_search_pattern("0xca:fe-ba_be").unwrap();
        assert_eq!(pat2, vec![0xCA, 0xFE, 0xBA, 0xBE]);
        assert_eq!(mask2, vec![true; 4]);

        assert!(parse_hex_search_pattern("ABC").is_err());
        assert!(parse_hex_search_pattern("A?").is_err());
        assert!(parse_hex_search_pattern("ZZ").is_err());
        assert!(parse_hex_search_pattern("0x").is_err());

        let data = [0x00, 0xDE, 0xAD, 0x11, 0xEF, 0xDE, 0xAD, 0x99, 0xEF];
        let matches = find_pattern_matches(&data, &pat, &mask);
        assert_eq!(
            matches,
            vec![HexByteRange::new(1, 5), HexByteRange::new(5, 9)]
        );
    }

    #[test]
    fn ascii_search_case_sensitivity_and_overlap() {
        let data = b"abcABCabABa";
        let ci = find_ascii_matches(data, "ab", false);
        assert_eq!(
            ci,
            vec![
                HexByteRange::new(0, 2),
                HexByteRange::new(3, 5),
                HexByteRange::new(6, 8),
                HexByteRange::new(8, 10),
            ]
        );
        let cs = find_ascii_matches(data, "AB", true);
        assert_eq!(cs, vec![HexByteRange::new(3, 5), HexByteRange::new(8, 10)]);

        let overlap = find_ascii_matches(b"aaaa", "aa", true);
        assert_eq!(
            overlap,
            vec![
                HexByteRange::new(0, 2),
                HexByteRange::new(1, 3),
                HexByteRange::new(2, 4),
            ]
        );
        assert!(find_ascii_matches(b"abc", "", false).is_empty());
        assert!(find_ascii_matches(b"a", "abcd", false).is_empty());
    }

    #[test]
    fn state_search_navigation_wrap_around() {
        let data = b"Hello world, hello HELLO!";
        let mut st = HexEditorState::new();
        st.search_mode = HexSearchMode::Ascii;
        st.search_case_sensitive = false;
        st.search_buf = "hello".to_owned();

        assert_eq!(st.execute_search(data), 3);
        assert_eq!(st.current_search_match(), Some(HexByteRange::new(0, 5)));
        assert_eq!(st.is_byte_in_search_match(2), (true, true));
        assert_eq!(st.is_byte_in_search_match(14), (true, false));
        assert_eq!(st.is_byte_in_search_match(7), (false, false));

        assert_eq!(st.search_next(data.len()), Some(HexByteRange::new(13, 18)));
        assert_eq!(st.search_next(data.len()), Some(HexByteRange::new(19, 24)));
        assert_eq!(st.search_next(data.len()), Some(HexByteRange::new(0, 5)));
        assert_eq!(st.search_prev(data.len()), Some(HexByteRange::new(19, 24)));

        st.clear_search();
        assert!(st.search_matches.is_empty());
        assert!(st.search_current_idx.is_none());
    }

    #[test]
    fn nibble_editing_advance_readonly_and_backspace() {
        let mut data = [0x12u8, 0x34u8, 0x56u8];
        let mut st = HexEditorState::new();
        st.select_byte(0, data.len());

        assert_eq!(st.apply_nibble_char(&mut data, 'A'), Some(0));
        assert_eq!(data[0], 0xA2);
        assert_eq!(st.data_editing_addr, Some(0));
        assert_eq!(st.data_editing_nibble, 1);

        assert_eq!(st.apply_nibble_char(&mut data, 'f'), Some(0));
        assert_eq!(data[0], 0xAF);
        assert_eq!(st.data_editing_addr, Some(1));
        assert_eq!(st.data_editing_nibble, 0);
        assert_eq!(st.total_edits, 2);

        // Non-hex character ignored.
        assert_eq!(st.apply_nibble_char(&mut data, 'Z'), None);
        assert_eq!(st.total_edits, 2);

        // Backspace steps back to byte 0 low nibble and clears it.
        assert!(st.backspace_nibble(&mut data));
        assert_eq!(st.data_editing_addr, Some(0));
        assert_eq!(st.data_editing_nibble, 1);
        assert_eq!(data[0], 0xA0);

        // Direct byte write advances cursor.
        assert_eq!(st.write_byte_at_cursor(&mut data, 0x7E), Some(0));
        assert_eq!(data[0], 0x7E);
        assert_eq!(st.data_editing_addr, Some(1));

        // Read-only prevents all mutations.
        st.set_read_only(true);
        assert_eq!(st.apply_nibble_digit(&mut data, 0xF), None);
        assert_eq!(st.write_byte_at_cursor(&mut data, 0xFF), None);
        assert!(!st.backspace_nibble(&mut data));
        assert_eq!(data[1], 0x34);
    }

    #[test]
    fn goto_and_highlight_state_methods() {
        let mut st = HexEditorState::new();
        st.config.base_display_addr = 0x1000;
        assert_eq!(st.parse_and_goto("0x1008", 32), Some(8));
        assert_eq!(st.consume_goto_addr(), Some(8));
        assert!(st.consume_goto_addr().is_none());
        assert!(st.is_byte_highlighted(8));
        assert!(!st.is_byte_highlighted(9));

        assert_eq!(st.parse_and_goto("0x2000", 32), None);
        st.set_highlight_range(12, 4);
        assert_eq!(st.highlight_range(), Some(HexByteRange::new(4, 12)));
        st.clear_highlight();
        assert!(st.highlight_range().is_none());
    }

    #[test]
    fn hex_formatting_hexii_ascii_and_line_dump() {
        assert_eq!(format_hex_byte(0x0A, true), *b"0A");
        assert_eq!(format_hex_byte(0x0A, false), *b"0a");
        assert_eq!(format_hex_ii(0x00, true), *b"  ");
        assert_eq!(format_hex_ii(b'K', true), *b".K");
        assert_eq!(format_hex_ii(0xFF, true), *b"##");
        assert_eq!(format_hex_ii(0x0B, false), *b"0b");
        assert_eq!(format_ascii_byte(b'A'), 'A');
        assert_eq!(format_ascii_byte(0x07), '.');
        assert_eq!(format_ascii_byte(0x7F), '.');
        assert_eq!(format_binary_u8(0b1011_0010), *b"10110010");

        let data = [0x48u8, 0x69, 0x00, 0xFF];
        assert_eq!(
            copy_range_as_hex(&data, HexByteRange::new(0, 4), true, true),
            "48 69 00 FF"
        );
        assert_eq!(
            copy_range_as_hex(&data, HexByteRange::new(0, 4), false, false),
            "486900ff"
        );
        assert_eq!(copy_range_as_ascii(&data, HexByteRange::new(0, 4)), "Hi..");

        let mut line = String::new();
        let cfg = HexEditorConfig::new().with_cols(4);
        compute_hex_line_text(&data, 0, &cfg, &mut line);
        assert_eq!(line, "0000: 48 69 00 FF  |Hi..|");
    }

    #[test]
    fn metrics_hit_testing_and_virtual_clipping() {
        let cfg = HexEditorConfig::new().with_cols(16);
        let m = HexEditorMetrics::calc(&cfg, 256, 13.0, 8.0, 4.0, 14.0);
        assert_eq!(m.total_lines, 16);
        assert_eq!(m.addr_digits_count, 4);
        assert!(m.pos_ascii_start > m.pos_hex_end);

        let x0 = m.hex_col_x(0, cfg.mid_cols_count) + 1.0;
        assert_eq!(m.hit_test_hex_byte(x0, 2.0, &cfg, 256), Some(0));
        let x9 = m.hex_col_x(9, cfg.mid_cols_count) + 1.0;
        assert_eq!(
            m.hit_test_hex_byte(x9, m.line_height + 2.0, &cfg, 256),
            Some(25)
        );
        assert_eq!(m.hit_test_hex_byte(0.0, 0.0, &cfg, 256), None);

        let ax3 = m.ascii_col_x(3) + 1.0;
        assert_eq!(m.hit_test_ascii_byte(ax3, 1.0, &cfg, 256), Some(3));

        assert_eq!(compute_visible_row_range(0.0, 100.0, 20.0, 50), (0, 6));
        assert_eq!(compute_visible_row_range(100.0, 60.0, 20.0, 50), (5, 9));
        assert_eq!(compute_visible_row_range(0.0, 100.0, 20.0, 0), (0, 0));

        let sy = compute_scroll_y_for_addr(160, 16, 20.0, 100.0, 50);
        assert!(sy > 0.0 && sy <= 50.0 * 20.0 - 100.0);
    }

    #[test]
    fn draw_hex_editor_frames_and_window_clean() {
        let mut ctx = Context::new();
        let mut state = HexEditorState::new();
        state.config.show_data_preview = true;
        state.config.show_hex_ii = false;
        state.select_byte(4, 64);
        state.set_highlight_range(2, 10);
        state.search_mode = HexSearchMode::Hex;
        state.search_buf = "01".to_owned();
        let mut data = sample_bytes();
        state.execute_search(&data);

        let r1 = run_frame(&mut ctx, &mut state, &mut data);
        assert!(r1.goto_applied);
        assert_eq!(r1.selected_addr, state.data_editing_addr);

        // Read-only viewer wrapper renders cleanly.
        ctx.new_frame();
        if ctx.begin("ROHex") {
            let ro_resp = draw_hex_editor_readonly(&mut ctx, &mut state, &data);
            assert!(!ro_resp.data_modified);
        }
        ctx.end();
        let _ = ctx.render();

        // Standalone window helper renders cleanly and handles empty buffers.
        let mut empty: Vec<u8> = Vec::new();
        let mut open = true;
        ctx.new_frame();
        let _ = draw_hex_editor_window(&mut ctx, "EmptyHex", Some(&mut open), &mut state, &mut empty);
        let _ = ctx.render();
    }

    #[test]
    fn cursor_row_movement_clamps_bounds() {
        let mut st = HexEditorState::with_cols(8);
        st.select_byte(2, 20);
        assert_eq!(st.move_cursor_row(1, 20), Some(10));
        assert_eq!(st.move_cursor_row(5, 20), Some(19));
        assert_eq!(st.move_cursor_row(-10, 20), Some(0));
        assert_eq!(st.move_cursor(-5, 20), Some(0));
        assert_eq!(st.move_cursor(1, 0), None);
        assert!(st.selected_addr().is_none());
    }
}
