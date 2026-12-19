// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Safe-Rust 1:1 port of Dear ImGui's `imstb_textedit.h` text-editing engine.
//!
//! Features:
//! - UTF-8 safe byte-offset cursor and selection (`clamp_char_boundary`,
//!   `prev_char_boundary`, `next_char_boundary`).
//! - Double-ended circular undo/redo buffer ([`UndoState`], [`UndoRecord`])
//!   matching `StbUndoState` / `StbUndoRecord` with consecutive coalescing for
//!   typing inserts, backspaces, and forward deletes (plus overwrite/replace,
//!   paste/cut isolation, and safe eviction on record/byte overflow).
//! - Row layout abstraction ([`TextEditLayout`]), built-in [`MonospaceLayout`]
//!   with optional soft word wrapping, [`find_char_pos`], and [`locate_coord`].
//! - Full navigation: char/word left & right (Windows & macOS end-of-word),
//!   line Home/End, document Ctrl+Home/Ctrl+End, Up/Down with `preferred_x`
//!   retention, PageUp/PageDown, and selection collapsing/extension.
//! - Mouse interaction: click, Shift+click, drag-select, double-click word
//!   selection, and triple-click line selection.
//! - UTF-8 safe editing: insert, overwrite (`insert_mode`), paste, backspace,
//!   forward delete, word delete left/right, cut, copy, undo, redo.
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, zero `Rc<RefCell>`.

use core::fmt;

/// Maximum number of undo/redo records (`STB_TEXTEDIT_UNDOSTATECOUNT`).
pub const STB_TEXTEDIT_UNDOSTATECOUNT: usize = 99;

/// Maximum number of deleted UTF-8 bytes retained (`STB_TEXTEDIT_UNDOCHARCOUNT`).
pub const STB_TEXTEDIT_UNDOCHARCOUNT: usize = 999;

// ---------------------------------------------------------------------------
// UTF-8 boundary and word/line helpers
// ---------------------------------------------------------------------------

/// Clamps `pos` to `<= text.len()` and rounds down to a valid UTF-8 char boundary.
#[inline]
pub fn clamp_char_boundary(text: &str, pos: usize) -> usize {
    let mut i = pos.min(text.len());
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Returns the byte offset of the previous UTF-8 character before `pos`
/// (or `0` when already at the start).
#[inline]
pub fn prev_char_boundary(text: &str, pos: usize) -> usize {
    let p = clamp_char_boundary(text, pos);
    if p == 0 {
        return 0;
    }
    let mut i = p - 1;
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Returns the byte offset of the next UTF-8 character after `pos`
/// (or `text.len()` when already at the end).
#[inline]
pub fn next_char_boundary(text: &str, pos: usize) -> usize {
    let p = clamp_char_boundary(text, pos);
    if p >= text.len() {
        return text.len();
    }
    let mut i = p + 1;
    while i < text.len() && !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Coarse character class used for word navigation and double-click selection.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CharClass {
    /// Whitespace (`' '`, `'\t'`, Unicode spaces excluding line breaks).
    Whitespace,
    /// Punctuation / delimiter separator (matching Dear ImGui's `is_separator`).
    Separator,
    /// Word content character (letters, digits, `'_'`, non-separator symbols).
    Word,
}

/// Returns `true` if `ch` is treated as horizontal whitespace (`STB_TEXTEDIT_IS_SPACE`).
#[inline]
pub fn is_word_space(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\u{3000}') || (ch.is_whitespace() && !matches!(ch, '\n' | '\r'))
}

/// Returns `true` if `ch` is a separator/punctuation character matching Dear ImGui's
/// `is_separator()` table in `imgui_widgets.cpp`.
#[inline]
pub fn is_word_separator(ch: char) -> bool {
    matches!(
        ch,
        ',' | ';' | '(' | ')' | '{' | '}' | '[' | ']' | '|' | '\n' | '\r' | '.' | '!'
    )
}

/// Classifies `ch` into [`CharClass`].
#[inline]
pub fn classify_char(ch: char) -> CharClass {
    if is_word_space(ch) {
        CharClass::Whitespace
    } else if is_word_separator(ch) {
        CharClass::Separator
    } else {
        CharClass::Word
    }
}

/// Moves backward to the start of the previous word (`STB_TEXTEDIT_MOVEWORDLEFT_IMPL`).
pub fn move_to_word_previous(text: &str, pos: usize) -> usize {
    let mut p = clamp_char_boundary(text, pos);
    if p == 0 {
        return 0;
    }
    // Step off current position and skip trailing whitespace/separators immediately left.
    p = prev_char_boundary(text, p);
    while p > 0 {
        let Some(ch) = text[p..].chars().next() else {
            break;
        };
        if !is_word_space(ch) {
            break;
        }
        p = prev_char_boundary(text, p);
    }
    let Some(anchor) = text[p..].chars().next() else {
        return 0;
    };
    let anchor_class = classify_char(anchor);
    if anchor_class == CharClass::Whitespace {
        return 0;
    }
    // Walk left while the preceding character shares the anchor's class.
    while p > 0 {
        let prev = prev_char_boundary(text, p);
        let Some(ch) = text[prev..].chars().next() else {
            break;
        };
        if classify_char(ch) != anchor_class {
            break;
        }
        p = prev;
    }
    p
}

/// Moves forward to the start of the next word (`STB_TEXTEDIT_MOVEWORDRIGHT_WIN`).
pub fn move_to_word_next(text: &str, pos: usize) -> usize {
    let len = text.len();
    let mut p = clamp_char_boundary(text, pos);
    if p >= len {
        return len;
    }
    let Some(first) = text[p..].chars().next() else {
        return len;
    };
    let start_class = classify_char(first);
    // Advance past the current run if not already on whitespace.
    if start_class != CharClass::Whitespace {
        while p < len {
            let Some(ch) = text[p..].chars().next() else {
                break;
            };
            if classify_char(ch) != start_class {
                break;
            }
            p += ch.len_utf8();
        }
    }
    // Skip any horizontal whitespace leading up to the next token.
    while p < len {
        let Some(ch) = text[p..].chars().next() else {
            break;
        };
        if !is_word_space(ch) {
            break;
        }
        p += ch.len_utf8();
    }
    p
}

/// Moves forward to the end of the current or next word (`STB_TEXTEDIT_MOVEWORDRIGHT_MAC`).
pub fn move_to_word_next_end(text: &str, pos: usize) -> usize {
    let len = text.len();
    let mut p = clamp_char_boundary(text, pos);
    if p >= len {
        return len;
    }
    // Skip leading whitespace.
    while p < len {
        let Some(ch) = text[p..].chars().next() else {
            break;
        };
        if !is_word_space(ch) {
            break;
        }
        p += ch.len_utf8();
    }
    if p >= len {
        return len;
    }
    let Some(anchor) = text[p..].chars().next() else {
        return len;
    };
    let anchor_class = classify_char(anchor);
    while p < len {
        let Some(ch) = text[p..].chars().next() else {
            break;
        };
        if classify_char(ch) != anchor_class {
            break;
        }
        p += ch.len_utf8();
    }
    p
}

/// Returns `(start, end)` byte offsets of the contiguous [`CharClass`] run at `pos`.
pub fn word_bounds_at(text: &str, pos: usize) -> (usize, usize) {
    let len = text.len();
    if len == 0 {
        return (0, 0);
    }
    let p = clamp_char_boundary(text, pos);
    if p >= len {
        return (len, len);
    }
    let Some(anchor) = text[p..].chars().next() else {
        return (p, p);
    };
    if matches!(anchor, '\n' | '\r') {
        return (p, p);
    }
    let target = classify_char(anchor);
    let mut start = p;
    while start > 0 {
        let prev = prev_char_boundary(text, start);
        let Some(ch) = text[prev..].chars().next() else {
            break;
        };
        if classify_char(ch) != target {
            break;
        }
        start = prev;
    }
    let mut end = p + anchor.len_utf8();
    while end < len {
        let Some(ch) = text[end..].chars().next() else {
            break;
        };
        if classify_char(ch) != target {
            break;
        }
        end += ch.len_utf8();
    }
    (start, end)
}

/// Returns `(start, end)` byte offsets of the logical line containing `pos`,
/// excluding any trailing `'\r'` / `'\n'`.
pub fn line_bounds_at(text: &str, pos: usize) -> (usize, usize) {
    let p = clamp_char_boundary(text, pos);
    let bytes = text.as_bytes();
    let mut start = p;
    while start > 0 && bytes[start - 1] != b'\n' {
        start -= 1;
    }
    let mut end = p;
    while end < bytes.len() && bytes[end] != b'\n' {
        end += 1;
    }
    if end > start && bytes[end - 1] == b'\r' {
        end -= 1;
    }
    (start, end)
}

/// Strips `'\r'` and `'\n'` from `input` into `out` (used for single-line mode).
fn sanitize_single_line(input: &str, out: &mut String) {
    out.clear();
    out.reserve(input.len());
    for ch in input.chars() {
        if !matches!(ch, '\r' | '\n') {
            out.push(ch);
        }
    }
}

/// Returns the byte offset just before a trailing `'\n'` (or `"\r\n"`) on a row
/// spanning `row_start..row_end`, or `row_end` if the row does not end with `'\n'`.
#[inline]
fn strip_row_newline_end(text: &str, row_start: usize, row_end: usize) -> usize {
    let bytes = text.as_bytes();
    let mut end = row_end.min(bytes.len());
    if end > row_start && bytes[end - 1] == b'\n' {
        end -= 1;
        if end > row_start && bytes[end - 1] == b'\r' {
            end -= 1;
        }
    }
    end
}

// ---------------------------------------------------------------------------
// Layout primitives (`StbTexteditRow`, `StbFindState`, `find_char_pos`)
// ---------------------------------------------------------------------------

/// Visual metrics of a single laid-out text row (`StbTexteditRow`).
///
/// `num_chars` is the UTF-8 byte length of the row slice in the source string
/// (matching Dear ImGui's byte-indexed `imstb_textedit.h` adaptation).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TextEditRow {
    /// Starting X coordinate relative to the text box origin.
    pub x0: f32,
    /// Ending X coordinate (excluding trailing newline glyph).
    pub x1: f32,
    /// Vertical distance from this row's baseline to the next row's baseline.
    pub baseline_y_delta: f32,
    /// Top offset relative to this row's baseline/origin (typically `0.0` or negative ascent).
    pub ymin: f32,
    /// Bottom offset relative to this row's baseline/origin (typically `line_height`).
    pub ymax: f32,
    /// Number of UTF-8 bytes belonging to this row (including trailing `'\n'` if present).
    pub num_chars: usize,
}

/// Result of [`find_char_pos`] (`StbFindState`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FindState {
    /// X coordinate of the queried character position.
    pub x: f32,
    /// Y coordinate of the top/baseline of the containing row.
    pub y: f32,
    /// Height of the containing row (`ymax - ymin`).
    pub height: f32,
    /// Starting byte offset of the containing row.
    pub first_char: usize,
    /// Byte length of the containing row (`row.num_chars`).
    pub length: usize,
    /// Starting byte offset of the immediately preceding row (`0` on the first row).
    pub prev_first: usize,
}

/// Callback trait corresponding to `STB_TEXTEDIT_LAYOUTROW` and `STB_TEXTEDIT_GETWIDTH`.
pub trait TextEditLayout {
    /// Computes layout metrics for the row beginning at UTF-8 byte offset `start`.
    fn layout_row(&self, text: &str, start: usize) -> TextEditRow;

    /// Returns the horizontal advance of the UTF-8 character starting at `char_pos`
    /// within the row that begins at `line_start`.
    fn char_width(&self, text: &str, line_start: usize, char_pos: usize) -> f32;
}

/// Simple deterministic monospace layout supporting single-line, multi-line,
/// CRLF handling, and optional word wrapping.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MonospaceLayout {
    /// Advance width of one Unicode scalar value.
    pub glyph_width: f32,
    /// Line height (`ymax - ymin`).
    pub line_height: f32,
    /// Vertical step between successive rows (`baseline_y_delta`).
    pub baseline_y_delta: f32,
    /// Optional maximum row width for soft word wrapping.
    pub wrap_width: Option<f32>,
}

impl Default for MonospaceLayout {
    fn default() -> Self {
        Self {
            glyph_width: 8.0,
            line_height: 16.0,
            baseline_y_delta: 16.0,
            wrap_width: None,
        }
    }
}

impl MonospaceLayout {
    /// Creates a monospace layout with explicit cell dimensions.
    pub const fn new(glyph_width: f32, line_height: f32) -> Self {
        Self {
            glyph_width,
            line_height,
            baseline_y_delta: line_height,
            wrap_width: None,
        }
    }

    /// Enables soft word wrapping at `max_width` pixels.
    pub const fn with_wrap_width(mut self, max_width: f32) -> Self {
        self.wrap_width = Some(max_width);
        self
    }
}

impl TextEditLayout for MonospaceLayout {
    fn layout_row(&self, text: &str, start: usize) -> TextEditRow {
        let len = text.len();
        let row_start = clamp_char_boundary(text, start);
        if row_start >= len {
            return TextEditRow {
                x0: 0.0,
                x1: 0.0,
                baseline_y_delta: self.baseline_y_delta,
                ymin: 0.0,
                ymax: self.line_height,
                num_chars: 0,
            };
        }

        let gw = self.glyph_width.max(0.0);
        let mut x = 0.0_f32;
        let mut pos = row_start;
        let mut last_break: Option<(usize, f32)> = None; // (byte_pos_after_space, x_at_break)
        let mut chars_on_row = 0_usize;

        while pos < len {
            let Some(ch) = text[pos..].chars().next() else {
                break;
            };
            let ch_len = ch.len_utf8();

            // Hard newline terminates the row and is included in num_chars (zero width).
            if ch == '\n' {
                pos += ch_len;
                return TextEditRow {
                    x0: 0.0,
                    x1: x,
                    baseline_y_delta: self.baseline_y_delta,
                    ymin: 0.0,
                    ymax: self.line_height,
                    num_chars: pos - row_start,
                };
            }
            if ch == '\r' {
                // Treat "\r\n" as a single line terminator without visual width.
                if pos + ch_len < len && text.as_bytes()[pos + ch_len] == b'\n' {
                    pos += ch_len + 1;
                    return TextEditRow {
                        x0: 0.0,
                        x1: x,
                        baseline_y_delta: self.baseline_y_delta,
                        ymin: 0.0,
                        ymax: self.line_height,
                        num_chars: pos - row_start,
                    };
                }
                pos += ch_len;
                return TextEditRow {
                    x0: 0.0,
                    x1: x,
                    baseline_y_delta: self.baseline_y_delta,
                    ymin: 0.0,
                    ymax: self.line_height,
                    num_chars: pos - row_start,
                };
            }

            if let Some(max_w) = self.wrap_width {
                if chars_on_row > 0 && x + gw > max_w {
                    let (break_pos, break_x) = match last_break {
                        Some((bp, bx)) if bp > row_start => (bp, bx),
                        _ => (pos, x),
                    };
                    return TextEditRow {
                        x0: 0.0,
                        x1: break_x,
                        baseline_y_delta: self.baseline_y_delta,
                        ymin: 0.0,
                        ymax: self.line_height,
                        num_chars: break_pos - row_start,
                    };
                }
            }

            x += gw;
            pos += ch_len;
            chars_on_row += 1;

            if is_word_space(ch) {
                last_break = Some((pos, x));
            }
        }

        TextEditRow {
            x0: 0.0,
            x1: x,
            baseline_y_delta: self.baseline_y_delta,
            ymin: 0.0,
            ymax: self.line_height,
            num_chars: pos - row_start,
        }
    }

    fn char_width(&self, text: &str, _line_start: usize, char_pos: usize) -> f32 {
        let p = clamp_char_boundary(text, char_pos);
        match text[p..].chars().next() {
            Some('\n' | '\r') | None => 0.0,
            Some(_) => self.glyph_width.max(0.0),
        }
    }
}

/// Computes the visual row and coordinates of UTF-8 byte offset `n`
/// (`stb_textedit_find_charpos`).
pub fn find_char_pos(
    text: &str,
    layout: &impl TextEditLayout,
    n: usize,
    single_line: bool,
) -> FindState {
    let target = clamp_char_boundary(text, n);
    let len = text.len();
    let ends_with_nl = len > 0 && matches!(text.as_bytes()[len - 1], b'\n' | b'\r');

    if single_line {
        let r = layout.layout_row(text, 0);
        let x = measure_span_width(text, layout, 0, target.min(r.num_chars), r.x0);
        return FindState {
            x,
            y: 0.0,
            height: r.ymax - r.ymin,
            first_char: 0,
            length: r.num_chars,
            prev_first: 0,
        };
    }

    let mut i = 0_usize;
    let mut prev_first = 0_usize;
    let mut y = 0.0_f32;

    loop {
        let r = layout.layout_row(text, i);
        let row_end = (i + r.num_chars).min(len);
        let on_final_non_nl = row_end == target && target == len && !ends_with_nl;

        if r.num_chars == 0 || row_end > target || on_final_non_nl {
            let x = measure_span_width(text, layout, i, target, r.x0);
            return FindState {
                x,
                y,
                height: r.ymax - r.ymin,
                first_char: i,
                length: r.num_chars,
                prev_first,
            };
        }

        prev_first = i;
        i = row_end;
        y += r.baseline_y_delta;
    }
}

/// Maps local `(x, y)` coordinates to the closest UTF-8 byte offset
/// (`stb_text_locate_coord`).
pub fn locate_coord(
    text: &str,
    layout: &impl TextEditLayout,
    x: f32,
    y: f32,
    single_line: bool,
) -> usize {
    let len = text.len();
    let mut base_y = 0.0_f32;
    let mut i = 0_usize;

    loop {
        let r = layout.layout_row(text, i);
        if r.num_chars == 0 {
            return len;
        }

        let row_end = (i + r.num_chars).min(len);
        let hit_row = single_line || y < base_y + r.ymax;

        if !single_line && y < base_y + r.ymin {
            return i;
        }

        if hit_row {
            if x < r.x0 {
                return i;
            }
            let content_end = strip_row_newline_end(text, i, row_end);
            let mut cur_x = r.x0;
            let mut pos = i;
            while pos < content_end {
                let Some(ch) = text[pos..].chars().next() else {
                    break;
                };
                let w = layout.char_width(text, i, pos);
                if x < cur_x + w * 0.5 {
                    return pos;
                }
                cur_x += w;
                pos += ch.len_utf8();
            }

            // Past the end of this row.
            if content_end < row_end {
                // Hard newline terminated row: stop before '\r'/'\n'.
                return content_end;
            }
            if row_end >= len {
                return len;
            }
            // Soft-wrapped row without newline: keep cursor on this visual row.
            return prev_char_boundary(text, row_end);
        }

        i = row_end;
        base_y += r.baseline_y_delta;
        if i >= len {
            return len;
        }
    }
}

/// Measures horizontal span from `line_start` to `end` starting at `x0`.
fn measure_span_width(
    text: &str,
    layout: &impl TextEditLayout,
    line_start: usize,
    end: usize,
    x0: f32,
) -> f32 {
    let stop = clamp_char_boundary(text, end);
    let mut pos = clamp_char_boundary(text, line_start);
    let mut x = x0;
    while pos < stop {
        let Some(ch) = text[pos..].chars().next() else {
            break;
        };
        x += layout.char_width(text, line_start, pos);
        pos += ch.len_utf8();
    }
    x
}

// ---------------------------------------------------------------------------
// Undo / Redo circular double-ended buffer (`StbUndoRecord`, `StbUndoState`)
// ---------------------------------------------------------------------------

/// Single entry in the double-ended undo/redo ring buffer (`StbUndoRecord`).
///
/// All offsets and lengths are UTF-8 byte offsets/lengths into the edited buffer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UndoRecord {
    /// Byte offset where the edit begins.
    pub where_pos: usize,
    /// Byte length inserted by this operation (deleted when this record is applied).
    pub insert_length: usize,
    /// Byte length deleted by this operation (re-inserted when this record is applied).
    pub delete_length: usize,
    /// Starting offset into `UndoState::undo_char`, or `None` if no deleted bytes
    /// are stored (corresponds to `-1` in `imstb_textedit.h`).
    pub char_storage: Option<usize>,
}

impl UndoRecord {
    /// Empty placeholder record.
    pub const EMPTY: Self = Self {
        where_pos: 0,
        insert_length: 0,
        delete_length: 0,
        char_storage: None,
    };
}

/// Last contiguous edit kind used to prevent bogus coalescing (e.g., merging
/// a Backspace with a subsequent forward Delete at the same offset).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum UndoOp {
    #[default]
    None,
    Insert,
    Backspace,
    Delete,
}

/// Double-ended undo/redo state (`StbUndoState`).
///
/// - Undo records occupy `undo_rec[0..undo_point]` (growing upward).
/// - Redo records occupy `undo_rec[redo_point..STB_TEXTEDIT_UNDOSTATECOUNT]` (growing downward).
/// - Undo deleted UTF-8 bytes occupy `undo_char[0..undo_char_point]` (growing upward).
/// - Redo deleted UTF-8 bytes occupy `undo_char[redo_char_point..STB_TEXTEDIT_UNDOCHARCOUNT]` (growing downward).
#[derive(Clone)]
pub struct UndoState {
    pub undo_rec: [UndoRecord; STB_TEXTEDIT_UNDOSTATECOUNT],
    pub undo_char: [u8; STB_TEXTEDIT_UNDOCHARCOUNT],
    pub undo_point: usize,
    pub redo_point: usize,
    pub undo_char_point: usize,
    pub redo_char_point: usize,
    last_op: UndoOp,
}

impl Default for UndoState {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for UndoState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UndoState")
            .field("undo_point", &self.undo_point)
            .field("redo_count", &(STB_TEXTEDIT_UNDOSTATECOUNT - self.redo_point))
            .field("undo_char_point", &self.undo_char_point)
            .field(
                "redo_char_used",
                &(STB_TEXTEDIT_UNDOCHARCOUNT - self.redo_char_point),
            )
            .field("last_op", &self.last_op)
            .finish()
    }
}

impl PartialEq for UndoState {
    fn eq(&self, other: &Self) -> bool {
        self.undo_point == other.undo_point
            && self.redo_point == other.redo_point
            && self.undo_char_point == other.undo_char_point
            && self.redo_char_point == other.redo_char_point
            && self.last_op == other.last_op
            && self.undo_rec[..self.undo_point] == other.undo_rec[..other.undo_point]
            && self.undo_rec[self.redo_point..] == other.undo_rec[other.redo_point..]
            && self.undo_char[..self.undo_char_point] == other.undo_char[..other.undo_char_point]
            && self.undo_char[self.redo_char_point..] == other.undo_char[other.redo_char_point..]
    }
}

impl Eq for UndoState {}

impl UndoState {
    /// Creates an empty undo/redo buffer.
    pub const fn new() -> Self {
        Self {
            undo_rec: [UndoRecord::EMPTY; STB_TEXTEDIT_UNDOSTATECOUNT],
            undo_char: [0u8; STB_TEXTEDIT_UNDOCHARCOUNT],
            undo_point: 0,
            redo_point: STB_TEXTEDIT_UNDOSTATECOUNT,
            undo_char_point: 0,
            redo_char_point: STB_TEXTEDIT_UNDOCHARCOUNT,
            last_op: UndoOp::None,
        }
    }

    /// Clears all undo and redo history.
    pub fn clear(&mut self) {
        self.undo_point = 0;
        self.redo_point = STB_TEXTEDIT_UNDOSTATECOUNT;
        self.undo_char_point = 0;
        self.redo_char_point = STB_TEXTEDIT_UNDOCHARCOUNT;
        self.last_op = UndoOp::None;
    }

    /// Number of undo steps currently available.
    #[inline]
    pub fn undo_count(&self) -> usize {
        self.undo_point
    }

    /// Number of redo steps currently available.
    #[inline]
    pub fn redo_count(&self) -> usize {
        STB_TEXTEDIT_UNDOSTATECOUNT - self.redo_point
    }

    /// Returns `true` if at least one undo step is available.
    #[inline]
    pub fn can_undo(&self) -> bool {
        self.undo_point > 0
    }

    /// Returns `true` if at least one redo step is available.
    #[inline]
    pub fn can_redo(&self) -> bool {
        self.redo_point < STB_TEXTEDIT_UNDOSTATECOUNT
    }

    /// Prevents the next edit from coalescing with the most recent undo record.
    #[inline]
    pub fn break_coalescing(&mut self) {
        self.last_op = UndoOp::None;
    }

    /// Discards all pending redo records (`stb_textedit_flush_redo`).
    #[inline]
    pub fn flush_redo(&mut self) {
        self.redo_point = STB_TEXTEDIT_UNDOSTATECOUNT;
        self.redo_char_point = STB_TEXTEDIT_UNDOCHARCOUNT;
    }

    /// Discards the oldest undo record at index `0` (`stb_textedit_discard_undo`).
    pub fn discard_undo(&mut self) {
        if self.undo_point == 0 {
            return;
        }
        if self.undo_rec[0].char_storage.is_some() {
            let n = self.undo_rec[0].delete_length;
            let old_point = self.undo_char_point;
            if n <= old_point {
                self.undo_char.copy_within(n..old_point, 0);
                self.undo_char_point = old_point - n;
            } else {
                self.undo_char_point = 0;
            }
            for rec in &mut self.undo_rec[..self.undo_point] {
                if let Some(cs) = rec.char_storage.as_mut() {
                    *cs = cs.saturating_sub(n);
                }
            }
        }
        self.undo_rec.copy_within(1..self.undo_point, 0);
        self.undo_point -= 1;
        if self.undo_point == 0 {
            self.last_op = UndoOp::None;
        }
    }

    /// Discards the oldest redo record at `STB_TEXTEDIT_UNDOSTATECOUNT - 1`
    /// (`stb_textedit_discard_redo`).
    pub fn discard_redo(&mut self) {
        let k = STB_TEXTEDIT_UNDOSTATECOUNT - 1;
        if self.redo_point > k {
            return;
        }
        if self.undo_rec[k].char_storage.is_some() {
            let n = self.undo_rec[k].delete_length;
            let old_rcp = self.redo_char_point;
            let end = STB_TEXTEDIT_UNDOCHARCOUNT.saturating_sub(n);
            if old_rcp < end {
                self.undo_char.copy_within(old_rcp..end, old_rcp + n);
            }
            self.redo_char_point = (old_rcp + n).min(STB_TEXTEDIT_UNDOCHARCOUNT);
            for rec in &mut self.undo_rec[self.redo_point..k] {
                if let Some(cs) = rec.char_storage.as_mut() {
                    *cs = (*cs + n).min(STB_TEXTEDIT_UNDOCHARCOUNT);
                }
            }
        }
        if self.redo_point < k {
            self.undo_rec.copy_within(self.redo_point..k, self.redo_point + 1);
        }
        self.redo_point += 1;
    }

    /// Allocates a new undo record slot with room for `delete_bytes` deleted bytes
    /// (`stb_text_createundo`). Returns `None` if `delete_bytes` exceeds the buffer capacity.
    fn create_undo_record(&mut self, delete_bytes: usize) -> Option<usize> {
        self.flush_redo();

        if self.undo_point == STB_TEXTEDIT_UNDOSTATECOUNT {
            self.discard_undo();
        }

        if delete_bytes > STB_TEXTEDIT_UNDOCHARCOUNT {
            self.undo_point = 0;
            self.undo_char_point = 0;
            self.last_op = UndoOp::None;
            return None;
        }

        while self.undo_char_point + delete_bytes > STB_TEXTEDIT_UNDOCHARCOUNT {
            self.discard_undo();
        }

        let slot = self.undo_point;
        self.undo_point += 1;
        Some(slot)
    }

    /// Records an insertion of `length` UTF-8 bytes at `where_pos`.
    /// Coalesces with the previous record when `coalesce` is `true` and the
    /// previous operation was a contiguous insert.
    pub fn make_undo_insert(&mut self, where_pos: usize, length: usize, coalesce: bool) {
        if length == 0 {
            return;
        }
        if coalesce && self.last_op == UndoOp::Insert && self.undo_point > 0 {
            let idx = self.undo_point - 1;
            if self.undo_rec[idx].delete_length == 0
                && self.undo_rec[idx].where_pos + self.undo_rec[idx].insert_length == where_pos
            {
                self.flush_redo();
                self.undo_rec[idx].insert_length += length;
                return;
            }
        }
        if let Some(slot) = self.create_undo_record(0) {
            self.undo_rec[slot] = UndoRecord {
                where_pos,
                insert_length: length,
                delete_length: 0,
                char_storage: None,
            };
            self.last_op = if coalesce {
                UndoOp::Insert
            } else {
                UndoOp::None
            };
        }
    }

    /// Records a forward deletion of `deleted` UTF-8 bytes at `where_pos`.
    /// Coalesces when `coalesce` is `true` and the previous operation was a
    /// contiguous forward delete at the same offset.
    pub fn make_undo_delete(&mut self, where_pos: usize, deleted: &[u8], coalesce: bool) {
        let dlen = deleted.len();
        if dlen == 0 {
            return;
        }
        if coalesce && self.last_op == UndoOp::Delete && self.undo_point > 0 {
            let can_match = {
                let last = &self.undo_rec[self.undo_point - 1];
                last.insert_length == 0 && last.char_storage.is_some() && last.where_pos == where_pos
            };
            if can_match {
                while self.undo_point > 1
                    && self.undo_char_point + dlen > STB_TEXTEDIT_UNDOCHARCOUNT
                {
                    self.discard_undo();
                }
                let still_top = self.undo_point > 0
                    && self.undo_char_point + dlen <= STB_TEXTEDIT_UNDOCHARCOUNT
                    && self.undo_rec[self.undo_point - 1].insert_length == 0
                    && self.undo_rec[self.undo_point - 1].char_storage.is_some()
                    && self.undo_rec[self.undo_point - 1].where_pos == where_pos;
                if still_top {
                    self.flush_redo();
                    let end = self.undo_char_point;
                    self.undo_char[end..end + dlen].copy_from_slice(deleted);
                    self.undo_char_point = end + dlen;
                    self.undo_rec[self.undo_point - 1].delete_length += dlen;
                    return;
                }
            }
        }
        if let Some(slot) = self.create_undo_record(dlen) {
            let cs = self.undo_char_point;
            self.undo_char[cs..cs + dlen].copy_from_slice(deleted);
            self.undo_char_point = cs + dlen;
            self.undo_rec[slot] = UndoRecord {
                where_pos,
                insert_length: 0,
                delete_length: dlen,
                char_storage: Some(cs),
            };
            self.last_op = if coalesce {
                UndoOp::Delete
            } else {
                UndoOp::None
            };
        }
    }

    /// Records a backward deletion (Backspace) of `deleted` UTF-8 bytes starting at
    /// `where_pos`. Coalesces by prepending to the previous Backspace record when contiguous.
    pub fn make_undo_backspace(&mut self, where_pos: usize, deleted: &[u8], coalesce: bool) {
        let dlen = deleted.len();
        if dlen == 0 {
            return;
        }
        if coalesce && self.last_op == UndoOp::Backspace && self.undo_point > 0 {
            let can_match = {
                let last = &self.undo_rec[self.undo_point - 1];
                last.insert_length == 0
                    && last.char_storage.is_some()
                    && where_pos + dlen == last.where_pos
            };
            if can_match {
                while self.undo_point > 1
                    && self.undo_char_point + dlen > STB_TEXTEDIT_UNDOCHARCOUNT
                {
                    self.discard_undo();
                }
                let still_top = self.undo_point > 0
                    && self.undo_char_point + dlen <= STB_TEXTEDIT_UNDOCHARCOUNT
                    && self.undo_rec[self.undo_point - 1].insert_length == 0
                    && self.undo_rec[self.undo_point - 1].char_storage.is_some()
                    && where_pos + dlen == self.undo_rec[self.undo_point - 1].where_pos;
                if still_top {
                    self.flush_redo();
                    let top = self.undo_point - 1;
                    let old_start = self.undo_rec[top].char_storage.unwrap_or(0);
                    let old_len = self.undo_rec[top].delete_length;
                    if old_start + old_len == self.undo_char_point {
                        self.undo_char
                            .copy_within(old_start..old_start + old_len, old_start + dlen);
                        self.undo_char[old_start..old_start + dlen].copy_from_slice(deleted);
                        self.undo_char_point += dlen;
                        self.undo_rec[top].where_pos = where_pos;
                        self.undo_rec[top].delete_length += dlen;
                        return;
                    }
                }
            }
        }
        if let Some(slot) = self.create_undo_record(dlen) {
            let cs = self.undo_char_point;
            self.undo_char[cs..cs + dlen].copy_from_slice(deleted);
            self.undo_char_point = cs + dlen;
            self.undo_rec[slot] = UndoRecord {
                where_pos,
                insert_length: 0,
                delete_length: dlen,
                char_storage: Some(cs),
            };
            self.last_op = if coalesce {
                UndoOp::Backspace
            } else {
                UndoOp::None
            };
        }
    }

    /// Records replacing `deleted` bytes at `where_pos` with `insert_len` new bytes.
    /// Always starts a fresh non-coalescing undo entry.
    pub fn make_undo_replace(&mut self, where_pos: usize, deleted: &[u8], insert_len: usize) {
        let dlen = deleted.len();
        if dlen == 0 && insert_len == 0 {
            return;
        }
        if let Some(slot) = self.create_undo_record(dlen) {
            let char_storage = if dlen > 0 {
                let cs = self.undo_char_point;
                self.undo_char[cs..cs + dlen].copy_from_slice(deleted);
                self.undo_char_point = cs + dlen;
                Some(cs)
            } else {
                None
            };
            self.undo_rec[slot] = UndoRecord {
                where_pos,
                insert_length: insert_len,
                delete_length: dlen,
                char_storage,
            };
            self.last_op = UndoOp::None;
        }
    }
}

// ---------------------------------------------------------------------------
// TextEditKey and TextEditState (`STB_TexteditState`)
// ---------------------------------------------------------------------------

/// Editing / navigation key event (`STB_TEXTEDIT_K_*`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TextEditKey {
    Left,
    Right,
    Up,
    Down,
    WordLeft,
    WordRight,
    LineStart,
    LineEnd,
    TextStart,
    TextEnd,
    PageUp,
    PageDown,
    Backspace,
    Delete,
    WordDeleteLeft,
    WordDeleteRight,
    Undo,
    Redo,
    SelectAll,
    InsertToggle,
    Char(char),
}

/// Complete editing state corresponding to `STB_TexteditState`.
#[derive(Clone, Debug, PartialEq)]
pub struct TextEditState {
    /// Current caret position as a UTF-8 byte offset.
    pub cursor: usize,
    /// Anchor byte offset of the selection (`select_start == select_end` means no selection).
    pub select_start: usize,
    /// Active end byte offset of the selection (moves with the cursor during Shift/drag).
    pub select_end: usize,
    /// `true` for overwrite mode (Insert key toggle), `false` for standard insert mode.
    pub insert_mode: bool,
    /// Number of rows stepped by PageUp / PageDown.
    pub row_count_per_page: usize,
    /// Tracks whether the caret visually sits at the end of a soft-wrapped line.
    pub cursor_at_end_of_line: bool,
    /// `true` when `preferred_x` holds a valid horizontal goal for vertical navigation.
    pub has_preferred_x: bool,
    /// `true` for single-line input boxes (newlines stripped, Up/Down ignored).
    pub single_line: bool,
    /// Saved horizontal X goal for repeated Up/Down/PageUp/PageDown movement.
    pub preferred_x: f32,
    /// Double-ended undo/redo ring buffer.
    pub undostate: UndoState,
}

impl Default for TextEditState {
    fn default() -> Self {
        Self::new(false)
    }
}

impl TextEditState {
    /// Creates a new `TextEditState`.
    pub const fn new(single_line: bool) -> Self {
        Self {
            cursor: 0,
            select_start: 0,
            select_end: 0,
            insert_mode: false,
            row_count_per_page: 10,
            cursor_at_end_of_line: false,
            has_preferred_x: false,
            single_line,
            preferred_x: 0.0,
            undostate: UndoState::new(),
        }
    }

    /// Resets cursor, selection, flags, and undo history.
    pub fn clear(&mut self) {
        self.cursor = 0;
        self.select_start = 0;
        self.select_end = 0;
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.preferred_x = 0.0;
        self.undostate.clear();
    }

    /// Clamps `cursor`, `select_start`, and `select_end` to valid UTF-8 boundaries `<= text.len()`.
    pub fn clamp(&mut self, text: &str) {
        self.cursor = clamp_char_boundary(text, self.cursor);
        self.select_start = clamp_char_boundary(text, self.select_start);
        self.select_end = clamp_char_boundary(text, self.select_end);
        if self.select_start == self.select_end {
            self.select_start = self.cursor;
            self.select_end = self.cursor;
        }
    }

    /// Returns `true` if a non-empty selection is active.
    #[inline]
    pub fn has_selection(&self) -> bool {
        self.select_start != self.select_end
    }

    /// Returns the selection byte range `(start, end)` ordered so `start <= end`.
    #[inline]
    pub fn selection_range(&self) -> (usize, usize) {
        if self.select_start <= self.select_end {
            (self.select_start, self.select_end)
        } else {
            (self.select_end, self.select_start)
        }
    }

    /// Orders `select_start <= select_end` in place.
    #[inline]
    pub fn sort_selection(&mut self) {
        if self.select_start > self.select_end {
            core::mem::swap(&mut self.select_start, &mut self.select_end);
        }
    }

    /// Collapses the selection to the current cursor.
    #[inline]
    pub fn clear_selection(&mut self) {
        self.select_start = self.cursor;
        self.select_end = self.cursor;
    }

    /// Anchors selection at `cursor` if no selection currently exists.
    #[inline]
    fn prep_selection_at_cursor(&mut self) {
        if !self.has_selection() {
            self.select_start = self.cursor;
            self.select_end = self.cursor;
        }
    }

    /// Selects the entire buffer and places `cursor` at `text.len()`.
    pub fn select_all(&mut self, text: &str) {
        self.select_start = 0;
        self.select_end = text.len();
        self.cursor = text.len();
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
    }

    /// Borrows the currently selected slice of `text`.
    pub fn selected_text<'a>(&self, text: &'a str) -> &'a str {
        let (a, b) = self.selection_range();
        let start = clamp_char_boundary(text, a);
        let end = clamp_char_boundary(text, b);
        if start < end {
            &text[start..end]
        } else {
            ""
        }
    }

    /// Breaks undo coalescing manually (e.g., on focus change or timeout).
    #[inline]
    pub fn break_coalescing(&mut self) {
        self.undostate.break_coalescing();
    }

    // -----------------------------------------------------------------------
    // Mouse interaction
    // -----------------------------------------------------------------------

    /// Handles a primary mouse click (`stb_textedit_click`).
    pub fn click(&mut self, text: &str, layout: &impl TextEditLayout, x: f32, y: f32) {
        let pos = locate_coord(text, layout, x, y, self.single_line);
        self.cursor = pos;
        self.select_start = pos;
        self.select_end = pos;
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
    }

    /// Handles Shift+click to extend the selection from `select_start` to `(x, y)`.
    pub fn click_with_shift(&mut self, text: &str, layout: &impl TextEditLayout, x: f32, y: f32) {
        self.prep_selection_at_cursor();
        let pos = locate_coord(text, layout, x, y, self.single_line);
        self.cursor = pos;
        self.select_end = pos;
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
    }

    /// Handles mouse drag-selection (`stb_textedit_drag`).
    pub fn drag(&mut self, text: &str, layout: &impl TextEditLayout, x: f32, y: f32) {
        let pos = locate_coord(text, layout, x, y, self.single_line);
        if self.select_start == self.select_end {
            self.select_start = self.cursor;
        }
        self.cursor = pos;
        self.select_end = pos;
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
    }

    /// Handles double-click word selection at `(x, y)`.
    pub fn double_click(&mut self, text: &str, layout: &impl TextEditLayout, x: f32, y: f32) {
        let mut pos = locate_coord(text, layout, x, y, self.single_line);
        let (line_start, line_end) = line_bounds_at(text, pos);
        if pos == line_end && pos > line_start {
            pos = prev_char_boundary(text, pos);
        }
        let (ws, we) = word_bounds_at(text, pos);
        self.select_start = ws;
        self.select_end = we;
        self.cursor = we;
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
    }

    /// Handles triple-click line selection (or full buffer in single-line mode).
    pub fn triple_click(&mut self, text: &str, layout: &impl TextEditLayout, x: f32, y: f32) {
        if self.single_line {
            self.select_all(text);
            return;
        }
        let pos = locate_coord(text, layout, x, y, false);
        let (ls, le) = line_bounds_at(text, pos);
        self.select_start = ls;
        self.select_end = le;
        self.cursor = le;
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
    }

    // -----------------------------------------------------------------------
    // Cursor navigation
    // -----------------------------------------------------------------------

    /// Moves the caret one UTF-8 character left (`STB_TEXTEDIT_K_LEFT`).
    pub fn move_left(&mut self, text: &str, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);
        if select {
            self.prep_selection_at_cursor();
            self.cursor = prev_char_boundary(text, self.cursor);
            self.select_end = self.cursor;
        } else if self.has_selection() {
            let (start, _) = self.selection_range();
            self.cursor = start;
            self.clear_selection();
        } else {
            self.cursor = prev_char_boundary(text, self.cursor);
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret one UTF-8 character right (`STB_TEXTEDIT_K_RIGHT`).
    pub fn move_right(&mut self, text: &str, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);
        if select {
            self.prep_selection_at_cursor();
            self.cursor = next_char_boundary(text, self.cursor);
            self.select_end = self.cursor;
        } else if self.has_selection() {
            let (_, end) = self.selection_range();
            self.cursor = end;
            self.clear_selection();
        } else {
            self.cursor = next_char_boundary(text, self.cursor);
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret one word left (`STB_TEXTEDIT_K_WORDLEFT`).
    pub fn move_word_left(&mut self, text: &str, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);
        if select {
            self.prep_selection_at_cursor();
            self.cursor = move_to_word_previous(text, self.cursor);
            self.select_end = self.cursor;
        } else {
            if self.has_selection() {
                let (start, _) = self.selection_range();
                self.cursor = start;
            }
            self.cursor = move_to_word_previous(text, self.cursor);
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret to the start of the next word (`STB_TEXTEDIT_MOVEWORDRIGHT_WIN`).
    pub fn move_word_right(&mut self, text: &str, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);
        if select {
            self.prep_selection_at_cursor();
            self.cursor = move_to_word_next(text, self.cursor);
            self.select_end = self.cursor;
        } else {
            if self.has_selection() {
                let (_, end) = self.selection_range();
                self.cursor = end;
            }
            self.cursor = move_to_word_next(text, self.cursor);
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret to the end of the current/next word (`STB_TEXTEDIT_MOVEWORDRIGHT_MAC`).
    pub fn move_word_right_end(&mut self, text: &str, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);
        if select {
            self.prep_selection_at_cursor();
            self.cursor = move_to_word_next_end(text, self.cursor);
            self.select_end = self.cursor;
        } else {
            if self.has_selection() {
                let (_, end) = self.selection_range();
                self.cursor = end;
            }
            self.cursor = move_to_word_next_end(text, self.cursor);
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret to the start of the current visual line (`STB_TEXTEDIT_K_LINESTART`).
    pub fn move_line_start(&mut self, text: &str, layout: &impl TextEditLayout, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);
        let new_pos = if self.single_line {
            0
        } else {
            let find = find_char_pos(text, layout, self.cursor, false);
            find.first_char
        };
        if select {
            self.prep_selection_at_cursor();
            self.cursor = new_pos;
            self.select_end = new_pos;
        } else {
            self.cursor = new_pos;
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret to the end of the current visual line (`STB_TEXTEDIT_K_LINEEND`).
    pub fn move_line_end(&mut self, text: &str, layout: &impl TextEditLayout, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);
        let new_pos = if self.single_line {
            text.len()
        } else {
            let find = find_char_pos(text, layout, self.cursor, false);
            let row_end = (find.first_char + find.length).min(text.len());
            let content_end = strip_row_newline_end(text, find.first_char, row_end);
            if content_end == row_end && row_end < text.len() && row_end > find.first_char {
                // Soft-wrapped row without hard newline: stay on this visual row.
                prev_char_boundary(text, row_end)
            } else {
                content_end
            }
        };
        if select {
            self.prep_selection_at_cursor();
            self.cursor = new_pos;
            self.select_end = new_pos;
        } else {
            self.cursor = new_pos;
            self.clear_selection();
        }
        self.cursor_at_end_of_line = true;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret to the start of the document (`STB_TEXTEDIT_K_TEXTSTART`).
    pub fn move_text_start(&mut self, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        if select {
            self.prep_selection_at_cursor();
            self.cursor = 0;
            self.select_end = 0;
        } else {
            self.cursor = 0;
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret to the end of the document (`STB_TEXTEDIT_K_TEXTEND`).
    pub fn move_text_end(&mut self, text: &str, select: bool) -> bool {
        let before = (self.cursor, self.select_start, self.select_end);
        let len = text.len();
        if select {
            self.prep_selection_at_cursor();
            self.cursor = len;
            self.select_end = len;
        } else {
            self.cursor = len;
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret up by `rows` visual lines, preserving `preferred_x`.
    fn move_vertical(&mut self, text: &str, layout: &impl TextEditLayout, rows: isize, select: bool) -> bool {
        if self.single_line || rows == 0 {
            return false;
        }
        let before = (self.cursor, self.select_start, self.select_end);
        self.clamp(text);

        if select {
            self.prep_selection_at_cursor();
        }

        let find = find_char_pos(text, layout, self.cursor, false);
        let goal_x = if self.has_preferred_x {
            self.preferred_x
        } else {
            self.preferred_x = find.x;
            self.has_preferred_x = true;
            find.x
        };

        let new_pos = if rows == -1 {
            if find.first_char == 0 {
                0
            } else {
                let target_y = (find.y - find.height * 0.5).max(0.0);
                locate_coord(text, layout, goal_x, target_y, false)
            }
        } else if rows == 1 {
            let row_end = (find.first_char + find.length).min(text.len());
            if row_end >= text.len() && (text.is_empty() || !matches!(text.as_bytes()[text.len() - 1], b'\n' | b'\r')) {
                text.len()
            } else {
                let target_y = find.y + find.height * 1.5;
                locate_coord(text, layout, goal_x, target_y, false)
            }
        } else {
            let step = find.height.max(1.0);
            let target_y = (find.y + step * (rows as f32 + 0.5)).max(0.0);
            if rows < 0 && find.y <= 0.0 {
                0
            } else {
                locate_coord(text, layout, goal_x, target_y, false)
            }
        };

        self.cursor = new_pos;
        if select {
            self.select_end = new_pos;
        } else {
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.undostate.break_coalescing();
        before != (self.cursor, self.select_start, self.select_end)
    }

    /// Moves the caret one line up (`STB_TEXTEDIT_K_UP`).
    pub fn move_up(&mut self, text: &str, layout: &impl TextEditLayout, select: bool) -> bool {
        self.move_vertical(text, layout, -1, select)
    }

    /// Moves the caret one line down (`STB_TEXTEDIT_K_DOWN`).
    pub fn move_down(&mut self, text: &str, layout: &impl TextEditLayout, select: bool) -> bool {
        self.move_vertical(text, layout, 1, select)
    }

    /// Moves the caret up by `row_count_per_page` lines (`STB_TEXTEDIT_K_PGUP`).
    pub fn move_page_up(&mut self, text: &str, layout: &impl TextEditLayout, select: bool) -> bool {
        let n = self.row_count_per_page.max(1) as isize;
        self.move_vertical(text, layout, -n, select)
    }

    /// Moves the caret down by `row_count_per_page` lines (`STB_TEXTEDIT_K_PGDOWN`).
    pub fn move_page_down(&mut self, text: &str, layout: &impl TextEditLayout, select: bool) -> bool {
        let n = self.row_count_per_page.max(1) as isize;
        self.move_vertical(text, layout, n, select)
    }

    // -----------------------------------------------------------------------
    // UTF-8 safe editing & undo/redo
    // -----------------------------------------------------------------------

    /// Deletes the active selection and records a non-coalescing undo entry.
    pub fn delete_selection(&mut self, text: &mut String) -> bool {
        self.clamp(text);
        if !self.has_selection() {
            return false;
        }
        let (start, end) = self.selection_range();
        let deleted = text.as_bytes()[start..end].to_vec();
        self.undostate.make_undo_replace(start, &deleted, 0);
        text.replace_range(start..end, "");
        self.cursor = start;
        self.clear_selection();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        true
    }

    /// Inserts a single Unicode scalar value (or overwrites in `insert_mode`).
    pub fn insert_char(&mut self, text: &mut String, ch: char) -> bool {
        if self.single_line && matches!(ch, '\r' | '\n') {
            return false;
        }
        self.clamp(text);

        let mut buf = [0u8; 4];
        let encoded = ch.encode_utf8(&mut buf);
        let ins_len = encoded.len();

        if self.has_selection() {
            let (start, end) = self.selection_range();
            let deleted = text.as_bytes()[start..end].to_vec();
            self.undostate.make_undo_replace(start, &deleted, ins_len);
            text.replace_range(start..end, encoded);
            self.cursor = start + ins_len;
            self.clear_selection();
        } else if self.insert_mode
            && self.cursor < text.len()
            && !matches!(text[self.cursor..].chars().next(), Some('\n' | '\r'))
        {
            let start = self.cursor;
            let end = next_char_boundary(text, start);
            let deleted = text.as_bytes()[start..end].to_vec();
            self.undostate.make_undo_replace(start, &deleted, ins_len);
            text.replace_range(start..end, encoded);
            self.cursor = start + ins_len;
            self.clear_selection();
        } else {
            let pos = self.cursor;
            self.undostate.make_undo_insert(pos, ins_len, true);
            text.insert_str(pos, encoded);
            self.cursor = pos + ins_len;
            self.clear_selection();
        }
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        true
    }

    /// Inserts or replaces the selection with `inserted` as a single non-coalescing undo step.
    /// Line breaks are stripped when `self.single_line` is `true`.
    pub fn insert_text(&mut self, text: &mut String, inserted: &str) -> bool {
        self.clamp(text);
        let mut clean = String::new();
        let payload = if self.single_line && inserted.bytes().any(|b| b == b'\r' || b == b'\n') {
            sanitize_single_line(inserted, &mut clean);
            clean.as_str()
        } else {
            inserted
        };

        if payload.is_empty() && !self.has_selection() {
            return false;
        }

        if self.has_selection() {
            let (start, end) = self.selection_range();
            let deleted = text.as_bytes()[start..end].to_vec();
            self.undostate
                .make_undo_replace(start, &deleted, payload.len());
            text.replace_range(start..end, payload);
            self.cursor = start + payload.len();
            self.clear_selection();
        } else {
            let pos = self.cursor;
            self.undostate.make_undo_insert(pos, payload.len(), false);
            text.insert_str(pos, payload);
            self.cursor = pos + payload.len();
            self.clear_selection();
        }
        self.undostate.break_coalescing();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        true
    }

    /// Pastes `clipboard` text (`stb_textedit_paste`), always as an isolated undo step.
    pub fn paste(&mut self, text: &mut String, clipboard: &str) -> bool {
        self.undostate.break_coalescing();
        let changed = self.insert_text(text, clipboard);
        self.undostate.break_coalescing();
        changed
    }

    /// Copies the active selection without mutating `text`.
    pub fn copy(&self, text: &str) -> Option<String> {
        if !self.has_selection() {
            return None;
        }
        Some(self.selected_text(text).to_owned())
    }

    /// Cuts the active selection (`stb_textedit_cut`), returning the removed UTF-8 string.
    pub fn cut(&mut self, text: &mut String) -> Option<String> {
        self.clamp(text);
        if !self.has_selection() {
            return None;
        }
        let (start, end) = self.selection_range();
        let removed = text[start..end].to_owned();
        self.delete_selection(text);
        self.undostate.break_coalescing();
        Some(removed)
    }

    /// Deletes the active selection or the previous UTF-8 character (`STB_TEXTEDIT_K_BACKSPACE`).
    pub fn backspace(&mut self, text: &mut String) -> bool {
        self.clamp(text);
        if self.has_selection() {
            return self.delete_selection(text);
        }
        if self.cursor == 0 {
            return false;
        }
        let end = self.cursor;
        let start = prev_char_boundary(text, end);
        let deleted = text.as_bytes()[start..end].to_vec();
        self.undostate.make_undo_backspace(start, &deleted, true);
        text.replace_range(start..end, "");
        self.cursor = start;
        self.clear_selection();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        true
    }

    /// Deletes the active selection or the next UTF-8 character (`STB_TEXTEDIT_K_DELETE`).
    pub fn delete_forward(&mut self, text: &mut String) -> bool {
        self.clamp(text);
        if self.has_selection() {
            return self.delete_selection(text);
        }
        if self.cursor >= text.len() {
            return false;
        }
        let start = self.cursor;
        let end = next_char_boundary(text, start);
        let deleted = text.as_bytes()[start..end].to_vec();
        self.undostate.make_undo_delete(start, &deleted, true);
        text.replace_range(start..end, "");
        self.cursor = start;
        self.clear_selection();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        true
    }

    /// Deletes backward to the previous word boundary (`Ctrl+Backspace`).
    pub fn delete_word_left(&mut self, text: &mut String) -> bool {
        self.clamp(text);
        if self.has_selection() {
            return self.delete_selection(text);
        }
        if self.cursor == 0 {
            return false;
        }
        let end = self.cursor;
        let start = move_to_word_previous(text, end);
        if start == end {
            return false;
        }
        let deleted = text.as_bytes()[start..end].to_vec();
        self.undostate.make_undo_backspace(start, &deleted, false);
        text.replace_range(start..end, "");
        self.cursor = start;
        self.clear_selection();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        true
    }

    /// Deletes forward to the next word boundary (`Ctrl+Delete`).
    pub fn delete_word_right(&mut self, text: &mut String) -> bool {
        self.clamp(text);
        if self.has_selection() {
            return self.delete_selection(text);
        }
        if self.cursor >= text.len() {
            return false;
        }
        let start = self.cursor;
        let end = move_to_word_next(text, start);
        if start == end {
            return false;
        }
        let deleted = text.as_bytes()[start..end].to_vec();
        self.undostate.make_undo_delete(start, &deleted, false);
        text.replace_range(start..end, "");
        self.cursor = start;
        self.clear_selection();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        true
    }

    /// Reverts the most recent undo record (`stb_text_undo`).
    pub fn undo(&mut self, text: &mut String) -> bool {
        if self.undostate.undo_point == 0 {
            return false;
        }
        let u_idx = self.undostate.undo_point - 1;
        let u = self.undostate.undo_rec[u_idx];

        let del_end = u.where_pos.saturating_add(u.insert_length);
        if del_end > text.len()
            || !text.is_char_boundary(u.where_pos)
            || !text.is_char_boundary(del_end)
        {
            self.undostate.clear();
            return false;
        }

        // Pull bytes to re-insert (if any) out of undo char storage.
        let mut reinsert = [0u8; STB_TEXTEDIT_UNDOCHARCOUNT];
        let reinsert_str = if u.delete_length > 0 {
            let Some(cs) = u.char_storage else {
                return false;
            };
            let Some(end) = cs.checked_add(u.delete_length) else {
                return false;
            };
            if end > self.undostate.undo_char_point || end > STB_TEXTEDIT_UNDOCHARCOUNT {
                return false;
            }
            reinsert[..u.delete_length].copy_from_slice(&self.undostate.undo_char[cs..end]);
            let Ok(s) = core::str::from_utf8(&reinsert[..u.delete_length]) else {
                return false;
            };
            s
        } else {
            ""
        };

        // Pop the consumed undo record and its deleted bytes first so redo storage
        // can reuse the freed gap between undo_char_point and redo_char_point.
        self.undostate.undo_point = u_idx;
        if u.char_storage.is_some() {
            self.undostate.undo_char_point =
                self.undostate.undo_char_point.saturating_sub(u.delete_length);
        }

        // Push the mirrored redo record storing the bytes we are about to delete.
        let mut redo_rec = UndoRecord {
            where_pos: u.where_pos,
            insert_length: u.delete_length,
            delete_length: u.insert_length,
            char_storage: None,
        };
        if u.insert_length > 0 && u.insert_length <= STB_TEXTEDIT_UNDOCHARCOUNT {
            while self.undostate.redo_char_point
                < self.undostate.undo_char_point + u.insert_length
            {
                if self.undostate.redo_point < STB_TEXTEDIT_UNDOSTATECOUNT {
                    self.undostate.discard_redo();
                } else {
                    break;
                }
            }
            if self.undostate.redo_char_point >= self.undostate.undo_char_point + u.insert_length
                && self.undostate.redo_point > 0
            {
                let new_rcp = self.undostate.redo_char_point - u.insert_length;
                self.undostate.undo_char[new_rcp..new_rcp + u.insert_length]
                    .copy_from_slice(&text.as_bytes()[u.where_pos..del_end]);
                self.undostate.redo_char_point = new_rcp;
                redo_rec.char_storage = Some(new_rcp);
            }
        }

        text.replace_range(u.where_pos..del_end, reinsert_str);

        if self.undostate.redo_point > 0
            && (u.insert_length == 0 || redo_rec.char_storage.is_some())
        {
            self.undostate.redo_point -= 1;
            self.undostate.undo_rec[self.undostate.redo_point] = redo_rec;
        }

        self.cursor = u.where_pos + u.delete_length;
        self.clear_selection();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        true
    }

    /// Re-applies the most recently undone record (`stb_text_redo`).
    pub fn redo(&mut self, text: &mut String) -> bool {
        if self.undostate.redo_point >= STB_TEXTEDIT_UNDOSTATECOUNT {
            return false;
        }
        let r_idx = self.undostate.redo_point;
        let r = self.undostate.undo_rec[r_idx];

        let del_end = r.where_pos.saturating_add(r.insert_length);
        if del_end > text.len()
            || !text.is_char_boundary(r.where_pos)
            || !text.is_char_boundary(del_end)
        {
            self.undostate.flush_redo();
            return false;
        }

        let mut reinsert = [0u8; STB_TEXTEDIT_UNDOCHARCOUNT];
        let reinsert_str = if r.delete_length > 0 {
            let Some(cs) = r.char_storage else {
                return false;
            };
            let Some(end) = cs.checked_add(r.delete_length) else {
                return false;
            };
            if end > STB_TEXTEDIT_UNDOCHARCOUNT {
                return false;
            }
            reinsert[..r.delete_length].copy_from_slice(&self.undostate.undo_char[cs..end]);
            let Ok(s) = core::str::from_utf8(&reinsert[..r.delete_length]) else {
                return false;
            };
            s
        } else {
            ""
        };

        // Pop the redo record and its bytes first.
        self.undostate.redo_point = r_idx + 1;
        if r.char_storage.is_some() {
            self.undostate.redo_char_point =
                (self.undostate.redo_char_point + r.delete_length).min(STB_TEXTEDIT_UNDOCHARCOUNT);
        }

        let mut undo_rec = UndoRecord {
            where_pos: r.where_pos,
            insert_length: r.delete_length,
            delete_length: r.insert_length,
            char_storage: None,
        };
        if r.insert_length > 0 && r.insert_length <= STB_TEXTEDIT_UNDOCHARCOUNT {
            while self.undostate.undo_char_point + r.insert_length
                > self.undostate.redo_char_point
            {
                if self.undostate.undo_point > 0 {
                    self.undostate.discard_undo();
                } else {
                    break;
                }
            }
            if self.undostate.undo_point == STB_TEXTEDIT_UNDOSTATECOUNT {
                self.undostate.discard_undo();
            }
            if self.undostate.undo_char_point + r.insert_length <= self.undostate.redo_char_point {
                let cs = self.undostate.undo_char_point;
                self.undostate.undo_char[cs..cs + r.insert_length]
                    .copy_from_slice(&text.as_bytes()[r.where_pos..del_end]);
                self.undostate.undo_char_point = cs + r.insert_length;
                undo_rec.char_storage = Some(cs);
            }
        } else if self.undostate.undo_point == STB_TEXTEDIT_UNDOSTATECOUNT {
            self.undostate.discard_undo();
        }

        text.replace_range(r.where_pos..del_end, reinsert_str);

        if self.undostate.undo_point < STB_TEXTEDIT_UNDOSTATECOUNT
            && (r.insert_length == 0 || undo_rec.char_storage.is_some())
        {
            self.undostate.undo_rec[self.undostate.undo_point] = undo_rec;
            self.undostate.undo_point += 1;
        }

        self.cursor = r.where_pos + r.delete_length;
        self.clear_selection();
        self.cursor_at_end_of_line = false;
        self.has_preferred_x = false;
        self.undostate.break_coalescing();
        true
    }

    /// Dispatches a [`TextEditKey`] event (`stb_textedit_key`).
    /// Returns `true` if `text` was modified.
    pub fn handle_key(
        &mut self,
        text: &mut String,
        layout: &impl TextEditLayout,
        key: TextEditKey,
        shift: bool,
    ) -> bool {
        match key {
            TextEditKey::Left => {
                self.move_left(text, shift);
                false
            }
            TextEditKey::Right => {
                self.move_right(text, shift);
                false
            }
            TextEditKey::Up => {
                self.move_up(text, layout, shift);
                false
            }
            TextEditKey::Down => {
                self.move_down(text, layout, shift);
                false
            }
            TextEditKey::WordLeft => {
                self.move_word_left(text, shift);
                false
            }
            TextEditKey::WordRight => {
                self.move_word_right(text, shift);
                false
            }
            TextEditKey::LineStart => {
                self.move_line_start(text, layout, shift);
                false
            }
            TextEditKey::LineEnd => {
                self.move_line_end(text, layout, shift);
                false
            }
            TextEditKey::TextStart => {
                self.move_text_start(shift);
                false
            }
            TextEditKey::TextEnd => {
                self.move_text_end(text, shift);
                false
            }
            TextEditKey::PageUp => {
                self.move_page_up(text, layout, shift);
                false
            }
            TextEditKey::PageDown => {
                self.move_page_down(text, layout, shift);
                false
            }
            TextEditKey::Backspace => self.backspace(text),
            TextEditKey::Delete => self.delete_forward(text),
            TextEditKey::WordDeleteLeft => self.delete_word_left(text),
            TextEditKey::WordDeleteRight => self.delete_word_right(text),
            TextEditKey::Undo => self.undo(text),
            TextEditKey::Redo => self.redo(text),
            TextEditKey::SelectAll => {
                self.select_all(text);
                false
            }
            TextEditKey::InsertToggle => {
                self.insert_mode = !self.insert_mode;
                self.undostate.break_coalescing();
                false
            }
            TextEditKey::Char(ch) => self.insert_char(text, ch),
        }
    }
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn mono() -> MonospaceLayout {
        MonospaceLayout::new(8.0, 16.0)
    }

    #[test]
    fn utf8_boundaries_ascii_polish_cjk_emoji() {
        let s = "aą中🚀b";
        assert_eq!(s.len(), 1 + 2 + 3 + 4 + 1);
        assert_eq!(clamp_char_boundary(s, 0), 0);
        assert_eq!(clamp_char_boundary(s, 2), 1); // inside 'ą'
        assert_eq!(clamp_char_boundary(s, 4), 3); // inside '中'
        assert_eq!(clamp_char_boundary(s, 8), 6); // inside '🚀'
        assert_eq!(clamp_char_boundary(s, 99), s.len());

        assert_eq!(next_char_boundary(s, 0), 1);
        assert_eq!(next_char_boundary(s, 1), 3);
        assert_eq!(next_char_boundary(s, 3), 6);
        assert_eq!(next_char_boundary(s, 6), 10);
        assert_eq!(next_char_boundary(s, 10), 11);
        assert_eq!(next_char_boundary(s, 11), 11);

        assert_eq!(prev_char_boundary(s, 11), 10);
        assert_eq!(prev_char_boundary(s, 10), 6);
        assert_eq!(prev_char_boundary(s, 6), 3);
        assert_eq!(prev_char_boundary(s, 3), 1);
        assert_eq!(prev_char_boundary(s, 1), 0);
        assert_eq!(prev_char_boundary(s, 0), 0);
    }

    #[test]
    fn layout_row_multiline_and_crlf() {
        let l = mono();
        let text = "abc\r\nde\n";
        let r0 = l.layout_row(text, 0);
        assert_eq!(r0.num_chars, 5); // "abc\r\n"
        assert_eq!(r0.x1, 24.0);

        let r1 = l.layout_row(text, 5);
        assert_eq!(r1.num_chars, 3); // "de\n"
        assert_eq!(r1.x1, 16.0);

        let r2 = l.layout_row(text, 8);
        assert_eq!(r2.num_chars, 0);
    }

    #[test]
    fn layout_row_soft_wrap_and_narrow_guard() {
        let l = MonospaceLayout::new(10.0, 20.0).with_wrap_width(50.0);
        let text = "foo barbaz";
        let r0 = l.layout_row(text, 0);
        assert_eq!(&text[..r0.num_chars], "foo ");
        let r1 = l.layout_row(text, r0.num_chars);
        assert_eq!(&text[r0.num_chars..r0.num_chars + r1.num_chars], "barba");
        let r2 = l.layout_row(text, r0.num_chars + r1.num_chars);
        assert_eq!(&text[r0.num_chars + r1.num_chars..], "z");
        assert_eq!(r2.num_chars, 1);

        // Extremely narrow width must still make progress with 1 char per row.
        let tiny = MonospaceLayout::new(10.0, 12.0).with_wrap_width(1.0);
        let u = "łą";
        let u0 = tiny.layout_row(u, 0);
        assert_eq!(u0.num_chars, 2); // 'ł'
        let u1 = tiny.layout_row(u, u0.num_chars);
        assert_eq!(u1.num_chars, 2); // 'ą'
    }

    #[test]
    fn find_char_pos_and_locate_coord_round_trip() {
        let l = mono();
        let text = "ab\ncdef\n";

        let f_empty = find_char_pos("", &l, 0, false);
        assert_eq!((f_empty.x, f_empty.y, f_empty.first_char), (0.0, 0.0, 0));

        let f0 = find_char_pos(text, &l, 2, false); // right before '\n' on line 0
        assert_eq!((f0.x, f0.y, f0.first_char), (16.0, 0.0, 0));

        let f1 = find_char_pos(text, &l, 5, false); // 'e' on line 1
        assert_eq!((f1.x, f1.y, f1.first_char, f1.prev_first), (16.0, 16.0, 3, 0));

        let f_end = find_char_pos(text, &l, text.len(), false); // trailing empty line
        assert_eq!((f_end.x, f_end.y, f_end.first_char), (0.0, 32.0, 8));

        // Clicking past line 0 stops before '\n'.
        assert_eq!(locate_coord(text, &l, 200.0, 4.0, false), 2);
        // Clicking half-way into 'b' snaps to index 1 vs 2.
        assert_eq!(locate_coord(text, &l, 11.0, 4.0, false), 1);
        assert_eq!(locate_coord(text, &l, 13.0, 4.0, false), 2);
        // Clicking above row 0 goes to 0; below all rows goes to text.len().
        assert_eq!(locate_coord(text, &l, 10.0, -5.0, false), 0);
        assert_eq!(locate_coord(text, &l, 10.0, 200.0, false), text.len());
    }

    #[test]
    fn mouse_click_shift_drag_double_triple_click() {
        let l = mono();
        let text = "hello, world!\nsecond line";
        let mut st = TextEditState::new(false);

        st.click(text, &l, 16.0, 4.0);
        assert_eq!(st.cursor, 2);
        assert!(!st.has_selection());

        st.drag(text, &l, 40.0, 4.0);
        assert_eq!(st.selected_text(text), "llo");

        st.click_with_shift(text, &l, 0.0, 4.0);
        assert_eq!(st.selected_text(text), "he");

        // Double click word "world".
        st.double_click(text, &l, 8.0 * 8.0 + 1.0, 4.0);
        assert_eq!(st.selected_text(text), "world");

        // Double click punctuation ",".
        st.double_click(text, &l, 8.0 * 5.0 + 1.0, 4.0);
        assert_eq!(st.selected_text(text), ",");

        // Triple click second line.
        st.triple_click(text, &l, 10.0, 20.0);
        assert_eq!(st.selected_text(text), "second line");

        // Triple click in single-line mode selects everything.
        let mut single = TextEditState::new(true);
        single.triple_click("abc def", &l, 10.0, 0.0);
        assert_eq!(single.selected_text("abc def"), "abc def");
    }

    #[test]
    fn navigation_words_lines_doc_and_preferred_x() {
        let l = mono();
        let text = "one two, three!\nhi\nlongline";
        let mut st = TextEditState::new(false);

        // Word right (Win) vs end-of-word (Mac).
        assert_eq!(move_to_word_next(text, 0), 4);
        assert_eq!(move_to_word_next_end(text, 0), 3);
        assert_eq!(move_to_word_previous(text, 8), 7); // ','
        assert_eq!(move_to_word_previous(text, 7), 4); // "two"

        // Vertical navigation retains preferred_x across short line "hi".
        st.click(text, &l, 8.0 * 6.0, 4.0);
        assert_eq!(st.cursor, 6);
        st.move_down(text, &l, false);
        assert_eq!(st.cursor, 18); // end of "hi"
        st.move_down(text, &l, false);
        assert_eq!(st.cursor, 25); // col 6 on "longline"

        // Left collapses selection to min; right collapses to max.
        st.select_start = 10;
        st.select_end = 4;
        st.cursor = 4;
        st.move_left(text, false);
        assert_eq!(st.cursor, 4);
        assert!(!st.has_selection());

        st.select_start = 4;
        st.select_end = 10;
        st.cursor = 4;
        st.move_right(text, false);
        assert_eq!(st.cursor, 10);

        // Line Home/End & Doc Start/End.
        st.move_line_start(text, &l, false);
        assert_eq!(st.cursor, 0);
        st.move_line_end(text, &l, true);
        assert_eq!(st.selected_text(text), "one two, three!");
        st.move_text_end(text, false);
        assert_eq!(st.cursor, text.len());
        st.move_text_start(false);
        assert_eq!(st.cursor, 0);

        // Single-line mode ignores Up/Down.
        let mut s = TextEditState::new(true);
        assert!(!s.move_up("hello", &l, false));
        assert!(!s.move_down("hello", &l, false));
    }

    #[test]
    fn editing_insert_overwrite_paste_cut_and_word_delete() {
        let mut text = String::from("hello\nworld");
        let mut st = TextEditState::new(false);
        st.cursor = 5;

        // Overwrite mode does not swallow '\n'.
        st.insert_mode = true;
        st.insert_char(&mut text, '!');
        assert_eq!(text, "hello!\nworld");

        // Overwrite replaces 'w' with 'W'.
        st.cursor = 7;
        st.insert_char(&mut text, 'W');
        assert_eq!(text, "hello!\nWorld");

        // Single-line paste strips newlines.
        let mut sl = String::new();
        let mut sst = TextEditState::new(true);
        sst.paste(&mut sl, "a\r\nb\nc");
        assert_eq!(sl, "abc");

        // Copy & cut.
        sst.select_start = 1;
        sst.select_end = 3;
        assert_eq!(sst.copy(&sl).as_deref(), Some("bc"));
        assert_eq!(sst.cut(&mut sl).as_deref(), Some("bc"));
        assert_eq!(sl, "a");

        // Word delete left & right.
        let mut w = String::from("alpha beta gamma");
        let mut wst = TextEditState::new(false);
        wst.cursor = w.len();
        wst.delete_word_left(&mut w);
        assert_eq!(w, "alpha beta ");
        wst.cursor = 0;
        wst.delete_word_right(&mut w);
        assert_eq!(w, "beta ");
    }

    #[test]
    fn undo_redo_coalescing_for_insert_backspace_delete_and_replace() {
        let mut text = String::new();
        let mut st = TextEditState::new(false);

        // Consecutive inserts coalesce into 1 undo record.
        for ch in "hello".chars() {
            st.insert_char(&mut text, ch);
        }
        assert_eq!(text, "hello");
        assert_eq!(st.undostate.undo_count(), 1);

        // Breaking coalescing creates a second record.
        st.break_coalescing();
        for ch in "!".chars() {
            st.insert_char(&mut text, ch);
        }
        assert_eq!(st.undostate.undo_count(), 2);

        // Consecutive backspaces coalesce into 1 undo record.
        st.backspace(&mut text); // removes '!'
        st.backspace(&mut text); // removes 'o'
        assert_eq!(text, "hell");
        assert_eq!(st.undostate.undo_count(), 3);

        // Forward delete at same offset MUST NOT coalesce with Backspace.
        st.cursor = 0;
        st.delete_forward(&mut text); // 'h'
        st.delete_forward(&mut text); // 'e'
        assert_eq!(text, "ll");
        assert_eq!(st.undostate.undo_count(), 4);

        // Undo step by step.
        assert!(st.undo(&mut text));
        assert_eq!(text, "hell");
        assert!(st.undo(&mut text));
        assert_eq!(text, "hello!");
        assert!(st.undo(&mut text));
        assert_eq!(text, "hello");
        assert!(st.undo(&mut text));
        assert_eq!(text, "");
        assert!(!st.undo(&mut text));

        // Redo all the way back.
        assert!(st.redo(&mut text));
        assert_eq!(text, "hello");
        assert!(st.redo(&mut text));
        assert_eq!(text, "hello!");
        assert!(st.redo(&mut text));
        assert_eq!(text, "hell");
        assert!(st.redo(&mut text));
        assert_eq!(text, "ll");
        assert!(!st.redo(&mut text));

        // New edit flushes redo stack.
        assert!(st.undo(&mut text));
        assert_eq!(st.undostate.redo_count(), 1);
        st.insert_char(&mut text, 'X');
        assert_eq!(st.undostate.redo_count(), 0);
    }

    #[test]
    fn undo_redo_utf8_multibyte_and_paste_isolation() {
        let mut text = String::from("Zażółć gęślą jaźń");
        let original = text.clone();
        let mut st = TextEditState::new(false);

        st.select_start = 0;
        st.select_end = "Zażółć".len();
        st.paste(&mut text, "🚀中文");
        assert_eq!(text, "🚀中文 gęślą jaźń");
        assert_eq!(st.undostate.undo_count(), 1);

        assert!(st.undo(&mut text));
        assert_eq!(text, original);
        assert!(st.redo(&mut text));
        assert_eq!(text, "🚀中文 gęślą jaźń");

        // Backspace coalescing across multi-byte Polish & emoji scalars.
        st.cursor = "🚀中文".len();
        st.backspace(&mut text);
        st.backspace(&mut text);
        st.backspace(&mut text);
        assert_eq!(text, " gęślą jaźń");
        assert!(st.undo(&mut text));
        assert_eq!(text, "🚀中文 gęślą jaźń");
    }

    #[test]
    fn undo_ring_record_and_char_buffer_eviction() {
        let mut text = String::new();
        let mut st = TextEditState::new(false);

        // Exceed STB_TEXTEDIT_UNDOSTATECOUNT (99) records.
        for i in 0..(STB_TEXTEDIT_UNDOSTATECOUNT + 25) {
            st.break_coalescing();
            st.insert_char(&mut text, if i % 2 == 0 { 'a' } else { 'b' });
        }
        assert_eq!(st.undostate.undo_count(), STB_TEXTEDIT_UNDOSTATECOUNT);
        let expected_after_all_undo_len = 25;
        while st.undo(&mut text) {}
        assert_eq!(text.len(), expected_after_all_undo_len);

        // Exceed STB_TEXTEDIT_UNDOCHARCOUNT (999) deleted bytes.
        let mut big = "x".repeat(600);
        let mut bst = TextEditState::new(false);
        bst.select_start = 0;
        bst.select_end = 600;
        bst.delete_selection(&mut big);
        bst.paste(&mut big, &"y".repeat(600));
        bst.select_start = 0;
        bst.select_end = 600;
        bst.delete_selection(&mut big);
        // Only the latest 600-byte deletion fits in the 999-byte char storage.
        assert_eq!(bst.undostate.undo_char_point, 600);
        assert!(bst.undo(&mut big));
        assert_eq!(big.len(), 600);
        assert!(big.bytes().all(|b| b == b'y'));
    }

    #[test]
    fn handle_key_dispatch_end_to_end() {
        let l = mono();
        let mut text = String::new();
        let mut st = TextEditState::new(false);

        assert!(st.handle_key(&mut text, &l, TextEditKey::Char('a'), false));
        assert!(st.handle_key(&mut text, &l, TextEditKey::Char('b'), false));
        assert!(st.handle_key(&mut text, &l, TextEditKey::Char('c'), false));
        assert_eq!(text, "abc");

        st.handle_key(&mut text, &l, TextEditKey::Left, true);
        assert_eq!(st.selected_text(&text), "c");
        assert!(st.handle_key(&mut text, &l, TextEditKey::Backspace, false));
        assert_eq!(text, "ab");

        assert!(st.handle_key(&mut text, &l, TextEditKey::Undo, false));
        assert_eq!(text, "abc");
        assert!(st.handle_key(&mut text, &l, TextEditKey::Redo, false));
        assert_eq!(text, "ab");

        st.handle_key(&mut text, &l, TextEditKey::SelectAll, false);
        assert_eq!(st.selected_text(&text), "ab");
        st.handle_key(&mut text, &l, TextEditKey::InsertToggle, false);
        assert!(st.insert_mode);
    }

    #[test]
    fn redo_char_storage_discard_preserves_remaining_entries() {
        let mut u = UndoState::new();
        let mut text = "a".repeat(700);
        let mut st = TextEditState::new(false);

        // Two isolated edits whose redo storage together exceeds 999 bytes.
        st.select_start = 0;
        st.select_end = 550;
        st.delete_selection(&mut text); // 550 bytes deleted
        let after_first = text.clone();

        st.select_start = 0;
        st.select_end = 150;
        st.delete_selection(&mut text); // 150 bytes deleted

        // Ensure discard_redo directly exercises byte-shift & offset fixup.
        u.redo_point = STB_TEXTEDIT_UNDOSTATECOUNT - 2;
        u.undo_rec[STB_TEXTEDIT_UNDOSTATECOUNT - 1] = UndoRecord {
            where_pos: 0,
            insert_length: 0,
            delete_length: 3,
            char_storage: Some(STB_TEXTEDIT_UNDOCHARCOUNT - 3),
        };
        u.undo_rec[STB_TEXTEDIT_UNDOSTATECOUNT - 2] = UndoRecord {
            where_pos: 0,
            insert_length: 0,
            delete_length: 2,
            char_storage: Some(STB_TEXTEDIT_UNDOCHARCOUNT - 5),
        };
        u.redo_char_point = STB_TEXTEDIT_UNDOCHARCOUNT - 5;
        u.undo_char[STB_TEXTEDIT_UNDOCHARCOUNT - 5..STB_TEXTEDIT_UNDOCHARCOUNT - 3]
            .copy_from_slice(b"de");
        u.undo_char[STB_TEXTEDIT_UNDOCHARCOUNT - 3..STB_TEXTEDIT_UNDOCHARCOUNT]
            .copy_from_slice(b"abc");

        u.discard_redo();
        assert_eq!(u.redo_count(), 1);
        assert_eq!(u.redo_char_point, STB_TEXTEDIT_UNDOCHARCOUNT - 2);
        let rem = u.undo_rec[STB_TEXTEDIT_UNDOSTATECOUNT - 1];
        assert_eq!(rem.char_storage, Some(STB_TEXTEDIT_UNDOCHARCOUNT - 2));
        assert_eq!(
            &u.undo_char[STB_TEXTEDIT_UNDOCHARCOUNT - 2..STB_TEXTEDIT_UNDOCHARCOUNT],
            b"de"
        );

        // Undo the two deletes above and confirm text restoration.
        assert!(st.undo(&mut text));
        assert_eq!(text, after_first);
        assert!(st.undo(&mut text));
        assert_eq!(text.len(), 700);
    }
}
