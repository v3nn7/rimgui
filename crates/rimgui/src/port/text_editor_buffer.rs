// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! `ImGuiColorTextEdit`-style multi-line code editor buffer.
//!
//! This module provides a standalone, UTF-8 safe, zero-dependency code buffer
//! suitable for syntax-highlighted code editors and text-processing tools:
//!
//! - [`LineEnding`]: LF (`\n`) vs. CRLF (`\r\n`) detection and serialization.
//! - [`TextCoord`] and [`TextRange`]: 0-based `(line, byte_col)` coordinates
//!   with lexicographic ordering and normalization helpers.
//! - [`CursorState`] and multi-cursor editing: back-to-front atomic multi-caret
//!   insert, delete, backspace, newline, indent/dedent, comment toggling, and
//!   automatic overlap merging with exact coordinate shifting.
//! - [`CodeBuffer`]: line-vector storage guaranteeing at least one line and
//!   valid UTF-8 boundaries, with tab expansion, smart auto-indent, bracket
//!   matching (`()[]{}`), word navigation, and line manipulation.
//! - [`UndoStack`] and [`UndoSnapshot`]: snapshot-based undo/redo history with
//!   bounded depth, approximate byte budgeting, and nested edit grouping.
//! - [`CodeSearchState`]: cached find, find-all, find-next/prev, wrap-around,
//!   case sensitivity, whole-word matching (Unicode-safe case folding without
//!   byte-offset assumptions), and single/all replace operations.
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, zero
//! `Rc<RefCell>`.

use core::cmp::Ordering;
use core::fmt;

/// Default tab stop width in visual columns.
pub const DEFAULT_TAB_SIZE: usize = 4;

/// Default maximum number of undo snapshots retained by [`UndoStack`].
pub const DEFAULT_MAX_UNDO_SNAPSHOTS: usize = 256;

/// Default soft memory budget (in bytes) for retained undo/redo snapshots.
pub const DEFAULT_MAX_UNDO_BYTES: usize = 16 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Line endings, coordinates, ranges, and indentation configuration
// ---------------------------------------------------------------------------

/// Line ending style used when serializing a [`CodeBuffer`] to a flat string.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineEnding {
    /// Unix line feed (`\n`).
    #[default]
    Lf,
    /// Windows carriage return + line feed (`\r\n`).
    CrLf,
}

impl LineEnding {
    /// Returns the string representation of this line ending.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lf => "\n",
            Self::CrLf => "\r\n",
        }
    }

    /// Returns the UTF-8 byte length of this line ending (`1` or `2`).
    #[inline]
    pub const fn len(self) -> usize {
        match self {
            Self::Lf => 1,
            Self::CrLf => 2,
        }
    }

    /// Always returns `false` because line endings are never empty.
    #[inline]
    pub const fn is_empty(self) -> bool {
        false
    }

    /// Detects the line ending style from the first line break in `text`.
    ///
    /// Returns [`LineEnding::Lf`] when `text` contains no line breaks or when
    /// `\n` appears before `\r\n`.
    pub fn detect(text: &str) -> Self {
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'\r' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                        return Self::CrLf;
                    }
                    return Self::Lf;
                }
                b'\n' => return Self::Lf,
                _ => i += 1,
            }
        }
        Self::Lf
    }
}

impl fmt::Display for LineEnding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lf => f.write_str("LF"),
            Self::CrLf => f.write_str("CRLF"),
        }
    }
}

/// Zero-based position inside a [`CodeBuffer`].
///
/// `line` indexes into the buffer's line vector. `col` is a UTF-8 byte offset
/// within that line; buffer operations always clamp `col` down to a valid
/// UTF-8 character boundary within the line's length.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextCoord {
    /// Zero-based line index.
    pub line: usize,
    /// Zero-based UTF-8 byte column offset within `line`.
    pub col: usize,
}

impl TextCoord {
    /// Origin coordinate `(0, 0)`.
    pub const ZERO: Self = Self { line: 0, col: 0 };

    /// Creates a new coordinate from a line index and UTF-8 byte column.
    #[inline]
    pub const fn new(line: usize, col: usize) -> Self {
        Self { line, col }
    }

    /// Returns `true` if this coordinate is at `(0, 0)`.
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.line == 0 && self.col == 0
    }

    /// Returns a copy with `col` shifted by `delta`, saturating at `0` / `usize::MAX`.
    #[inline]
    pub const fn with_col_offset(self, delta: isize) -> Self {
        let col = if delta >= 0 {
            self.col.saturating_add(delta as usize)
        } else {
            self.col.saturating_sub(delta.unsigned_abs())
        };
        Self {
            line: self.line,
            col,
        }
    }

    /// Formats this coordinate using 1-based line and column numbers (for UI display).
    pub fn format_one_based(self) -> String {
        format!("{}:{}", self.line.saturating_add(1), self.col.saturating_add(1))
    }
}

impl Ord for TextCoord {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.line.cmp(&other.line).then_with(|| self.col.cmp(&other.col))
    }
}

impl PartialOrd for TextCoord {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for TextCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Half-open span `[start, end)` between two [`TextCoord`]s.
///
/// Ranges constructed directly may be reversed (`start > end`); call
/// [`TextRange::normalized`] to obtain canonical ascending order.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextRange {
    /// Start coordinate (inclusive when normalized).
    pub start: TextCoord,
    /// End coordinate (exclusive when normalized).
    pub end: TextCoord,
}

impl TextRange {
    /// Creates a new range from `start` to `end` without reordering.
    #[inline]
    pub const fn new(start: TextCoord, end: TextCoord) -> Self {
        Self { start, end }
    }

    /// Creates a normalized range from `a` and `b`.
    #[inline]
    pub fn from_unordered(a: TextCoord, b: TextCoord) -> Self {
        if a <= b {
            Self { start: a, end: b }
        } else {
            Self { start: b, end: a }
        }
    }

    /// Creates an empty range collapsed at `pos`.
    #[inline]
    pub const fn empty_at(pos: TextCoord) -> Self {
        Self {
            start: pos,
            end: pos,
        }
    }

    /// Returns a copy with `start <= end`.
    #[inline]
    pub fn normalized(self) -> Self {
        Self::from_unordered(self.start, self.end)
    }

    /// Reorders `start` and `end` in place so that `start <= end`.
    #[inline]
    pub fn normalize(&mut self) {
        if self.start > self.end {
            core::mem::swap(&mut self.start, &mut self.end);
        }
    }

    /// Returns `true` if `start == end`.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// Returns `true` if both endpoints lie on the same line.
    #[inline]
    pub fn is_single_line(self) -> bool {
        self.start.line == self.end.line
    }

    /// Returns `true` if `pos` lies in the half-open normalized span `[start, end)`.
    #[inline]
    pub fn contains(self, pos: TextCoord) -> bool {
        let r = self.normalized();
        pos >= r.start && pos < r.end
    }

    /// Returns `true` if `pos` lies in the closed normalized span `[start, end]`.
    #[inline]
    pub fn contains_inclusive(self, pos: TextCoord) -> bool {
        let r = self.normalized();
        pos >= r.start && pos <= r.end
    }

    /// Returns `true` if two normalized ranges overlap (strictly sharing content).
    ///
    /// Empty ranges overlap only if contained within the other range.
    pub fn overlaps(self, other: Self) -> bool {
        let a = self.normalized();
        let b = other.normalized();
        if a.is_empty() && b.is_empty() {
            return a.start == b.start;
        }
        if a.is_empty() {
            return b.contains(a.start);
        }
        if b.is_empty() {
            return a.contains(b.start);
        }
        a.start < b.end && b.start < a.end
    }

    /// Returns `true` if two ranges overlap or share a boundary coordinate.
    #[inline]
    pub fn touches_or_overlaps(self, other: Self) -> bool {
        let a = self.normalized();
        let b = other.normalized();
        a.start <= b.end && b.start <= a.end
    }

    /// Returns the smallest normalized range covering both `self` and `other`.
    pub fn union(self, other: Self) -> Self {
        let a = self.normalized();
        let b = other.normalized();
        Self {
            start: a.start.min(b.start),
            end: a.end.max(b.end),
        }
    }

    /// Returns the overlapping span of `self` and `other`, or `None` if disjoint.
    pub fn intersect(self, other: Self) -> Option<Self> {
        let a = self.normalized();
        let b = other.normalized();
        let start = a.start.max(b.start);
        let end = a.end.min(b.end);
        if start <= end {
            Some(Self { start, end })
        } else {
            None
        }
    }
}

impl fmt::Display for TextRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}..{}", self.start, self.end)
    }
}

/// Indentation and tab-expansion preferences for [`CodeBuffer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndentConfig {
    /// Width of a tab stop in visual columns (clamped to `>= 1` on use).
    pub tab_size: usize,
    /// When `true`, pressing Tab inserts spaces instead of `'\t'`.
    pub use_spaces: bool,
    /// When `true`, newline preserves leading indentation and indents after openers.
    pub auto_indent: bool,
    /// When `true`, typing a closing delimiter dedents an indentation-only line
    /// and Enter between matched braces inserts an inner indented line.
    pub smart_brace_indent: bool,
}

impl Default for IndentConfig {
    fn default() -> Self {
        Self {
            tab_size: DEFAULT_TAB_SIZE,
            use_spaces: true,
            auto_indent: true,
            smart_brace_indent: true,
        }
    }
}

impl IndentConfig {
    /// Returns `tab_size.max(1)` so division/modulo by tab width never panics.
    #[inline]
    pub const fn effective_tab_size(self) -> usize {
        if self.tab_size == 0 {
            1
        } else {
            self.tab_size
        }
    }

    /// Returns a single indentation unit (`"    "` for 4 spaces, or `"\t"`).
    pub fn indent_unit(self) -> String {
        if self.use_spaces {
            " ".repeat(self.effective_tab_size())
        } else {
            "\t".to_string()
        }
    }
}

/// A matched pair of delimiter brackets inside a [`CodeBuffer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BracketMatch {
    /// Coordinate of the opening delimiter (`(`, `[`, or `{`).
    pub open: TextCoord,
    /// Coordinate of the closing delimiter (`)`, `]`, or `}`).
    pub close: TextCoord,
    /// Opening character.
    pub open_char: char,
    /// Closing character.
    pub close_char: char,
}

/// Detailed result when probing a coordinate for bracket matching.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BracketOutcome {
    /// A matching pair was located.
    Matched(BracketMatch),
    /// A bracket delimiter was found at `pos`, but has no matching partner.
    Unmatched {
        /// Coordinate of the unmatched bracket.
        pos: TextCoord,
        /// The unmatched bracket character.
        ch: char,
    },
    /// Neither the character at the probe position nor the preceding character is a bracket.
    NotABracket,
}

// ---------------------------------------------------------------------------
// Cursors and Undo/Redo snapshots
// ---------------------------------------------------------------------------

/// A single editor cursor with an optional selection span.
///
/// The active caret is at `head`; the fixed end of the selection is at `anchor`.
/// When `anchor == head`, the cursor is collapsed (no selection).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CursorState {
    /// Fixed anchor end of the selection.
    pub anchor: TextCoord,
    /// Moving caret end of the selection.
    pub head: TextCoord,
}

impl CursorState {
    /// Creates a collapsed cursor at `pos`.
    #[inline]
    pub const fn caret(pos: TextCoord) -> Self {
        Self {
            anchor: pos,
            head: pos,
        }
    }

    /// Creates a cursor with explicit `anchor` and `head`.
    #[inline]
    pub const fn new(anchor: TextCoord, head: TextCoord) -> Self {
        Self { anchor, head }
    }

    /// Creates a cursor selecting `range`, with `head` placed at `range.end`.
    #[inline]
    pub fn from_range(range: TextRange) -> Self {
        let r = range.normalized();
        Self {
            anchor: r.start,
            head: r.end,
        }
    }

    /// Returns the normalized selection span `[min, max)`.
    #[inline]
    pub fn selection_range(self) -> TextRange {
        TextRange::from_unordered(self.anchor, self.head)
    }

    /// Returns `true` if `anchor == head`.
    #[inline]
    pub fn is_collapsed(self) -> bool {
        self.anchor == self.head
    }

    /// Moves `head` to `pos`; if `keep_anchor` is `false`, collapses `anchor` to `pos`.
    #[inline]
    pub fn move_to(&mut self, pos: TextCoord, keep_anchor: bool) {
        self.head = pos;
        if !keep_anchor {
            self.anchor = pos;
        }
    }

    /// Collapses the cursor to the start of its selection.
    #[inline]
    pub fn collapse_to_start(&mut self) {
        let s = self.selection_range().start;
        self.anchor = s;
        self.head = s;
    }

    /// Collapses the cursor to the end of its selection.
    #[inline]
    pub fn collapse_to_end(&mut self) {
        let e = self.selection_range().end;
        self.anchor = e;
        self.head = e;
    }

    /// Collapses the cursor to its current caret (`head`).
    #[inline]
    pub fn collapse_to_head(&mut self) {
        self.anchor = self.head;
    }
}

/// Immutable snapshot of a [`CodeBuffer`]'s text, cursors, and line ending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UndoSnapshot {
    /// Complete copy of the line vector at snapshot time.
    pub lines: Vec<String>,
    /// All cursor states at snapshot time.
    pub cursors: Vec<CursorState>,
    /// Active line ending style at snapshot time.
    pub line_ending: LineEnding,
    /// Document version counter when the snapshot was captured.
    pub version: u64,
    /// Optional human-readable description of the edit that created this snapshot.
    pub label: &'static str,
}

impl UndoSnapshot {
    /// Returns an approximate heap byte footprint of this snapshot.
    pub fn approx_bytes(&self) -> usize {
        let line_bytes: usize = self
            .lines
            .iter()
            .map(|l| l.len().saturating_add(core::mem::size_of::<String>()))
            .sum();
        let cursor_bytes = self
            .cursors
            .len()
            .saturating_mul(core::mem::size_of::<CursorState>());
        line_bytes
            .saturating_add(cursor_bytes)
            .saturating_add(core::mem::size_of::<Self>())
    }
}

/// Snapshot-based undo/redo history stack with count and byte-budget eviction.
#[derive(Clone, Debug)]
pub struct UndoStack {
    undo: Vec<UndoSnapshot>,
    redo: Vec<UndoSnapshot>,
    max_snapshots: usize,
    max_bytes: usize,
    total_bytes: usize,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_UNDO_SNAPSHOTS, DEFAULT_MAX_UNDO_BYTES)
    }
}

impl UndoStack {
    /// Creates an empty stack bounded by `max_snapshots` and `max_bytes`.
    pub fn new(max_snapshots: usize, max_bytes: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            max_snapshots: max_snapshots.max(1),
            max_bytes,
            total_bytes: 0,
        }
    }

    /// Maximum number of undo entries kept before evicting the oldest snapshot.
    #[inline]
    pub fn max_snapshots(&self) -> usize {
        self.max_snapshots
    }

    /// Updates the maximum snapshot count and evicts oldest undo entries if needed.
    pub fn set_max_snapshots(&mut self, max_snapshots: usize) {
        self.max_snapshots = max_snapshots.max(1);
        self.enforce_limits();
    }

    /// Soft byte budget across undo and redo snapshots.
    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Updates the soft byte budget and evicts oldest undo entries if needed.
    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        self.enforce_limits();
    }

    /// Approximate total heap bytes retained by both stacks.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of available undo steps.
    #[inline]
    pub fn undo_count(&self) -> usize {
        self.undo.len()
    }

    /// Number of available redo steps.
    #[inline]
    pub fn redo_count(&self) -> usize {
        self.redo.len()
    }

    /// Returns `true` if at least one undo snapshot is available.
    #[inline]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Returns `true` if at least one redo snapshot is available.
    #[inline]
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Returns the top undo snapshot without removing it.
    #[inline]
    pub fn peek_undo(&self) -> Option<&UndoSnapshot> {
        self.undo.last()
    }

    /// Returns the top redo snapshot without removing it.
    #[inline]
    pub fn peek_redo(&self) -> Option<&UndoSnapshot> {
        self.redo.last()
    }

    /// Pushes a new undo snapshot and clears the redo branch.
    pub fn push(&mut self, snapshot: UndoSnapshot) {
        for r in self.redo.drain(..) {
            self.total_bytes = self.total_bytes.saturating_sub(r.approx_bytes());
        }
        let bytes = snapshot.approx_bytes();
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.undo.push(snapshot);
        self.enforce_limits();
    }

    /// Moves one step backward: saves `current` onto redo and returns the undo target.
    pub fn step_undo(&mut self, current: UndoSnapshot) -> Option<UndoSnapshot> {
        let target = self.undo.pop()?;
        self.total_bytes = self.total_bytes.saturating_sub(target.approx_bytes());
        self.total_bytes = self.total_bytes.saturating_add(current.approx_bytes());
        self.redo.push(current);
        Some(target)
    }

    /// Moves one step forward: saves `current` onto undo and returns the redo target.
    pub fn step_redo(&mut self, current: UndoSnapshot) -> Option<UndoSnapshot> {
        let target = self.redo.pop()?;
        self.total_bytes = self.total_bytes.saturating_sub(target.approx_bytes());
        self.total_bytes = self.total_bytes.saturating_add(current.approx_bytes());
        self.undo.push(current);
        Some(target)
    }

    /// Drops all undo and redo snapshots.
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.total_bytes = 0;
    }

    fn enforce_limits(&mut self) {
        while self.undo.len() > self.max_snapshots {
            let removed = self.undo.remove(0);
            self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes());
        }
        // Always retain at least one undo entry if the budget is non-zero,
        // so very large files can still undo the most recent edit.
        while self.undo.len() > 1 && self.max_bytes > 0 && self.total_bytes > self.max_bytes {
            let removed = self.undo.remove(0);
            self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes());
        }
    }
}

// ---------------------------------------------------------------------------
// UTF-8, tab, word, bracket, and search helper functions
// ---------------------------------------------------------------------------

/// Clamps `byte_idx` to `<= s.len()` and steps backward to a UTF-8 char boundary.
#[inline]
pub fn clamp_char_boundary(s: &str, byte_idx: usize) -> usize {
    let mut i = byte_idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Returns the byte offset of the previous UTF-8 character before `byte_idx`.
#[inline]
pub fn prev_char_boundary(s: &str, byte_idx: usize) -> usize {
    let p = clamp_char_boundary(s, byte_idx);
    if p == 0 {
        return 0;
    }
    let mut i = p - 1;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Returns the byte offset of the next UTF-8 character after `byte_idx`.
#[inline]
pub fn next_char_boundary(s: &str, byte_idx: usize) -> usize {
    let p = clamp_char_boundary(s, byte_idx);
    if p >= s.len() {
        return s.len();
    }
    let mut i = p + 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Converts a UTF-8 byte offset within `s` into a 0-based Unicode scalar count.
pub fn byte_to_char_col(s: &str, byte_col: usize) -> usize {
    let clamped = clamp_char_boundary(s, byte_col);
    s[..clamped].chars().count()
}

/// Converts a 0-based Unicode scalar index within `s` into a UTF-8 byte offset.
pub fn char_to_byte_col(s: &str, char_col: usize) -> usize {
    s.char_indices()
        .nth(char_col)
        .map_or(s.len(), |(idx, _)| idx)
}

/// Converts a UTF-8 byte offset into a visual column accounting for tab stops.
pub fn byte_to_visual_col(s: &str, byte_col: usize, tab_size: usize) -> usize {
    let ts = tab_size.max(1);
    let clamped = clamp_char_boundary(s, byte_col);
    let mut visual = 0usize;
    for ch in s[..clamped].chars() {
        if ch == '\t' {
            visual += ts - (visual % ts);
        } else {
            visual += 1;
        }
    }
    visual
}

/// Converts a visual column (with tab expansion) back to a UTF-8 byte offset.
///
/// If `visual_col` falls strictly inside an expanded tab, returns the byte
/// offset of that tab character.
pub fn visual_to_byte_col(s: &str, visual_col: usize, tab_size: usize) -> usize {
    let ts = tab_size.max(1);
    let mut visual = 0usize;
    for (byte_idx, ch) in s.char_indices() {
        if visual >= visual_col {
            return byte_idx;
        }
        let advance = if ch == '\t' {
            ts - (visual % ts)
        } else {
            1
        };
        if visual + advance > visual_col {
            return byte_idx;
        }
        visual += advance;
    }
    s.len()
}

/// Expands all `'\t'` characters in `s` into spaces aligned to `tab_size`.
pub fn expand_tabs(s: &str, tab_size: usize) -> String {
    expand_tabs_from_col(s, 0, tab_size)
}

/// Expands all `'\t'` characters in `s` starting at visual column `start_visual_col`.
pub fn expand_tabs_from_col(s: &str, start_visual_col: usize, tab_size: usize) -> String {
    let ts = tab_size.max(1);
    if !s.contains('\t') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut col = start_visual_col;
    for ch in s.chars() {
        match ch {
            '\t' => {
                let spaces = ts - (col % ts);
                for _ in 0..spaces {
                    out.push(' ');
                }
                col += spaces;
            }
            '\n' | '\r' => {
                out.push(ch);
                col = 0;
            }
            _ => {
                out.push(ch);
                col += 1;
            }
        }
    }
    out
}

/// Collapses leading groups of spaces into tab characters according to `tab_size`.
///
/// Only touches the leading whitespace prefix of `s`; trailing/internal spaces
/// are preserved verbatim.
pub fn collapse_leading_spaces_to_tabs(s: &str, tab_size: usize) -> String {
    let ts = tab_size.max(1);
    let prefix = leading_whitespace(s);
    if prefix.is_empty() {
        return s.to_string();
    }
    let mut col = 0usize;
    for ch in prefix.chars() {
        if ch == '\t' {
            col += ts - (col % ts);
        } else {
            col += 1;
        }
    }
    let tabs = col / ts;
    let rem_spaces = col % ts;
    let rest = &s[prefix.len()..];
    let mut out = String::with_capacity(tabs + rem_spaces + rest.len());
    for _ in 0..tabs {
        out.push('\t');
    }
    for _ in 0..rem_spaces {
        out.push(' ');
    }
    out.push_str(rest);
    out
}

/// Returns the leading `' '` / `'\t'` prefix slice of a single line.
#[inline]
pub fn leading_whitespace(line: &str) -> &str {
    let end = line
        .char_indices()
        .find(|&(_, ch)| ch != ' ' && ch != '\t')
        .map_or(line.len(), |(idx, _)| idx);
    &line[..end]
}

/// Returns `true` for identifier/word characters (Unicode alphanumeric or `'_'`).
#[inline]
pub fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Returns `true` if `ch` is an opening delimiter among `(`, `[`, `{`.
#[inline]
pub const fn is_bracket_open(ch: char) -> bool {
    matches!(ch, '(' | '[' | '{')
}

/// Returns `true` if `ch` is a closing delimiter among `)`, `]`, `}`.
#[inline]
pub const fn is_bracket_close(ch: char) -> bool {
    matches!(ch, ')' | ']' | '}')
}

/// Returns the matching counterpart for any delimiter in `()[]{}`, or `None`.
#[inline]
pub const fn matching_bracket(ch: char) -> Option<char> {
    match ch {
        '(' => Some(')'),
        ')' => Some('('),
        '[' => Some(']'),
        ']' => Some('['),
        '{' => Some('}'),
        '}' => Some('{'),
        _ => None,
    }
}

/// Splits `text` on `\r\n`, `\n`, or lone `\r`, always returning at least one line.
///
/// A trailing line ending produces a trailing empty line so that round-tripping
/// `split -> join` is lossless for uniform line endings.
pub fn split_lines_preserving_empty(text: &str) -> (Vec<String>, LineEnding) {
    let ending = LineEnding::detect(text);
    let mut lines = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            lines.push(text[start..i].to_string());
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
            start = i;
        } else if bytes[i] == b'\n' {
            lines.push(text[start..i].to_string());
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    lines.push(text[start..].to_string());
    (lines, ending)
}

/// Adjusts a coordinate after replacing `edit_range` (normalized) with text
/// whose end landed at `new_end`.
///
/// Coordinates strictly before `edit_range.start` are unchanged. Coordinates
/// inside the deleted span snap to `new_end`. Coordinates on or after
/// `edit_range.end` shift by the resulting line/column deltas.
pub fn adjust_coord_after_edit(
    coord: TextCoord,
    edit_range: TextRange,
    new_end: TextCoord,
) -> TextCoord {
    let r = edit_range.normalized();
    if coord < r.start {
        return coord;
    }
    if coord <= r.end {
        return new_end;
    }
    if coord.line == r.end.line {
        let col_after = coord.col.saturating_sub(r.end.col);
        TextCoord::new(new_end.line, new_end.col.saturating_add(col_after))
    } else {
        let line_after = coord.line.saturating_sub(r.end.line);
        TextCoord::new(new_end.line.saturating_add(line_after), coord.col)
    }
}

/// Computes the byte-length match end of `needle` at the start of `slice` using
/// Unicode-aware case folding, or `None` if `slice` does not start with a match.
fn match_prefix_case_insensitive(slice: &str, needle: &str) -> Option<usize> {
    let mut n_iter = needle.chars().flat_map(char::to_lowercase);
    let mut h_chars = slice.char_indices();

    let mut pending_n = n_iter.next();
    if pending_n.is_none() {
        return Some(0);
    }

    for (idx, hc) in h_chars.by_ref() {
        let char_end = idx + hc.len_utf8();
        for folded_h in hc.to_lowercase() {
            match pending_n {
                Some(folded_n) if folded_h == folded_n => {
                    pending_n = n_iter.next();
                }
                _ => return None,
            }
        }
        if pending_n.is_none() {
            return Some(char_end);
        }
    }
    None
}

/// Checks whether a byte span `[start, end)` inside `line` satisfies whole-word
/// boundaries relative to surrounding characters.
fn is_whole_word_boundary(line: &str, start: usize, end: usize) -> bool {
    let matched = &line[start..end];
    let first_ch = matched.chars().next();
    let last_ch = matched.chars().next_back();
    let prev_ch = line[..start].chars().next_back();
    let next_ch = line[end..].chars().next();

    let left_ok = match (prev_ch, first_ch) {
        (Some(p), Some(f)) => !(is_word_char(p) && is_word_char(f)),
        _ => true,
    };
    let right_ok = match (last_ch, next_ch) {
        (Some(l), Some(n)) => !(is_word_char(l) && is_word_char(n)),
        _ => true,
    };
    left_ok && right_ok
}

/// Finds all non-overlapping byte spans `(start, end)` matching `query` on a single line.
pub fn find_matches_in_line(
    line: &str,
    query: &str,
    case_sensitive: bool,
    whole_word: bool,
) -> Vec<(usize, usize)> {
    if query.is_empty() {
        return Vec::new();
    }
    let mut results = Vec::new();
    let mut pos = 0usize;

    if case_sensitive {
        while pos <= line.len() {
            let Some(rel) = line[pos..].find(query) else {
                break;
            };
            let start = pos + rel;
            let end = start + query.len();
            if !whole_word || is_whole_word_boundary(line, start, end) {
                results.push((start, end));
                pos = end.max(next_char_boundary(line, start));
            } else {
                pos = next_char_boundary(line, start);
            }
            if pos >= line.len() {
                break;
            }
        }
    } else {
        while pos < line.len() {
            if let Some(match_len) = match_prefix_case_insensitive(&line[pos..], query) {
                let end = pos + match_len;
                if match_len > 0 && (!whole_word || is_whole_word_boundary(line, pos, end)) {
                    results.push((pos, end));
                    pos = end.max(next_char_boundary(line, pos));
                    continue;
                }
            }
            pos = next_char_boundary(line, pos);
        }
    }
    results
}

/// Normalizes a slice of cursors: sorts by normalized start coordinate and merges
/// overlapping selections (or duplicate carets). Always preserves at least one
/// cursor if `cursors` was non-empty.
fn merge_and_sort_cursors(cursors: &mut Vec<CursorState>) {
    if cursors.len() <= 1 {
        return;
    }
    cursors.sort_by(|a, b| {
        let ra = a.selection_range();
        let rb = b.selection_range();
        ra.start.cmp(&rb.start).then_with(|| ra.end.cmp(&rb.end))
    });

    let mut merged: Vec<CursorState> = Vec::with_capacity(cursors.len());
    for cur in cursors.drain(..) {
        if let Some(last) = merged.last_mut() {
            let ra = last.selection_range();
            let rb = cur.selection_range();
            let should_merge = if ra.is_empty() && rb.is_empty() {
                ra.start == rb.start
            } else if ra.is_empty() {
                rb.contains(ra.start)
            } else if rb.is_empty() {
                ra.contains(rb.start)
            } else {
                ra.overlaps(rb)
            };
            if should_merge {
                let union = ra.union(rb);
                let head_at_start = cur.head <= cur.anchor && last.head <= last.anchor;
                *last = if head_at_start {
                    CursorState::new(union.end, union.start)
                } else {
                    CursorState::new(union.start, union.end)
                };
                continue;
            }
        }
        merged.push(cur);
    }
    *cursors = merged;
}

// ---------------------------------------------------------------------------
// CodeBuffer
// ---------------------------------------------------------------------------

/// Multi-line, UTF-8 safe code editor buffer inspired by `ImGuiColorTextEdit`.
///
/// Invariants maintained by all public methods:
/// - `lines` always contains at least one element (`lines.len() >= 1`).
/// - No element of `lines` contains `'\n'` or `'\r'`.
/// - `cursors` always contains at least one cursor clamped to valid UTF-8
///   boundaries within `lines`.
#[derive(Clone, Debug)]
pub struct CodeBuffer {
    lines: Vec<String>,
    line_ending: LineEnding,
    indent: IndentConfig,
    cursors: Vec<CursorState>,
    undo_stack: UndoStack,
    undo_group_depth: usize,
    undo_group_saved: bool,
    version: u64,
    saved_version: u64,
    read_only: bool,
}

impl Default for CodeBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeBuffer {
    /// Creates an empty buffer containing a single empty line and LF endings.
    pub fn new() -> Self {
        Self {
            lines: vec![String::new()],
            line_ending: LineEnding::Lf,
            indent: IndentConfig::default(),
            cursors: vec![CursorState::caret(TextCoord::ZERO)],
            undo_stack: UndoStack::default(),
            undo_group_depth: 0,
            undo_group_saved: false,
            version: 0,
            saved_version: 0,
            read_only: false,
        }
    }

    /// Creates a buffer initialized from `text`, auto-detecting line endings.
    pub fn from_text(text: &str) -> Self {
        let (lines, line_ending) = split_lines_preserving_empty(text);
        Self {
            lines,
            line_ending,
            indent: IndentConfig::default(),
            cursors: vec![CursorState::caret(TextCoord::ZERO)],
            undo_stack: UndoStack::default(),
            undo_group_depth: 0,
            undo_group_saved: false,
            version: 0,
            saved_version: 0,
            read_only: false,
        }
    }

    /// Builder method setting the preferred serialization [`LineEnding`].
    pub fn with_line_ending(mut self, ending: LineEnding) -> Self {
        self.line_ending = ending;
        self
    }

    /// Builder method setting [`IndentConfig`].
    pub fn with_indent(mut self, indent: IndentConfig) -> Self {
        self.indent = indent;
        self
    }

    /// Builder method setting the maximum undo snapshot count.
    pub fn with_undo_limit(mut self, max_snapshots: usize) -> Self {
        self.undo_stack.set_max_snapshots(max_snapshots);
        self
    }

    /// Replaces the entire buffer contents, resets cursors to `(0, 0)`, clears
    /// undo history, and marks the document as unmodified.
    pub fn set_text(&mut self, text: &str) {
        let (lines, ending) = split_lines_preserving_empty(text);
        self.lines = lines;
        self.line_ending = ending;
        self.cursors = vec![CursorState::caret(TextCoord::ZERO)];
        self.undo_stack.clear();
        self.undo_group_depth = 0;
        self.undo_group_saved = false;
        self.version = self.version.wrapping_add(1);
        self.saved_version = self.version;
    }

    /// Clears all text in the buffer as an undoable edit.
    pub fn clear(&mut self) {
        if self.read_only || self.is_empty() {
            return;
        }
        let full = TextRange::new(self.start_coord(), self.end_coord());
        self.record_undo_before_edit("clear");
        self.delete_range_raw(full);
        self.cursors = vec![CursorState::caret(TextCoord::ZERO)];
        self.bump_version();
    }

    /// Serializes the entire buffer using [`Self::line_ending`].
    pub fn to_text(&self) -> String {
        self.to_text_with_ending(self.line_ending)
    }

    /// Serializes the entire buffer using the specified [`LineEnding`].
    pub fn to_text_with_ending(&self, ending: LineEnding) -> String {
        let sep = ending.as_str();
        let total = self
            .lines
            .iter()
            .map(String::len)
            .sum::<usize>()
            .saturating_add(self.lines.len().saturating_sub(1).saturating_mul(sep.len()));
        let mut out = String::with_capacity(total);
        for (i, line) in self.lines.iter().enumerate() {
            if i > 0 {
                out.push_str(sep);
            }
            out.push_str(line);
        }
        out
    }

    /// Extracts text covered by `range` (normalized and clamped) using `self.line_ending`.
    pub fn get_text_range(&self, range: TextRange) -> String {
        let r = self.clamp_range(range);
        if r.is_empty() {
            return String::new();
        }
        if r.is_single_line() {
            return self.lines[r.start.line][r.start.col..r.end.col].to_string();
        }
        let sep = self.line_ending.as_str();
        let mut out = String::new();
        out.push_str(&self.lines[r.start.line][r.start.col..]);
        for line_idx in (r.start.line + 1)..r.end.line {
            out.push_str(sep);
            out.push_str(&self.lines[line_idx]);
        }
        out.push_str(sep);
        out.push_str(&self.lines[r.end.line][..r.end.col]);
        out
    }

    /// Returns the text selected by the primary cursor (empty if collapsed).
    pub fn get_selected_text(&self) -> String {
        self.get_text_range(self.selection())
    }

    /// Returns the selected text for each active cursor in buffer order.
    pub fn get_all_selected_texts(&self) -> Vec<String> {
        self.cursors
            .iter()
            .map(|c| self.get_text_range(c.selection_range()))
            .collect()
    }

    // -- Inspection & metadata -----------------------------------------------

    /// Number of lines in the buffer (always `>= 1`).
    #[inline]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Returns line `idx` without its trailing line ending, or `None` if out of bounds.
    #[inline]
    pub fn line(&self, idx: usize) -> Option<&str> {
        self.lines.get(idx).map(String::as_str)
    }

    /// Returns a slice of all lines in the buffer.
    #[inline]
    pub fn lines(&self) -> &[String] {
        &self.lines
    }

    /// UTF-8 byte length of line `idx`, or `0` if out of bounds.
    #[inline]
    pub fn line_len(&self, idx: usize) -> usize {
        self.lines.get(idx).map_or(0, String::len)
    }

    /// Unicode scalar count of line `idx`, or `0` if out of bounds.
    #[inline]
    pub fn line_char_len(&self, idx: usize) -> usize {
        self.lines.get(idx).map_or(0, |l| l.chars().count())
    }

    /// Total UTF-8 byte length when serialized with `self.line_ending`.
    pub fn total_bytes(&self) -> usize {
        let content: usize = self.lines.iter().map(String::len).sum();
        let breaks = self
            .lines
            .len()
            .saturating_sub(1)
            .saturating_mul(self.line_ending.len());
        content.saturating_add(breaks)
    }

    /// Total Unicode scalar count when serialized with `self.line_ending`.
    pub fn total_chars(&self) -> usize {
        let content: usize = self.lines.iter().map(|l| l.chars().count()).sum();
        let breaks = self
            .lines
            .len()
            .saturating_sub(1)
            .saturating_mul(self.line_ending.len());
        content.saturating_add(breaks)
    }

    /// Returns `true` if the buffer contains only a single empty line.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lines.len() == 1 && self.lines[0].is_empty()
    }

    /// Active line ending style.
    #[inline]
    pub fn line_ending(&self) -> LineEnding {
        self.line_ending
    }

    /// Changes the active line ending style (does not alter line contents).
    pub fn set_line_ending(&mut self, ending: LineEnding) {
        if self.line_ending != ending {
            self.line_ending = ending;
            self.bump_version();
        }
    }

    /// Returns the active [`IndentConfig`].
    #[inline]
    pub fn indent_config(&self) -> IndentConfig {
        self.indent
    }

    /// Updates the active [`IndentConfig`].
    #[inline]
    pub fn set_indent_config(&mut self, indent: IndentConfig) {
        self.indent = indent;
    }

    /// Monotonically increasing version counter incremented on every mutation.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Returns `true` if the buffer has changed since creation, `set_text`, or `mark_saved`.
    #[inline]
    pub fn is_modified(&self) -> bool {
        self.version != self.saved_version
    }

    /// Marks the current buffer version as saved.
    #[inline]
    pub fn mark_saved(&mut self) {
        self.saved_version = self.version;
    }

    /// Returns `true` when mutations are blocked by read-only mode.
    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Enables or disables read-only mode.
    #[inline]
    pub fn set_read_only(&mut self, read_only: bool) {
        self.read_only = read_only;
    }

    // -- Coordinates, offsets, and navigation --------------------------------

    /// Start coordinate of the document: `(0, 0)`.
    #[inline]
    pub const fn start_coord(&self) -> TextCoord {
        TextCoord::ZERO
    }

    /// End coordinate of the document (end of the last line).
    #[inline]
    pub fn end_coord(&self) -> TextCoord {
        let last = self.lines.len().saturating_sub(1);
        TextCoord::new(last, self.lines[last].len())
    }

    /// Clamps `pos` to valid line bounds and rounds `col` down to a UTF-8 char boundary.
    pub fn clamp_coord(&self, pos: TextCoord) -> TextCoord {
        let last_line = self.lines.len().saturating_sub(1);
        let line = pos.line.min(last_line);
        let col = clamp_char_boundary(&self.lines[line], pos.col);
        TextCoord::new(line, col)
    }

    /// Normalizes `range` and clamps both endpoints to valid UTF-8 coordinates.
    pub fn clamp_range(&self, range: TextRange) -> TextRange {
        let r = range.normalized();
        TextRange::new(self.clamp_coord(r.start), self.clamp_coord(r.end))
    }

    /// Converts a [`TextCoord`] into an absolute UTF-8 byte offset inside `self.to_text()`.
    pub fn coord_to_byte_offset(&self, pos: TextCoord) -> usize {
        let p = self.clamp_coord(pos);
        let sep_len = self.line_ending.len();
        let mut offset = 0usize;
        for line_idx in 0..p.line {
            offset = offset
                .saturating_add(self.lines[line_idx].len())
                .saturating_add(sep_len);
        }
        offset.saturating_add(p.col)
    }

    /// Converts an absolute UTF-8 byte offset inside `self.to_text()` back to a [`TextCoord`].
    ///
    /// Offsets falling inside a `\r\n` separator clamp to the end of the line
    /// preceding the separator.
    pub fn byte_offset_to_coord(&self, offset: usize) -> TextCoord {
        let sep_len = self.line_ending.len();
        let mut remaining = offset;
        for (idx, line) in self.lines.iter().enumerate() {
            let len = line.len();
            if remaining <= len {
                return TextCoord::new(idx, clamp_char_boundary(line, remaining));
            }
            if idx + 1 < self.lines.len() {
                if remaining < len + sep_len {
                    return TextCoord::new(idx, len);
                }
                remaining -= len + sep_len;
            } else {
                return TextCoord::new(idx, len);
            }
        }
        self.end_coord()
    }

    /// Converts `pos` into a visual column using `self.indent.tab_size`.
    pub fn coord_to_visual_col(&self, pos: TextCoord) -> usize {
        let p = self.clamp_coord(pos);
        byte_to_visual_col(&self.lines[p.line], p.col, self.indent.effective_tab_size())
    }

    /// Converts a visual column on `line` back to a clamped [`TextCoord`].
    pub fn visual_col_to_coord(&self, line: usize, visual_col: usize) -> TextCoord {
        let clamped_line = line.min(self.lines.len().saturating_sub(1));
        let col = visual_to_byte_col(
            &self.lines[clamped_line],
            visual_col,
            self.indent.effective_tab_size(),
        );
        TextCoord::new(clamped_line, col)
    }

    /// Returns the character starting at `pos`, or `'\n'` at end of non-final line.
    pub fn char_at(&self, pos: TextCoord) -> Option<char> {
        let p = self.clamp_coord(pos);
        let line = &self.lines[p.line];
        if p.col < line.len() {
            line[p.col..].chars().next()
        } else if p.line + 1 < self.lines.len() {
            Some('\n')
        } else {
            None
        }
    }

    /// Returns the character immediately before `pos`, or `'\n'` at start of line `> 0`.
    pub fn char_before(&self, pos: TextCoord) -> Option<char> {
        let p = self.clamp_coord(pos);
        let line = &self.lines[p.line];
        if p.col > 0 {
            line[..p.col].chars().next_back()
        } else if p.line > 0 {
            Some('\n')
        } else {
            None
        }
    }

    /// Returns the coordinate one Unicode scalar left of `pos` (wrapping to previous line).
    pub fn step_left(&self, pos: TextCoord) -> TextCoord {
        let p = self.clamp_coord(pos);
        if p.col > 0 {
            TextCoord::new(p.line, prev_char_boundary(&self.lines[p.line], p.col))
        } else if p.line > 0 {
            let prev_line = p.line - 1;
            TextCoord::new(prev_line, self.lines[prev_line].len())
        } else {
            TextCoord::ZERO
        }
    }

    /// Returns the coordinate one Unicode scalar right of `pos` (wrapping to next line).
    pub fn step_right(&self, pos: TextCoord) -> TextCoord {
        let p = self.clamp_coord(pos);
        let line = &self.lines[p.line];
        if p.col < line.len() {
            TextCoord::new(p.line, next_char_boundary(line, p.col))
        } else if p.line + 1 < self.lines.len() {
            TextCoord::new(p.line + 1, 0)
        } else {
            p
        }
    }

    /// Moves one word-start boundary to the left of `pos`.
    pub fn step_word_left(&self, pos: TextCoord) -> TextCoord {
        let mut p = self.clamp_coord(pos);
        if p.is_zero() {
            return p;
        }
        if p.col == 0 {
            return TextCoord::new(p.line - 1, self.lines[p.line - 1].len());
        }
        let line = &self.lines[p.line];
        // Skip whitespace immediately left of caret.
        while p.col > 0 {
            let prev = prev_char_boundary(line, p.col);
            let ch = line[prev..p.col].chars().next().unwrap_or(' ');
            if ch.is_whitespace() {
                p.col = prev;
            } else {
                break;
            }
        }
        if p.col == 0 {
            return p;
        }
        let prev = prev_char_boundary(line, p.col);
        let target_is_word = line[prev..p.col].chars().next().is_some_and(is_word_char);
        while p.col > 0 {
            let prev_col = prev_char_boundary(line, p.col);
            let ch = line[prev_col..p.col].chars().next().unwrap_or(' ');
            if ch.is_whitespace() || is_word_char(ch) != target_is_word {
                break;
            }
            p.col = prev_col;
        }
        p
    }

    /// Moves one word boundary to the right of `pos`.
    pub fn step_word_right(&self, pos: TextCoord) -> TextCoord {
        let mut p = self.clamp_coord(pos);
        let line = &self.lines[p.line];
        if p.col >= line.len() {
            return if p.line + 1 < self.lines.len() {
                TextCoord::new(p.line + 1, 0)
            } else {
                p
            };
        }
        let first_ch = line[p.col..].chars().next().unwrap_or(' ');
        if first_ch.is_whitespace() {
            while p.col < line.len() {
                let ch = line[p.col..].chars().next().unwrap_or(' ');
                if ch.is_whitespace() {
                    p.col = next_char_boundary(line, p.col);
                } else {
                    break;
                }
            }
            return p;
        }
        let target_is_word = is_word_char(first_ch);
        while p.col < line.len() {
            let ch = line[p.col..].chars().next().unwrap_or(' ');
            if ch.is_whitespace() || is_word_char(ch) != target_is_word {
                break;
            }
            p.col = next_char_boundary(line, p.col);
        }
        while p.col < line.len() {
            let ch = line[p.col..].chars().next().unwrap_or(' ');
            if ch.is_whitespace() {
                p.col = next_char_boundary(line, p.col);
            } else {
                break;
            }
        }
        p
    }

    /// Returns the word span enclosing or touching `pos`, or `None` on whitespace.
    pub fn word_range_at(&self, pos: TextCoord) -> Option<TextRange> {
        let p = self.clamp_coord(pos);
        let line = &self.lines[p.line];
        if line.is_empty() {
            return None;
        }
        let probe = if p.col < line.len()
            && line[p.col..].chars().next().is_some_and(is_word_char)
        {
            p.col
        } else if p.col > 0 {
            let prev = prev_char_boundary(line, p.col);
            if line[prev..p.col].chars().next().is_some_and(is_word_char) {
                prev
            } else {
                return None;
            }
        } else {
            return None;
        };

        let mut start = probe;
        while start > 0 {
            let prev = prev_char_boundary(line, start);
            if line[prev..start].chars().next().is_some_and(is_word_char) {
                start = prev;
            } else {
                break;
            }
        }
        let mut end = next_char_boundary(line, probe);
        while end < line.len() {
            if line[end..].chars().next().is_some_and(is_word_char) {
                end = next_char_boundary(line, end);
            } else {
                break;
            }
        }
        Some(TextRange::new(
            TextCoord::new(p.line, start),
            TextCoord::new(p.line, end),
        ))
    }

    /// Returns the full content span of line `line` (excluding its line ending).
    pub fn line_range(&self, line: usize) -> Option<TextRange> {
        let len = self.lines.get(line)?.len();
        Some(TextRange::new(TextCoord::new(line, 0), TextCoord::new(line, len)))
    }

    /// Returns the byte column of the first non-whitespace character on `line`
    /// (or the line's length if it is empty/whitespace-only).
    pub fn first_non_whitespace_col(&self, line: usize) -> usize {
        self.lines
            .get(line)
            .map_or(0, |l| leading_whitespace(l).len())
    }

    /// Computes where the end coordinate would land if `inserted` were inserted at `start`.
    pub fn advance_coord(&self, start: TextCoord, inserted: &str) -> TextCoord {
        let s = self.clamp_coord(start);
        let (parts, _) = split_lines_preserving_empty(inserted);
        if parts.len() == 1 {
            TextCoord::new(s.line, s.col.saturating_add(parts[0].len()))
        } else {
            TextCoord::new(
                s.line.saturating_add(parts.len() - 1),
                parts.last().map_or(0, String::len),
            )
        }
    }

    // -- Low-level range editing ---------------------------------------------

    /// Inserts `text` at `pos` as an undoable edit, returning the end coordinate
    /// of the inserted text.
    ///
    /// Returns `self.clamp_coord(pos)` without modifying the buffer if `read_only`
    /// is set or `text` is empty.
    pub fn insert_at(&mut self, pos: TextCoord, text: &str) -> TextCoord {
        let p = self.clamp_coord(pos);
        if self.read_only || text.is_empty() {
            return p;
        }
        self.record_undo_before_edit("insert");
        let end = self.insert_raw(p, text);
        self.shift_cursors_after_edit(TextRange::empty_at(p), end);
        self.bump_version();
        end
    }

    /// Deletes `range` (normalized and clamped) as an undoable edit and returns
    /// the removed text.
    pub fn delete_range(&mut self, range: TextRange) -> String {
        let r = self.clamp_range(range);
        if self.read_only || r.is_empty() {
            return String::new();
        }
        self.record_undo_before_edit("delete");
        let removed = self.delete_range_raw(r);
        self.shift_cursors_after_edit(r, r.start);
        self.bump_version();
        removed
    }

    /// Atomically replaces `range` with `replacement` in a single undo step,
    /// returning the end coordinate of the inserted replacement text.
    pub fn replace_range(&mut self, range: TextRange, replacement: &str) -> TextCoord {
        let r = self.clamp_range(range);
        if self.read_only || (r.is_empty() && replacement.is_empty()) {
            return r.start;
        }
        self.record_undo_before_edit("replace");
        if !r.is_empty() {
            self.delete_range_raw(r);
        }
        let end = if replacement.is_empty() {
            r.start
        } else {
            self.insert_raw(r.start, replacement)
        };
        self.shift_cursors_after_edit(r, end);
        self.bump_version();
        end
    }

    fn insert_raw(&mut self, pos: TextCoord, text: &str) -> TextCoord {
        let p = self.clamp_coord(pos);
        let (parts, _) = split_lines_preserving_empty(text);
        if parts.len() == 1 {
            let chunk = &parts[0];
            self.lines[p.line].insert_str(p.col, chunk);
            TextCoord::new(p.line, p.col + chunk.len())
        } else {
            let tail = self.lines[p.line].split_off(p.col);
            self.lines[p.line].push_str(&parts[0]);
            let last_idx = parts.len() - 1;
            let last_len = parts[last_idx].len();
            let mut new_lines = Vec::with_capacity(last_idx);
            for mid in &parts[1..last_idx] {
                new_lines.push(mid.clone());
            }
            let mut final_line = parts[last_idx].clone();
            final_line.push_str(&tail);
            new_lines.push(final_line);
            self.lines.splice((p.line + 1)..(p.line + 1), new_lines);
            TextCoord::new(p.line + last_idx, last_len)
        }
    }

    fn delete_range_raw(&mut self, range: TextRange) -> String {
        let r = self.clamp_range(range);
        if r.is_empty() {
            return String::new();
        }
        if r.is_single_line() {
            return self.lines[r.start.line]
                .drain(r.start.col..r.end.col)
                .collect();
        }
        let sep = self.line_ending.as_str();
        let mut removed = String::new();
        removed.push_str(&self.lines[r.start.line][r.start.col..]);
        self.lines[r.start.line].truncate(r.start.col);
        for idx in (r.start.line + 1)..r.end.line {
            removed.push_str(sep);
            removed.push_str(&self.lines[idx]);
        }
        removed.push_str(sep);
        removed.push_str(&self.lines[r.end.line][..r.end.col]);
        let tail = self.lines[r.end.line][r.end.col..].to_string();
        self.lines[r.start.line].push_str(&tail);
        self.lines.drain((r.start.line + 1)..=r.end.line);
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        removed
    }

    fn shift_cursors_after_edit(&mut self, edit_range: TextRange, new_end: TextCoord) {
        for cur in &mut self.cursors {
            cur.anchor = adjust_coord_after_edit(cur.anchor, edit_range, new_end);
            cur.head = adjust_coord_after_edit(cur.head, edit_range, new_end);
        }
        self.normalize_cursors();
    }

    // -- Cursors & multi-cursor helpers --------------------------------------

    /// Primary cursor state (index `0`).
    #[inline]
    pub fn cursor(&self) -> CursorState {
        self.cursors[0]
    }

    /// Caret coordinate (`head`) of the primary cursor.
    #[inline]
    pub fn cursor_pos(&self) -> TextCoord {
        self.cursors[0].head
    }

    /// Normalized selection range of the primary cursor.
    #[inline]
    pub fn selection(&self) -> TextRange {
        self.cursors[0].selection_range()
    }

    /// Slice of all active cursors.
    #[inline]
    pub fn cursors(&self) -> &[CursorState] {
        &self.cursors
    }

    /// Number of active cursors (always `>= 1`).
    #[inline]
    pub fn cursor_count(&self) -> usize {
        self.cursors.len()
    }

    /// Returns `true` if any active cursor has a non-empty selection.
    pub fn has_selection(&self) -> bool {
        self.cursors.iter().any(|c| !c.is_collapsed())
    }

    /// Collapses to a single cursor at `pos` (clamped).
    pub fn set_cursor(&mut self, pos: TextCoord) {
        let p = self.clamp_coord(pos);
        self.cursors.clear();
        self.cursors.push(CursorState::caret(p));
    }

    /// Sets a single cursor selecting `range` (normalized and clamped).
    pub fn set_selection(&mut self, range: TextRange) {
        let r = self.clamp_range(range);
        self.cursors.clear();
        self.cursors.push(CursorState::from_range(r));
    }

    /// Sets a single cursor with explicit `anchor` and `head` (clamped).
    pub fn set_cursor_with_anchor(&mut self, anchor: TextCoord, head: TextCoord) {
        self.cursors.clear();
        self.cursors
            .push(CursorState::new(self.clamp_coord(anchor), self.clamp_coord(head)));
    }

    /// Selects the entire buffer with a single cursor.
    pub fn select_all(&mut self) {
        self.set_cursor_with_anchor(self.start_coord(), self.end_coord());
    }

    /// Selects the entire contents of `line` (clamped to valid lines).
    pub fn select_line(&mut self, line: usize) {
        let clamped_line = line.min(self.lines.len().saturating_sub(1));
        let end_col = self.lines[clamped_line].len();
        self.set_selection(TextRange::new(
            TextCoord::new(clamped_line, 0),
            TextCoord::new(clamped_line, end_col),
        ));
    }

    /// Selects the word touching `pos`. Returns `true` if a word was selected.
    pub fn select_word_at(&mut self, pos: TextCoord) -> bool {
        if let Some(range) = self.word_range_at(pos) {
            self.set_selection(range);
            true
        } else {
            false
        }
    }

    /// Adds a collapsed secondary cursor at `pos` and normalizes overlaps.
    pub fn add_cursor(&mut self, pos: TextCoord) {
        let p = self.clamp_coord(pos);
        self.cursors.push(CursorState::caret(p));
        self.normalize_cursors();
    }

    /// Adds a secondary cursor with explicit `anchor` and `head`, normalizing overlaps.
    pub fn add_cursor_with_selection(&mut self, anchor: TextCoord, head: TextCoord) {
        self.cursors
            .push(CursorState::new(self.clamp_coord(anchor), self.clamp_coord(head)));
        self.normalize_cursors();
    }

    /// Adds a cursor one line above the topmost cursor at the same visual column.
    ///
    /// Returns `true` if a new cursor was added.
    pub fn add_cursor_above(&mut self) -> bool {
        let top = self.cursors[0];
        if top.head.line == 0 {
            return false;
        }
        let target_visual = self.coord_to_visual_col(top.head);
        let new_pos = self.visual_col_to_coord(top.head.line - 1, target_visual);
        let before = self.cursors.len();
        self.add_cursor(new_pos);
        self.cursors.len() > before
    }

    /// Adds a cursor one line below the bottommost cursor at the same visual column.
    ///
    /// Returns `true` if a new cursor was added.
    pub fn add_cursor_below(&mut self) -> bool {
        let bottom = *self.cursors.last().unwrap_or(&self.cursors[0]);
        if bottom.head.line + 1 >= self.lines.len() {
            return false;
        }
        let target_visual = self.coord_to_visual_col(bottom.head);
        let new_pos = self.visual_col_to_coord(bottom.head.line + 1, target_visual);
        let before = self.cursors.len();
        self.add_cursor(new_pos);
        self.cursors.len() > before
    }

    /// Multi-cursor "select next occurrence" (`Ctrl+D` style).
    ///
    /// If the primary cursor is collapsed, selects the word at the primary cursor
    /// and returns `true`. Otherwise searches forward (wrapping around) for the
    /// next occurrence of the selected text and adds it as a cursor.
    pub fn add_next_occurrence(&mut self, case_sensitive: bool) -> bool {
        let last = *self.cursors.last().unwrap_or(&self.cursors[0]);
        if last.is_collapsed() {
            return if let Some(word) = self.word_range_at(last.head) {
                self.cursors[0] = CursorState::from_range(word);
                self.normalize_cursors();
                true
            } else {
                false
            };
        }
        let needle = self.get_text_range(last.selection_range());
        if needle.is_empty() || needle.contains('\n') || needle.contains('\r') {
            return false;
        }
        let mut search = CodeSearchState::with_query(needle);
        search.set_case_sensitive(case_sensitive);
        search.set_wrap_around(true);
        let matches = search.find_all(self).to_vec();
        if matches.is_empty() {
            return false;
        }
        let after = last.selection_range().end;
        let ordered = matches
            .iter()
            .copied()
            .filter(|m| m.start >= after)
            .chain(matches.iter().copied().filter(|m| m.start < after));
        for candidate in ordered {
            let already_present = self
                .cursors
                .iter()
                .any(|c| c.selection_range() == candidate);
            if !already_present {
                self.add_cursor_with_selection(candidate.start, candidate.end);
                return true;
            }
        }
        false
    }

    /// Removes all secondary cursors, keeping only the primary cursor.
    pub fn clear_secondary_cursors(&mut self) {
        self.cursors.truncate(1);
    }

    /// Removes all secondary cursors and collapses the primary cursor to its head.
    pub fn collapse_to_primary_cursor(&mut self) {
        let head = self.clamp_coord(self.cursors[0].head);
        self.cursors.clear();
        self.cursors.push(CursorState::caret(head));
    }

    /// Clamps, sorts, and merges overlapping or duplicate cursors.
    pub fn normalize_cursors(&mut self) {
        if self.cursors.is_empty() {
            self.cursors.push(CursorState::caret(TextCoord::ZERO));
            return;
        }
        let mut cursors = core::mem::take(&mut self.cursors);
        for cur in &mut cursors {
            cur.anchor = self.clamp_coord(cur.anchor);
            cur.head = self.clamp_coord(cur.head);
        }
        merge_and_sort_cursors(&mut cursors);
        self.cursors = cursors;
    }

    // -- High-level multi-cursor editing -------------------------------------

    /// Inserts `text` at every active cursor, replacing each cursor's selection.
    pub fn insert_text(&mut self, text: &str) {
        if self.read_only || (text.is_empty() && !self.has_selection()) {
            return;
        }
        self.record_undo_before_edit("insert_text");
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            if !range.is_empty() {
                buf.delete_range_raw(range);
            }
            let end = if text.is_empty() {
                range.start
            } else {
                buf.insert_raw(range.start, text)
            };
            (range, end, CursorState::caret(end))
        });
        self.bump_version();
    }

    /// Handles typing a single character across all cursors, dispatching `'\n'`
    /// to [`Self::insert_newline`], `'\t'` to [`Self::insert_tab`], and optional
    /// smart closing-brace dedent when `indent.smart_brace_indent` is enabled.
    pub fn insert_char(&mut self, ch: char) {
        if self.read_only {
            return;
        }
        match ch {
            '\n' | '\r' => self.insert_newline(),
            '\t' => self.insert_tab(),
            '}' | ']' | ')' if self.indent.smart_brace_indent => {
                self.insert_closing_delimiter(ch);
            }
            _ => {
                let mut buf = [0u8; 4];
                self.insert_text(ch.encode_utf8(&mut buf));
            }
        }
    }

    fn insert_closing_delimiter(&mut self, ch: char) {
        self.record_undo_before_edit("insert_delimiter");
        let unit_len = self.indent.indent_unit().len();
        let mut s_buf = [0u8; 4];
        let s = ch.encode_utf8(&mut s_buf);
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            if !range.is_empty() {
                buf.delete_range_raw(range);
            }
            let mut pos = range.start;
            let mut edit_start = pos;
            if range.is_empty() {
                let prefix = &buf.lines[pos.line][..pos.col];
                if !prefix.is_empty() && prefix.chars().all(|c| c == ' ' || c == '\t') {
                    let remove_bytes = if prefix.ends_with('\t') {
                        1
                    } else {
                        let spaces = prefix
                            .chars()
                            .rev()
                            .take_while(|&c| c == ' ')
                            .count();
                        spaces.min(unit_len.max(1))
                    };
                    let dedent_start = TextCoord::new(pos.line, pos.col.saturating_sub(remove_bytes));
                    let dedent_range = TextRange::new(dedent_start, pos);
                    buf.delete_range_raw(dedent_range);
                    pos = dedent_start;
                    edit_start = dedent_start;
                }
            }
            let end = buf.insert_raw(pos, s);
            (
                TextRange::new(edit_start, range.end),
                end,
                CursorState::caret(end),
            )
        });
        self.bump_version();
    }

    /// Computes the auto-indentation string for a newline inserted at `pos`.
    pub fn compute_auto_indent(&self, pos: TextCoord) -> String {
        if !self.indent.auto_indent {
            return String::new();
        }
        let p = self.clamp_coord(pos);
        let before = &self.lines[p.line][..p.col];
        let mut indent = leading_whitespace(before).to_string();
        let trimmed = before.trim_end();
        if trimmed
            .chars()
            .next_back()
            .is_some_and(|last| matches!(last, '{' | '[' | '(' | ':'))
        {
            indent.push_str(&self.indent.indent_unit());
        }
        indent
    }

    /// Inserts a newline at every cursor, applying auto-indent and smart brace splitting.
    pub fn insert_newline(&mut self) {
        if self.read_only {
            return;
        }
        self.record_undo_before_edit("newline");
        let auto_indent = self.indent.auto_indent;
        let smart_brace = self.indent.smart_brace_indent;
        let unit = self.indent.indent_unit();
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            if !range.is_empty() {
                buf.delete_range_raw(range);
            }
            let pos = range.start;
            let before = &buf.lines[pos.line][..pos.col];
            let base_indent = if auto_indent {
                leading_whitespace(before).to_string()
            } else {
                String::new()
            };
            let trimmed = before.trim_end();
            let opened = auto_indent
                && trimmed
                    .chars()
                    .next_back()
                    .is_some_and(|c| matches!(c, '{' | '[' | '(' | ':'));
            let inner_indent = if opened {
                let mut s = base_indent.clone();
                s.push_str(&unit);
                s
            } else {
                base_indent.clone()
            };
            let next_ch = buf.lines[pos.line][pos.col..].chars().next();
            let split_pair = smart_brace
                && opened
                && matches!(
                    (trimmed.chars().next_back(), next_ch),
                    (Some('{'), Some('}'))
                        | (Some('['), Some(']'))
                        | (Some('('), Some(')'))
                );
            if split_pair {
                let mut insert_str = String::with_capacity(2 + inner_indent.len() + base_indent.len());
                insert_str.push('\n');
                insert_str.push_str(&inner_indent);
                insert_str.push('\n');
                insert_str.push_str(&base_indent);
                let end = buf.insert_raw(pos, &insert_str);
                let caret = TextCoord::new(pos.line + 1, inner_indent.len());
                (range, end, CursorState::caret(caret))
            } else {
                let mut insert_str = String::with_capacity(1 + inner_indent.len());
                insert_str.push('\n');
                insert_str.push_str(&inner_indent);
                let end = buf.insert_raw(pos, &insert_str);
                (range, end, CursorState::caret(end))
            }
        });
        self.bump_version();
    }

    /// Inserts a tab (or spaces to the next tab stop). If any cursor has a
    /// multi-line selection, indents all selected lines instead.
    pub fn insert_tab(&mut self) {
        if self.read_only {
            return;
        }
        let has_multiline = self
            .cursors
            .iter()
            .any(|c| !c.selection_range().is_single_line());
        if has_multiline {
            self.indent_selected_lines();
            return;
        }
        self.record_undo_before_edit("tab");
        let use_spaces = self.indent.use_spaces;
        let ts = self.indent.effective_tab_size();
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            if !range.is_empty() {
                buf.delete_range_raw(range);
            }
            let insertion = if use_spaces {
                let vis = byte_to_visual_col(&buf.lines[range.start.line], range.start.col, ts);
                let spaces = ts - (vis % ts);
                " ".repeat(spaces)
            } else {
                "\t".to_string()
            };
            let end = buf.insert_raw(range.start, &insertion);
            (range, end, CursorState::caret(end))
        });
        self.bump_version();
    }

    /// Indents every line touched by any active cursor by one indent unit.
    pub fn indent_selected_lines(&mut self) {
        if self.read_only {
            return;
        }
        let lines = self.selected_line_indices();
        if lines.is_empty() {
            return;
        }
        self.record_undo_before_edit("indent_lines");
        let unit = self.indent.indent_unit();
        for &line_idx in &lines {
            self.lines[line_idx].insert_str(0, &unit);
            for cur in &mut self.cursors {
                if cur.anchor.line == line_idx {
                    cur.anchor.col = cur.anchor.col.saturating_add(unit.len());
                }
                if cur.head.line == line_idx {
                    cur.head.col = cur.head.col.saturating_add(unit.len());
                }
            }
        }
        self.normalize_cursors();
        self.bump_version();
    }

    /// Dedents every line touched by any active cursor by up to one indent unit.
    pub fn dedent_selected_lines(&mut self) {
        if self.read_only {
            return;
        }
        let lines = self.selected_line_indices();
        if lines.is_empty() {
            return;
        }
        let ts = self.indent.effective_tab_size();
        let mut any_changed = false;
        for &line_idx in &lines {
            if self.compute_dedent_bytes(line_idx, ts) > 0 {
                any_changed = true;
                break;
            }
        }
        if !any_changed {
            return;
        }
        self.record_undo_before_edit("dedent_lines");
        for &line_idx in &lines {
            let remove = self.compute_dedent_bytes(line_idx, ts);
            if remove == 0 {
                continue;
            }
            self.lines[line_idx].drain(0..remove);
            for cur in &mut self.cursors {
                if cur.anchor.line == line_idx {
                    cur.anchor.col = cur.anchor.col.saturating_sub(remove);
                }
                if cur.head.line == line_idx {
                    cur.head.col = cur.head.col.saturating_sub(remove);
                }
            }
        }
        self.normalize_cursors();
        self.bump_version();
    }

    fn compute_dedent_bytes(&self, line_idx: usize, tab_size: usize) -> usize {
        let line = &self.lines[line_idx];
        if line.starts_with('\t') {
            1
        } else {
            line.bytes()
                .take(tab_size)
                .take_while(|&b| b == b' ')
                .count()
        }
    }

    /// Deletes selections or the character immediately before each cursor.
    ///
    /// When `indent.use_spaces` is enabled and the caret sits at the end of a
    /// pure-space indentation prefix, removes up to one tab stop of spaces.
    pub fn backspace(&mut self) {
        if self.read_only {
            return;
        }
        if !self.has_selection() && self.cursors.iter().all(|c| c.head.is_zero()) {
            return;
        }
        self.record_undo_before_edit("backspace");
        let use_spaces = self.indent.use_spaces;
        let ts = self.indent.effective_tab_size();
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            let del_range = if !range.is_empty() {
                range
            } else if cur.head.is_zero() {
                return (range, range.start, CursorState::caret(range.start));
            } else if use_spaces && cur.head.col > 0 {
                let prefix = &buf.lines[cur.head.line][..cur.head.col];
                if prefix.bytes().all(|b| b == b' ') {
                    let rem = prefix.len() % ts;
                    let step = if rem == 0 { ts } else { rem };
                    let start_col = cur.head.col.saturating_sub(step);
                    TextRange::new(TextCoord::new(cur.head.line, start_col), cur.head)
                } else {
                    TextRange::new(buf.step_left(cur.head), cur.head)
                }
            } else {
                TextRange::new(buf.step_left(cur.head), cur.head)
            };
            buf.delete_range_raw(del_range);
            (del_range, del_range.start, CursorState::caret(del_range.start))
        });
        self.bump_version();
    }

    /// Deletes selections or the character immediately after each cursor.
    pub fn delete_forward(&mut self) {
        if self.read_only {
            return;
        }
        let end = self.end_coord();
        if !self.has_selection() && self.cursors.iter().all(|c| c.head == end) {
            return;
        }
        self.record_undo_before_edit("delete_forward");
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            let del_range = if !range.is_empty() {
                range
            } else {
                let next = buf.step_right(cur.head);
                if next == cur.head {
                    return (range, range.start, CursorState::caret(range.start));
                }
                TextRange::new(cur.head, next)
            };
            buf.delete_range_raw(del_range);
            (del_range, del_range.start, CursorState::caret(del_range.start))
        });
        self.bump_version();
    }

    /// Deletes the word immediately before each collapsed cursor (or its selection).
    pub fn delete_word_left(&mut self) {
        if self.read_only {
            return;
        }
        self.record_undo_before_edit("delete_word_left");
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            let del_range = if !range.is_empty() {
                range
            } else {
                TextRange::new(buf.step_word_left(cur.head), cur.head)
            };
            if !del_range.is_empty() {
                buf.delete_range_raw(del_range);
            }
            (del_range, del_range.start, CursorState::caret(del_range.start))
        });
        self.bump_version();
    }

    /// Deletes the word immediately after each collapsed cursor (or its selection).
    pub fn delete_word_right(&mut self) {
        if self.read_only {
            return;
        }
        self.record_undo_before_edit("delete_word_right");
        self.apply_cursor_edits(|buf, cur| {
            let range = cur.selection_range();
            let del_range = if !range.is_empty() {
                range
            } else {
                TextRange::new(cur.head, buf.step_word_right(cur.head))
            };
            if !del_range.is_empty() {
                buf.delete_range_raw(del_range);
            }
            (del_range, del_range.start, CursorState::caret(del_range.start))
        });
        self.bump_version();
    }

    /// Deletes every line touched by any active cursor.
    pub fn delete_line(&mut self) {
        if self.read_only {
            return;
        }
        let lines = self.selected_line_indices();
        if lines.is_empty() {
            return;
        }
        self.record_undo_before_edit("delete_line");
        let first_line = lines[0];
        for &idx in lines.iter().rev() {
            self.lines.remove(idx);
        }
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        let target_line = first_line.min(self.lines.len().saturating_sub(1));
        self.cursors = vec![CursorState::caret(TextCoord::new(target_line, 0))];
        self.bump_version();
    }

    /// Duplicates every line touched by any active cursor immediately below itself.
    pub fn duplicate_line(&mut self) {
        if self.read_only {
            return;
        }
        let lines = self.selected_line_indices();
        if lines.is_empty() {
            return;
        }
        self.record_undo_before_edit("duplicate_line");
        for &idx in lines.iter().rev() {
            let copy = self.lines[idx].clone();
            self.lines.insert(idx + 1, copy);
            for cur in &mut self.cursors {
                if cur.anchor.line >= idx {
                    cur.anchor.line += 1;
                }
                if cur.head.line >= idx {
                    cur.head.line += 1;
                }
            }
        }
        self.normalize_cursors();
        self.bump_version();
    }

    /// Moves the contiguous block of lines spanned by the primary cursor up by one line.
    ///
    /// Returns `true` if the block moved.
    pub fn move_lines_up(&mut self) -> bool {
        if self.read_only {
            return false;
        }
        let sel = self.selection();
        if sel.start.line == 0 {
            return false;
        }
        let start = sel.start.line;
        let end = sel.end.line;
        self.record_undo_before_edit("move_lines_up");
        let line_above = self.lines.remove(start - 1);
        self.lines.insert(end, line_above);
        for cur in &mut self.cursors {
            if cur.anchor.line >= start && cur.anchor.line <= end {
                cur.anchor.line -= 1;
            }
            if cur.head.line >= start && cur.head.line <= end {
                cur.head.line -= 1;
            }
        }
        self.normalize_cursors();
        self.bump_version();
        true
    }

    /// Moves the contiguous block of lines spanned by the primary cursor down by one line.
    ///
    /// Returns `true` if the block moved.
    pub fn move_lines_down(&mut self) -> bool {
        if self.read_only {
            return false;
        }
        let sel = self.selection();
        if sel.end.line + 1 >= self.lines.len() {
            return false;
        }
        let start = sel.start.line;
        let end = sel.end.line;
        self.record_undo_before_edit("move_lines_down");
        let line_below = self.lines.remove(end + 1);
        self.lines.insert(start, line_below);
        for cur in &mut self.cursors {
            if cur.anchor.line >= start && cur.anchor.line <= end {
                cur.anchor.line += 1;
            }
            if cur.head.line >= start && cur.head.line <= end {
                cur.head.line += 1;
            }
        }
        self.normalize_cursors();
        self.bump_version();
        true
    }

    /// Toggles a single-line comment `prefix` (e.g., `"//"`, `"#"`) on all selected lines.
    pub fn toggle_line_comment(&mut self, prefix: &str) {
        if self.read_only || prefix.is_empty() {
            return;
        }
        let lines = self.selected_line_indices();
        if lines.is_empty() {
            return;
        }
        let all_commented = lines.iter().all(|&idx| {
            let line = &self.lines[idx];
            line.trim_start().starts_with(prefix)
        });
        self.record_undo_before_edit("toggle_comment");
        if all_commented {
            for &idx in &lines {
                let ws_len = leading_whitespace(&self.lines[idx]).len();
                let after_prefix = ws_len + prefix.len();
                let remove_space = self.lines[idx][after_prefix..].starts_with(' ');
                let remove_end = after_prefix + usize::from(remove_space);
                let removed = remove_end - ws_len;
                self.lines[idx].drain(ws_len..remove_end);
                for cur in &mut self.cursors {
                    if cur.anchor.line == idx && cur.anchor.col > ws_len {
                        cur.anchor.col = cur.anchor.col.saturating_sub(removed).max(ws_len);
                    }
                    if cur.head.line == idx && cur.head.col > ws_len {
                        cur.head.col = cur.head.col.saturating_sub(removed).max(ws_len);
                    }
                }
            }
        } else {
            let min_indent = lines
                .iter()
                .filter(|&&idx| !self.lines[idx].trim().is_empty())
                .map(|&idx| leading_whitespace(&self.lines[idx]).len())
                .min()
                .unwrap_or(0);
            let mut insert_text = String::with_capacity(prefix.len() + 1);
            insert_text.push_str(prefix);
            insert_text.push(' ');
            for &idx in &lines {
                let col = min_indent.min(self.lines[idx].len());
                let safe_col = clamp_char_boundary(&self.lines[idx], col);
                self.lines[idx].insert_str(safe_col, &insert_text);
                for cur in &mut self.cursors {
                    if cur.anchor.line == idx && cur.anchor.col >= safe_col {
                        cur.anchor.col = cur.anchor.col.saturating_add(insert_text.len());
                    }
                    if cur.head.line == idx && cur.head.col >= safe_col {
                        cur.head.col = cur.head.col.saturating_add(insert_text.len());
                    }
                }
            }
        }
        self.normalize_cursors();
        self.bump_version();
    }

    /// Expands all `'\t'` characters across the entire buffer into spaces using
    /// `self.indent.tab_size`, keeping cursor coordinates aligned.
    pub fn expand_all_tabs(&mut self) {
        if self.read_only {
            return;
        }
        if !self.lines.iter().any(|l| l.contains('\t')) {
            return;
        }
        self.record_undo_before_edit("expand_tabs");
        let ts = self.indent.effective_tab_size();
        for (line_idx, line) in self.lines.iter_mut().enumerate() {
            if !line.contains('\t') {
                continue;
            }
            let expanded = expand_tabs(line, ts);
            for cur in &mut self.cursors {
                if cur.anchor.line == line_idx {
                    let vis = byte_to_visual_col(line, cur.anchor.col, ts);
                    cur.anchor.col = visual_to_byte_col(&expanded, vis, ts);
                }
                if cur.head.line == line_idx {
                    let vis = byte_to_visual_col(line, cur.head.col, ts);
                    cur.head.col = visual_to_byte_col(&expanded, vis, ts);
                }
            }
            *line = expanded;
        }
        self.normalize_cursors();
        self.bump_version();
    }

    /// Converts leading space indentation on every line to tabs (`self.indent.tab_size`).
    pub fn convert_leading_spaces_to_tabs(&mut self) {
        if self.read_only {
            return;
        }
        let ts = self.indent.effective_tab_size();
        let mut changed = false;
        let next_lines: Vec<String> = self
            .lines
            .iter()
            .map(|l| {
                let c = collapse_leading_spaces_to_tabs(l, ts);
                if c != *l {
                    changed = true;
                }
                c
            })
            .collect();
        if !changed {
            return;
        }
        self.record_undo_before_edit("spaces_to_tabs");
        self.lines = next_lines;
        self.normalize_cursors();
        self.bump_version();
    }

    /// Trims trailing spaces and tabs from every line in the buffer.
    pub fn trim_trailing_whitespace(&mut self) -> usize {
        if self.read_only {
            return 0;
        }
        let mut trimmed_bytes = 0usize;
        for line in &self.lines {
            let trimmed_len = line.trim_end_matches([' ', '\t']).len();
            trimmed_bytes += line.len() - trimmed_len;
        }
        if trimmed_bytes == 0 {
            return 0;
        }
        self.record_undo_before_edit("trim_trailing_ws");
        for line in &mut self.lines {
            let trimmed_len = line.trim_end_matches([' ', '\t']).len();
            line.truncate(trimmed_len);
        }
        self.normalize_cursors();
        self.bump_version();
        trimmed_bytes
    }

    fn selected_line_indices(&self) -> Vec<usize> {
        let mut lines = Vec::new();
        for cur in &self.cursors {
            let r = cur.selection_range();
            for l in r.start.line..=r.end.line {
                lines.push(l);
            }
        }
        lines.sort_unstable();
        lines.dedup();
        lines
    }

    /// Applies an edit closure to each cursor from back to front while shifting
    /// already-computed coordinates of later cursors accurately.
    fn apply_cursor_edits<F>(&mut self, mut edit_fn: F)
    where
        F: FnMut(&mut Self, CursorState) -> (TextRange, TextCoord, CursorState),
    {
        let mut ordered = self.cursors.clone();
        merge_and_sort_cursors(&mut ordered);
        let mut updated: Vec<CursorState> = vec![CursorState::caret(TextCoord::ZERO); ordered.len()];
        for i in (0..ordered.len()).rev() {
            let (edit_range, new_end, new_cur) = edit_fn(self, ordered[i]);
            updated[i] = new_cur;
            for later in &mut updated[(i + 1)..] {
                later.anchor = adjust_coord_after_edit(later.anchor, edit_range, new_end);
                later.head = adjust_coord_after_edit(later.head, edit_range, new_end);
            }
        }
        self.cursors = updated;
        self.normalize_cursors();
    }

    // -- Bracket matching ()[]{} ---------------------------------------------

    /// Finds the matching delimiter pair for the bracket at `pos` (or immediately
    /// before `pos`), returning `None` if no matching pair exists.
    pub fn find_matching_bracket(&self, pos: TextCoord) -> Option<BracketMatch> {
        match self.match_bracket_at(pos) {
            BracketOutcome::Matched(pair) => Some(pair),
            BracketOutcome::Unmatched { .. } | BracketOutcome::NotABracket => None,
        }
    }

    /// Probes `pos` (preferring the character at `pos`, then the character
    /// immediately before `pos`) and returns detailed matching status.
    pub fn match_bracket_at(&self, pos: TextCoord) -> BracketOutcome {
        let p = self.clamp_coord(pos);
        let probe = if let Some(ch) = self.char_at(p).filter(|&c| matching_bracket(c).is_some()) {
            Some((p, ch))
        } else if !p.is_zero() {
            let prev = self.step_left(p);
            self.char_at(prev)
                .filter(|&ch| matching_bracket(ch).is_some())
                .map(|ch| (prev, ch))
        } else {
            None
        };

        let Some((origin, ch)) = probe else {
            return BracketOutcome::NotABracket;
        };
        if is_bracket_open(ch) {
            let Some(close_ch) = matching_bracket(ch) else {
                return BracketOutcome::NotABracket;
            };
            match self.scan_forward_for_close(origin, ch, close_ch) {
                Some(close_pos) => BracketOutcome::Matched(BracketMatch {
                    open: origin,
                    close: close_pos,
                    open_char: ch,
                    close_char: close_ch,
                }),
                None => BracketOutcome::Unmatched { pos: origin, ch },
            }
        } else {
            let Some(open_ch) = matching_bracket(ch) else {
                return BracketOutcome::NotABracket;
            };
            match self.scan_backward_for_open(origin, open_ch, ch) {
                Some(open_pos) => BracketOutcome::Matched(BracketMatch {
                    open: open_pos,
                    close: origin,
                    open_char: open_ch,
                    close_char: ch,
                }),
                None => BracketOutcome::Unmatched { pos: origin, ch },
            }
        }
    }

    /// Finds the innermost matched bracket pair of kind `target_open` (`'('`, `'['`,
    /// or `'{'`) enclosing `pos`.
    pub fn find_enclosing_brackets(&self, pos: TextCoord, target_open: char) -> Option<BracketMatch> {
        let target_close = matching_bracket(target_open)?;
        if !is_bracket_open(target_open) {
            return None;
        }
        let start = self.clamp_coord(pos);
        let mut depth = 0usize;
        let mut line_idx = start.line;
        loop {
            let line = &self.lines[line_idx];
            let end_col = if line_idx == start.line {
                start.col
            } else {
                line.len()
            };
            for (byte_idx, ch) in line[..end_col].char_indices().rev() {
                if ch == target_close {
                    depth += 1;
                } else if ch == target_open {
                    if depth == 0 {
                        let open_pos = TextCoord::new(line_idx, byte_idx);
                        let close_pos =
                            self.scan_forward_for_close(open_pos, target_open, target_close)?;
                        return Some(BracketMatch {
                            open: open_pos,
                            close: close_pos,
                            open_char: target_open,
                            close_char: target_close,
                        });
                    }
                    depth -= 1;
                }
            }
            if line_idx == 0 {
                break;
            }
            line_idx -= 1;
        }
        None
    }

    /// Scans the entire buffer and returns every unmatched bracket among `()[]{}`.
    pub fn find_all_unmatched_brackets(&self) -> Vec<(TextCoord, char)> {
        let mut stack: Vec<(TextCoord, char)> = Vec::new();
        let mut unmatched: Vec<(TextCoord, char)> = Vec::new();
        for (line_idx, line) in self.lines.iter().enumerate() {
            for (byte_idx, ch) in line.char_indices() {
                let coord = TextCoord::new(line_idx, byte_idx);
                if is_bracket_open(ch) {
                    stack.push((coord, ch));
                } else if is_bracket_close(ch) {
                    let expected = matching_bracket(ch);
                    if stack.last().is_some_and(|&(_, open)| Some(open) == expected) {
                        stack.pop();
                    } else {
                        unmatched.push((coord, ch));
                    }
                }
            }
        }
        unmatched.extend(stack);
        unmatched.sort_by_key(|&(pos, _)| pos);
        unmatched
    }

    fn scan_forward_for_close(
        &self,
        origin: TextCoord,
        open_ch: char,
        close_ch: char,
    ) -> Option<TextCoord> {
        let mut depth = 0usize;
        for line_idx in origin.line..self.lines.len() {
            let line = &self.lines[line_idx];
            let start_col = if line_idx == origin.line {
                next_char_boundary(line, origin.col)
            } else {
                0
            };
            for (rel_idx, ch) in line[start_col..].char_indices() {
                if ch == open_ch {
                    depth += 1;
                } else if ch == close_ch {
                    if depth == 0 {
                        return Some(TextCoord::new(line_idx, start_col + rel_idx));
                    }
                    depth -= 1;
                }
            }
        }
        None
    }

    fn scan_backward_for_open(
        &self,
        origin: TextCoord,
        open_ch: char,
        close_ch: char,
    ) -> Option<TextCoord> {
        let mut depth = 0usize;
        let mut line_idx = origin.line;
        loop {
            let line = &self.lines[line_idx];
            let end_col = if line_idx == origin.line {
                origin.col
            } else {
                line.len()
            };
            for (byte_idx, ch) in line[..end_col].char_indices().rev() {
                if ch == close_ch {
                    depth += 1;
                } else if ch == open_ch {
                    if depth == 0 {
                        return Some(TextCoord::new(line_idx, byte_idx));
                    }
                    depth -= 1;
                }
            }
            if line_idx == 0 {
                break;
            }
            line_idx -= 1;
        }
        None
    }

    // -- Undo / Redo snapshots -----------------------------------------------

    /// Captures a snapshot of the current buffer state.
    pub fn snapshot(&self, label: &'static str) -> UndoSnapshot {
        UndoSnapshot {
            lines: self.lines.clone(),
            cursors: self.cursors.clone(),
            line_ending: self.line_ending,
            version: self.version,
            label,
        }
    }

    /// Manually pushes a snapshot onto the undo stack with the given `label`.
    pub fn push_undo_snapshot(&mut self, label: &'static str) {
        let snap = self.snapshot(label);
        self.undo_stack.push(snap);
    }

    /// Begins a nested undo group so subsequent edits coalesce into a single snapshot.
    pub fn begin_undo_group(&mut self) {
        if self.undo_group_depth == 0 {
            self.undo_group_saved = false;
        }
        self.undo_group_depth += 1;
    }

    /// Ends one level of an undo group started with [`Self::begin_undo_group`].
    pub fn end_undo_group(&mut self) {
        if self.undo_group_depth > 0 {
            self.undo_group_depth -= 1;
            if self.undo_group_depth == 0 {
                self.undo_group_saved = false;
            }
        }
    }

    /// Reverts to the most recent undo snapshot. Returns `true` if state changed.
    pub fn undo(&mut self) -> bool {
        if self.read_only || !self.undo_stack.can_undo() {
            return false;
        }
        let current = self.snapshot("redo_state");
        if let Some(target) = self.undo_stack.step_undo(current) {
            self.apply_snapshot(target);
            true
        } else {
            false
        }
    }

    /// Re-applies the most recently undone snapshot. Returns `true` if state changed.
    pub fn redo(&mut self) -> bool {
        if self.read_only || !self.undo_stack.can_redo() {
            return false;
        }
        let current = self.snapshot("undo_state");
        if let Some(target) = self.undo_stack.step_redo(current) {
            self.apply_snapshot(target);
            true
        } else {
            false
        }
    }

    /// Returns `true` if [`Self::undo`] can revert an edit.
    #[inline]
    pub fn can_undo(&self) -> bool {
        self.undo_stack.can_undo()
    }

    /// Returns `true` if [`Self::redo`] can re-apply an undone edit.
    #[inline]
    pub fn can_redo(&self) -> bool {
        self.undo_stack.can_redo()
    }

    /// Number of available undo snapshots.
    #[inline]
    pub fn undo_count(&self) -> usize {
        self.undo_stack.undo_count()
    }

    /// Number of available redo snapshots.
    #[inline]
    pub fn redo_count(&self) -> usize {
        self.undo_stack.redo_count()
    }

    /// Clears all undo and redo history.
    #[inline]
    pub fn clear_undo_history(&mut self) {
        self.undo_stack.clear();
        self.undo_group_saved = false;
    }

    /// Borrows the underlying [`UndoStack`].
    #[inline]
    pub fn undo_stack(&self) -> &UndoStack {
        &self.undo_stack
    }

    fn record_undo_before_edit(&mut self, label: &'static str) {
        if self.undo_group_depth > 0 {
            if !self.undo_group_saved {
                self.push_undo_snapshot(label);
                self.undo_group_saved = true;
            }
        } else {
            self.push_undo_snapshot(label);
        }
    }

    fn apply_snapshot(&mut self, snap: UndoSnapshot) {
        self.lines = if snap.lines.is_empty() {
            vec![String::new()]
        } else {
            snap.lines
        };
        self.line_ending = snap.line_ending;
        self.cursors = snap.cursors;
        self.version = snap.version;
        self.normalize_cursors();
    }

    #[inline]
    fn bump_version(&mut self) {
        self.version = self.version.wrapping_add(1);
    }

    // -- Convenience search & replace wrappers -------------------------------

    /// Searches forward from `from` using `search`.
    #[inline]
    pub fn find_next(&self, search: &mut CodeSearchState, from: TextCoord) -> Option<TextRange> {
        search.find_next(self, from)
    }

    /// Searches backward from `from` using `search`.
    #[inline]
    pub fn find_prev(&self, search: &mut CodeSearchState, from: TextCoord) -> Option<TextRange> {
        search.find_prev(self, from)
    }

    /// Returns all matches in this buffer using `search`.
    #[inline]
    pub fn find_all<'a>(&self, search: &'a mut CodeSearchState) -> &'a [TextRange] {
        search.find_all(self)
    }

    /// Replaces the active match in `search` within this buffer.
    #[inline]
    pub fn replace_current(&mut self, search: &mut CodeSearchState) -> Option<TextRange> {
        search.replace_current(self)
    }

    /// Replaces every match in this buffer using `search` in a single undo step.
    #[inline]
    pub fn replace_all(&mut self, search: &mut CodeSearchState) -> usize {
        search.replace_all(self)
    }
}

impl fmt::Display for CodeBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_text())
    }
}

// ---------------------------------------------------------------------------
// CodeSearchState
// ---------------------------------------------------------------------------

/// Stateful find/replace engine paired with [`CodeBuffer`].
///
/// Caches computed match ranges keyed by the buffer's [`CodeBuffer::version`]
/// and invalidates automatically when query or option flags change.
#[derive(Clone, Debug)]
pub struct CodeSearchState {
    /// Text needle to search for.
    pub query: String,
    /// Replacement text inserted by [`Self::replace_current`] / [`Self::replace_all`].
    pub replacement: String,
    /// When `true`, search performs exact case matching.
    pub case_sensitive: bool,
    /// When `true`, matches must satisfy whole-word boundaries.
    pub whole_word: bool,
    /// When `true`, `find_next` / `find_prev` wrap around document ends.
    pub wrap_around: bool,
    matches: Vec<TextRange>,
    active_match: Option<usize>,
    cached_version: Option<u64>,
    dirty: bool,
}

impl Default for CodeSearchState {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeSearchState {
    /// Creates an empty search state with case-insensitive, wrap-around defaults.
    pub fn new() -> Self {
        Self {
            query: String::new(),
            replacement: String::new(),
            case_sensitive: false,
            whole_word: false,
            wrap_around: true,
            matches: Vec::new(),
            active_match: None,
            cached_version: None,
            dirty: true,
        }
    }

    /// Creates a search state initialized with `query`.
    pub fn with_query(query: impl Into<String>) -> Self {
        let mut s = Self::new();
        s.set_query(query);
        s
    }

    /// Updates the search query and invalidates cached matches when changed.
    pub fn set_query(&mut self, query: impl Into<String>) {
        let q = query.into();
        if self.query != q {
            self.query = q;
            self.invalidate();
        }
    }

    /// Updates the replacement text.
    pub fn set_replacement(&mut self, replacement: impl Into<String>) {
        self.replacement = replacement.into();
    }

    /// Toggles case-sensitive matching.
    pub fn set_case_sensitive(&mut self, enabled: bool) {
        if self.case_sensitive != enabled {
            self.case_sensitive = enabled;
            self.invalidate();
        }
    }

    /// Toggles whole-word boundary matching.
    pub fn set_whole_word(&mut self, enabled: bool) {
        if self.whole_word != enabled {
            self.whole_word = enabled;
            self.invalidate();
        }
    }

    /// Toggles wrap-around behavior for `find_next` / `find_prev`.
    pub fn set_wrap_around(&mut self, enabled: bool) {
        self.wrap_around = enabled;
    }

    /// Clears the query, replacement, and cached matches.
    pub fn clear(&mut self) {
        self.query.clear();
        self.replacement.clear();
        self.matches.clear();
        self.active_match = None;
        self.cached_version = None;
        self.dirty = false;
    }

    /// Marks cached matches as stale so the next search recomputes them.
    #[inline]
    pub fn invalidate(&mut self) {
        self.dirty = true;
        self.active_match = None;
    }

    /// Returns `true` if the cached match list needs recomputation.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns the currently cached match ranges.
    #[inline]
    pub fn matches(&self) -> &[TextRange] {
        &self.matches
    }

    /// Number of currently cached matches.
    #[inline]
    pub fn match_count(&self) -> usize {
        self.matches.len()
    }

    /// Index of the currently active match inside [`Self::matches`].
    #[inline]
    pub fn active_index(&self) -> Option<usize> {
        self.active_match
    }

    /// Range of the currently active match, if any.
    #[inline]
    pub fn active_range(&self) -> Option<TextRange> {
        self.active_match.and_then(|i| self.matches.get(i).copied())
    }

    /// Recomputes cached matches only when dirty or when `buffer.version()` changed.
    pub fn refresh(&mut self, buffer: &CodeBuffer) -> &[TextRange] {
        if self.dirty || self.cached_version != Some(buffer.version()) {
            self.recompute(buffer);
        }
        &self.matches
    }

    /// Finds and caches every match of `self.query` in `buffer`.
    pub fn find_all(&mut self, buffer: &CodeBuffer) -> &[TextRange] {
        self.refresh(buffer)
    }

    /// Finds all matches strictly contained within `range` without mutating cached state.
    pub fn find_in_range(&self, buffer: &CodeBuffer, range: TextRange) -> Vec<TextRange> {
        if self.query.is_empty() {
            return Vec::new();
        }
        let r = buffer.clamp_range(range);
        let mut found = Vec::new();
        for line_idx in r.start.line..=r.end.line {
            let line = buffer.lines[line_idx].as_str();
            let spans = find_matches_in_line(line, &self.query, self.case_sensitive, self.whole_word);
            for (s, e) in spans {
                let cand = TextRange::new(
                    TextCoord::new(line_idx, s),
                    TextCoord::new(line_idx, e),
                );
                if cand.start >= r.start && cand.end <= r.end {
                    found.push(cand);
                }
            }
        }
        found
    }

    /// Finds the first match starting at or after `from`, optionally wrapping around.
    pub fn find_next(&mut self, buffer: &CodeBuffer, from: TextCoord) -> Option<TextRange> {
        self.refresh(buffer);
        if self.matches.is_empty() {
            self.active_match = None;
            return None;
        }
        let start = buffer.clamp_coord(from);
        let idx = self
            .matches
            .iter()
            .position(|m| m.start >= start)
            .or(if self.wrap_around { Some(0) } else { None })?;
        self.active_match = Some(idx);
        Some(self.matches[idx])
    }

    /// Finds the last match starting strictly before `from`, optionally wrapping around.
    pub fn find_prev(&mut self, buffer: &CodeBuffer, from: TextCoord) -> Option<TextRange> {
        self.refresh(buffer);
        if self.matches.is_empty() {
            self.active_match = None;
            return None;
        }
        let pos = buffer.clamp_coord(from);
        let idx = self
            .matches
            .iter()
            .rposition(|m| m.start < pos)
            .or(if self.wrap_around {
                Some(self.matches.len() - 1)
            } else {
                None
            })?;
        self.active_match = Some(idx);
        Some(self.matches[idx])
    }

    /// Advances to the next match after the current primary selection and selects it.
    pub fn select_next_match(&mut self, buffer: &mut CodeBuffer) -> Option<TextRange> {
        let from = buffer.selection().end;
        let found = self.find_next(buffer, from)?;
        buffer.set_selection(found);
        Some(found)
    }

    /// Moves to the previous match before the current primary selection and selects it.
    pub fn select_prev_match(&mut self, buffer: &mut CodeBuffer) -> Option<TextRange> {
        let from = buffer.selection().start;
        let found = self.find_prev(buffer, from)?;
        buffer.set_selection(found);
        Some(found)
    }

    /// Selects every match in `buffer` as a multi-cursor selection.
    ///
    /// Returns the number of matches selected.
    pub fn select_all_matches_as_cursors(&mut self, buffer: &mut CodeBuffer) -> usize {
        self.refresh(buffer);
        if self.matches.is_empty() {
            return 0;
        }
        buffer.cursors.clear();
        for &m in &self.matches {
            buffer.cursors.push(CursorState::from_range(m));
        }
        buffer.normalize_cursors();
        buffer.cursor_count()
    }

    /// Replaces the currently active match (or finds the next one from cursor
    /// position if none is active), returning the inserted replacement range.
    pub fn replace_current(&mut self, buffer: &mut CodeBuffer) -> Option<TextRange> {
        if buffer.is_read_only() || self.query.is_empty() {
            return None;
        }
        self.refresh(buffer);
        let target = if let Some(active) = self.active_range() {
            active
        } else {
            self.find_next(buffer, buffer.selection().start)?
        };
        let end = buffer.replace_range(target, &self.replacement);
        let replaced_range = TextRange::new(target.start, end);
        buffer.set_selection(replaced_range);
        self.invalidate();
        self.recompute(buffer);
        // Point active_match at the next match after the replacement if present.
        if !self.matches.is_empty() {
            self.active_match = self
                .matches
                .iter()
                .position(|m| m.start >= replaced_range.end)
                .or(if self.wrap_around { Some(0) } else { None });
        }
        Some(replaced_range)
    }

    /// Replaces every match in `buffer` inside a single undo snapshot, returning
    /// the number of replacements performed.
    pub fn replace_all(&mut self, buffer: &mut CodeBuffer) -> usize {
        if buffer.is_read_only() || self.query.is_empty() {
            return 0;
        }
        self.refresh(buffer);
        let count = self.matches.len();
        if count == 0 {
            return 0;
        }
        buffer.begin_undo_group();
        buffer.push_undo_snapshot("replace_all");
        buffer.undo_group_saved = true;
        for &m in self.matches.iter().rev() {
            let end = buffer.replace_range(m, &self.replacement);
            let _ = end;
        }
        buffer.end_undo_group();
        self.invalidate();
        self.recompute(buffer);
        count
    }

    fn recompute(&mut self, buffer: &CodeBuffer) {
        self.matches.clear();
        if !self.query.is_empty() {
            if self.query.contains('\n') || self.query.contains('\r') {
                self.recompute_multiline(buffer);
            } else {
                for (line_idx, line) in buffer.lines.iter().enumerate() {
                    let spans = find_matches_in_line(
                        line,
                        &self.query,
                        self.case_sensitive,
                        self.whole_word,
                    );
                    for (start, end) in spans {
                        self.matches.push(TextRange::new(
                            TextCoord::new(line_idx, start),
                            TextCoord::new(line_idx, end),
                        ));
                    }
                }
            }
        }
        self.cached_version = Some(buffer.version());
        self.dirty = false;
        if self.matches.is_empty() {
            self.active_match = None;
        } else if let Some(idx) = self.active_match {
            if idx >= self.matches.len() {
                self.active_match = Some(self.matches.len() - 1);
            }
        }
    }

    fn recompute_multiline(&mut self, buffer: &CodeBuffer) {
        let flat = buffer.to_text_with_ending(LineEnding::Lf);
        let (query_parts, _) = split_lines_preserving_empty(&self.query);
        let normalized_query = query_parts.join("\n");
        let spans = find_matches_in_line(
            &flat,
            &normalized_query,
            self.case_sensitive,
            self.whole_word,
        );
        // Build line start offsets in LF-normalized coordinates.
        let mut line_starts = Vec::with_capacity(buffer.lines.len());
        let mut acc = 0usize;
        for line in &buffer.lines {
            line_starts.push(acc);
            acc = acc.saturating_add(line.len()).saturating_add(1);
        }
        let offset_to_coord = |off: usize| -> TextCoord {
            let idx = match line_starts.binary_search(&off) {
                Ok(i) => i,
                Err(i) => i.saturating_sub(1),
            };
            let col = clamp_char_boundary(&buffer.lines[idx], off.saturating_sub(line_starts[idx]));
            TextCoord::new(idx, col)
        };
        for (start, end) in spans {
            self.matches
                .push(TextRange::new(offset_to_coord(start), offset_to_coord(end)));
        }
    }
}

// ---------------------------------------------------------------------------
// Exhaustive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- LineEnding, TextCoord, TextRange ------------------------------------

    #[test]
    fn line_ending_detection_and_formatting() {
        assert_eq!(LineEnding::detect(""), LineEnding::Lf);
        assert_eq!(LineEnding::detect("hello"), LineEnding::Lf);
        assert_eq!(LineEnding::detect("a\nb\r\nc"), LineEnding::Lf);
        assert_eq!(LineEnding::detect("a\r\nb\nc"), LineEnding::CrLf);
        assert_eq!(LineEnding::Lf.as_str(), "\n");
        assert_eq!(LineEnding::CrLf.as_str(), "\r\n");
        assert_eq!(LineEnding::Lf.len(), 1);
        assert_eq!(LineEnding::CrLf.len(), 2);
        assert_eq!(format!("{}", LineEnding::Lf), "LF");
        assert_eq!(format!("{}", LineEnding::CrLf), "CRLF");
    }

    #[test]
    fn text_coord_ordering_and_display() {
        let a = TextCoord::new(0, 5);
        let b = TextCoord::new(1, 0);
        let c = TextCoord::new(1, 3);
        assert!(TextCoord::ZERO.is_zero());
        assert!(!a.is_zero());
        assert!(a < b && b < c);
        assert_eq!(a.with_col_offset(2), TextCoord::new(0, 7));
        assert_eq!(a.with_col_offset(-10), TextCoord::new(0, 0));
        assert_eq!(a.format_one_based(), "1:6");
        assert_eq!(format!("{c}"), "1:3");
    }

    #[test]
    fn text_range_operations() {
        let rev = TextRange::new(TextCoord::new(2, 4), TextCoord::new(1, 2));
        assert_eq!(
            rev.normalized(),
            TextRange::new(TextCoord::new(1, 2), TextCoord::new(2, 4))
        );
        let a = TextRange::new(TextCoord::new(0, 2), TextCoord::new(0, 6));
        let b = TextRange::new(TextCoord::new(0, 4), TextCoord::new(0, 9));
        let c = TextRange::new(TextCoord::new(0, 6), TextCoord::new(0, 8));
        assert!(a.contains(TextCoord::new(0, 2)));
        assert!(a.contains(TextCoord::new(0, 5)));
        assert!(!a.contains(TextCoord::new(0, 6)));
        assert!(a.contains_inclusive(TextCoord::new(0, 6)));
        assert!(a.overlaps(b));
        assert!(!a.overlaps(c));
        assert!(a.touches_or_overlaps(c));
        assert_eq!(
            a.union(b),
            TextRange::new(TextCoord::new(0, 2), TextCoord::new(0, 9))
        );
        assert_eq!(
            a.intersect(b),
            Some(TextRange::new(TextCoord::new(0, 4), TextCoord::new(0, 6)))
        );
        assert_eq!(
            a.intersect(TextRange::new(TextCoord::new(1, 0), TextCoord::new(1, 2))),
            None
        );
        let empty = TextRange::empty_at(TextCoord::new(0, 4));
        assert!(empty.is_empty());
        assert!(a.overlaps(empty));
        assert!(empty.overlaps(a));
    }

    // -- UTF-8 & tab helpers -------------------------------------------------

    #[test]
    fn utf8_boundary_and_column_conversions() {
        let s = "aé中🦀z";
        // byte layout: 'a'(0..1), 'é'(1..3), '中'(3..6), '🦀'(6..10), 'z'(10..11)
        assert_eq!(clamp_char_boundary(s, 2), 1);
        assert_eq!(clamp_char_boundary(s, 5), 3);
        assert_eq!(clamp_char_boundary(s, 9), 6);
        assert_eq!(clamp_char_boundary(s, 99), 11);
        assert_eq!(prev_char_boundary(s, 10), 6);
        assert_eq!(prev_char_boundary(s, 6), 3);
        assert_eq!(prev_char_boundary(s, 0), 0);
        assert_eq!(next_char_boundary(s, 1), 3);
        assert_eq!(next_char_boundary(s, 6), 10);
        assert_eq!(next_char_boundary(s, 11), 11);
        assert_eq!(byte_to_char_col(s, 6), 3);
        assert_eq!(char_to_byte_col(s, 4), 10);
    }

    #[test]
    fn tab_expansion_and_collapsing() {
        assert_eq!(expand_tabs("\ta\tb", 4), "    a   b");
        assert_eq!(expand_tabs("ab\tc", 4), "ab  c");
        assert_eq!(expand_tabs_from_col("\tx", 2, 4), "  x");
        assert_eq!(byte_to_visual_col("\ta", 0, 4), 0);
        assert_eq!(byte_to_visual_col("\ta", 1, 4), 4);
        assert_eq!(byte_to_visual_col("ab\tc", 3, 4), 4);
        assert_eq!(visual_to_byte_col("\ta", 2, 4), 0);
        assert_eq!(visual_to_byte_col("\ta", 4, 4), 1);
        assert_eq!(collapse_leading_spaces_to_tabs("      fn foo()", 4), "\t  fn foo()");
        assert_eq!(collapse_leading_spaces_to_tabs("        x", 4), "\t\tx");
    }

    #[test]
    fn split_and_roundtrip_line_endings() {
        let lf = "one\ntwo\nthree\n";
        let (lines, ending) = split_lines_preserving_empty(lf);
        assert_eq!(ending, LineEnding::Lf);
        assert_eq!(lines, vec!["one", "two", "three", ""]);
        let buf = CodeBuffer::from_text(lf);
        assert_eq!(buf.to_text(), lf);

        let crlf = "alpha\r\nbeta\r\n";
        let buf2 = CodeBuffer::from_text(crlf);
        assert_eq!(buf2.line_ending(), LineEnding::CrLf);
        assert_eq!(buf2.line_count(), 3);
        assert_eq!(buf2.to_text(), crlf);
        assert_eq!(buf2.to_text_with_ending(LineEnding::Lf), "alpha\nbeta\n");
    }

    // -- Basic CodeBuffer editing & offsets ----------------------------------

    #[test]
    fn empty_buffer_invariants() {
        let buf = CodeBuffer::new();
        assert_eq!(buf.line_count(), 1);
        assert!(buf.is_empty());
        assert_eq!(buf.cursor_pos(), TextCoord::ZERO);
        assert_eq!(buf.end_coord(), TextCoord::ZERO);
        assert!(!buf.is_modified());
        assert!(!buf.can_undo());
        assert!(!buf.can_redo());
        assert_eq!(buf.total_bytes(), 0);
        assert_eq!(buf.total_chars(), 0);
    }

    #[test]
    fn insert_delete_replace_utf8_safe() {
        let mut buf = CodeBuffer::from_text("héllo 🌍");
        // Insert inside multibyte byte index -> clamps down safely to char boundary.
        let end = buf.insert_at(TextCoord::new(0, 2), "X");
        assert_eq!(buf.line(0), Some("hXéllo 🌍"));
        assert_eq!(end, TextCoord::new(0, 2));

        // Multi-line insert and extract.
        let end2 = buf.insert_at(TextCoord::new(0, 1), "1\n22\n3");
        assert_eq!(buf.line_count(), 3);
        assert_eq!(end2, TextCoord::new(2, 1));
        assert_eq!(
            buf.get_text_range(TextRange::new(TextCoord::new(0, 1), end2)),
            "1\n22\n3"
        );

        // Multi-line delete returns exact removed text.
        let removed = buf.delete_range(TextRange::new(TextCoord::new(0, 1), end2));
        assert_eq!(removed, "1\n22\n3");
        assert_eq!(buf.to_text(), "hXéllo 🌍");

        // Replace single-line span.
        let r_end = buf.replace_range(
            TextRange::new(TextCoord::new(0, 1), TextCoord::new(0, 4)),
            "e",
        );
        assert_eq!(r_end, TextCoord::new(0, 2));
        assert_eq!(buf.to_text(), "hello 🌍");
    }

    #[test]
    fn coord_byte_offset_roundtrip_crlf() {
        let buf = CodeBuffer::from_text("ab\r\ncdé\r\nf");
        assert_eq!(buf.line_ending(), LineEnding::CrLf);
        let c = TextCoord::new(1, 3); // after "cd" (1 byte 'c', 1 byte 'd') -> 'é' starts at 2
        let clamped = buf.clamp_coord(c);
        assert_eq!(clamped, TextCoord::new(1, 2));
        let off = buf.coord_to_byte_offset(clamped);
        assert_eq!(off, 6); // "ab\r\n" (4) + "cd" (2)
        assert_eq!(buf.byte_offset_to_coord(off), clamped);
        // Inside "\r\n" clamps to end of preceding line.
        assert_eq!(buf.byte_offset_to_coord(3), TextCoord::new(0, 2));
    }

    #[test]
    fn word_navigation_and_selection() {
        let mut buf = CodeBuffer::from_text("fn foo_bar(baz: usize)");
        assert_eq!(buf.step_word_right(TextCoord::new(0, 0)), TextCoord::new(0, 3));
        assert_eq!(buf.step_word_right(TextCoord::new(0, 3)), TextCoord::new(0, 10));
        assert_eq!(buf.step_word_left(TextCoord::new(0, 10)), TextCoord::new(0, 3));
        assert!(buf.select_word_at(TextCoord::new(0, 6)));
        assert_eq!(buf.get_selected_text(), "foo_bar");
        // Col 10 touches the end of "foo_bar" (before '(').
        assert!(buf.select_word_at(TextCoord::new(0, 10)));
        assert_eq!(buf.get_selected_text(), "foo_bar");
        // Col 15 is whitespace after ':' with no adjacent word character.
        assert!(!buf.select_word_at(TextCoord::new(0, 15)));
    }

    // -- Auto-indent, smart braces, tabs, comments ---------------------------

    #[test]
    fn auto_indent_and_smart_brace_split() {
        let mut buf = CodeBuffer::from_text("    if ok {}");
        buf.set_cursor(TextCoord::new(0, 11)); // between '{' and '}'
        buf.insert_newline();
        assert_eq!(buf.line_count(), 3);
        assert_eq!(buf.line(0), Some("    if ok {"));
        assert_eq!(buf.line(1), Some("        "));
        assert_eq!(buf.line(2), Some("    }"));
        assert_eq!(buf.cursor_pos(), TextCoord::new(1, 8));
    }

    #[test]
    fn smart_closing_brace_dedents() {
        let mut buf = CodeBuffer::from_text("fn main() {\n    ");
        buf.set_cursor(TextCoord::new(1, 4));
        buf.insert_char('}');
        assert_eq!(buf.line(1), Some("}"));
        assert_eq!(buf.cursor_pos(), TextCoord::new(1, 1));
    }

    #[test]
    fn tab_indent_dedent_and_expand_all() {
        let mut buf = CodeBuffer::from_text("a\nb\nc");
        buf.set_selection(TextRange::new(TextCoord::new(0, 0), TextCoord::new(1, 1)));
        buf.insert_tab(); // multi-line selection triggers line indent
        assert_eq!(buf.to_text(), "    a\n    b\nc");
        buf.dedent_selected_lines();
        assert_eq!(buf.to_text(), "a\nb\nc");

        buf.set_text("\tfoo\n  \tbar");
        buf.set_cursor(TextCoord::new(0, 2)); // after "\tf"
        buf.expand_all_tabs();
        assert_eq!(buf.line(0), Some("    foo"));
        assert_eq!(buf.line(1), Some("    bar"));
        assert_eq!(buf.cursor_pos(), TextCoord::new(0, 5));

        buf.convert_leading_spaces_to_tabs();
        assert_eq!(buf.line(0), Some("\tfoo"));
        assert_eq!(buf.line(1), Some("\tbar"));
    }

    #[test]
    fn toggle_comment_and_line_ops() {
        let mut buf = CodeBuffer::from_text("  let a = 1;\n  let b = 2;\nlet c = 3;");
        buf.set_selection(TextRange::new(TextCoord::new(0, 2), TextCoord::new(1, 5)));
        buf.toggle_line_comment("//");
        assert_eq!(buf.line(0), Some("  // let a = 1;"));
        assert_eq!(buf.line(1), Some("  // let b = 2;"));
        buf.toggle_line_comment("//");
        assert_eq!(buf.line(0), Some("  let a = 1;"));
        assert_eq!(buf.line(1), Some("  let b = 2;"));

        assert!(buf.move_lines_down());
        assert_eq!(buf.line(0), Some("let c = 3;"));
        assert_eq!(buf.line(1), Some("  let a = 1;"));
        assert_eq!(buf.line(2), Some("  let b = 2;"));
        assert!(buf.move_lines_up());
        assert_eq!(buf.line(0), Some("  let a = 1;"));

        buf.set_cursor(TextCoord::new(0, 0));
        buf.duplicate_line();
        assert_eq!(buf.line_count(), 4);
        assert_eq!(buf.line(0), buf.line(1));
        buf.delete_line();
        assert_eq!(buf.line_count(), 3);
    }

    // -- Bracket matching ----------------------------------------------------

    #[test]
    fn bracket_matching_nested_and_unmatched() {
        let src = "fn f(a: [i32; 2]) {\n    let x = (1 + [2 * (3)]);\n}";
        let buf = CodeBuffer::from_text(src);

        // Outer braces across multiple lines.
        let m = buf
            .find_matching_bracket(TextCoord::new(0, 18))
            .expect("should match '{'");
        assert_eq!(m.open, TextCoord::new(0, 18));
        assert_eq!(m.close, TextCoord::new(2, 0));
        assert_eq!(m.open_char, '{');
        assert_eq!(m.close_char, '}');

        // Cursor just after ')' matches backward.
        let m2 = buf
            .find_matching_bracket(TextCoord::new(0, 17))
            .expect("should match ')' before cursor");
        assert_eq!(m2.open, TextCoord::new(0, 4));
        assert_eq!(m2.close, TextCoord::new(0, 16));

        // Enclosing '[' around '3'.
        let enc = buf
            .find_enclosing_brackets(TextCoord::new(1, 21), '[')
            .expect("should find enclosing '['");
        assert_eq!(enc.open, TextCoord::new(1, 17));
        assert_eq!(enc.close, TextCoord::new(1, 25));

        // Non-bracket position.
        assert_eq!(
            buf.match_bracket_at(TextCoord::new(0, 0)),
            BracketOutcome::NotABracket
        );

        // Unmatched bracket reporting.
        let bad = CodeBuffer::from_text("({[})");
        let unm = bad.find_all_unmatched_brackets();
        assert!(!unm.is_empty());
        let bad2 = CodeBuffer::from_text("((a)");
        assert_eq!(
            bad2.match_bracket_at(TextCoord::new(0, 0)),
            BracketOutcome::Unmatched {
                pos: TextCoord::new(0, 0),
                ch: '('
            }
        );
        assert_eq!(
            bad2.find_all_unmatched_brackets(),
            vec![(TextCoord::new(0, 0), '(')]
        );
    }

    // -- Multi-cursor editing ------------------------------------------------

    #[test]
    fn multi_cursor_insert_backspace_and_same_line_shift() {
        let mut buf = CodeBuffer::from_text("aa bb cc");
        buf.set_cursor(TextCoord::new(0, 2));
        buf.add_cursor(TextCoord::new(0, 5));
        buf.add_cursor(TextCoord::new(0, 8));
        assert_eq!(buf.cursor_count(), 3);

        buf.insert_text("!");
        assert_eq!(buf.to_text(), "aa! bb! cc!");
        assert_eq!(buf.cursors()[0].head, TextCoord::new(0, 3));
        assert_eq!(buf.cursors()[1].head, TextCoord::new(0, 7));
        assert_eq!(buf.cursors()[2].head, TextCoord::new(0, 11));

        buf.backspace();
        assert_eq!(buf.to_text(), "aa bb cc");
        assert_eq!(buf.cursors()[0].head, TextCoord::new(0, 2));
        assert_eq!(buf.cursors()[1].head, TextCoord::new(0, 5));
        assert_eq!(buf.cursors()[2].head, TextCoord::new(0, 8));
    }

    #[test]
    fn multi_cursor_add_above_below_and_next_occurrence() {
        let mut buf = CodeBuffer::from_text("foo = 1\nfoo = 2\nfoo = 3");
        buf.set_cursor(TextCoord::new(0, 0));
        assert!(buf.add_cursor_below());
        assert!(buf.add_cursor_below());
        assert!(!buf.add_cursor_below());
        assert_eq!(buf.cursor_count(), 3);
        buf.insert_text("let ");
        assert_eq!(buf.to_text(), "let foo = 1\nlet foo = 2\nlet foo = 3");

        buf.clear_secondary_cursors();
        assert_eq!(buf.cursor_count(), 1);
        buf.set_cursor(TextCoord::new(0, 5));
        assert!(buf.add_next_occurrence(true)); // selects "foo" on line 0
        assert!(buf.add_next_occurrence(true)); // adds "foo" on line 1
        assert!(buf.add_next_occurrence(true)); // adds "foo" on line 2
        assert!(!buf.add_next_occurrence(true)); // all selected
        assert_eq!(buf.cursor_count(), 3);
        buf.insert_text("bar");
        assert_eq!(buf.to_text(), "let bar = 1\nlet bar = 2\nlet bar = 3");
    }

    #[test]
    fn multi_cursor_overlap_merging() {
        let mut buf = CodeBuffer::from_text("abcdef");
        buf.set_selection(TextRange::new(TextCoord::new(0, 1), TextCoord::new(0, 4)));
        buf.add_cursor_with_selection(TextCoord::new(0, 3), TextCoord::new(0, 5));
        assert_eq!(buf.cursor_count(), 1);
        assert_eq!(buf.get_selected_text(), "bcde");
    }

    // -- Undo / Redo snapshots -----------------------------------------------

    #[test]
    fn undo_redo_and_grouping() {
        let mut buf = CodeBuffer::from_text("start");
        let start_ver = buf.version();
        assert!(!buf.is_modified());

        buf.set_cursor(TextCoord::new(0, 5));
        buf.insert_text(" one");
        buf.insert_text(" two");
        assert_eq!(buf.to_text(), "start one two");
        assert_eq!(buf.undo_count(), 2);
        assert!(buf.is_modified());

        assert!(buf.undo());
        assert_eq!(buf.to_text(), "start one");
        assert!(buf.can_redo());

        assert!(buf.undo());
        assert_eq!(buf.to_text(), "start");
        assert_eq!(buf.version(), start_ver);
        assert!(!buf.is_modified());

        assert!(buf.redo());
        assert_eq!(buf.to_text(), "start one");

        // Grouped edits undo as one atomic step.
        buf.begin_undo_group();
        buf.insert_text(" A");
        buf.insert_text(" B");
        buf.insert_text(" C");
        buf.end_undo_group();
        assert_eq!(buf.to_text(), "start one A B C");
        assert_eq!(buf.undo_count(), 2);
        assert!(buf.undo());
        assert_eq!(buf.to_text(), "start one");
    }

    #[test]
    fn undo_limit_eviction() {
        let mut buf = CodeBuffer::from_text("").with_undo_limit(3);
        for ch in ['a', 'b', 'c', 'd', 'e'] {
            buf.insert_char(ch);
        }
        assert_eq!(buf.to_text(), "abcde");
        assert_eq!(buf.undo_count(), 3);
        assert!(buf.undo());
        assert!(buf.undo());
        assert!(buf.undo());
        assert!(!buf.undo());
        assert_eq!(buf.to_text(), "ab");
    }

    #[test]
    fn read_only_blocks_all_mutations() {
        let mut buf = CodeBuffer::from_text("locked");
        buf.set_read_only(true);
        buf.insert_text("x");
        buf.insert_char('y');
        buf.backspace();
        buf.delete_forward();
        buf.delete_line();
        buf.clear();
        assert_eq!(buf.to_text(), "locked");
        assert!(!buf.can_undo());
        let mut search = CodeSearchState::with_query("locked");
        search.set_replacement("open");
        assert_eq!(buf.replace_all(&mut search), 0);
        assert_eq!(buf.to_text(), "locked");
    }

    // -- Search & Replace ----------------------------------------------------

    #[test]
    fn search_case_whole_word_and_wrap() {
        let buf = CodeBuffer::from_text("Cat scatter CAT cat_dog cat\nDog cat");
        let mut s = CodeSearchState::with_query("cat");

        // Case-insensitive, substring matches.
        let all = s.find_all(&buf);
        assert_eq!(all.len(), 6);

        // Case-sensitive.
        s.set_case_sensitive(true);
        assert_eq!(s.find_all(&buf).len(), 4);

        // Whole word + case-sensitive -> excludes "scatter" and "cat_dog".
        s.set_whole_word(true);
        let ww = s.find_all(&buf).to_vec();
        assert_eq!(ww.len(), 2);
        assert_eq!(ww[0], TextRange::new(TextCoord::new(0, 24), TextCoord::new(0, 27)));
        assert_eq!(ww[1], TextRange::new(TextCoord::new(1, 4), TextCoord::new(1, 7)));

        // Wrap-around next/prev.
        assert_eq!(s.find_next(&buf, TextCoord::new(1, 5)), Some(ww[0]));
        assert_eq!(s.find_prev(&buf, TextCoord::new(0, 1)), Some(ww[1]));

        s.set_wrap_around(false);
        assert_eq!(s.find_next(&buf, TextCoord::new(1, 5)), None);
        assert_eq!(s.find_prev(&buf, TextCoord::new(0, 1)), None);
    }

    #[test]
    fn search_unicode_case_insensitive_safety() {
        let buf = CodeBuffer::from_text("Größen Straße İSTANBUL");
        let mut s = CodeSearchState::with_query("straße");
        s.set_case_sensitive(false);
        let hits = s.find_all(&buf);
        assert_eq!(hits.len(), 1);
        assert_eq!(buf.get_text_range(hits[0]), "Straße");

        // Ensure multi-byte expanding lowercase fold ('İ' -> "i\u{307}") never panics.
        s.set_query("istanbul");
        let _ = s.find_all(&buf);
    }

    #[test]
    fn replace_current_replace_all_and_select_all_matches() {
        let mut buf = CodeBuffer::from_text("foo 1 foo 2\nfoo 3");
        let mut s = CodeSearchState::with_query("foo");
        s.set_replacement("barbaz");

        let r1 = s.replace_current(&mut buf).expect("should replace first");
        assert_eq!(buf.get_text_range(r1), "barbaz");
        assert_eq!(buf.to_text(), "barbaz 1 foo 2\nfoo 3");

        let count = s.replace_all(&mut buf);
        assert_eq!(count, 2);
        assert_eq!(buf.to_text(), "barbaz 1 barbaz 2\nbarbaz 3");

        // Single undo reverts replace_all cleanly.
        assert!(buf.undo());
        assert_eq!(buf.to_text(), "barbaz 1 foo 2\nfoo 3");
        assert!(buf.undo());
        assert_eq!(buf.to_text(), "foo 1 foo 2\nfoo 3");

        // Select all matches as multi-cursors.
        let n = s.select_all_matches_as_cursors(&mut buf);
        assert_eq!(n, 3);
        buf.insert_text("qux");
        assert_eq!(buf.to_text(), "qux 1 qux 2\nqux 3");
    }

    #[test]
    fn search_multiline_query_and_in_range() {
        let buf = CodeBuffer::from_text("a\nb\nc\na\nb");
        let mut s = CodeSearchState::with_query("a\nb");
        let hits = s.find_all(&buf);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0], TextRange::new(TextCoord::new(0, 0), TextCoord::new(1, 1)));
        assert_eq!(hits[1], TextRange::new(TextCoord::new(3, 0), TextCoord::new(4, 1)));

        s.set_query("b");
        let sub = s.find_in_range(
            &buf,
            TextRange::new(TextCoord::new(0, 0), TextCoord::new(2, 1)),
        );
        assert_eq!(sub.len(), 1);
        assert_eq!(sub[0], TextRange::new(TextCoord::new(1, 0), TextCoord::new(1, 1)));
    }

    #[test]
    fn trim_trailing_whitespace_and_delete_words() {
        let mut buf = CodeBuffer::from_text("alpha   \nbeta\t \n");
        let removed = buf.trim_trailing_whitespace();
        assert_eq!(removed, 5);
        assert_eq!(buf.to_text(), "alpha\nbeta\n");

        buf.set_cursor(TextCoord::new(0, 5));
        buf.delete_word_left();
        assert_eq!(buf.line(0), Some(""));

        buf.set_cursor(TextCoord::new(1, 0));
        buf.delete_word_right();
        assert_eq!(buf.line(1), Some(""));
    }

    #[test]
    fn backspace_smart_tab_stops_and_forward_delete() {
        let mut buf = CodeBuffer::from_text("      x");
        buf.set_cursor(TextCoord::new(0, 6));
        buf.backspace(); // snaps from col 6 -> 4
        assert_eq!(buf.to_text(), "    x");
        assert_eq!(buf.cursor_pos(), TextCoord::new(0, 4));
        buf.backspace(); // snaps from col 4 -> 0
        assert_eq!(buf.to_text(), "x");
        buf.delete_forward();
        assert_eq!(buf.to_text(), "");
        buf.delete_forward(); // no-op on empty
        assert!(buf.is_empty());
    }
}
