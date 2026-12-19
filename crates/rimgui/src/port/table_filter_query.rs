// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Zero-allocation structured table filter DSL parser and evaluator.
//!
//! Compiles human-readable filter queries directly into fixed-capacity inline
//! storage referencing slices of the original query string—performing zero heap
//! allocations during both parsing and row evaluation.
//!
//! # Supported Grammar
//!
//! ```text
//! query        := ws? (clause (or_op clause)*)? ws? EOF
//! or_op        := "OR" | "or" | "||" | "|"
//! clause       := term (and_op? term)*
//! and_op       := "AND" | "and" | "&&"
//! term         := ("-" | "!")? (column_term | text_term)
//! column_term  := ident op value_or_range
//! op           := ":" | "==" | "=" | "!=" | ">=" | "<=" | ">" | "<"
//! value        := quoted_str | unquoted_value
//! range        := number ".." number        (inclusive [min, max], min <= max)
//! text_term    := quoted_str | unquoted_word
//! ```
//!
//! # Precedence & Semantics
//!
//! - **AND** binds tighter than **OR**: `a b OR c d` evaluates as
//!   `(a AND b) OR (c AND d)`.
//! - Whitespace between terms implies **AND** (`status:open prio>=2`).
//! - Keywords `AND` and `OR` are ASCII case-insensitive and only act as
//!   operators when standalone (not inside quotes, not part of a longer word
//!   like `android` or `order`, and not immediately followed by a column
//!   operator like `or:true`).
//! - Empty or whitespace-only queries match every row.
//! - Free-text terms (`error`, `-debug`, `"fatal error"`) perform ASCII
//!   case-insensitive substring search across all searchable columns.
//! - Column text matching uses `:` for substring containment (`col:val`) and
//!   `=` / `==` / `!=` for exact ASCII case-insensitive equality.
//! - Column numeric comparisons support `>`, `>=`, `<`, `<=`, `=`, `==`, `!=`,
//!   and inclusive numeric ranges `col=a..b` (and `col!=a..b`).
//! - Quoted strings support both `"..."` and `'...'` with escapes `\"`, `\'`,
//!   `\\`, `\n`, `\r`, `\t`, and `\0`, decoded on the fly with zero allocation.
//! - Identifiers for unquoted column names must start with ASCII `[A-Za-z_]`
//!   and may continue with `[A-Za-z0-9_.-]`. This keeps timestamps like `12:30`
//!   as free-text terms; quote column names containing spaces or leading digits
//!   (e.g., `"first name":Alice`, `"2024":sales`).
//! - Optional horizontal/vertical whitespace is allowed around column operators
//!   (`price >= 100`, `status: open`).
//! - Leading `-` or `!` negates any term. Negative numbers inside numeric
//!   comparisons or ranges (`temp>-5`, `temp=-20.5..-5`) are parsed as signed
//!   numbers rather than negation.
//!
//! # Non-Finite Numbers & Missing Columns
//!
//! - Non-finite numbers (`NaN`, `inf`, `-inf`) are rejected in query literals.
//! - When evaluating a row cell whose numeric value is `NaN`, all numeric
//!   comparisons and ranges evaluate to `false` (before any outer `-`/`!`
//!   negation).
//! - Positive column terms against a column that does not exist in the row
//!   schema return `false`; negated column terms (`-col:val`, `-col>10`) return
//!   `true` (standard boolean negation `!(match)`).

use core::fmt;
use core::iter::FusedIterator;
use core::str;

/// Maximum total number of [`FilterTerm`]s stored inline in a
/// [`TableFilterQuery`].
pub const MAX_TERMS: usize = 64;

/// Maximum number of OR-separated conjunction clauses stored inline in a
/// [`TableFilterQuery`].
pub const MAX_CLAUSES: usize = 16;

const EMPTY_QUERY_STR: QueryStr<'static> = QueryStr {
    raw: "",
    escaped: false,
};

const EMPTY_TERM: FilterTerm<'static> = FilterTerm::Text {
    value: EMPTY_QUERY_STR,
    negated: false,
};

const EMPTY_CLAUSE_SPAN: ClauseSpan = ClauseSpan { start: 0, len: 0 };

// ---------------------------------------------------------------------------
// Character classification & zero-alloc byte matching helpers
// ---------------------------------------------------------------------------

#[inline]
const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
const fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.'
}

#[inline]
const fn is_term_separator_start(bytes: &[u8], pos: usize) -> bool {
    if pos >= bytes.len() {
        return true;
    }
    let b = bytes[pos];
    if b.is_ascii_whitespace() || b == b'|' {
        return true;
    }
    b == b'&' && pos + 1 < bytes.len() && bytes[pos + 1] == b'&'
}

#[inline]
const fn needs_quoting_byte(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'"' | b'\'' | b'\\' | b'|' | b'&' | b':' | b'=' | b'<' | b'>' | b'!' | b'\0'
        )
}

#[inline]
const fn decode_escape_byte(b: u8) -> Option<u8> {
    match b {
        b'"' => Some(b'"'),
        b'\'' => Some(b'\''),
        b'\\' => Some(b'\\'),
        b'n' => Some(b'\n'),
        b'r' => Some(b'\r'),
        b't' => Some(b'\t'),
        b'0' => Some(b'\0'),
        _ => None,
    }
}

/// Zero-allocation ASCII case-insensitive substring search over raw byte
/// slices.
///
/// Folds ASCII letters (`A..=Z` -> `a..=z`) and compares non-ASCII bytes
/// verbatim. Returns the byte offset of the first match, or `None` if `needle`
/// is empty, longer than `haystack`, or not present.
#[inline]
pub fn str_istr_ascii(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0].to_ascii_lowercase();
    let tail = &needle[1..];
    let last_start = haystack.len() - needle.len();
    let mut i = 0;
    while i <= last_start {
        if haystack[i].to_ascii_lowercase() == first
            && haystack[i + 1..i + 1 + tail.len()].eq_ignore_ascii_case(tail)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Strictly validates and parses a finite decimal or scientific-notation `f64`.
///
/// Accepts `[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?`. Rejects empty strings,
/// whitespace, underscores, `NaN`, `inf`, `infinity`, and overflowing literals.
fn parse_query_number(s: &str) -> Option<f64> {
    if !is_strict_decimal_syntax(s.as_bytes()) {
        return None;
    }
    let val = s.parse::<f64>().ok()?;
    if val.is_finite() { Some(val) } else { None }
}

/// Parses a finite numeric value from a table cell string, trimming surrounding
/// ASCII whitespace first.
///
/// Accepts standard decimal and scientific notation
/// (`[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?`). Rejects `NaN`, `inf`, and
/// trailing junk.
#[inline]
pub fn parse_numeric_value(s: &str) -> Option<f64> {
    parse_query_number(s.trim_ascii())
}

/// Validates `[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?` without allocating.
fn is_strict_decimal_syntax(bytes: &[u8]) -> bool {
    let len = bytes.len();
    if len == 0 {
        return false;
    }
    let mut i = 0;
    if bytes[i] == b'+' || bytes[i] == b'-' {
        i += 1;
        if i >= len {
            return false;
        }
    }

    let mut int_digits = 0usize;
    while i < len && bytes[i].is_ascii_digit() {
        int_digits += 1;
        i += 1;
    }

    let mut frac_digits = 0usize;
    if i < len && bytes[i] == b'.' {
        i += 1;
        while i < len && bytes[i].is_ascii_digit() {
            frac_digits += 1;
            i += 1;
        }
    }

    if int_digits == 0 && frac_digits == 0 {
        return false;
    }

    if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut exp_digits = 0usize;
        while i < len && bytes[i].is_ascii_digit() {
            exp_digits += 1;
            i += 1;
        }
        if exp_digits == 0 {
            return false;
        }
    }

    i == len
}

// ---------------------------------------------------------------------------
// QueryStr & zero-alloc escape decoder
// ---------------------------------------------------------------------------

/// A borrowed string slice from the original query input that decodes escape
/// sequences on the fly with zero heap allocation.
///
/// For unquoted tokens and quoted strings without backslashes, [`raw`](Self::raw)
/// is already the exact decoded text and [`as_unescaped`](Self::as_unescaped)
/// returns `Some(raw)`. For quoted strings containing escapes (`\"`, `\'`,
/// `\\`, `\n`, `\r`, `\t`, `\0`), [`bytes`](Self::bytes),
/// [`eq_ignore_ascii_case`](Self::eq_ignore_ascii_case), and
/// [`is_contained_in_ignore_ascii_case`](Self::is_contained_in_ignore_ascii_case)
/// stream the decoded bytes directly.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct QueryStr<'a> {
    raw: &'a str,
    escaped: bool,
}

impl<'a> QueryStr<'a> {
    /// An empty, unescaped query string.
    pub const EMPTY: Self = EMPTY_QUERY_STR;

    /// Wraps a raw unescaped string slice.
    #[inline]
    pub const fn new(raw: &'a str) -> Self {
        Self {
            raw,
            escaped: false,
        }
    }

    /// Wraps a slice known to come from inside a quoted string, recording
    /// whether it contains validated escape sequences.
    #[inline]
    pub const fn from_quoted(raw: &'a str, escaped: bool) -> Self {
        Self { raw, escaped }
    }

    /// Returns the raw backing slice (without surrounding quotes).
    #[inline]
    pub const fn raw(self) -> &'a str {
        self.raw
    }

    /// Returns `true` if the backing slice contains at least one escape
    /// sequence.
    #[inline]
    pub const fn has_escapes(self) -> bool {
        self.escaped
    }

    /// Returns `true` if this string decodes to zero bytes.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.raw.is_empty()
    }

    /// Returns `Some(raw)` when there are no escape sequences to decode.
    #[inline]
    pub const fn as_unescaped(self) -> Option<&'a str> {
        if self.escaped { None } else { Some(self.raw) }
    }

    /// Returns a zero-allocation iterator over the decoded UTF-8 bytes.
    #[inline]
    pub fn bytes(self) -> UnescapedBytes<'a> {
        UnescapedBytes {
            bytes: self.raw.as_bytes(),
            pos: 0,
            escaped: self.escaped,
        }
    }

    /// Computes the exact byte length after decoding escape sequences.
    #[inline]
    pub fn decoded_len(self) -> usize {
        if !self.escaped {
            return self.raw.len();
        }
        let raw = self.raw.as_bytes();
        let mut i = 0;
        let mut count = 0;
        while i < raw.len() {
            if raw[i] == b'\\' && i + 1 < raw.len() {
                i += 2;
            } else {
                i += 1;
            }
            count += 1;
        }
        count
    }

    /// Zero-allocation exact equality comparison (ASCII case-insensitive).
    #[inline]
    pub fn eq_ignore_ascii_case(self, other: &str) -> bool {
        if !self.escaped {
            return self.raw.eq_ignore_ascii_case(other);
        }
        let mut a = self.bytes();
        let mut b = other.bytes();
        loop {
            match (a.next(), b.next()) {
                (Some(x), Some(y)) => {
                    if x.to_ascii_lowercase() != y.to_ascii_lowercase() {
                        return false;
                    }
                }
                (None, None) => return true,
                _ => return false,
            }
        }
    }

    /// Zero-allocation exact equality comparison against another [`QueryStr`]
    /// (ASCII case-insensitive).
    #[inline]
    pub fn eq_query_str_ignore_ascii_case(self, other: QueryStr<'_>) -> bool {
        if !self.escaped && !other.escaped {
            return self.raw.eq_ignore_ascii_case(other.raw);
        }
        let mut a = self.bytes();
        let mut b = other.bytes();
        loop {
            match (a.next(), b.next()) {
                (Some(x), Some(y)) => {
                    if x.to_ascii_lowercase() != y.to_ascii_lowercase() {
                        return false;
                    }
                }
                (None, None) => return true,
                _ => return false,
            }
        }
    }

    /// Returns `true` if the decoded value occurs anywhere inside `haystack`
    /// using ASCII case-insensitive matching.
    ///
    /// An empty needle matches every haystack (consistent with
    /// `str::contains("") == true`).
    #[inline]
    pub fn is_contained_in_ignore_ascii_case(self, haystack: &str) -> bool {
        if self.raw.is_empty() {
            return true;
        }
        if !self.escaped {
            return str_istr_ascii(haystack.as_bytes(), self.raw.as_bytes()).is_some();
        }
        let h = haystack.as_bytes();
        let needle_len = self.decoded_len();
        if needle_len == 0 {
            return true;
        }
        if needle_len > h.len() {
            return false;
        }
        let last_start = h.len() - needle_len;
        let mut start = 0;
        while start <= last_start {
            let mut it = self.bytes();
            let mut matched = true;
            let mut offset = 0;
            while let Some(nb) = it.next() {
                if h[start + offset].to_ascii_lowercase() != nb.to_ascii_lowercase() {
                    matched = false;
                    break;
                }
                offset += 1;
            }
            if matched {
                return true;
            }
            start += 1;
        }
        false
    }

    /// Copies the decoded UTF-8 string into a caller-provided stack buffer.
    ///
    /// Returns `None` if `buf` is smaller than [`decoded_len`](Self::decoded_len)
    /// or if invalid UTF-8 is somehow encountered.
    pub fn copy_to_buf<'b>(self, buf: &'b mut [u8]) -> Option<&'b str> {
        let mut written = 0;
        for b in self.bytes() {
            if written >= buf.len() {
                return None;
            }
            buf[written] = b;
            written += 1;
        }
        str::from_utf8(&buf[..written]).ok()
    }

    /// Writes the decoded string verbatim to `f`.
    pub fn write_unescaped(self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.escaped {
            return f.write_str(self.raw);
        }
        let raw = self.raw.as_bytes();
        let mut i = 0;
        let mut chunk_start = 0;
        while i < raw.len() {
            if raw[i] == b'\\' && i + 1 < raw.len() {
                if chunk_start < i {
                    let seg = str::from_utf8(&raw[chunk_start..i]).map_err(|_| fmt::Error)?;
                    f.write_str(seg)?;
                }
                let decoded = decode_escape_byte(raw[i + 1]).ok_or(fmt::Error)?;
                let single = [decoded];
                let ch = str::from_utf8(&single).map_err(|_| fmt::Error)?;
                f.write_str(ch)?;
                i += 2;
                chunk_start = i;
            } else {
                i += 1;
            }
        }
        if chunk_start < raw.len() {
            let seg = str::from_utf8(&raw[chunk_start..]).map_err(|_| fmt::Error)?;
            f.write_str(seg)?;
        }
        Ok(())
    }
}

/// Safe UTF-8-aware DSL quoting writer that emits complete multi-byte
/// characters verbatim without ever splitting a UTF-8 sequence.
fn write_query_str_dsl(qs: QueryStr<'_>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let mut quote = qs.raw.is_empty();
    if !quote {
        for b in qs.bytes() {
            if needs_quoting_byte(b) {
                quote = true;
                break;
            }
        }
    }
    if !quote {
        return qs.write_unescaped(f);
    }

    f.write_str("\"")?;
    let raw = qs.raw.as_bytes();
    let mut i = 0;
    let mut chunk_start = 0;
    while i < raw.len() {
        let b = raw[i];
        if qs.escaped && b == b'\\' && i + 1 < raw.len() {
            if chunk_start < i {
                let seg = str::from_utf8(&raw[chunk_start..i]).map_err(|_| fmt::Error)?;
                f.write_str(seg)?;
            }
            let decoded = decode_escape_byte(raw[i + 1]).ok_or(fmt::Error)?;
            write_escaped_ascii_byte(decoded, f)?;
            i += 2;
            chunk_start = i;
        } else if matches!(b, b'"' | b'\\' | b'\n' | b'\r' | b'\t' | b'\0') {
            if chunk_start < i {
                let seg = str::from_utf8(&raw[chunk_start..i]).map_err(|_| fmt::Error)?;
                f.write_str(seg)?;
            }
            write_escaped_ascii_byte(b, f)?;
            i += 1;
            chunk_start = i;
        } else {
            i += 1;
        }
    }
    if chunk_start < raw.len() {
        let seg = str::from_utf8(&raw[chunk_start..]).map_err(|_| fmt::Error)?;
        f.write_str(seg)?;
    }
    f.write_str("\"")
}

#[inline]
fn write_escaped_ascii_byte(b: u8, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match b {
        b'"' => f.write_str("\\\""),
        b'\\' => f.write_str("\\\\"),
        b'\n' => f.write_str("\\n"),
        b'\r' => f.write_str("\\r"),
        b'\t' => f.write_str("\\t"),
        b'\0' => f.write_str("\\0"),
        other => {
            let single = [other];
            let s = str::from_utf8(&single).map_err(|_| fmt::Error)?;
            f.write_str(s)
        }
    }
}

impl fmt::Display for QueryStr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_unescaped(f)
    }
}

/// Zero-allocation iterator over the decoded UTF-8 bytes of a [`QueryStr`].
#[derive(Copy, Clone, Debug)]
pub struct UnescapedBytes<'a> {
    bytes: &'a [u8],
    pos: usize,
    escaped: bool,
}

impl Iterator for UnescapedBytes<'_> {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.bytes.len() {
            return None;
        }
        let b = self.bytes[self.pos];
        if self.escaped && b == b'\\' && self.pos + 1 < self.bytes.len() {
            let next = self.bytes[self.pos + 1];
            self.pos += 2;
            decode_escape_byte(next)
        } else {
            self.pos += 1;
            Some(b)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.bytes.len() - self.pos;
        if self.escaped {
            (remaining.div_ceil(2), Some(remaining))
        } else {
            (remaining, Some(remaining))
        }
    }
}

impl FusedIterator for UnescapedBytes<'_> {}

// ---------------------------------------------------------------------------
// Core DSL AST types
// ---------------------------------------------------------------------------

/// Numeric comparison operator used in column comparison predicates.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    /// Equality (`=` or `==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Strictly greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
}

impl CompareOp {
    /// Returns the canonical DSL operator token.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "=",
            Self::Ne => "!=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Lt => "<",
            Self::Le => "<=",
        }
    }

    /// Returns `true` if this operator orders values (`>`, `>=`, `<`, `<=`).
    #[inline]
    pub const fn is_ordering(self) -> bool {
        matches!(self, Self::Gt | Self::Ge | Self::Lt | Self::Le)
    }

    /// Returns `true` if this operator tests equality (`=` or `!=`).
    #[inline]
    pub const fn is_equality(self) -> bool {
        matches!(self, Self::Eq | Self::Ne)
    }

    /// Returns the logical complement of this operator for finite numbers.
    #[inline]
    pub const fn negate(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
        }
    }

    /// Evaluates `lhs <op> rhs` on `f64` values.
    ///
    /// Returns `false` if either operand is `NaN` so non-numeric/missing float
    /// values never unexpectedly match numeric table filters.
    #[inline]
    pub fn eval_f64(self, lhs: f64, rhs: f64) -> bool {
        if lhs.is_nan() || rhs.is_nan() {
            return false;
        }
        match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
        }
    }
}

impl fmt::Display for CompareOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Matching mode for column text predicates.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TextMatchMode {
    /// ASCII case-insensitive substring containment (`col:val`).
    Contains,
    /// ASCII case-insensitive full-string equality (`col=val`, `col==val`, `col!=val`).
    Equals,
}

impl TextMatchMode {
    /// Returns the canonical operator separator for this mode.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contains => ":",
            Self::Equals => "=",
        }
    }
}

/// A single atomic predicate inside a [`TableFilterQuery`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum FilterTerm<'a> {
    /// Free-text include (`foo`, `"foo bar"`) or exclude (`-foo`, `-"foo bar"`).
    ///
    /// Matches when any searchable column's text value contains `value`
    /// (ASCII case-insensitive).
    Text {
        /// Pattern text referencing the original query string.
        value: QueryStr<'a>,
        /// `true` when prefixed with `-` or `!`.
        negated: bool,
    },
    /// Column text predicate (`col:val`, `-col:val`, `col=val`, `col==val`, `col!=val`).
    ColumnText {
        /// Target column name.
        column: QueryStr<'a>,
        /// Substring containment or exact equality mode.
        mode: TextMatchMode,
        /// Pattern text referencing the original query string.
        value: QueryStr<'a>,
        /// `true` when prefixed with `-`/`!`, or written with `!=`.
        negated: bool,
    },
    /// Column numeric comparison (`col>num`, `col>=num`, `col<num`, `col<=num`,
    /// `col=num`, `col==num`, `col!=num`).
    ColumnCompare {
        /// Target column name.
        column: QueryStr<'a>,
        /// Comparison operator.
        op: CompareOp,
        /// Parsed finite numeric threshold.
        value: f64,
        /// Original raw literal slice (used as fallback for exact text equality
        /// on text-only cells when `op` is `Eq` or `Ne`).
        raw: QueryStr<'a>,
        /// `true` when prefixed with `-` or `!`.
        negated: bool,
    },
    /// Column inclusive numeric range (`col=a..b`, `-col=a..b`, `col!=a..b`).
    ColumnRange {
        /// Target column name.
        column: QueryStr<'a>,
        /// Inclusive lower bound (`min <= max`).
        min: f64,
        /// Inclusive upper bound (`min <= max`).
        max: f64,
        /// `true` when prefixed with `-`/`!`, or written with `!=`.
        negated: bool,
    },
}

impl<'a> FilterTerm<'a> {
    /// Returns `true` if this term is negated.
    #[inline]
    pub const fn is_negated(&self) -> bool {
        match *self {
            Self::Text { negated, .. }
            | Self::ColumnText { negated, .. }
            | Self::ColumnCompare { negated, .. }
            | Self::ColumnRange { negated, .. } => negated,
        }
    }

    /// Returns the targeted column name, or `None` for free-text terms.
    #[inline]
    pub const fn column(&self) -> Option<QueryStr<'a>> {
        match *self {
            Self::Text { .. } => None,
            Self::ColumnText { column, .. }
            | Self::ColumnCompare { column, .. }
            | Self::ColumnRange { column, .. } => Some(column),
        }
    }

    /// Returns `true` if this term performs a numeric comparison or range check.
    #[inline]
    pub const fn is_numeric(&self) -> bool {
        matches!(self, Self::ColumnCompare { .. } | Self::ColumnRange { .. })
    }

    /// Returns `true` if this term is an unqualified free-text include/exclude.
    #[inline]
    pub const fn is_free_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    /// Returns a copy of this term with its outer negation flag inverted.
    #[inline]
    pub const fn inverted(self) -> Self {
        match self {
            Self::Text { value, negated } => Self::Text {
                value,
                negated: !negated,
            },
            Self::ColumnText {
                column,
                mode,
                value,
                negated,
            } => Self::ColumnText {
                column,
                mode,
                value,
                negated: !negated,
            },
            Self::ColumnCompare {
                column,
                op,
                value,
                raw,
                negated,
            } => Self::ColumnCompare {
                column,
                op,
                value,
                raw,
                negated: !negated,
            },
            Self::ColumnRange {
                column,
                min,
                max,
                negated,
            } => Self::ColumnRange {
                column,
                min,
                max,
                negated: !negated,
            },
        }
    }

    /// Formats this term in canonical DSL syntax so that it round-trips cleanly
    /// through [`TableFilterQuery::parse`].
    pub fn write_dsl(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Text { value, negated } => {
                if negated {
                    f.write_str("-")?;
                }
                write_query_str_dsl(value, f)
            }
            Self::ColumnText {
                column,
                mode,
                value,
                negated,
            } => match (mode, negated) {
                (TextMatchMode::Equals, true) => {
                    write_query_str_dsl(column, f)?;
                    f.write_str("!=")?;
                    write_query_str_dsl(value, f)
                }
                (TextMatchMode::Contains, true) => {
                    f.write_str("-")?;
                    write_query_str_dsl(column, f)?;
                    f.write_str(":")?;
                    write_query_str_dsl(value, f)
                }
                (_, false) => {
                    write_query_str_dsl(column, f)?;
                    f.write_str(mode.as_str())?;
                    write_query_str_dsl(value, f)
                }
            },
            Self::ColumnCompare {
                column,
                op,
                raw,
                negated,
                ..
            } => {
                if negated {
                    f.write_str("-")?;
                }
                write_query_str_dsl(column, f)?;
                f.write_str(op.as_str())?;
                f.write_str(raw.raw())
            }
            Self::ColumnRange {
                column,
                min,
                max,
                negated,
            } => {
                if negated {
                    f.write_str("-")?;
                }
                write_query_str_dsl(column, f)?;
                write!(f, "={min}..{max}")
            }
        }
    }
}

impl fmt::Display for FilterTerm<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_dsl(f)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct ClauseSpan {
    start: usize,
    len: usize,
}

impl ClauseSpan {
    #[inline]
    const fn end(self) -> usize {
        self.start + self.len
    }
}

// ---------------------------------------------------------------------------
// Parse errors
// ---------------------------------------------------------------------------

/// Specific syntax or validation error reported by [`TableFilterQuery::parse`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QueryParseErrorKind {
    /// Opening quote (`"` or `'`) had no matching closing quote.
    UnterminatedQuote,
    /// Unsupported backslash escape sequence inside a quoted string.
    InvalidEscape,
    /// Negation prefix (`-` or `!`) was not followed by a term.
    EmptyNegation,
    /// Column operator (`:`, `=`, `!=`, `>`, `>=`, `<`, `<=`) appeared with no
    /// preceding column name.
    MissingColumn,
    /// Column operator was not followed by a value or range literal.
    MissingValue,
    /// Quoted column name was empty (e.g., `"":value`).
    EmptyColumnName,
    /// Numeric comparison operand could not be parsed as a finite `f64`.
    InvalidNumber,
    /// Numeric range literal (`a..b`) was malformed (missing bound, extra dots,
    /// or non-finite/non-numeric endpoint).
    InvalidRange,
    /// Numeric range had lower bound strictly greater than upper bound.
    InvertedRange,
    /// Expected a filter term after an operator.
    ExpectedTerm,
    /// Unexpected boolean operator (`AND`, `OR`, `&&`, `||`, `|`).
    UnexpectedOperator,
    /// Query exceeded [`MAX_TERMS`] total terms.
    TooManyTerms,
    /// Query exceeded [`MAX_CLAUSES`] OR-separated clauses.
    TooManyClauses,
    /// Unexpected token or malformed syntax.
    UnexpectedToken,
}

impl QueryParseErrorKind {
    /// Returns a concise, static human-readable description of this error kind.
    #[inline]
    pub const fn message(self) -> &'static str {
        match self {
            Self::UnterminatedQuote => "unterminated quoted string",
            Self::InvalidEscape => "invalid escape sequence in quoted string",
            Self::EmptyNegation => "negation prefix must be followed by a term",
            Self::MissingColumn => "column operator requires a column name",
            Self::MissingValue => "column operator requires a value",
            Self::EmptyColumnName => "column name cannot be empty",
            Self::InvalidNumber => "expected a finite numeric value",
            Self::InvalidRange => "malformed numeric range; expected min..max",
            Self::InvertedRange => "numeric range minimum exceeds maximum",
            Self::ExpectedTerm => "expected a filter term",
            Self::UnexpectedOperator => "unexpected boolean operator",
            Self::TooManyTerms => "query exceeds maximum number of terms",
            Self::TooManyClauses => "query exceeds maximum number of OR clauses",
            Self::UnexpectedToken => "unexpected token in filter query",
        }
    }
}

/// Zero-allocation error with exact byte span returned by
/// [`TableFilterQuery::parse`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct QueryParseError {
    /// Error category.
    pub kind: QueryParseErrorKind,
    /// Start byte offset into the original query input.
    pub offset: usize,
    /// Byte length of the offending span (may be `0` at EOF).
    pub len: usize,
}

impl QueryParseError {
    /// Constructs a new parse error spanning `[offset, offset + len)`.
    #[inline]
    pub const fn new(kind: QueryParseErrorKind, offset: usize, len: usize) -> Self {
        Self { kind, offset, len }
    }

    /// Returns the exclusive end byte offset of the offending span.
    #[inline]
    pub const fn end(self) -> usize {
        self.offset.saturating_add(self.len)
    }

    /// Returns the offending slice within `input`, clamping safely to empty if
    /// out of bounds or not on UTF-8 boundaries.
    #[inline]
    pub fn slice<'a>(self, input: &'a str) -> &'a str {
        input.get(self.offset..self.end()).unwrap_or("")
    }

    /// Returns a static human-readable message describing [`kind`](Self::kind).
    #[inline]
    pub const fn message(self) -> &'static str {
        self.kind.message()
    }
}

impl fmt::Display for QueryParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.kind.message(), self.offset)
    }
}

impl std::error::Error for QueryParseError {}

// ---------------------------------------------------------------------------
// RowFieldView trait & zero-alloc row adapters
// ---------------------------------------------------------------------------

/// Read-only, zero-allocation view over a single table row's fields.
///
/// Implement this trait on your row type (or lightweight wrapper borrowing a row
/// and table column schema) to evaluate any [`TableFilterQuery`] directly
/// without constructing intermediate maps or strings.
pub trait RowFieldView {
    /// Returns the total number of columns in this row.
    fn field_count(&self) -> usize;

    /// Returns the column identifier/header name for `col_index`, if in bounds.
    fn column_name(&self, col_index: usize) -> Option<&str>;

    /// Returns the text representation of the cell at `col_index`, if present.
    fn field_text(&self, col_index: usize) -> Option<&str>;

    /// Returns the numeric value of the cell at `col_index`, if numeric.
    ///
    /// By default, attempts to parse [`field_text`](Self::field_text) using
    /// [`parse_numeric_value`].
    fn field_number(&self, col_index: usize) -> Option<f64> {
        let text = self.field_text(col_index)?;
        parse_numeric_value(text)
    }

    /// Looks up the column index matching `name` (ASCII case-insensitive).
    ///
    /// Types with a static schema may override this for O(1) lookup.
    fn find_column(&self, name: &str) -> Option<usize> {
        let count = self.field_count();
        let mut i = 0;
        while i < count {
            if let Some(col_name) = self.column_name(i) {
                if col_name.eq_ignore_ascii_case(name) {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    /// Returns `true` if `col_index` is searched by unqualified free-text terms.
    ///
    /// Defaults to `true` for all valid column indices.
    fn is_searchable(&self, col_index: usize) -> bool {
        col_index < self.field_count()
    }
}

impl<T: RowFieldView + ?Sized> RowFieldView for &T {
    #[inline]
    fn field_count(&self) -> usize {
        (**self).field_count()
    }

    #[inline]
    fn column_name(&self, col_index: usize) -> Option<&str> {
        (**self).column_name(col_index)
    }

    #[inline]
    fn field_text(&self, col_index: usize) -> Option<&str> {
        (**self).field_text(col_index)
    }

    #[inline]
    fn field_number(&self, col_index: usize) -> Option<f64> {
        (**self).field_number(col_index)
    }

    #[inline]
    fn find_column(&self, name: &str) -> Option<usize> {
        (**self).find_column(name)
    }

    #[inline]
    fn is_searchable(&self, col_index: usize) -> bool {
        (**self).is_searchable(col_index)
    }
}

/// Zero-allocation [`RowFieldView`] backed by a slice of `(column_name, value)`
/// string pairs.
#[derive(Copy, Clone, Debug)]
pub struct SliceRowView<'a> {
    fields: &'a [(&'a str, &'a str)],
}

impl<'a> SliceRowView<'a> {
    /// Creates a new row view from `(column_name, text_value)` pairs.
    #[inline]
    pub const fn new(fields: &'a [(&'a str, &'a str)]) -> Self {
        Self { fields }
    }

    /// Returns the underlying field slice.
    #[inline]
    pub const fn fields(self) -> &'a [(&'a str, &'a str)] {
        self.fields
    }
}

impl RowFieldView for SliceRowView<'_> {
    #[inline]
    fn field_count(&self) -> usize {
        self.fields.len()
    }

    #[inline]
    fn column_name(&self, col_index: usize) -> Option<&str> {
        self.fields.get(col_index).map(|&(name, _)| name)
    }

    #[inline]
    fn field_text(&self, col_index: usize) -> Option<&str> {
        self.fields.get(col_index).map(|&(_, val)| val)
    }
}

/// Typed cell value for use with [`TypedRowView`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum TypedField<'a> {
    /// Missing or null cell value.
    Empty,
    /// Text-only cell value.
    Text(&'a str),
    /// Floating-point numeric cell value.
    Number(f64),
    /// Signed 64-bit integer cell value.
    Int(i64),
    /// Boolean cell value (exposed as `"true"` / `"false"` text).
    Bool(bool),
    /// Formatted display text paired with an explicit numeric sort/filter value
    /// (e.g., `("$1,234.50", 1234.5)` or `("42ms", 42.0)`).
    Both {
        /// Display string used by text matching and free-text search.
        text: &'a str,
        /// Numeric value used by comparisons and range filters.
        number: f64,
    },
}

impl<'a> TypedField<'a> {
    /// Returns the text representation of this cell, if any.
    #[inline]
    pub const fn as_text(&self) -> Option<&'a str> {
        match *self {
            Self::Text(s) => Some(s),
            Self::Bool(true) => Some("true"),
            Self::Bool(false) => Some("false"),
            Self::Both { text, .. } => Some(text),
            Self::Empty | Self::Number(_) | Self::Int(_) => None,
        }
    }

    /// Returns the numeric representation of this cell, if any.
    #[inline]
    pub fn as_number(&self) -> Option<f64> {
        match *self {
            Self::Number(n) => Some(n),
            Self::Int(i) => Some(i as f64),
            Self::Both { number, .. } => Some(number),
            Self::Text(s) => parse_numeric_value(s),
            Self::Empty | Self::Bool(_) => None,
        }
    }
}

/// Zero-allocation [`RowFieldView`] backed by a slice of
/// `(column_name, TypedField)` pairs.
#[derive(Copy, Clone, Debug)]
pub struct TypedRowView<'a> {
    fields: &'a [(&'a str, TypedField<'a>)],
}

impl<'a> TypedRowView<'a> {
    /// Creates a new typed row view from `(column_name, field)` pairs.
    #[inline]
    pub const fn new(fields: &'a [(&'a str, TypedField<'a>)]) -> Self {
        Self { fields }
    }

    /// Returns the underlying field slice.
    #[inline]
    pub const fn fields(self) -> &'a [(&'a str, TypedField<'a>)] {
        self.fields
    }
}

impl RowFieldView for TypedRowView<'_> {
    #[inline]
    fn field_count(&self) -> usize {
        self.fields.len()
    }

    #[inline]
    fn column_name(&self, col_index: usize) -> Option<&str> {
        self.fields.get(col_index).map(|&(name, _)| name)
    }

    #[inline]
    fn field_text(&self, col_index: usize) -> Option<&str> {
        self.fields.get(col_index).and_then(|&(_, ref f)| f.as_text())
    }

    #[inline]
    fn field_number(&self, col_index: usize) -> Option<f64> {
        self.fields
            .get(col_index)
            .and_then(|&(_, ref f)| f.as_number())
    }
}

// ---------------------------------------------------------------------------
// Compiled TableFilterQuery
// ---------------------------------------------------------------------------

/// A compiled, zero-allocation table filter query in disjunctive normal form
/// (OR of AND clauses).
///
/// Up to [`MAX_TERMS`] terms across up to [`MAX_CLAUSES`] OR clauses are stored
/// inline, borrowing string slices directly from the original query text.
#[derive(Clone, Debug)]
pub struct TableFilterQuery<'a> {
    source: &'a str,
    terms: [FilterTerm<'a>; MAX_TERMS],
    term_count: usize,
    clauses: [ClauseSpan; MAX_CLAUSES],
    clause_count: usize,
}

impl<'a> PartialEq for TableFilterQuery<'a> {
    fn eq(&self, other: &Self) -> bool {
        self.term_count == other.term_count
            && self.clause_count == other.clause_count
            && self.clauses[..self.clause_count] == other.clauses[..other.clause_count]
            && self.terms[..self.term_count] == other.terms[..other.term_count]
    }
}

impl<'a> Default for TableFilterQuery<'a> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<'a> TableFilterQuery<'a> {
    /// Maximum total number of [`FilterTerm`]s allowed per query.
    pub const MAX_TERMS: usize = MAX_TERMS;

    /// Maximum number of OR-separated clauses allowed per query.
    pub const MAX_CLAUSES: usize = MAX_CLAUSES;

    /// Returns an empty query that matches every row.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            source: "",
            terms: [EMPTY_TERM; MAX_TERMS],
            term_count: 0,
            clauses: [EMPTY_CLAUSE_SPAN; MAX_CLAUSES],
            clause_count: 0,
        }
    }

    /// Parses a structured filter query string without allocating.
    pub fn parse(input: &'a str) -> Result<Self, QueryParseError> {
        let mut query = Self {
            source: input,
            terms: [EMPTY_TERM; MAX_TERMS],
            term_count: 0,
            clauses: [EMPTY_CLAUSE_SPAN; MAX_CLAUSES],
            clause_count: 0,
        };
        let mut parser = Parser::new(input);
        parser.parse_into(&mut query)?;
        Ok(query)
    }

    /// Parses `input`, or—if `input` is temporarily malformed (e.g., while a
    /// user is mid-keystroke in a live search box)—falls back to a single
    /// free-text include term over the trimmed input.
    ///
    /// Returns [`Self::empty`] if the trimmed input is empty.
    pub fn parse_or_literal(input: &'a str) -> Self {
        if let Ok(q) = Self::parse(input) {
            return q;
        }
        let trimmed = input.trim_ascii();
        if trimmed.is_empty() {
            return Self::empty();
        }
        let mut q = Self::empty();
        q.source = input;
        q.terms[0] = FilterTerm::Text {
            value: QueryStr::new(trimmed),
            negated: false,
        };
        q.term_count = 1;
        q.clauses[0] = ClauseSpan { start: 0, len: 1 };
        q.clause_count = 1;
        q
    }

    /// Returns the original input string slice from which this query was parsed.
    #[inline]
    pub const fn source(&self) -> &'a str {
        self.source
    }

    /// Returns `true` if the query contains no terms (matches all rows).
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.clause_count == 0
    }

    /// Returns the number of OR-separated conjunction clauses.
    #[inline]
    pub const fn clause_count(&self) -> usize {
        self.clause_count
    }

    /// Returns the total number of compiled [`FilterTerm`]s across all clauses.
    #[inline]
    pub const fn term_count(&self) -> usize {
        self.term_count
    }

    /// Returns a flat slice of all compiled [`FilterTerm`]s.
    #[inline]
    pub fn terms(&self) -> &[FilterTerm<'a>] {
        &self.terms[..self.term_count]
    }

    /// Returns the slice of AND-combined terms belonging to OR clause `index`.
    #[inline]
    pub fn clause(&self, index: usize) -> Option<&[FilterTerm<'a>]> {
        let span = self.clauses.get(index)?;
        if index >= self.clause_count {
            return None;
        }
        Some(&self.terms[span.start..span.end()])
    }

    /// Returns an iterator over all OR clauses (each yielded as `&[FilterTerm]`).
    #[inline]
    pub fn clauses(&self) -> ClauseIter<'_, 'a> {
        ClauseIter {
            query: self,
            start: 0,
            end: self.clause_count,
        }
    }

    /// Evaluates whether `row` satisfies this query.
    #[inline]
    pub fn matches_row<R: RowFieldView + ?Sized>(&self, row: &R) -> bool {
        evaluate_row(self, row)
    }

    /// Returns the index of the first OR clause that matches `row`, or `Some(0)`
    /// for an empty query, or `None` if no clause matches.
    pub fn explain_match<R: RowFieldView + ?Sized>(&self, row: &R) -> Option<usize> {
        if self.is_empty() {
            return Some(0);
        }
        let mut c = 0;
        while c < self.clause_count {
            let span = self.clauses[c];
            if evaluate_clause(&self.terms[span.start..span.end()], row) {
                return Some(c);
            }
            c += 1;
        }
        None
    }

    /// Returns `true` if any term targets `column` (ASCII case-insensitive).
    pub fn references_column(&self, column: &str) -> bool {
        let mut i = 0;
        while i < self.term_count {
            if let Some(col) = self.terms[i].column() {
                if col.eq_ignore_ascii_case(column) {
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    /// Returns `true` if any term in this query is negated.
    pub fn has_negation(&self) -> bool {
        self.terms().iter().any(FilterTerm::is_negated)
    }

    /// Returns `true` if any term in this query performs numeric comparison or
    /// range matching.
    pub fn has_numeric_terms(&self) -> bool {
        self.terms().iter().any(FilterTerm::is_numeric)
    }

    /// Returns `true` if this query has more than one OR clause.
    #[inline]
    pub const fn has_disjunction(&self) -> bool {
        self.clause_count > 1
    }

    /// Counts how many rows yielded by `rows` match this query.
    pub fn count_matching_rows<R, I>(&self, rows: I) -> usize
    where
        R: RowFieldView,
        I: IntoIterator<Item = R>,
    {
        let mut count = 0usize;
        for row in rows {
            if evaluate_row(self, &row) {
                count += 1;
            }
        }
        count
    }

    /// Filters row indices `0..row_count` without allocating, writing matching
    /// indices into `out` and returning the number of indices written.
    ///
    /// Stops writing once `out` is full.
    pub fn filter_indices<R, F>(&self, row_count: usize, mut get_row: F, out: &mut [usize]) -> usize
    where
        R: RowFieldView,
        F: FnMut(usize) -> R,
    {
        let mut written = 0usize;
        let cap = out.len();
        if cap == 0 {
            return 0;
        }
        let mut row_idx = 0usize;
        while row_idx < row_count {
            let row = get_row(row_idx);
            if evaluate_row(self, &row) {
                out[written] = row_idx;
                written += 1;
                if written == cap {
                    break;
                }
            }
            row_idx += 1;
        }
        written
    }

    /// Writes the query in canonical normalized DSL syntax.
    pub fn write_normalized(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut c = 0;
        while c < self.clause_count {
            if c > 0 {
                f.write_str(" OR ")?;
            }
            let span = self.clauses[c];
            let terms = &self.terms[span.start..span.end()];
            let mut t = 0;
            while t < terms.len() {
                if t > 0 {
                    f.write_str(" ")?;
                }
                terms[t].write_dsl(f)?;
                t += 1;
            }
            c += 1;
        }
        Ok(())
    }

    #[inline]
    fn push_term(&mut self, term: FilterTerm<'a>, offset: usize) -> Result<(), QueryParseError> {
        if self.term_count >= MAX_TERMS {
            return Err(QueryParseError::new(
                QueryParseErrorKind::TooManyTerms,
                offset,
                0,
            ));
        }
        self.terms[self.term_count] = term;
        self.term_count += 1;
        Ok(())
    }

    #[inline]
    fn push_clause(
        &mut self,
        start: usize,
        len: usize,
        offset: usize,
    ) -> Result<(), QueryParseError> {
        if self.clause_count >= MAX_CLAUSES {
            return Err(QueryParseError::new(
                QueryParseErrorKind::TooManyClauses,
                offset,
                0,
            ));
        }
        self.clauses[self.clause_count] = ClauseSpan { start, len };
        self.clause_count += 1;
        Ok(())
    }
}

impl fmt::Display for TableFilterQuery<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_normalized(f)
    }
}

/// Iterator over the OR clauses of a [`TableFilterQuery`].
#[derive(Copy, Clone, Debug)]
pub struct ClauseIter<'q, 'a> {
    query: &'q TableFilterQuery<'a>,
    start: usize,
    end: usize,
}

impl<'q, 'a> Iterator for ClauseIter<'q, 'a> {
    type Item = &'q [FilterTerm<'a>];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.start >= self.end {
            return None;
        }
        let span = self.query.clauses[self.start];
        self.start += 1;
        Some(&self.query.terms[span.start..span.end()])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end - self.start;
        (rem, Some(rem))
    }
}

impl<'q, 'a> DoubleEndedIterator for ClauseIter<'q, 'a> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.start >= self.end {
            return None;
        }
        self.end -= 1;
        let span = self.query.clauses[self.end];
        Some(&self.query.terms[span.start..span.end()])
    }
}

impl ExactSizeIterator for ClauseIter<'_, '_> {}
impl FusedIterator for ClauseIter<'_, '_> {}

// ---------------------------------------------------------------------------
// Zero-alloc recursive-descent parser
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RawOp {
    Colon,
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

impl RawOp {
    #[inline]
    const fn to_compare_op(self) -> Option<CompareOp> {
        match self {
            Self::Colon => None,
            Self::Eq => Some(CompareOp::Eq),
            Self::Ne => Some(CompareOp::Ne),
            Self::Gt => Some(CompareOp::Gt),
            Self::Ge => Some(CompareOp::Ge),
            Self::Lt => Some(CompareOp::Lt),
            Self::Le => Some(CompareOp::Le),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BoolOp {
    And,
    Or,
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek_skip_ws(&self, mut pos: usize) -> usize {
        while pos < self.bytes.len() && self.bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        pos
    }

    fn parse_into(&mut self, query: &mut TableFilterQuery<'a>) -> Result<(), QueryParseError> {
        self.skip_ws();
        if self.is_eof() {
            return Ok(());
        }

        loop {
            let clause_offset = self.pos;
            let clause_start = query.term_count;
            self.parse_clause(query)?;
            let clause_len = query.term_count - clause_start;
            query.push_clause(clause_start, clause_len, clause_offset)?;

            self.skip_ws();
            if self.is_eof() {
                break;
            }
            match self.try_consume_bool_op() {
                Some((BoolOp::Or, _op_start, _op_len)) => {
                    self.skip_ws();
                    if self.is_eof() {
                        return Err(QueryParseError::new(
                            QueryParseErrorKind::ExpectedTerm,
                            self.pos,
                            0,
                        ));
                    }
                    if let Some((_next_op, next_start, next_len)) = self.peek_bool_op() {
                        return Err(QueryParseError::new(
                            QueryParseErrorKind::UnexpectedOperator,
                            next_start,
                            next_len,
                        ));
                    }
                }
                Some((BoolOp::And, op_start, op_len)) => {
                    return Err(QueryParseError::new(
                        QueryParseErrorKind::UnexpectedOperator,
                        op_start,
                        op_len,
                    ));
                }
                None => {
                    return Err(QueryParseError::new(
                        QueryParseErrorKind::UnexpectedToken,
                        self.pos,
                        self.bytes.len() - self.pos,
                    ));
                }
            }
        }

        Ok(())
    }

    fn parse_clause(&mut self, query: &mut TableFilterQuery<'a>) -> Result<(), QueryParseError> {
        self.skip_ws();
        if self.is_eof() {
            return Err(QueryParseError::new(
                QueryParseErrorKind::ExpectedTerm,
                self.pos,
                0,
            ));
        }
        if let Some((_op, op_start, op_len)) = self.peek_bool_op() {
            return Err(QueryParseError::new(
                QueryParseErrorKind::UnexpectedOperator,
                op_start,
                op_len,
            ));
        }

        let first_offset = self.pos;
        let first_term = self.parse_term()?;
        query.push_term(first_term, first_offset)?;

        loop {
            self.skip_ws();
            if self.is_eof() {
                break;
            }
            match self.peek_bool_op() {
                Some((BoolOp::Or, _, _)) => break,
                Some((BoolOp::And, _op_start, op_len)) => {
                    self.pos += op_len;
                    self.skip_ws();
                    if self.is_eof() {
                        return Err(QueryParseError::new(
                            QueryParseErrorKind::ExpectedTerm,
                            self.pos,
                            0,
                        ));
                    }
                    if let Some((_next_op, next_start, next_len)) = self.peek_bool_op() {
                        return Err(QueryParseError::new(
                            QueryParseErrorKind::UnexpectedOperator,
                            next_start,
                            next_len,
                        ));
                    }
                    let offset = self.pos;
                    let term = self.parse_term()?;
                    query.push_term(term, offset)?;
                }
                None => {
                    let offset = self.pos;
                    let term = self.parse_term()?;
                    query.push_term(term, offset)?;
                }
            }
        }

        Ok(())
    }

    fn peek_bool_op(&self) -> Option<(BoolOp, usize, usize)> {
        let pos = self.pos;
        if pos >= self.bytes.len() {
            return None;
        }
        let b = self.bytes[pos];
        if b == b'|' {
            let len = if pos + 1 < self.bytes.len() && self.bytes[pos + 1] == b'|' {
                2
            } else {
                1
            };
            return Some((BoolOp::Or, pos, len));
        }
        if b == b'&' && pos + 1 < self.bytes.len() && self.bytes[pos + 1] == b'&' {
            return Some((BoolOp::And, pos, 2));
        }
        if pos + 2 <= self.bytes.len()
            && self.bytes[pos..pos + 2].eq_ignore_ascii_case(b"or")
            && is_term_separator_start(self.bytes, pos + 2)
        {
            return Some((BoolOp::Or, pos, 2));
        }
        if pos + 3 <= self.bytes.len()
            && self.bytes[pos..pos + 3].eq_ignore_ascii_case(b"and")
            && is_term_separator_start(self.bytes, pos + 3)
        {
            return Some((BoolOp::And, pos, 3));
        }
        None
    }

    #[inline]
    fn try_consume_bool_op(&mut self) -> Option<(BoolOp, usize, usize)> {
        let hit = self.peek_bool_op()?;
        self.pos += hit.2;
        Some(hit)
    }

    fn match_op_at(&self, pos: usize) -> Option<(RawOp, usize)> {
        if pos >= self.bytes.len() {
            return None;
        }
        let b = self.bytes[pos];
        let next = if pos + 1 < self.bytes.len() {
            self.bytes[pos + 1]
        } else {
            0
        };
        match (b, next) {
            (b'=', b'=') => Some((RawOp::Eq, 2)),
            (b'!', b'=') => Some((RawOp::Ne, 2)),
            (b'>', b'=') => Some((RawOp::Ge, 2)),
            (b'<', b'=') => Some((RawOp::Le, 2)),
            (b':', _) => Some((RawOp::Colon, 1)),
            (b'=', _) => Some((RawOp::Eq, 1)),
            (b'>', _) => Some((RawOp::Gt, 1)),
            (b'<', _) => Some((RawOp::Lt, 1)),
            _ => None,
        }
    }

    fn parse_term(&mut self) -> Result<FilterTerm<'a>, QueryParseError> {
        let start = self.pos;

        // Check for bare comparison/colon operator with no column name.
        if let Some((_op, op_len)) = self.match_op_at(self.pos) {
            return Err(QueryParseError::new(
                QueryParseErrorKind::MissingColumn,
                self.pos,
                op_len,
            ));
        }

        // Optional negation prefix (`-` or `!`).
        let mut negated = false;
        if self.pos < self.bytes.len() && (self.bytes[self.pos] == b'-' || self.bytes[self.pos] == b'!')
        {
            negated = true;
            self.pos += 1;
            if is_term_separator_start(self.bytes, self.pos) {
                return Err(QueryParseError::new(
                    QueryParseErrorKind::EmptyNegation,
                    start,
                    1,
                ));
            }
            if let Some((_op, op_len)) = self.match_op_at(self.pos) {
                return Err(QueryParseError::new(
                    QueryParseErrorKind::MissingColumn,
                    self.pos,
                    op_len,
                ));
            }
        }

        // Quoted start: either quoted column name or quoted free-text term.
        if self.bytes[self.pos] == b'"' || self.bytes[self.pos] == b'\'' {
            let quote_start = self.pos;
            let qs = self.parse_quoted_string()?;
            let after_quote = self.pos;
            let op_pos = self.peek_skip_ws(after_quote);
            if let Some((raw_op, op_len)) = self.match_op_at(op_pos) {
                if qs.is_empty() {
                    return Err(QueryParseError::new(
                        QueryParseErrorKind::EmptyColumnName,
                        quote_start,
                        after_quote - quote_start,
                    ));
                }
                self.pos = op_pos + op_len;
                return self.parse_column_rhs(qs, raw_op, negated);
            }
            return Ok(FilterTerm::Text { value: qs, negated });
        }

        // Unquoted identifier: possibly a column predicate.
        if is_ident_start(self.bytes[self.pos]) {
            let ident_start = self.pos;
            let mut end = ident_start + 1;
            while end < self.bytes.len() && is_ident_continue(self.bytes[end]) {
                end += 1;
            }
            let ident = &self.input[ident_start..end];

            // Immediate operator always wins (allows columns named `or:`/`and=`).
            if let Some((raw_op, op_len)) = self.match_op_at(end) {
                let col = QueryStr::new(ident);
                self.pos = end + op_len;
                return self.parse_column_rhs(col, raw_op, negated);
            }

            // Allow whitespace before operator for non-keyword identifiers
            // (e.g., `price >= 100`, `status: open`).
            let is_kw = (ident.eq_ignore_ascii_case("and") || ident.eq_ignore_ascii_case("or"))
                && is_term_separator_start(self.bytes, end);
            if !is_kw {
                let ws_end = self.peek_skip_ws(end);
                if ws_end > end {
                    if let Some((raw_op, op_len)) = self.match_op_at(ws_end) {
                        let col = QueryStr::new(ident);
                        self.pos = ws_end + op_len;
                        return self.parse_column_rhs(col, raw_op, negated);
                    }
                }
            }
        }

        // Fallback: bare unquoted free-text term.
        let word = self.read_unquoted_word();
        Ok(FilterTerm::Text {
            value: QueryStr::new(word),
            negated,
        })
    }

    fn parse_column_rhs(
        &mut self,
        column: QueryStr<'a>,
        raw_op: RawOp,
        negated: bool,
    ) -> Result<FilterTerm<'a>, QueryParseError> {
        self.skip_ws();
        if self.is_eof() || is_term_separator_start(self.bytes, self.pos) {
            return Err(QueryParseError::new(
                QueryParseErrorKind::MissingValue,
                self.pos,
                0,
            ));
        }

        // Quoted value on RHS is always literal text (or numeric literal for
        // ordering operators), never a range expression.
        if self.bytes[self.pos] == b'"' || self.bytes[self.pos] == b'\'' {
            let val_start = self.pos;
            let qs = self.parse_quoted_string()?;
            let val_len = self.pos - val_start;
            return match raw_op {
                RawOp::Colon => Ok(FilterTerm::ColumnText {
                    column,
                    mode: TextMatchMode::Contains,
                    value: qs,
                    negated,
                }),
                RawOp::Eq => Ok(FilterTerm::ColumnText {
                    column,
                    mode: TextMatchMode::Equals,
                    value: qs,
                    negated,
                }),
                RawOp::Ne => Ok(FilterTerm::ColumnText {
                    column,
                    mode: TextMatchMode::Equals,
                    value: qs,
                    negated: !negated,
                }),
                RawOp::Gt | RawOp::Ge | RawOp::Lt | RawOp::Le => {
                    let op = match raw_op.to_compare_op() {
                        Some(op) => op,
                        None => {
                            return Err(QueryParseError::new(
                                QueryParseErrorKind::UnexpectedToken,
                                val_start,
                                val_len,
                            ));
                        }
                    };
                    let num = qs
                        .as_unescaped()
                        .and_then(parse_query_number)
                        .ok_or_else(|| {
                            QueryParseError::new(
                                QueryParseErrorKind::InvalidNumber,
                                val_start,
                                val_len,
                            )
                        })?;
                    Ok(FilterTerm::ColumnCompare {
                        column,
                        op,
                        value: num,
                        raw: qs,
                        negated,
                    })
                }
            };
        }

        let val_start = self.pos;
        let raw = self.read_unquoted_word();
        let val_len = raw.len();
        if val_len == 0 {
            return Err(QueryParseError::new(
                QueryParseErrorKind::MissingValue,
                val_start,
                0,
            ));
        }

        // Range syntax `col=a..b` (and `col!=a..b`).
        if matches!(raw_op, RawOp::Eq | RawOp::Ne) {
            if let Some(dot_pos) = raw.find("..") {
                let lhs = &raw[..dot_pos];
                let rhs = &raw[dot_pos + 2..];
                if lhs.is_empty()
                    || rhs.is_empty()
                    || rhs.starts_with('.')
                    || rhs.contains("..")
                {
                    return Err(QueryParseError::new(
                        QueryParseErrorKind::InvalidRange,
                        val_start,
                        val_len,
                    ));
                }
                let min = parse_query_number(lhs).ok_or_else(|| {
                    QueryParseError::new(QueryParseErrorKind::InvalidRange, val_start, lhs.len())
                })?;
                let max = parse_query_number(rhs).ok_or_else(|| {
                    QueryParseError::new(
                        QueryParseErrorKind::InvalidRange,
                        val_start + dot_pos + 2,
                        rhs.len(),
                    )
                })?;
                if min > max {
                    return Err(QueryParseError::new(
                        QueryParseErrorKind::InvertedRange,
                        val_start,
                        val_len,
                    ));
                }
                return Ok(FilterTerm::ColumnRange {
                    column,
                    min,
                    max,
                    negated: if raw_op == RawOp::Ne {
                        !negated
                    } else {
                        negated
                    },
                });
            }
        }

        match raw_op {
            RawOp::Colon => Ok(FilterTerm::ColumnText {
                column,
                mode: TextMatchMode::Contains,
                value: QueryStr::new(raw),
                negated,
            }),
            RawOp::Eq => {
                if let Some(num) = parse_query_number(raw) {
                    Ok(FilterTerm::ColumnCompare {
                        column,
                        op: CompareOp::Eq,
                        value: num,
                        raw: QueryStr::new(raw),
                        negated,
                    })
                } else {
                    Ok(FilterTerm::ColumnText {
                        column,
                        mode: TextMatchMode::Equals,
                        value: QueryStr::new(raw),
                        negated,
                    })
                }
            }
            RawOp::Ne => {
                if let Some(num) = parse_query_number(raw) {
                    Ok(FilterTerm::ColumnCompare {
                        column,
                        op: CompareOp::Ne,
                        value: num,
                        raw: QueryStr::new(raw),
                        negated,
                    })
                } else {
                    Ok(FilterTerm::ColumnText {
                        column,
                        mode: TextMatchMode::Equals,
                        value: QueryStr::new(raw),
                        negated: !negated,
                    })
                }
            }
            RawOp::Gt | RawOp::Ge | RawOp::Lt | RawOp::Le => {
                let op = match raw_op.to_compare_op() {
                    Some(op) => op,
                    None => {
                        return Err(QueryParseError::new(
                            QueryParseErrorKind::UnexpectedToken,
                            val_start,
                            val_len,
                        ));
                    }
                };
                let num = parse_query_number(raw).ok_or_else(|| {
                    QueryParseError::new(QueryParseErrorKind::InvalidNumber, val_start, val_len)
                })?;
                Ok(FilterTerm::ColumnCompare {
                    column,
                    op,
                    value: num,
                    raw: QueryStr::new(raw),
                    negated,
                })
            }
        }
    }

    fn parse_quoted_string(&mut self) -> Result<QueryStr<'a>, QueryParseError> {
        let open_pos = self.pos;
        let quote = self.bytes[open_pos];
        self.pos += 1;
        let content_start = self.pos;
        let mut has_escapes = false;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\\' {
                if self.pos + 1 >= self.bytes.len() {
                    return Err(QueryParseError::new(
                        QueryParseErrorKind::UnterminatedQuote,
                        open_pos,
                        self.bytes.len() - open_pos,
                    ));
                }
                let esc = self.bytes[self.pos + 1];
                if decode_escape_byte(esc).is_none() {
                    return Err(QueryParseError::new(
                        QueryParseErrorKind::InvalidEscape,
                        self.pos,
                        2,
                    ));
                }
                has_escapes = true;
                self.pos += 2;
                continue;
            }
            if b == quote {
                let content_end = self.pos;
                self.pos += 1;
                return Ok(QueryStr::from_quoted(
                    &self.input[content_start..content_end],
                    has_escapes,
                ));
            }
            self.pos += 1;
        }

        Err(QueryParseError::new(
            QueryParseErrorKind::UnterminatedQuote,
            open_pos,
            self.bytes.len() - open_pos,
        ))
    }

    fn read_unquoted_word(&mut self) -> &'a str {
        let start = self.pos;
        while self.pos < self.bytes.len() && !is_term_separator_start(self.bytes, self.pos) {
            self.pos += 1;
        }
        &self.input[start..self.pos]
    }
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

/// Evaluates a single [`FilterTerm`] against `row`.
pub fn evaluate_term<R: RowFieldView + ?Sized>(term: &FilterTerm<'_>, row: &R) -> bool {
    let (positive_match, negated) = match *term {
        FilterTerm::Text { value, negated } => (eval_free_text(value, row), negated),
        FilterTerm::ColumnText {
            column,
            mode,
            value,
            negated,
        } => (eval_column_text(column, mode, value, row), negated),
        FilterTerm::ColumnCompare {
            column,
            op,
            value,
            raw,
            negated,
        } => (eval_column_compare(column, op, value, raw, row), negated),
        FilterTerm::ColumnRange {
            column,
            min,
            max,
            negated,
        } => (eval_column_range(column, min, max, row), negated),
    };
    if negated {
        !positive_match
    } else {
        positive_match
    }
}

/// Evaluates a conjunction (AND) of terms against `row`, short-circuiting on the
/// first failing term.
#[inline]
pub fn evaluate_clause<R: RowFieldView + ?Sized>(terms: &[FilterTerm<'_>], row: &R) -> bool {
    let mut i = 0;
    while i < terms.len() {
        if !evaluate_term(&terms[i], row) {
            return false;
        }
        i += 1;
    }
    true
}

/// Evaluates a compiled [`TableFilterQuery`] against `row` with zero
/// allocations.
///
/// An empty query matches every row. Clauses are combined with logical OR
/// (short-circuiting on the first matching clause); terms within each clause
/// are combined with logical AND (short-circuiting on the first failing term).
#[inline]
pub fn evaluate_row<R: RowFieldView + ?Sized>(query: &TableFilterQuery<'_>, row: &R) -> bool {
    if query.is_empty() {
        return true;
    }
    let mut c = 0;
    while c < query.clause_count {
        let span = query.clauses[c];
        if evaluate_clause(&query.terms[span.start..span.end()], row) {
            return true;
        }
        c += 1;
    }
    false
}

/// Validates syntax of `input` without retaining the compiled query.
#[inline]
pub fn validate_query(input: &str) -> Result<(), QueryParseError> {
    TableFilterQuery::parse(input).map(|_| ())
}

/// Checks whether every column referenced by `query` exists in `schema`,
/// returning the first unknown column name if any.
pub fn validate_columns<'a, R: RowFieldView + ?Sized>(
    query: &TableFilterQuery<'a>,
    schema: &R,
) -> Option<QueryStr<'a>> {
    let mut i = 0;
    while i < query.term_count {
        if let Some(col) = query.terms[i].column() {
            let mut found = false;
            let count = schema.field_count();
            let mut k = 0;
            while k < count {
                if let Some(name) = schema.column_name(k) {
                    if col.eq_ignore_ascii_case(name) {
                        found = true;
                        break;
                    }
                }
                k += 1;
            }
            if !found {
                return Some(col);
            }
        }
        i += 1;
    }
    None
}

fn find_column_query_str<R: RowFieldView + ?Sized>(column: QueryStr<'_>, row: &R) -> Option<usize> {
    if let Some(plain) = column.as_unescaped() {
        return row.find_column(plain);
    }
    let count = row.field_count();
    let mut i = 0;
    while i < count {
        if let Some(name) = row.column_name(i) {
            if column.eq_ignore_ascii_case(name) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn eval_free_text<R: RowFieldView + ?Sized>(needle: QueryStr<'_>, row: &R) -> bool {
    if needle.is_empty() {
        return true;
    }
    let count = row.field_count();
    let mut i = 0;
    while i < count {
        if row.is_searchable(i) {
            if let Some(text) = row.field_text(i) {
                if needle.is_contained_in_ignore_ascii_case(text) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn eval_column_text<R: RowFieldView + ?Sized>(
    column: QueryStr<'_>,
    mode: TextMatchMode,
    value: QueryStr<'_>,
    row: &R,
) -> bool {
    let col_idx = match find_column_query_str(column, row) {
        Some(idx) => idx,
        None => return false,
    };
    let cell = match row.field_text(col_idx) {
        Some(text) => text,
        None => return false,
    };
    match mode {
        TextMatchMode::Contains => value.is_contained_in_ignore_ascii_case(cell),
        TextMatchMode::Equals => value.eq_ignore_ascii_case(cell),
    }
}

fn eval_column_compare<R: RowFieldView + ?Sized>(
    column: QueryStr<'_>,
    op: CompareOp,
    value: f64,
    raw: QueryStr<'_>,
    row: &R,
) -> bool {
    let col_idx = match find_column_query_str(column, row) {
        Some(idx) => idx,
        None => return false,
    };
    if let Some(num) = row.field_number(col_idx) {
        return op.eval_f64(num, value);
    }
    if op.is_equality() {
        if let Some(text) = row.field_text(col_idx) {
            let eq = raw.eq_ignore_ascii_case(text);
            return if op == CompareOp::Eq { eq } else { !eq };
        }
        return op == CompareOp::Ne;
    }
    false
}

fn eval_column_range<R: RowFieldView + ?Sized>(
    column: QueryStr<'_>,
    min: f64,
    max: f64,
    row: &R,
) -> bool {
    let col_idx = match find_column_query_str(column, row) {
        Some(idx) => idx,
        None => return false,
    };
    let num = match row.field_number(col_idx) {
        Some(n) if !n.is_nan() => n,
        _ => return false,
    };
    num >= min && num <= max
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rows<'a>() -> [TypedRowView<'a>; 5] {
        const R0: [(&str, TypedField<'_>); 6] = [
            ("id", TypedField::Int(101)),
            ("service", TypedField::Text("api-gateway")),
            ("level", TypedField::Text("ERROR")),
            ("latency", TypedField::Both { text: "245ms", number: 245.0 }),
            ("status", TypedField::Int(503)),
            ("msg", TypedField::Text("Upstream timeout after \"retry\"")),
        ];
        const R1: [(&str, TypedField<'_>); 6] = [
            ("id", TypedField::Int(102)),
            ("service", TypedField::Text("auth-service")),
            ("level", TypedField::Text("WARN")),
            ("latency", TypedField::Both { text: "48ms", number: 48.0 }),
            ("status", TypedField::Int(429)),
            ("msg", TypedField::Text("Rate limit exceeded for user alice")),
        ];
        const R2: [(&str, TypedField<'_>); 6] = [
            ("id", TypedField::Int(103)),
            ("service", TypedField::Text("billing")),
            ("level", TypedField::Text("INFO")),
            ("latency", TypedField::Both { text: "12.5ms", number: 12.5 }),
            ("status", TypedField::Int(200)),
            ("msg", TypedField::Text("Invoice paid: order #991 at 12:30")),
        ];
        const R3: [(&str, TypedField<'_>); 6] = [
            ("id", TypedField::Int(104)),
            ("service", TypedField::Text("search")),
            ("level", TypedField::Text("DEBUG")),
            ("latency", TypedField::Number(f64::NAN)),
            ("status", TypedField::Empty),
            ("msg", TypedField::Text("Cache miss; cold start")),
        ];
        const R4: [(&str, TypedField<'_>); 6] = [
            ("id", TypedField::Int(105)),
            ("service", TypedField::Text("metrics")),
            ("level", TypedField::Text("INFO")),
            ("latency", TypedField::Number(-5.5)),
            ("status", TypedField::Int(200)),
            ("msg", TypedField::Text("Clock skew detected (-5.5ms)")),
        ];
        [
            TypedRowView::new(&R0),
            TypedRowView::new(&R1),
            TypedRowView::new(&R2),
            TypedRowView::new(&R3),
            TypedRowView::new(&R4),
        ]
    }

    fn matched_ids(query_str: &str) -> Vec<i64> {
        let q = TableFilterQuery::parse(query_str).expect("query should parse");
        let rows = sample_rows();
        let mut out = Vec::new();
        for row in &rows {
            if evaluate_row(&q, row) {
                if let Some(id) = row.field_number(0) {
                    out.push(id as i64);
                }
            }
        }
        out
    }

    // -- QueryStr & byte matching -------------------------------------------

    #[test]
    fn str_istr_ascii_basics() {
        assert_eq!(str_istr_ascii(b"Hello World", b"world"), Some(6));
        assert_eq!(str_istr_ascii(b"Hello World", b"HELLO"), Some(0));
        assert_eq!(str_istr_ascii(b"abc", b"abcd"), None);
        assert_eq!(str_istr_ascii(b"abc", b""), None);
        assert_eq!(str_istr_ascii(b"", b"a"), None);
        assert_eq!(str_istr_ascii(b"caf\xC3\xA9", b"\xC3\xA9"), Some(3));
        assert_eq!(str_istr_ascii(b"aaab", b"aab"), Some(1));
    }

    #[test]
    fn query_str_plain_and_escaped() {
        let plain = QueryStr::new("Hello");
        assert!(!plain.has_escapes());
        assert_eq!(plain.as_unescaped(), Some("Hello"));
        assert_eq!(plain.decoded_len(), 5);
        assert!(plain.eq_ignore_ascii_case("hello"));
        assert!(!plain.eq_ignore_ascii_case("hell"));
        assert!(plain.is_contained_in_ignore_ascii_case("say HELLO!"));
        assert_eq!(plain.to_string(), "Hello");

        let esc = QueryStr::from_quoted(r#"a\"b\\c\nd\te\rf\0"#, true);
        assert!(esc.has_escapes());
        assert_eq!(esc.as_unescaped(), None);
        assert_eq!(esc.decoded_len(), 12);
        assert!(esc.eq_ignore_ascii_case("A\"B\\C\nD\tE\rF\0"));
        assert!(esc.is_contained_in_ignore_ascii_case("xxA\"B\\C\nD\tE\rF\0yy"));
        assert!(!esc.is_contained_in_ignore_ascii_case("ab"));

        let mut buf = [0u8; 12];
        assert_eq!(esc.copy_to_buf(&mut buf), Some("a\"b\\c\nd\te\rf\0"));
        let mut small = [0u8; 4];
        assert_eq!(esc.copy_to_buf(&mut small), None);
    }

    #[test]
    fn query_str_utf8_preserved() {
        let s = QueryStr::from_quoted("café \"naïve\"", true);
        assert!(s.eq_ignore_ascii_case("café \"naïve\""));
        let q = TableFilterQuery::parse(r#"msg:"café \"naïve\"""#).unwrap();
        assert_eq!(q.to_string(), r#"msg:"café \"naïve\"""#);
    }

    #[test]
    fn query_str_eq_query_str() {
        let a = QueryStr::new("a\"b");
        let b = QueryStr::from_quoted(r#"A\"B"#, true);
        assert!(a.eq_query_str_ignore_ascii_case(b));
        assert!(b.eq_query_str_ignore_ascii_case(a));
        let c = QueryStr::new("A\"B");
        assert!(a.eq_query_str_ignore_ascii_case(c));
    }

    #[test]
    fn unescaped_bytes_size_hint_and_fused() {
        let mut it = QueryStr::from_quoted(r"\n\t", true).bytes();
        assert_eq!(it.size_hint(), (2, Some(4)));
        assert_eq!(it.next(), Some(b'\n'));
        assert_eq!(it.next(), Some(b'\t'));
        assert_eq!(it.next(), None);
        assert_eq!(it.next(), None);
    }

    // -- CompareOp ----------------------------------------------------------

    #[test]
    fn compare_op_semantics_and_metadata() {
        assert_eq!(CompareOp::Eq.as_str(), "=");
        assert_eq!(CompareOp::Ne.as_str(), "!=");
        assert_eq!(CompareOp::Gt.as_str(), ">");
        assert_eq!(CompareOp::Ge.as_str(), ">=");
        assert_eq!(CompareOp::Lt.as_str(), "<");
        assert_eq!(CompareOp::Le.as_str(), "<=");

        assert!(CompareOp::Eq.is_equality());
        assert!(CompareOp::Ne.is_equality());
        assert!(!CompareOp::Gt.is_equality());

        assert!(CompareOp::Gt.is_ordering());
        assert!(CompareOp::Ge.is_ordering());
        assert!(CompareOp::Lt.is_ordering());
        assert!(CompareOp::Le.is_ordering());
        assert!(!CompareOp::Eq.is_ordering());

        assert_eq!(CompareOp::Eq.negate(), CompareOp::Ne);
        assert_eq!(CompareOp::Ne.negate(), CompareOp::Eq);
        assert_eq!(CompareOp::Gt.negate(), CompareOp::Le);
        assert_eq!(CompareOp::Ge.negate(), CompareOp::Lt);
        assert_eq!(CompareOp::Lt.negate(), CompareOp::Ge);
        assert_eq!(CompareOp::Le.negate(), CompareOp::Gt);

        assert!(CompareOp::Eq.eval_f64(-0.0, 0.0));
        assert!(CompareOp::Ne.eval_f64(1.0, 2.0));
        assert!(CompareOp::Gt.eval_f64(3.0, 2.0));
        assert!(CompareOp::Ge.eval_f64(3.0, 3.0));
        assert!(CompareOp::Lt.eval_f64(1.0, 3.0));
        assert!(CompareOp::Le.eval_f64(3.0, 3.0));

        for op in [
            CompareOp::Eq,
            CompareOp::Ne,
            CompareOp::Gt,
            CompareOp::Ge,
            CompareOp::Lt,
            CompareOp::Le,
        ] {
            assert!(!op.eval_f64(f64::NAN, 1.0));
            assert!(!op.eval_f64(1.0, f64::NAN));
            assert!(!op.eval_f64(f64::NAN, f64::NAN));
            assert_eq!(op.to_string(), op.as_str());
        }
    }

    // -- Number parsing -----------------------------------------------------

    #[test]
    fn numeric_parsing_valid_and_invalid() {
        assert_eq!(parse_numeric_value("0"), Some(0.0));
        assert_eq!(parse_numeric_value("  42  "), Some(42.0));
        assert_eq!(parse_numeric_value("-3.14"), Some(-3.14));
        assert_eq!(parse_numeric_value("+7"), Some(7.0));
        assert_eq!(parse_numeric_value(".5"), Some(0.5));
        assert_eq!(parse_numeric_value("5."), Some(5.0));
        assert_eq!(parse_numeric_value("1e3"), Some(1000.0));
        assert_eq!(parse_numeric_value("1.5E-2"), Some(0.015));
        assert_eq!(parse_numeric_value("-2e+4"), Some(-20000.0));

        assert_eq!(parse_numeric_value(""), None);
        assert_eq!(parse_numeric_value("   "), None);
        assert_eq!(parse_numeric_value("."), None);
        assert_eq!(parse_numeric_value("-"), None);
        assert_eq!(parse_numeric_value("+"), None);
        assert_eq!(parse_numeric_value("1e"), None);
        assert_eq!(parse_numeric_value("1e+"), None);
        assert_eq!(parse_numeric_value("NaN"), None);
        assert_eq!(parse_numeric_value("inf"), None);
        assert_eq!(parse_numeric_value("-inf"), None);
        assert_eq!(parse_numeric_value("infinity"), None);
        assert_eq!(parse_numeric_value("12ms"), None);
        assert_eq!(parse_numeric_value("1_000"), None);
        assert_eq!(parse_numeric_value("1e999"), None);
    }

    // -- Empty & free-text queries ------------------------------------------

    #[test]
    fn empty_and_whitespace_match_all() {
        for input in ["", "   ", "\t\n\r "] {
            let q = TableFilterQuery::parse(input).unwrap();
            assert!(q.is_empty());
            assert_eq!(q.clause_count(), 0);
            assert_eq!(q.term_count(), 0);
            assert!(!q.has_disjunction());
            assert!(!q.has_negation());
            assert!(!q.has_numeric_terms());
            assert_eq!(q.to_string(), "");
            assert_eq!(matched_ids(input), vec![101, 102, 103, 104, 105]);
        }
    }

    #[test]
    fn free_text_include_and_exclude() {
        assert_eq!(matched_ids("timeout"), vec![101]);
        assert_eq!(matched_ids("TIMEOUT"), vec![101]);
        assert_eq!(matched_ids("info"), vec![103, 105]);
        assert_eq!(matched_ids("-info"), vec![101, 102, 104]);
        assert_eq!(matched_ids("!info"), vec![101, 102, 104]);
        assert_eq!(matched_ids("info -billing"), vec![105]);
        assert_eq!(matched_ids("service -auth"), vec![]);
        assert_eq!(matched_ids("alice"), vec![102]);
        assert_eq!(matched_ids("12:30"), vec![103]);
        assert_eq!(matched_ids("(-5.5ms)"), vec![105]);
        assert_eq!(matched_ids("android"), vec![]);
        assert_eq!(matched_ids("order"), vec![103]);
    }

    #[test]
    fn quoted_strings_and_escapes() {
        assert_eq!(matched_ids(r#""rate limit""#), vec![102]);
        assert_eq!(matched_ids(r#"'rate limit'"#), vec![102]);
        assert_eq!(matched_ids(r#"-"rate limit""#), vec![101, 103, 104, 105]);
        assert_eq!(matched_ids(r#""\"retry\"""#), vec![101]);
        assert_eq!(matched_ids(r#""-5.5""#), vec![105]);
        assert_eq!(matched_ids(r#""OR""#), vec![101, 102, 103]);
        assert_eq!(matched_ids(r#""AND""#), vec![]);
        assert_eq!(matched_ids(r#"msg:"order #991""#), vec![103]);
        assert_eq!(matched_ids(r#"msg:'user alice'"#), vec![102]);
        assert_eq!(matched_ids(r#""service":billing"#), vec![103]);
        assert_eq!(matched_ids(r#""service" = auth-service"#), vec![102]);

        let q = TableFilterQuery::parse(r#""" "#).unwrap();
        assert_eq!(q.term_count(), 1);
        assert_eq!(matched_ids(r#""""#), vec![101, 102, 103, 104, 105]);
    }

    // -- Column text predicates ---------------------------------------------

    #[test]
    fn column_text_contains_equals_and_negation() {
        assert_eq!(matched_ids("service:auth"), vec![102]);
        assert_eq!(matched_ids("SERVICE:GATE"), vec![101]);
        assert_eq!(matched_ids("-service:auth"), vec![101, 103, 104, 105]);
        assert_eq!(matched_ids("!level:INFO"), vec![101, 102, 104]);
        assert_eq!(matched_ids("level=info"), vec![103, 105]);
        assert_eq!(matched_ids("level==WARN"), vec![102]);
        assert_eq!(matched_ids("level!=INFO"), vec![101, 102, 104]);
        assert_eq!(matched_ids("-level!=INFO"), vec![103, 105]);
        assert_eq!(matched_ids("level=inf"), vec![]);
        assert_eq!(matched_ids("msg:12:30"), vec![103]);
        assert_eq!(matched_ids("latency:ms"), vec![101, 102, 103]);
        assert_eq!(matched_ids("level: warn"), vec![102]);
        assert_eq!(matched_ids("level = debug"), vec![104]);
        assert_eq!(matched_ids("nonexistent:foo"), vec![]);
        assert_eq!(matched_ids("-nonexistent:foo"), vec![101, 102, 103, 104, 105]);
        assert_eq!(matched_ids("status:200"), vec![]); // TypedField::Int has no text
        assert_eq!(matched_ids("msg:1..2"), vec![]); // colon stays literal text
    }

    #[test]
    fn column_text_empty_value_semantics() {
        let r_empty = SliceRowView::new(&[("note", "")]);
        let r_nonempty = SliceRowView::new(&[("note", "hi")]);
        let r_missing = SliceRowView::new(&[("other", "x")]);

        let q_eq = TableFilterQuery::parse(r#"note="""#).unwrap();
        assert!(evaluate_row(&q_eq, &r_empty));
        assert!(!evaluate_row(&q_eq, &r_nonempty));
        assert!(!evaluate_row(&q_eq, &r_missing));

        let q_ne = TableFilterQuery::parse(r#"note!="""#).unwrap();
        assert!(!evaluate_row(&q_ne, &r_empty));
        assert!(evaluate_row(&q_ne, &r_nonempty));
        assert!(evaluate_row(&q_ne, &r_missing));

        let q_contains = TableFilterQuery::parse(r#"note:"""#).unwrap();
        assert!(evaluate_row(&q_contains, &r_empty));
        assert!(evaluate_row(&q_contains, &r_nonempty));
        assert!(!evaluate_row(&q_contains, &r_missing));
    }

    // -- Column numeric comparisons & ranges --------------------------------

    #[test]
    fn column_numeric_comparisons() {
        assert_eq!(matched_ids("status=200"), vec![103, 105]);
        assert_eq!(matched_ids("status==503"), vec![101]);
        assert_eq!(matched_ids("status!=200"), vec![101, 102, 104]);
        assert_eq!(matched_ids("-status!=200"), vec![103, 105]);
        assert_eq!(matched_ids("status>=400"), vec![101, 102]);
        assert_eq!(matched_ids("status>429"), vec![101]);
        assert_eq!(matched_ids("status<=200"), vec![103, 105]);
        assert_eq!(matched_ids("status<429"), vec![103, 105]);
        assert_eq!(matched_ids("latency > 50"), vec![101]);
        assert_eq!(matched_ids("latency >= 12.5"), vec![101, 102, 103]);
        assert_eq!(matched_ids("latency < 0"), vec![105]);
        assert_eq!(matched_ids("latency <= -5.5"), vec![105]);
        assert_eq!(matched_ids("latency = -5.5"), vec![105]);
        assert_eq!(matched_ids("latency > -10"), vec![101, 102, 103, 105]);
        assert_eq!(matched_ids("-latency>50"), vec![102, 103, 104, 105]);
        assert_eq!(matched_ids("id>=1.03e2"), vec![103, 104, 105]);
        assert_eq!(matched_ids("latency>0"), vec![101, 102, 103]);
        assert_eq!(matched_ids("status>100"), vec![101, 102, 103, 105]);
        // NaN cell fails positive numeric ops, passes negated numeric ops.
        assert_eq!(matched_ids("latency=0"), vec![]);
        assert_eq!(matched_ids("latency!=0"), vec![101, 102, 103, 105]);
    }

    #[test]
    fn column_numeric_eq_fallback_to_text_cell() {
        let r_text = SliceRowView::new(&[("code", "404-notfound")]);
        let r_num = SliceRowView::new(&[("code", "404")]);
        let r_zero_pad = SliceRowView::new(&[("code", "0404")]);

        let q_eq = TableFilterQuery::parse("code=404").unwrap();
        assert!(!evaluate_row(&q_eq, &r_text));
        assert!(evaluate_row(&q_eq, &r_num));
        assert!(evaluate_row(&q_eq, &r_zero_pad));

        let q_ne = TableFilterQuery::parse("code!=404").unwrap();
        assert!(evaluate_row(&q_ne, &r_text));
        assert!(!evaluate_row(&q_ne, &r_num));
        assert!(!evaluate_row(&q_ne, &r_zero_pad));
    }

    #[test]
    fn column_numeric_ranges() {
        assert_eq!(matched_ids("status=200..499"), vec![102, 103, 105]);
        assert_eq!(matched_ids("status=200..200"), vec![103, 105]);
        assert_eq!(matched_ids("status=429..503"), vec![101, 102]);
        assert_eq!(matched_ids("-status=200..499"), vec![101, 104]);
        assert_eq!(matched_ids("status!=200..499"), vec![101, 104]);
        assert_eq!(matched_ids("latency=-10..20"), vec![103, 105]);
        assert_eq!(matched_ids("latency=-6..-5.5"), vec![105]);
        assert_eq!(matched_ids("latency = 1.25e1..5e1"), vec![102, 103]);
        assert_eq!(matched_ids("latency=0..1000"), vec![101, 102, 103]); // NaN excluded
    }

    // -- OR / AND precedence ------------------------------------------------

    #[test]
    fn or_and_precedence_and_aliases() {
        // (level=ERROR AND status>=500) OR (level=INFO AND service:bill)
        assert_eq!(
            matched_ids("level=ERROR status>=500 OR level=INFO service:bill"),
            vec![101, 103]
        );
        // Same using && and ||
        assert_eq!(
            matched_ids("level=ERROR && status>=500 || level=INFO && service:bill"),
            vec![101, 103]
        );
        // Same using single pipe |
        assert_eq!(
            matched_ids("level=ERROR status>=500|level=INFO service:bill"),
            vec![101, 103]
        );
        // Case-insensitive keywords
        assert_eq!(
            matched_ids("id=101 or id=104 and level=DEBUG"),
            vec![101, 104]
        );
        // Implicit vs explicit AND produces same AST
        let q1 = TableFilterQuery::parse("a b OR c d").unwrap();
        let q2 = TableFilterQuery::parse("a AND b OR c && d").unwrap();
        assert_eq!(q1, q2);
        assert_eq!(q1.clause_count(), 2);
        assert_eq!(q1.term_count(), 4);
        assert!(q1.has_disjunction());

        // Explain match reports first matching OR branch
        let rows = sample_rows();
        let q = TableFilterQuery::parse("level=WARN OR status=200 OR level=DEBUG").unwrap();
        assert_eq!(q.explain_match(&rows[0]), None);
        assert_eq!(q.explain_match(&rows[1]), Some(0));
        assert_eq!(q.explain_match(&rows[2]), Some(1));
        assert_eq!(q.explain_match(&rows[3]), Some(2));
        assert_eq!(q.explain_match(&rows[4]), Some(1));
        assert_eq!(TableFilterQuery::empty().explain_match(&rows[0]), Some(0));
    }

    #[test]
    fn columns_named_or_and_allowed() {
        let row = SliceRowView::new(&[("or", "yes"), ("and", "7")]);
        let q = TableFilterQuery::parse("or:yes AND and>=5").unwrap();
        assert!(evaluate_row(&q, &row));
        assert_eq!(q.clause_count(), 1);
        assert_eq!(q.term_count(), 2);
    }

    // -- Error diagnostics --------------------------------------------------

    #[test]
    fn parse_errors_all_kinds_and_spans() {
        let cases: &[(&str, QueryParseErrorKind, usize, usize)] = &[
            (r#""unterminated"#, QueryParseErrorKind::UnterminatedQuote, 0, 13),
            (r#""bad trailing\"#, QueryParseErrorKind::UnterminatedQuote, 0, 14),
            (r#""bad \q escape""#, QueryParseErrorKind::InvalidEscape, 5, 2),
            ("-", QueryParseErrorKind::EmptyNegation, 0, 1),
            ("foo - bar", QueryParseErrorKind::EmptyNegation, 4, 1),
            ("!", QueryParseErrorKind::EmptyNegation, 0, 1),
            (">10", QueryParseErrorKind::MissingColumn, 0, 1),
            ("123 >=10", QueryParseErrorKind::MissingColumn, 4, 2),
            (":val", QueryParseErrorKind::MissingColumn, 0, 1),
            ("->5", QueryParseErrorKind::MissingColumn, 1, 1),
            ("status:", QueryParseErrorKind::MissingValue, 7, 0),
            ("status: ", QueryParseErrorKind::MissingValue, 8, 0),
            ("status: || foo", QueryParseErrorKind::MissingValue, 8, 0),
            (r#""":val"#, QueryParseErrorKind::EmptyColumnName, 0, 2),
            ("age>abc", QueryParseErrorKind::InvalidNumber, 4, 3),
            ("age>=NaN", QueryParseErrorKind::InvalidNumber, 5, 3),
            ("age<inf", QueryParseErrorKind::InvalidNumber, 4, 3),
            (r#"age>"nope""#, QueryParseErrorKind::InvalidNumber, 4, 6),
            ("age=10..", QueryParseErrorKind::InvalidRange, 4, 4),
            ("age=..20", QueryParseErrorKind::InvalidRange, 4, 4),
            ("age=1...2", QueryParseErrorKind::InvalidRange, 4, 5),
            ("age=1..2..3", QueryParseErrorKind::InvalidRange, 4, 7),
            ("age=foo..20", QueryParseErrorKind::InvalidRange, 4, 3),
            ("age=10..bar", QueryParseErrorKind::InvalidRange, 8, 3),
            ("age=20..10", QueryParseErrorKind::InvertedRange, 4, 6),
            ("foo OR", QueryParseErrorKind::ExpectedTerm, 6, 0),
            ("foo AND", QueryParseErrorKind::ExpectedTerm, 7, 0),
            ("foo &&", QueryParseErrorKind::ExpectedTerm, 6, 0),
            ("OR foo", QueryParseErrorKind::UnexpectedOperator, 0, 2),
            ("AND foo", QueryParseErrorKind::UnexpectedOperator, 0, 3),
            ("foo OR OR bar", QueryParseErrorKind::UnexpectedOperator, 7, 2),
            ("foo && OR bar", QueryParseErrorKind::UnexpectedOperator, 7, 2),
            ("foo OR AND bar", QueryParseErrorKind::UnexpectedOperator, 7, 3),
            ("foo || | bar", QueryParseErrorKind::UnexpectedOperator, 7, 1),
        ];

        for &(input, kind, offset, len) in cases {
            let err = TableFilterQuery::parse(input).unwrap_err();
            assert_eq!(err.kind, kind, "input={input:?}");
            assert_eq!(err.offset, offset, "input={input:?}");
            assert_eq!(err.len, len, "input={input:?}");
            assert_eq!(err.end(), offset + len, "input={input:?}");
            assert!(!err.message().is_empty());
            assert!(err.to_string().contains(err.message()));
            let _ = err.slice(input);
        }
        assert!(validate_query("status=200").is_ok());
        assert!(validate_query("status=").is_err());
    }

    // -- Capacity limits ----------------------------------------------------

    #[test]
    fn capacity_limits_terms_and_clauses() {
        let mut exact_terms = String::new();
        for i in 0..MAX_TERMS {
            if i > 0 {
                exact_terms.push(' ');
            }
            exact_terms.push('x');
        }
        let q = TableFilterQuery::parse(&exact_terms).unwrap();
        assert_eq!(q.term_count(), MAX_TERMS);
        assert_eq!(q.clause_count(), 1);

        exact_terms.push_str(" y");
        let err = TableFilterQuery::parse(&exact_terms).unwrap_err();
        assert_eq!(err.kind, QueryParseErrorKind::TooManyTerms);

        let mut exact_clauses = String::new();
        for i in 0..MAX_CLAUSES {
            if i > 0 {
                exact_clauses.push_str(" OR ");
            }
            exact_clauses.push('x');
        }
        let q = TableFilterQuery::parse(&exact_clauses).unwrap();
        assert_eq!(q.clause_count(), MAX_CLAUSES);
        assert_eq!(q.term_count(), MAX_CLAUSES);

        exact_clauses.push_str(" OR y");
        let err = TableFilterQuery::parse(&exact_clauses).unwrap_err();
        assert_eq!(err.kind, QueryParseErrorKind::TooManyClauses);
    }

    // -- Query API, Display round-trip, batch helpers -----------------------

    #[test]
    fn query_metadata_and_iterators() {
        let q = TableFilterQuery::parse("service:api -level=DEBUG status=200..599 OR timeout")
            .unwrap();
        assert_eq!(q.source(), "service:api -level=DEBUG status=200..599 OR timeout");
        assert!(q.references_column("SERVICE"));
        assert!(q.references_column("status"));
        assert!(!q.references_column("owner"));
        assert!(q.has_negation());
        assert!(q.has_numeric_terms());
        assert!(q.has_disjunction());

        let mut iter = q.clauses();
        assert_eq!(iter.len(), 2);
        let c0 = iter.next().unwrap();
        assert_eq!(c0.len(), 3);
        let c1 = iter.next_back().unwrap();
        assert_eq!(c1.len(), 1);
        assert!(iter.next().is_none());
        assert!(iter.next_back().is_none());
        assert_eq!(q.clause(0).unwrap().len(), 3);
        assert_eq!(q.clause(1).unwrap().len(), 1);
        assert!(q.clause(2).is_none());

        assert!(c0[0].column().unwrap().eq_ignore_ascii_case("service"));
        assert!(c0[1].is_negated());
        assert!(c0[2].is_numeric());
        assert!(c1[0].is_free_text());

        let inv = c0[0].inverted();
        assert!(inv.is_negated());
        assert!(!inv.inverted().is_negated());
    }

    #[test]
    fn display_round_trip() {
        let inputs = [
            "error -debug",
            r#"msg:"hello \"world\"" service:api"#,
            "status=200..499 latency>=12.5 -id=101 OR level!=INFO",
            r#""first name":"Alice Smith" "unit price">10"#,
            "a b OR c d OR e",
            "status!=200..299",
            r#"msg:"line1\nline2\tend""#,
            r#"tag:"a|b&&c""#,
            r#"note:"café""#,
        ];
        for input in inputs {
            let q1 = TableFilterQuery::parse(input).expect("initial parse failed");
            let printed = q1.to_string();
            let q2 = TableFilterQuery::parse(&printed).expect("round-trip parse failed");
            assert_eq!(q1, q2, "input={input:?} printed={printed:?}");
        }
    }

    #[test]
    fn parse_or_literal_fallback() {
        let ok = TableFilterQuery::parse_or_literal("level=ERROR");
        assert_eq!(ok.term_count(), 1);
        assert!(ok.references_column("level"));

        let fallback = TableFilterQuery::parse_or_literal("  status:  ");
        assert_eq!(fallback.term_count(), 1);
        assert!(fallback.terms()[0].is_free_text());

        let empty = TableFilterQuery::parse_or_literal("   ");
        assert!(empty.is_empty());
    }

    #[test]
    fn count_filter_indices_and_validate_columns() {
        let rows = sample_rows();
        let q = TableFilterQuery::parse("status>=200 -level=WARN").unwrap();
        assert_eq!(q.count_matching_rows(rows.iter().copied()), 3);

        let mut indices = [0usize; 2];
        let n = q.filter_indices(rows.len(), |i| rows[i], &mut indices);
        assert_eq!(n, 2);
        assert_eq!(&indices[..n], &[0, 2]);

        let mut empty_buf = [];
        assert_eq!(q.filter_indices(rows.len(), |i| rows[i], &mut empty_buf), 0);

        let mut full_buf = [0usize; 8];
        let n = q.filter_indices(rows.len(), |i| rows[i], &mut full_buf);
        assert_eq!(n, 3);
        assert_eq!(&full_buf[..n], &[0, 2, 4]);

        assert_eq!(validate_columns(&q, &rows[0]), None);
        let bad = TableFilterQuery::parse("service:api unknown_col=5").unwrap();
        assert_eq!(
            validate_columns(&bad, &rows[0]).unwrap().raw(),
            "unknown_col"
        );
    }

    // -- RowFieldView custom impls & non-searchable columns -----------------

    struct CustomRow<'a> {
        id: i32,
        name: &'a str,
        secret: &'a str,
        active: bool,
    }

    impl RowFieldView for CustomRow<'_> {
        fn field_count(&self) -> usize {
            4
        }

        fn column_name(&self, col_index: usize) -> Option<&str> {
            match col_index {
                0 => Some("id"),
                1 => Some("name"),
                2 => Some("secret"),
                3 => Some("active"),
                _ => None,
            }
        }

        fn field_text(&self, col_index: usize) -> Option<&str> {
            match col_index {
                1 => Some(self.name),
                2 => Some(self.secret),
                3 => Some(if self.active { "true" } else { "false" }),
                _ => None,
            }
        }

        fn field_number(&self, col_index: usize) -> Option<f64> {
            match col_index {
                0 => Some(self.id as f64),
                _ => None,
            }
        }

        fn is_searchable(&self, col_index: usize) -> bool {
            col_index != 2
        }
    }

    #[test]
    fn custom_row_non_searchable_and_ref_blanket_impl() {
        let row = CustomRow {
            id: 7,
            name: "alpha",
            secret: "topsecret",
            active: true,
        };
        let row_ref = &row;
        let q_free = TableFilterQuery::parse("topsecret").unwrap();
        assert!(!evaluate_row(&q_free, &row_ref));

        let q_col = TableFilterQuery::parse("secret:topsecret").unwrap();
        assert!(evaluate_row(&q_col, &row_ref));

        let q_combo = TableFilterQuery::parse("id=1..10 active=true name:alp").unwrap();
        assert!(evaluate_row(&q_combo, &row_ref));
    }

    #[test]
    fn slice_row_view_and_typed_field_bool() {
        let sr = SliceRowView::new(&[("host", "db-01.prod"), ("cpu", "78.5"), ("ok", "true")]);
        assert_eq!(sr.field_count(), 3);
        assert_eq!(sr.fields().len(), 3);
        assert_eq!(sr.column_name(9), None);
        assert_eq!(sr.field_text(9), None);
        let q = TableFilterQuery::parse("host:prod cpu>=75 cpu=50..80").unwrap();
        assert!(evaluate_row(&q, &sr));

        assert_eq!(TypedField::Bool(true).as_text(), Some("true"));
        assert_eq!(TypedField::Bool(false).as_text(), Some("false"));
        assert_eq!(TypedField::Bool(true).as_number(), None);
        assert_eq!(TypedField::Empty.as_text(), None);
        assert_eq!(TypedField::Empty.as_number(), None);
        assert_eq!(TypedField::Text("42").as_number(), Some(42.0));
        assert_eq!(TypedField::Text("hi").as_number(), None);
        assert_eq!(TypedField::Int(-3).as_number(), Some(-3.0));
        assert_eq!(TypedField::Number(2.5).as_number(), Some(2.5));
        assert_eq!(
            TypedField::Both {
                text: "$9.99",
                number: 9.99
            }
            .as_number(),
            Some(9.99)
        );
    }

    #[test]
    fn complex_real_world_queries() {
        let q = TableFilterQuery::parse(
            r#"(service:api status=500..599) OR (service:auth latency>=40) OR msg:"cold start""#,
        );
        // Parentheses are treated as literal text characters (not grouping syntax),
        // so `599)` is rejected as an invalid numeric range bound.
        assert_eq!(q.unwrap_err().kind, QueryParseErrorKind::InvalidRange);

        let q2 = TableFilterQuery::parse(
            r#"service:api status=500..599 latency>=200 OR service:auth status=429 OR msg:"cold start""#,
        )
        .unwrap();
        let rows = sample_rows();
        let mut hits = [0usize; 5];
        let n = q2.filter_indices(rows.len(), |i| rows[i], &mut hits);
        assert_eq!(&hits[..n], &[0, 1, 3]);

        // Hyphenated and dotted column names
        let metric_row = SliceRowView::new(&[("http-status", "502"), ("cpu.usage", "91.4")]);
        let q3 = TableFilterQuery::parse("http-status>=500 cpu.usage=90..100").unwrap();
        assert!(evaluate_row(&q3, &metric_row));
    }

    #[test]
    fn short_circuit_and_direct_term_clause_evaluation() {
        use core::cell::Cell;

        struct CountingRow<'a> {
            calls: Cell<usize>,
            fields: &'a [(&'a str, &'a str)],
        }

        impl RowFieldView for CountingRow<'_> {
            fn field_count(&self) -> usize {
                self.fields.len()
            }

            fn column_name(&self, col_index: usize) -> Option<&str> {
                self.fields.get(col_index).map(|&(name, _)| name)
            }

            fn field_text(&self, col_index: usize) -> Option<&str> {
                self.calls.set(self.calls.get() + 1);
                self.fields.get(col_index).map(|&(_, val)| val)
            }
        }

        let row = CountingRow {
            calls: Cell::new(0),
            fields: &[("a", "one"), ("b", "two"), ("c", "three")],
        };

        // AND short-circuits after first failing term.
        let q_and = TableFilterQuery::parse("a:zzz b:two c:three").unwrap();
        assert!(!evaluate_clause(q_and.terms(), &row));
        assert_eq!(row.calls.get(), 1);

        // OR short-circuits after first succeeding clause.
        row.calls.set(0);
        let q_or = TableFilterQuery::parse("a:one OR b:two OR c:three").unwrap();
        assert!(evaluate_row(&q_or, &row));
        assert_eq!(row.calls.get(), 1);

        // Direct single-term evaluation.
        assert!(evaluate_term(&q_or.terms()[0], &row));
        assert!(!evaluate_term(&q_and.terms()[0], &row));
    }

    #[test]
    fn quoted_escaped_column_name_and_validation() {
        let row = SliceRowView::new(&[("col \"x\"", "ok"), ("price", "  19.95 ")]);
        let q = TableFilterQuery::parse(r#""col \"x\"":ok price>=10 price<=20"#).unwrap();
        assert!(evaluate_row(&q, &row));
        assert_eq!(validate_columns(&q, &row), None);

        let missing = TableFilterQuery::parse(r#""col \"missing\"":ok"#).unwrap();
        assert!(validate_columns(&missing, &row).is_some());
        assert!(!evaluate_row(&missing, &row));
    }

    #[test]
    fn scientific_notation_and_whitespace_operator_edges() {
        let row = TypedRowView::new(&[
            ("freq", TypedField::Number(2.5e6)),
            ("temp", TypedField::Number(-12.25)),
            ("ratio", TypedField::Number(0.005)),
        ]);
        let q = TableFilterQuery::parse(
            "freq = 1e6..5e6 AND temp <= -1.2e1 AND ratio >= 5e-3",
        )
        .unwrap();
        assert!(evaluate_row(&q, &row));
        assert_eq!(q.clause_count(), 1);
        assert_eq!(q.term_count(), 3);

        let q_spaced_ne = TableFilterQuery::parse("freq != 1e6..2e6").unwrap();
        assert!(evaluate_row(&q_spaced_ne, &row));

        let q_quoted_num = TableFilterQuery::parse(r#"freq > "2e6""#).unwrap();
        assert!(evaluate_row(&q_quoted_num, &row));
    }

    #[test]
    fn single_quotes_and_multiline_whitespace() {
        let row = SliceRowView::new(&[
            ("author", "O'Brien"),
            ("title", "Hello World"),
            ("year", "2026"),
        ]);
        let q = TableFilterQuery::parse(
            "author:'O\\'Brien'\n\tAND\r\n title = 'hello world' \n year=2020..2030",
        )
        .unwrap();
        assert!(evaluate_row(&q, &row));

        let qs = q.to_string();
        let round = TableFilterQuery::parse(&qs).unwrap();
        assert!(evaluate_row(&round, &row));
        assert_eq!(round.term_count(), 3);
    }

    #[test]
    fn query_parse_error_slice_safety() {
        let input = "café";
        // Mid-UTF-8 byte offset must return empty slice rather than panic.
        let bad = QueryParseError::new(QueryParseErrorKind::UnexpectedToken, 4, 2);
        assert_eq!(bad.slice(input), "");
        let oob = QueryParseError::new(QueryParseErrorKind::UnexpectedToken, 99, 5);
        assert_eq!(oob.slice(input), "");
        let exact = QueryParseError::new(QueryParseErrorKind::UnexpectedToken, 0, 5);
        assert_eq!(exact.slice(input), "café");
    }

    #[test]
    fn empty_negated_and_double_negated_column_terms() {
        let row = SliceRowView::new(&[("a", "10"), ("b", "alpha")]);
        let q1 = TableFilterQuery::parse("-a=10").unwrap();
        assert!(!evaluate_row(&q1, &row));
        let q2 = TableFilterQuery::parse("-a!=10").unwrap();
        assert!(evaluate_row(&q2, &row));
        let q3 = TableFilterQuery::parse("-a=5..15").unwrap();
        assert!(!evaluate_row(&q3, &row));
        let q4 = TableFilterQuery::parse("-a=20..30").unwrap();
        assert!(evaluate_row(&q4, &row));
        let q5 = TableFilterQuery::parse("-b=alpha").unwrap();
        assert!(!evaluate_row(&q5, &row));
        let q6 = TableFilterQuery::parse("-b!=alpha").unwrap();
        assert!(evaluate_row(&q6, &row));
        let q7 = TableFilterQuery::parse("-b:alp").unwrap();
        assert!(!evaluate_row(&q7, &row));
        let q8 = TableFilterQuery::parse("-b:zzz").unwrap();
        assert!(evaluate_row(&q8, &row));
    }

    #[test]
    fn max_terms_across_multiple_clauses() {
        let mut s = String::new();
        for i in 0..MAX_TERMS {
            if i > 0 {
                if i % 4 == 0 {
                    s.push_str(" OR ");
                } else {
                    s.push(' ');
                }
            }
            s.push('t');
        }
        let q = TableFilterQuery::parse(&s).unwrap();
        assert_eq!(q.term_count(), MAX_TERMS);
        assert_eq!(q.clause_count(), MAX_CLAUSES);

        s.push_str(" extra");
        let err = TableFilterQuery::parse(&s).unwrap_err();
        assert_eq!(err.kind, QueryParseErrorKind::TooManyTerms);
    }

    #[test]
    fn free_text_and_column_text_with_escapes_round_trip() {
        let row = SliceRowView::new(&[("log", "line1\nline2\t\"quoted\"\\end")]);
        let q = TableFilterQuery::parse(r#"log:"line1\nline2\t\"quoted\"\\end""#).unwrap();
        assert!(evaluate_row(&q, &row));

        let q_sub = TableFilterQuery::parse(r#""\"quoted\"\\end""#).unwrap();
        assert!(evaluate_row(&q_sub, &row));

        let q_neg = TableFilterQuery::parse(r#"-"line1\nline2""#).unwrap();
        assert!(!evaluate_row(&q_neg, &row));

        let qs = q.to_string();
        let q_rt = TableFilterQuery::parse(&qs).unwrap();
        assert!(evaluate_row(&q_rt, &row));
    }
}
