// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Comma-separated include and `-exclude` text filter matching Dear ImGui's
//! `ImGuiTextFilter` and `ImGuiTextRange`.
//!
//! Uses safe byte index ranges into [`TextFilter::input_buf`] instead of raw
//! pointers, and performs zero heap allocations during [`TextFilter::build`],
//! [`TextFilter::set_filter`], [`TextFilter::clear`], and
//! [`TextFilter::pass_filter`] / [`TextFilter::pass_filter_bytes`] after warmup.

use crate::context::Context;
use crate::widgets::input_text;

/// Default maximum byte capacity of [`TextFilter::input_buf`], matching Dear
/// ImGui's `char InputBuf[256]`.
pub const DEFAULT_INPUT_BUF_CAPACITY: usize = 256;

/// Default widget label used by [`TextFilter::draw`], matching Dear ImGui's
/// `"Filter (inc,-exc)"`.
pub const DEFAULT_FILTER_LABEL: &str = "Filter (inc,-exc)";

/// ASCII-only blank check matching Dear ImGui's `ImCharIsBlankA`.
#[inline]
const fn is_blank_ascii(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

/// Zero-allocation ASCII case-insensitive byte substring search matching Dear
/// ImGui's `ImStristr`.
///
/// Returns the byte offset of the first occurrence of `needle` inside
/// `haystack`, folding ASCII letters (`a..=z`) to uppercase while comparing
/// non-ASCII bytes verbatim. Returns `None` if `needle` is empty, longer than
/// `haystack`, or not found.
#[inline]
pub fn str_istr(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0].to_ascii_uppercase();
    let tail = &needle[1..];
    let last_start = haystack.len() - needle.len();
    let mut i = 0;
    while i <= last_start {
        if haystack[i].to_ascii_uppercase() == first
            && haystack[i + 1..i + 1 + tail.len()].eq_ignore_ascii_case(tail)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Half-open byte range `[start, end)` referencing a slice of a text buffer.
///
/// Mirrors Dear ImGui's `ImGuiTextFilter::ImGuiTextRange` using safe indices
/// instead of raw pointers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextRange {
    /// Inclusive start byte offset.
    pub start: usize,
    /// Exclusive end byte offset.
    pub end: usize,
}

impl TextRange {
    /// Creates a new half-open byte range `[start, end)`.
    #[inline]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Returns `true` if the range contains no bytes (`ImGuiTextRange::empty`).
    #[inline]
    pub const fn empty(self) -> bool {
        self.start >= self.end
    }

    /// Returns the byte length of the range (saturating at `0` if inverted).
    #[inline]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if the range contains no bytes (idiomatic Rust alias for
    /// [`empty`](Self::empty)).
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the byte slice within `buf` referenced by this range.
    ///
    /// Out-of-bounds or inverted ranges clamp safely to an empty slice.
    #[inline]
    pub fn as_bytes(self, buf: &[u8]) -> &[u8] {
        let s = self.start.min(buf.len());
        let e = self.end.min(buf.len());
        if s < e { &buf[s..e] } else { &[] }
    }

    /// Returns the UTF-8 string slice within `buf` referenced by this range, or
    /// `""` if out of bounds or not on UTF-8 char boundaries.
    #[inline]
    pub fn as_str(self, buf: &str) -> &str {
        if self.start <= self.end {
            buf.get(self.start..self.end).unwrap_or("")
        } else {
            ""
        }
    }

    /// Splits this range on `separator`, clearing and reusing `out`
    /// (`ImGuiTextRange::split`).
    ///
    /// Matches Dear ImGui's exact behavior: trailing empty segments after a
    /// final separator are omitted, while leading or consecutive separators
    /// emit empty ranges.
    pub fn split(self, buf: &[u8], separator: u8, out: &mut Vec<TextRange>) {
        out.clear();
        let end = self.end.min(buf.len());
        let mut wb = self.start.min(end);
        let mut we = wb;
        while we < end {
            if buf[we] == separator {
                out.push(TextRange::new(wb, we));
                wb = we + 1;
            }
            we += 1;
        }
        if wb != we {
            out.push(TextRange::new(wb, we));
        }
    }
}

/// Comma-separated include/exclude text filter mirroring Dear ImGui's
/// `ImGuiTextFilter`.
///
/// Filter syntax:
/// - `""`: pass all lines.
/// - `"xxx"`: pass lines containing `"xxx"` (ASCII case-insensitive).
/// - `"xxx,yyy"`: pass lines containing `"xxx"` or `"yyy"`.
/// - `"-xxx"`: exclude lines containing `"xxx"`.
///
/// Leading and trailing ASCII spaces (`' '`) and tabs (`'\t'`) are trimmed from
/// each comma-separated term during [`build`](Self::build).
///
/// Matching preserves Dear ImGui's left-to-right short-circuit evaluation order.
/// For example, `"foo,-bar"` passes `"foobar"` because `"foo"` matches first,
/// whereas `"-bar,foo"` rejects `"foobar"` because `"-bar"` matches first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextFilter {
    /// Editable filter text buffer (mirrors `ImGuiTextFilter::InputBuf`).
    pub input_buf: String,
    /// Maximum byte length passed to `input_text` (defaults to
    /// [`DEFAULT_INPUT_BUF_CAPACITY`]).
    pub max_len: usize,
    /// Parsed comma-separated filter ranges into [`input_buf`](Self::input_buf)
    /// (mirrors `ImGuiTextFilter::Filters`).
    pub filters: Vec<TextRange>,
    /// Number of non-empty positive (include/grep) filter terms (mirrors
    /// `ImGuiTextFilter::CountGrep`).
    pub count_grep: usize,
}

impl Default for TextFilter {
    #[inline]
    fn default() -> Self {
        Self::new("")
    }
}

impl TextFilter {
    /// Creates a new filter initialized with `default_filter` and pre-reserved
    /// to at least [`DEFAULT_INPUT_BUF_CAPACITY`] bytes
    /// (`ImGuiTextFilter::ImGuiTextFilter`).
    #[inline]
    pub fn new(default_filter: &str) -> Self {
        Self::with_capacity(default_filter, DEFAULT_INPUT_BUF_CAPACITY)
    }

    /// Creates a new filter with an explicit maximum byte length for
    /// interactive `input_text` editing.
    ///
    /// If `default_filter` is longer than `max_len`, `max_len` is raised to
    /// `default_filter.len()` so the initial filter is never truncated or split
    /// mid-UTF-8 character.
    pub fn with_capacity(default_filter: &str, max_len: usize) -> Self {
        let effective_max = max_len.max(default_filter.len());
        let mut input_buf = String::with_capacity(effective_max);
        input_buf.push_str(default_filter);
        let mut filter = Self {
            input_buf,
            max_len: effective_max,
            filters: Vec::new(),
            count_grep: 0,
        };
        filter.build();
        filter
    }

    /// Draws the filter input widget with default label `"Filter (inc,-exc)"`
    /// and default item width (`ImGuiTextFilter::Draw`).
    ///
    /// Returns `true` and rebuilds the filter terms when the text changes.
    #[inline]
    pub fn draw(&mut self, ctx: &mut Context) -> bool {
        self.draw_ex(ctx, DEFAULT_FILTER_LABEL, 0.0)
    }

    /// Draws the filter input widget with a custom `label` and `width`
    /// (`ImGuiTextFilter::Draw`).
    ///
    /// When `width != 0.0`, calls `ctx.set_next_item_width(width)` before
    /// emitting `input_text`. Returns `true` and rebuilds the filter terms when
    /// the text changes.
    pub fn draw_ex(&mut self, ctx: &mut Context, label: &str, width: f32) -> bool {
        if width != 0.0 {
            ctx.set_next_item_width(width);
        }
        let value_changed = input_text(ctx, label, &mut self.input_buf, self.max_len);
        if value_changed {
            self.build();
        }
        value_changed
    }

    /// Returns `true` if `text` passes the compiled filter
    /// (`ImGuiTextFilter::PassFilter`).
    ///
    /// Evaluates comma-separated terms left-to-right and short-circuits on the
    /// first matching include (`true`) or `-exclude` (`false`) term. When no
    /// non-empty include terms are present (`count_grep == 0`), unmatched input
    /// passes implicitly.
    #[inline]
    pub fn pass_filter(&self, text: &str) -> bool {
        self.pass_filter_bytes(text.as_bytes())
    }

    /// Zero-allocation byte-slice variant of [`pass_filter`](Self::pass_filter),
    /// matching Dear ImGui's `PassFilter(text, text_end)` without requiring
    /// UTF-8 validation or raw pointers.
    pub fn pass_filter_bytes(&self, text: &[u8]) -> bool {
        if self.filters.is_empty() {
            return true;
        }

        let buf = self.input_buf.as_bytes();
        for &f in &self.filters {
            let token = f.as_bytes(buf);
            if token.is_empty() {
                continue;
            }
            if token[0] == b'-' {
                // Subtract: skip a bare "-" so typing '-' never hides every
                // line or reads past the token boundary.
                let needle = &token[1..];
                if !needle.is_empty() && str_istr(text, needle).is_some() {
                    return false;
                }
            } else {
                // Grep
                if str_istr(text, token).is_some() {
                    return true;
                }
            }
        }

        // Implicit * grep when no positive include filter was present.
        self.count_grep == 0
    }

    /// Parses [`input_buf`](Self::input_buf) into comma-separated trimmed
    /// [`TextRange`] entries (`ImGuiTextFilter::Build`).
    ///
    /// Reuses the existing `filters` vector capacity (zero heap allocations
    /// after warmup).
    pub fn build(&mut self) {
        let bytes = self.input_buf.as_bytes();
        TextRange::new(0, bytes.len()).split(bytes, b',', &mut self.filters);

        self.count_grep = 0;
        for f in &mut self.filters {
            while f.start < f.end && is_blank_ascii(bytes[f.start]) {
                f.start += 1;
            }
            while f.end > f.start && is_blank_ascii(bytes[f.end - 1]) {
                f.end -= 1;
            }
            if f.empty() {
                continue;
            }
            if bytes[f.start] != b'-' {
                self.count_grep += 1;
            }
        }
    }

    /// Replaces the filter text in place (reusing the existing buffer capacity)
    /// and rebuilds parsed filter ranges.
    pub fn set_filter(&mut self, filter: &str) {
        self.input_buf.clear();
        self.input_buf.push_str(filter);
        self.build();
    }

    /// Clears the filter text and resets parsed filter ranges
    /// (`ImGuiTextFilter::Clear`).
    #[inline]
    pub fn clear(&mut self) {
        self.input_buf.clear();
        self.build();
    }

    /// Returns `true` if any filter range is present
    /// (`ImGuiTextFilter::IsActive`).
    ///
    /// Mirrors Dear ImGui's `!Filters.empty()` check. Note that whitespace-only
    /// or comma-only input still creates empty trimmed ranges that pass all
    /// text; use [`has_effective_filters`](Self::has_effective_filters) to test
    /// whether at least one non-empty include or exclude term exists.
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.filters.is_empty()
    }

    /// Returns `true` if at least one non-empty include or `-exclude` term
    /// (excluding bare `"-"`) is active.
    #[inline]
    pub fn has_effective_filters(&self) -> bool {
        let bytes = self.input_buf.as_bytes();
        self.filters.iter().any(|&r| {
            let slice = r.as_bytes(bytes);
            !slice.is_empty() && slice != b"-"
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use crate::types::{Cond, Key, Vec2};

    #[test]
    fn default_empty_filter_passes_everything() {
        let f = TextFilter::default();
        assert!(!f.is_active());
        assert!(!f.has_effective_filters());
        assert_eq!(f.count_grep, 0);
        assert!(f.filters.is_empty());
        assert!(f.pass_filter(""));
        assert!(f.pass_filter("anything goes"));
    }

    #[test]
    fn single_and_multiple_include_filters_case_insensitive() {
        let f = TextFilter::new("foo, \tBaR\t ");
        assert!(f.is_active());
        assert!(f.has_effective_filters());
        assert_eq!(f.count_grep, 2);

        assert!(f.pass_filter("foo"));
        assert!(f.pass_filter("FOO"));
        assert!(f.pass_filter("prefix-Foo-suffix"));
        assert!(f.pass_filter("bar"));
        assert!(f.pass_filter("bAr"));
        assert!(!f.pass_filter("baz"));
        assert!(!f.pass_filter(""));
    }

    #[test]
    fn internal_whitespace_is_preserved_in_tokens() {
        let f = TextFilter::new("  hello world  ");
        assert_eq!(f.filters.len(), 1);
        assert_eq!(f.filters[0].as_str(&f.input_buf), "hello world");
        assert!(f.pass_filter("say HELLO WORLD!"));
        assert!(!f.pass_filter("helloworld"));
    }

    #[test]
    fn exclude_only_filters_implicitly_include_rest() {
        let f = TextFilter::new("-debug, -trace");
        assert!(f.is_active());
        assert!(f.has_effective_filters());
        assert_eq!(f.count_grep, 0);

        assert!(f.pass_filter("info: ready"));
        assert!(f.pass_filter(""));
        assert!(!f.pass_filter("DEBUG: noisy"));
        assert!(!f.pass_filter("trace frame 1"));
    }

    #[test]
    fn mixed_filters_preserve_left_to_right_short_circuit_order() {
        let include_first = TextFilter::new("foo,-bar");
        assert_eq!(include_first.count_grep, 1);
        assert!(include_first.pass_filter("foobar"));
        assert!(include_first.pass_filter("foo"));
        assert!(!include_first.pass_filter("bar"));
        assert!(!include_first.pass_filter("baz"));

        let exclude_first = TextFilter::new("-bar,foo");
        assert_eq!(exclude_first.count_grep, 1);
        assert!(!exclude_first.pass_filter("foobar"));
        assert!(exclude_first.pass_filter("foo"));
        assert!(!exclude_first.pass_filter("bar"));
        assert!(!exclude_first.pass_filter("baz"));
    }

    #[test]
    fn edge_cases_bare_minus_commas_and_blank_input() {
        let bare_minus = TextFilter::new("-");
        assert!(bare_minus.is_active());
        assert!(!bare_minus.has_effective_filters());
        assert_eq!(bare_minus.count_grep, 0);
        assert!(bare_minus.pass_filter("keep me"));
        assert!(bare_minus.pass_filter("has-dash,and,comma"));

        let minus_with_comma = TextFilter::new("-,foo");
        assert_eq!(minus_with_comma.count_grep, 1);
        assert!(minus_with_comma.pass_filter("foo,bar"));
        assert!(!minus_with_comma.pass_filter("bar,baz"));

        let spaces = TextFilter::new("   , \t ");
        assert!(spaces.is_active());
        assert!(!spaces.has_effective_filters());
        assert_eq!(spaces.count_grep, 0);
        assert!(spaces.pass_filter("still visible"));

        let empty_comma = TextFilter::new(",");
        assert!(empty_comma.is_active());
        assert!(!empty_comma.has_effective_filters());
        assert!(empty_comma.pass_filter("still visible"));
    }

    #[test]
    fn text_range_split_matches_dear_imgui_semantics() {
        let mut out = Vec::new();

        TextRange::new(0, 0).split(b"", b',', &mut out);
        assert!(out.is_empty());

        let s = b"foo,";
        TextRange::new(0, s.len()).split(s, b',', &mut out);
        assert_eq!(out, vec![TextRange::new(0, 3)]);

        let s = b",foo";
        TextRange::new(0, s.len()).split(s, b',', &mut out);
        assert_eq!(out, vec![TextRange::new(0, 0), TextRange::new(1, 4)]);

        let s = b"a,,b";
        TextRange::new(0, s.len()).split(s, b',', &mut out);
        assert_eq!(
            out,
            vec![
                TextRange::new(0, 1),
                TextRange::new(2, 2),
                TextRange::new(3, 4),
            ]
        );
    }

    #[test]
    fn text_range_clamps_safely_if_buffer_shrinks_without_rebuild() {
        let mut f = TextFilter::new("abcdef,ghijkl");
        f.input_buf.truncate(2);
        assert_eq!(f.filters[0].as_str(&f.input_buf), "");
        assert_eq!(f.filters[1].as_bytes(f.input_buf.as_bytes()), b"");
        let _ = f.pass_filter("ab");
    }

    #[test]
    fn str_istr_handles_ascii_case_bounds_and_utf8() {
        assert_eq!(str_istr(b"hello", b""), None);
        assert_eq!(str_istr(b"hi", b"hello"), None);
        assert_eq!(str_istr(b"Hello", b"he"), Some(0));
        assert_eq!(str_istr(b"Hello", b"LL"), Some(2));
        assert_eq!(str_istr(b"Hello", b"lo"), Some(3));
        assert_eq!(str_istr(b"a", b"A"), Some(0));
        assert_eq!(str_istr(b"Hello", b"world"), None);
        assert_eq!(
            str_istr("café latte".as_bytes(), "CAFÉ".as_bytes()),
            None // non-ASCII case is matched verbatim (matching ImToUpper)
        );
        assert_eq!(
            str_istr("café latte".as_bytes(), "café".as_bytes()),
            Some(0)
        );
        assert_eq!(
            str_istr("café Latte".as_bytes(), "latte".as_bytes()),
            Some(6)
        );
    }

    #[test]
    fn pass_filter_bytes_accepts_arbitrary_non_utf8_bytes() {
        let f = TextFilter::new("err");
        assert!(f.pass_filter_bytes(b"\xff\xfeERR\x00\x80"));
        assert!(!f.pass_filter_bytes(b"\xff\xfeOK\x00\x80"));
    }

    #[test]
    fn set_filter_and_clear_reuse_allocations() {
        let mut f = TextFilter::new("alpha,beta,gamma,delta");
        let buf_cap = f.input_buf.capacity();
        let filters_cap = f.filters.capacity();

        f.set_filter("one,two");
        assert_eq!(f.input_buf.capacity(), buf_cap);
        assert_eq!(f.filters.capacity(), filters_cap);
        assert!(f.pass_filter("two"));
        assert!(!f.pass_filter("alpha"));

        f.clear();
        assert_eq!(f.input_buf.capacity(), buf_cap);
        assert_eq!(f.filters.capacity(), filters_cap);
        assert!(!f.is_active());
        assert!(f.pass_filter("alpha"));
    }

    #[test]
    fn with_capacity_raises_max_len_for_long_default_filter() {
        let long = "a".repeat(DEFAULT_INPUT_BUF_CAPACITY + 32);
        let f = TextFilter::new(&long);
        assert_eq!(f.input_buf.len(), long.len());
        assert_eq!(f.max_len, long.len());
        assert!(f.pass_filter(&long));

        let custom = TextFilter::with_capacity("x", 16);
        assert_eq!(custom.max_len, 16);
    }

    #[test]
    fn draw_rebuilds_on_input_and_draw_ex_applies_width() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut filter = TextFilter::new("Old");

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 140.0), Cond::ALWAYS);
        ctx.begin("FilterWin");
        let _ = filter.draw_ex(&mut ctx, "##filter", 120.0);
        assert_eq!(ctx.get_item_rect_size().x, 120.0);
        ctx.end();
        ctx.end_frame();

        ctx.add_key_event(Key::Tab, true);
        ctx.new_frame();
        ctx.begin("FilterWin");
        let _ = filter.draw(&mut ctx);
        ctx.end();
        ctx.end_frame();

        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        ctx.begin("FilterWin");
        let _ = filter.draw(&mut ctx);
        ctx.end();
        ctx.end_frame();

        ctx.add_key_event(Key::Enter, false);
        ctx.add_input_character('N');
        ctx.new_frame();
        ctx.begin("FilterWin");
        assert!(filter.draw(&mut ctx));
        ctx.end();
        ctx.end_frame();

        assert_eq!(filter.input_buf, "N");
        assert!(filter.pass_filter("NewItem"));
        assert!(!filter.pass_filter("OldItem"));
    }
}
