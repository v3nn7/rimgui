// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Growable, capacity-preserving UTF-8 text buffer ported from Dear ImGui's
//! `ImGuiTextBuffer`.
//!
//! Unlike the C++ original, this buffer is NUL-free and guaranteed valid UTF-8:
//! callers read text via [`TextBuffer::as_str`] or [`Deref<Target = str>`]
//! instead of `c_str()`, and format into it via [`core::fmt::Write`] /
//! [`TextBuffer::append_fmt`] instead of `printf`-style varargs.

use core::borrow::Borrow;
use core::fmt;
use core::ops::Deref;

/// Growable, capacity-preserving UTF-8 text buffer (1:1 port of Dear ImGui's
/// `ImGuiTextBuffer`).
///
/// Calling [`TextBuffer::clear`] resets the length to `0` while keeping the
/// backing allocation intact, so repeated per-frame appends and formatting
/// perform zero heap allocations after warmup.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextBuffer {
    buf: String,
}

impl TextBuffer {
    /// Creates an empty text buffer without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self { buf: String::new() }
    }

    /// Creates an empty text buffer pre-allocated for at least `capacity` bytes.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: String::with_capacity(capacity),
        }
    }

    /// Returns the length of the buffer in UTF-8 bytes (equivalent to
    /// `ImGuiTextBuffer::size()` without a trailing NUL byte).
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if the buffer contains zero bytes (equivalent to
    /// `ImGuiTextBuffer::empty()`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Returns the allocated capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Returns the buffer contents as a UTF-8 string slice (replaces
    /// `ImGuiTextBuffer::c_str()`, `begin()`, and `end()`).
    #[inline]
    pub fn as_str(&self) -> &str {
        self.buf.as_str()
    }

    /// Returns the buffer contents as a mutable UTF-8 string slice.
    #[inline]
    pub fn as_mut_str(&mut self) -> &mut str {
        self.buf.as_mut_str()
    }

    /// Returns the buffer contents as raw UTF-8 bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.buf.as_bytes()
    }

    /// Returns the byte at `index`, or `None` if `index >= self.len()`.
    ///
    /// Safe equivalent of `ImGuiTextBuffer::operator[]`.
    #[inline]
    pub fn byte_at(&self, index: usize) -> Option<u8> {
        self.buf.as_bytes().get(index).copied()
    }

    /// Returns the subslice `start..end`, or `None` if the range is out of
    /// bounds or does not fall on UTF-8 character boundaries.
    #[inline]
    pub fn slice(&self, start: usize, end: usize) -> Option<&str> {
        self.buf.get(start..end)
    }

    /// Returns an iterator over the lines in the buffer.
    #[inline]
    pub fn lines(&self) -> core::str::Lines<'_> {
        self.buf.lines()
    }

    /// Returns an iterator over the Unicode scalar values in the buffer.
    #[inline]
    pub fn chars(&self) -> core::str::Chars<'_> {
        self.buf.chars()
    }

    /// Consumes the buffer and returns its backing [`String`].
    #[inline]
    pub fn into_string(self) -> String {
        self.buf
    }

    /// Clears the buffer contents while preserving its allocated capacity.
    ///
    /// Subsequent [`append`](Self::append) and [`append_fmt`](Self::append_fmt)
    /// calls reuse the existing allocation until capacity is exceeded.
    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Clears the buffer contents and releases its allocated memory.
    #[inline]
    pub fn clear_and_shrink(&mut self) {
        self.buf.clear();
        self.buf.shrink_to_fit();
    }

    /// Ensures the buffer's total capacity is at least `total_capacity` bytes.
    ///
    /// Matches Dear ImGui's `ImGuiTextBuffer::reserve(capacity)` semantics
    /// (total capacity, not additional bytes beyond `len()`).
    #[inline]
    pub fn reserve(&mut self, total_capacity: usize) {
        if total_capacity > self.buf.capacity() {
            self.buf.reserve(total_capacity - self.buf.len());
        }
    }

    /// Reserves capacity for at least `additional` more bytes to be appended
    /// beyond the current [`len`](Self::len).
    #[inline]
    pub fn reserve_additional(&mut self, additional: usize) {
        self.buf.reserve(additional);
    }

    /// Shrinks the capacity of the buffer as much as possible.
    #[inline]
    pub fn shrink_to_fit(&mut self) {
        self.buf.shrink_to_fit();
    }

    /// Shrinks the capacity of the buffer with a lower bound of `min_capacity`.
    #[inline]
    pub fn shrink_to(&mut self, min_capacity: usize) {
        self.buf.shrink_to(min_capacity);
    }

    /// Truncates the buffer to at most `new_len` bytes, clamping down to the
    /// nearest UTF-8 character boundary if `new_len` falls inside a multi-byte
    /// code point. Preserves allocated capacity.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.buf.len() {
            return;
        }
        let mut end = new_len;
        while end > 0 && !self.buf.is_char_boundary(end) {
            end -= 1;
        }
        self.buf.truncate(end);
    }

    /// Replaces the buffer contents with `s` while preserving capacity.
    #[inline]
    pub fn set(&mut self, s: &str) {
        self.buf.clear();
        self.buf.push_str(s);
    }

    /// Replaces the buffer contents with formatted arguments while preserving
    /// capacity.
    #[inline]
    pub fn set_fmt(&mut self, args: fmt::Arguments<'_>) {
        self.buf.clear();
        let _ = fmt::write(self, args);
    }

    /// Appends a UTF-8 string slice (equivalent to
    /// `ImGuiTextBuffer::append(str)`).
    #[inline]
    pub fn append(&mut self, s: &str) {
        self.buf.push_str(s);
    }

    /// Appends the subslice `&s[start..end]` (equivalent to
    /// `ImGuiTextBuffer::append(str, str_end)`).
    ///
    /// Returns `true` if `start..end` is in bounds and on UTF-8 character
    /// boundaries; otherwise leaves the buffer unchanged and returns `false`.
    #[inline]
    pub fn append_range(&mut self, s: &str, start: usize, end: usize) -> bool {
        match s.get(start..end) {
            Some(sub) => {
                self.buf.push_str(sub);
                true
            }
            None => false,
        }
    }

    /// Appends a single Unicode scalar value.
    #[inline]
    pub fn append_char(&mut self, ch: char) {
        self.buf.push(ch);
    }

    /// Appends `s` followed by a newline (`'\n'`).
    #[inline]
    pub fn append_line(&mut self, s: &str) {
        self.buf.reserve(s.len().saturating_add(1));
        self.buf.push_str(s);
        self.buf.push('\n');
    }

    /// Appends an arbitrary byte slice, replacing each maximal invalid UTF-8
    /// subsequence with `U+FFFD` without allocating a temporary `String`.
    pub fn append_lossy(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.buf.reserve(bytes.len());
        for chunk in bytes.utf8_chunks() {
            self.buf.push_str(chunk.valid());
            if !chunk.invalid().is_empty() {
                self.buf.push(char::REPLACEMENT_CHARACTER);
            }
        }
    }

    /// Appends formatted text via [`core::fmt::Write`] (replaces
    /// `ImGuiTextBuffer::appendf` and `appendfv`).
    ///
    /// Infallible convenience wrapper that ignores any [`fmt::Error`] returned
    /// by a custom [`fmt::Display`] implementation. Use
    /// [`try_append_fmt`](Self::try_append_fmt) or `write!` when errors matter.
    #[inline]
    pub fn append_fmt(&mut self, args: fmt::Arguments<'_>) {
        let _ = fmt::write(self, args);
    }

    /// Appends formatted text via [`core::fmt::Write`], returning any
    /// formatting error produced by the arguments.
    #[inline]
    pub fn try_append_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        fmt::write(self, args)
    }
}

impl fmt::Write for TextBuffer {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.buf.push_str(s);
        Ok(())
    }

    #[inline]
    fn write_char(&mut self, c: char) -> fmt::Result {
        self.buf.push(c);
        Ok(())
    }
}

impl fmt::Display for TextBuffer {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.buf)
    }
}

impl Deref for TextBuffer {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        self.buf.as_str()
    }
}

impl AsRef<str> for TextBuffer {
    #[inline]
    fn as_ref(&self) -> &str {
        self.buf.as_str()
    }
}

impl AsRef<[u8]> for TextBuffer {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.buf.as_bytes()
    }
}

impl Borrow<str> for TextBuffer {
    #[inline]
    fn borrow(&self) -> &str {
        self.buf.as_str()
    }
}

impl From<&str> for TextBuffer {
    #[inline]
    fn from(s: &str) -> Self {
        Self {
            buf: String::from(s),
        }
    }
}

impl From<String> for TextBuffer {
    #[inline]
    fn from(buf: String) -> Self {
        Self { buf }
    }
}

impl From<TextBuffer> for String {
    #[inline]
    fn from(text: TextBuffer) -> Self {
        text.buf
    }
}

impl PartialEq<str> for TextBuffer {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.buf == other
    }
}

impl PartialEq<&str> for TextBuffer {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.buf == *other
    }
}

impl PartialEq<String> for TextBuffer {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self.buf == *other
    }
}

impl Extend<char> for TextBuffer {
    #[inline]
    fn extend<I: IntoIterator<Item = char>>(&mut self, iter: I) {
        self.buf.extend(iter);
    }
}

impl<'a> Extend<&'a str> for TextBuffer {
    #[inline]
    fn extend<I: IntoIterator<Item = &'a str>>(&mut self, iter: I) {
        self.buf.extend(iter);
    }
}

impl Extend<String> for TextBuffer {
    #[inline]
    fn extend<I: IntoIterator<Item = String>>(&mut self, iter: I) {
        self.buf.extend(iter);
    }
}

impl FromIterator<char> for TextBuffer {
    #[inline]
    fn from_iter<I: IntoIterator<Item = char>>(iter: I) -> Self {
        Self {
            buf: iter.into_iter().collect(),
        }
    }
}

impl<'a> FromIterator<&'a str> for TextBuffer {
    #[inline]
    fn from_iter<I: IntoIterator<Item = &'a str>>(iter: I) -> Self {
        Self {
            buf: iter.into_iter().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::fmt::Write as _;
    use std::collections::HashMap;

    struct FailingDisplay;

    impl fmt::Display for FailingDisplay {
        fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
            Err(fmt::Error)
        }
    }

    #[test]
    fn new_and_default_are_empty() {
        let buf = TextBuffer::new();
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
        assert_eq!(buf.capacity(), 0);
        assert_eq!(buf.as_str(), "");
        assert_eq!(buf.as_bytes(), b"");
        assert_eq!(buf.byte_at(0), None);
        assert_eq!(buf.slice(0, 0), Some(""));
        assert_eq!(buf, TextBuffer::default());
    }

    #[test]
    fn append_and_utf8_multibyte() {
        let mut buf = TextBuffer::new();
        buf.append("hello ");
        buf.append("café ");
        buf.append("日本語 ");
        buf.append("🦀");
        assert_eq!(buf.as_str(), "hello café 日本語 🦀");
        assert_eq!(&*buf, "hello café 日本語 🦀");
        assert_eq!(buf.len(), "hello café 日本語 🦀".len());
        assert_eq!(buf.chars().count(), 16);
        assert_eq!(buf.to_string(), "hello café 日本語 🦀");
        let bytes: &[u8] = buf.as_ref();
        assert_eq!(bytes, buf.as_bytes());
    }

    #[test]
    fn append_range_bounds_and_utf8_boundaries() {
        let sample = "aé中🦀z";
        // Byte offsets: 'a' = 0..1, 'é' = 1..3, '中' = 3..6, '🦀' = 6..10, 'z' = 10..11
        let mut buf = TextBuffer::new();
        assert!(buf.append_range(sample, 1, 6));
        assert_eq!(buf.as_str(), "é中");
        assert!(buf.append_range(sample, 6, 6));
        assert_eq!(buf.as_str(), "é中");

        // Mid-codepoint boundaries and invalid ranges must fail without mutating.
        assert!(!buf.append_range(sample, 2, 6));
        assert!(!buf.append_range(sample, 1, 4));
        assert!(!buf.append_range(sample, 7, 10));
        assert!(!buf.append_range(sample, 6, 3));
        assert!(!buf.append_range(sample, 0, 99));
        assert_eq!(buf.as_str(), "é中");
    }

    #[test]
    fn clear_preserves_capacity_and_reuse() {
        let mut buf = TextBuffer::with_capacity(64);
        buf.append("some initial text for warmup");
        let cap = buf.capacity();
        assert!(cap >= 64);

        buf.clear();
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
        assert_eq!(buf.capacity(), cap);
        assert_eq!(buf.as_str(), "");

        buf.append("reused");
        assert_eq!(buf.as_str(), "reused");
        assert_eq!(buf.capacity(), cap);

        buf.clear_and_shrink();
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 0);
    }

    #[test]
    fn reserve_matches_total_capacity_semantics() {
        let mut buf = TextBuffer::new();
        buf.reserve(128);
        let initial_cap = buf.capacity();
        assert!(initial_cap >= 128);

        buf.append(&"x".repeat(50));
        // Total capacity 80 is already satisfied; must be a no-op.
        buf.reserve(80);
        assert_eq!(buf.capacity(), initial_cap);

        buf.reserve_additional(200);
        assert!(buf.capacity() >= buf.len() + 200);

        buf.shrink_to(100);
        assert!(buf.capacity() >= 100);

        buf.shrink_to_fit();
        assert!(buf.capacity() >= buf.len());
    }

    #[test]
    fn truncate_clamps_to_char_boundary() {
        let mut buf = TextBuffer::from("aé中🦀");
        let cap = buf.capacity();

        // Past end is a no-op.
        buf.truncate(100);
        assert_eq!(buf.as_str(), "aé中🦀");

        // Inside 4-byte emoji (6..10).
        buf.truncate(8);
        assert_eq!(buf.as_str(), "aé中");

        // Inside 3-byte CJK char (3..6).
        buf.truncate(4);
        assert_eq!(buf.as_str(), "aé");

        // Inside 2-byte Latin char (1..3).
        buf.truncate(2);
        assert_eq!(buf.as_str(), "a");

        buf.truncate(0);
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), cap);
    }

    #[test]
    fn fmt_write_and_append_fmt() {
        let mut buf = TextBuffer::with_capacity(64);
        let cap = buf.capacity();

        buf.append_fmt(format_args!("fps={:.1}, ", 60.0_f32));
        write!(buf, "frame={}", 42).unwrap();
        writeln!(buf, "!").unwrap();
        assert_eq!(buf.as_str(), "fps=60.0, frame=42!\n");
        assert_eq!(buf.capacity(), cap);

        buf.set_fmt(format_args!("x={}", 7));
        assert_eq!(buf.as_str(), "x=7");
        assert_eq!(buf.capacity(), cap);

        assert!(buf.try_append_fmt(format_args!("{}", FailingDisplay)).is_err());
        buf.append_fmt(format_args!("{}", FailingDisplay));
        assert_eq!(buf.as_str(), "x=7");
    }

    #[test]
    fn append_lossy_valid_and_invalid_utf8() {
        let mut buf = TextBuffer::new();
        buf.append_lossy(b"");
        assert!(buf.is_empty());

        buf.append_lossy(b"ok ");
        buf.append_lossy(&[b'A', 0xFF, b'B', 0xC3, 0x28, 0xFE, 0xFF]);
        assert_eq!(buf.as_str(), "ok A\u{FFFD}B\u{FFFD}(\u{FFFD}\u{FFFD}");
    }

    #[test]
    fn append_char_line_and_set() {
        let mut buf = TextBuffer::with_capacity(32);
        let cap = buf.capacity();
        buf.append_line("first");
        buf.append_char('>');
        buf.append("second");
        assert_eq!(buf.as_str(), "first\n>second");
        assert_eq!(buf.lines().collect::<Vec<_>>(), vec!["first", ">second"]);

        buf.set("replaced");
        assert_eq!(buf.as_str(), "replaced");
        assert_eq!(buf.capacity(), cap);
    }

    #[test]
    fn conversions_equality_and_collection_traits() {
        let from_str = TextBuffer::from("alpha");
        let from_string = TextBuffer::from(String::from("alpha"));
        assert_eq!(from_str, from_string);
        assert_eq!(from_str, *"alpha");
        assert_eq!(from_str, "alpha");
        assert_eq!(from_str, String::from("alpha"));

        let mut map = HashMap::new();
        map.insert(from_str.clone(), 123);
        assert_eq!(map.get("alpha"), Some(&123));

        let owned: String = from_string.into();
        assert_eq!(owned, "alpha");
        assert_eq!(from_str.into_string(), "alpha");

        let mut from_chars: TextBuffer = ['h', 'i'].into_iter().collect();
        from_chars.extend(['!']);
        from_chars.extend([" there"]);
        from_chars.extend([String::from(" :)")]);
        assert_eq!(from_chars.as_str(), "hi! there :)");

        let from_slices: TextBuffer = ["foo", "bar"].into_iter().collect();
        assert_eq!(from_slices.as_str(), "foobar");
    }

    #[test]
    fn slice_byte_at_and_as_mut_str() {
        let mut buf = TextBuffer::from("hello");
        assert_eq!(buf.byte_at(0), Some(b'h'));
        assert_eq!(buf.byte_at(4), Some(b'o'));
        assert_eq!(buf.byte_at(5), None);
        assert_eq!(buf.slice(1, 4), Some("ell"));
        assert_eq!(buf.slice(4, 1), None);
        assert_eq!(buf.slice(0, 6), None);

        buf.as_mut_str().make_ascii_uppercase();
        assert_eq!(buf.as_str(), "HELLO");
    }

    #[test]
    fn no_reallocation_across_frames_after_warmup() {
        let mut buf = TextBuffer::new();
        // Warmup frame.
        buf.append_fmt(format_args!("frame={:03} dt={:.3}ms", 0, 16.667_f32));
        let warmup_cap = buf.capacity();

        for frame in 1..100 {
            buf.clear();
            buf.append_fmt(format_args!("frame={:03} dt={:.3}ms", frame, 16.667_f32));
            assert_eq!(buf.capacity(), warmup_cap);
        }
        assert_eq!(buf.as_str(), "frame=099 dt=16.667ms");
    }
}
