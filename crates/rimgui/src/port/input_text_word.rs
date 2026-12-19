// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! UTF-8 word boundary navigation, deletion, and double-click word selection
//! for `InputText`, matching Dear ImGui's `is_word_boundary_from_right`,
//! `is_word_boundary_from_left`, `STB_TEXTEDIT_MOVEWORDLEFT_IMPL`,
//! `STB_TEXTEDIT_MOVEWORDRIGHT_WIN`/`MAC`, and double-click selection logic.
//!
//! All functions operate in pure safe Rust on UTF-8 byte indices with zero heap
//! allocations and clamp incoming byte offsets to valid character boundaries.

use crate::context::Context;
use crate::internal::Io;
use crate::types::{InputTextFlags, Key};

/// Coarse character classification used for word navigation and double-click
/// selection.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WordCharClass {
    /// Blank horizontal whitespace (`' '`, `'\t'`, `'\u{3000}'`, and other
    /// Unicode whitespace excluding `'\n'` and `'\r'`).
    Whitespace,
    /// Delimiter / punctuation separator matching Dear ImGui's
    /// `is_separator()`.
    Separator,
    /// Word content character (letters, digits, `'_'`, and non-separator
    /// symbols).
    Word,
}

/// Strategy used by [`next_word_boundary_ex`] and related forward word actions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum WordBreakMode {
    /// Stops at the start of the next word or separator run, matching Dear
    /// ImGui's Windows/Linux default (`STB_TEXTEDIT_MOVEWORDRIGHT_WIN`).
    #[default]
    StartOfWord,
    /// Stops at the end of the current/next word or separator run, matching
    /// macOS-style word-end navigation.
    EndOfWord,
}

/// Outcome returned by [`handle_input_text_word_keys`] and
/// [`handle_input_text_word_keys_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct InputTextWordResult {
    /// `true` if `cursor` or `select_start` changed.
    pub cursor_moved: bool,
    /// `true` if the text buffer was mutated.
    pub text_changed: bool,
}

/// Returns `true` if `ch` is treated as blank whitespace for word boundary
/// checks (matching Dear ImGui's `ImCharIsBlankW` plus Unicode horizontal
/// whitespace such as NBSP). Line endings (`'\n'`, `'\r'`) are classified as
/// separators instead so they always form boundaries.
#[inline]
pub fn is_word_blank(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\u{3000}') || (ch.is_whitespace() && !matches!(ch, '\n' | '\r'))
}

/// Returns `true` if `ch` is a word separator, matching Dear ImGui's
/// `is_separator()` table in `imgui_widgets.cpp`.
#[inline]
pub fn is_word_separator(ch: char) -> bool {
    matches!(
        ch,
        ',' | ';' | '(' | ')' | '{' | '}' | '[' | ']' | '|' | '\n' | '\r' | '.' | '!'
    )
}

/// Classifies `ch` into [`WordCharClass`].
#[inline]
pub fn classify_word_char(ch: char) -> WordCharClass {
    if is_word_blank(ch) {
        WordCharClass::Whitespace
    } else if is_word_separator(ch) {
        WordCharClass::Separator
    } else {
        WordCharClass::Word
    }
}

/// Clamps `pos` to `0..=s.len()`, rounding down to the nearest valid UTF-8
/// character boundary.
#[inline]
pub fn clamp_char_boundary(s: &str, mut pos: usize) -> usize {
    if pos > s.len() {
        pos = s.len();
    }
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Returns the UTF-8 byte index of the character immediately before `idx`, or
/// `0` if `idx == 0`.
#[inline]
pub fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = clamp_char_boundary(s, idx);
    if i == 0 {
        return 0;
    }
    i -= 1;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Returns the UTF-8 byte index immediately after the character at `idx`, or
/// `s.len()` if `idx >= s.len()`.
#[inline]
pub fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = clamp_char_boundary(s, idx);
    if i >= s.len() {
        return s.len();
    }
    i += 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Normalized `(lo, hi)` UTF-8 byte range when `cursor != anchor`, or `None`
/// if the selection is empty.
#[inline]
pub fn normalized_selection_range(
    buf: &str,
    cursor: usize,
    anchor: usize,
) -> Option<(usize, usize)> {
    let a = clamp_char_boundary(buf, cursor);
    let b = clamp_char_boundary(buf, anchor);
    if a == b {
        None
    } else if a < b {
        Some((a, b))
    } else {
        Some((b, a))
    }
}

/// Returns the character immediately before a valid UTF-8 byte boundary `idx`.
#[inline]
fn prev_char_at(s: &str, idx: usize) -> Option<char> {
    if idx == 0 || idx > s.len() {
        return None;
    }
    s[..idx].chars().next_back()
}

/// Returns the character starting at a valid UTF-8 byte boundary `idx`.
#[inline]
fn curr_char_at(s: &str, idx: usize) -> Option<char> {
    if idx >= s.len() {
        return None;
    }
    s[idx..].chars().next()
}

/// Returns `true` if `idx` is a word boundary when moving across the start of
/// words/separator runs, matching Dear ImGui's `is_word_boundary_from_right`.
#[inline]
pub fn is_word_boundary_from_right(s: &str, idx: usize) -> bool {
    is_word_boundary_from_right_ex(s, idx, InputTextFlags::NONE)
}

/// Extended [`is_word_boundary_from_right`] honoring
/// [`InputTextFlags::PASSWORD`].
///
/// When `PASSWORD` is set, every character boundary reports `true` so
/// `Ctrl+Arrow` and `Ctrl+Backspace`/`Ctrl+Delete` cannot leak the positions
/// of blanks or separators inside a masked field (matching Dear ImGui 1:1).
#[inline]
pub fn is_word_boundary_from_right_ex(s: &str, idx: usize, flags: InputTextFlags) -> bool {
    let i = clamp_char_boundary(s, idx);
    if flags.contains(InputTextFlags::PASSWORD) || i == 0 {
        return true;
    }
    let (Some(prev), Some(curr)) = (prev_char_at(s, i), curr_char_at(s, i)) else {
        return false;
    };
    let prev_white = is_word_blank(prev);
    let prev_separ = is_word_separator(prev);
    let curr_white = is_word_blank(curr);
    let curr_separ = is_word_separator(curr);
    ((prev_white || prev_separ) && !(curr_separ || curr_white)) || (curr_separ && !prev_separ)
}

/// Returns `true` if `idx` is a word boundary when stopping at the end of
/// words/separator runs (macOS-style forward word navigation).
#[inline]
pub fn is_word_boundary_from_left(s: &str, idx: usize) -> bool {
    is_word_boundary_from_left_ex(s, idx, InputTextFlags::NONE)
}

/// Extended [`is_word_boundary_from_left`] honoring
/// [`InputTextFlags::PASSWORD`].
#[inline]
pub fn is_word_boundary_from_left_ex(s: &str, idx: usize, flags: InputTextFlags) -> bool {
    let i = clamp_char_boundary(s, idx);
    if flags.contains(InputTextFlags::PASSWORD) || i == 0 || i >= s.len() {
        return true;
    }
    let (Some(prev), Some(curr)) = (prev_char_at(s, i), curr_char_at(s, i)) else {
        return true;
    };
    let prev_white = is_word_blank(prev);
    let prev_separ = is_word_separator(prev);
    let curr_white = is_word_blank(curr);
    let curr_separ = is_word_separator(curr);
    ((curr_white || curr_separ) && !(prev_separ || prev_white)) || (prev_separ && !curr_separ)
}

/// Computes the previous UTF-8 word boundary strictly before `cursor` (or `0`
/// if already at the start), matching Dear ImGui's
/// `STB_TEXTEDIT_MOVEWORDLEFT_IMPL`.
#[inline]
pub fn prev_word_boundary(s: &str, cursor: usize) -> usize {
    prev_word_boundary_ex(s, cursor, InputTextFlags::NONE)
}

/// Extended [`prev_word_boundary`] honoring [`InputTextFlags::PASSWORD`].
pub fn prev_word_boundary_ex(s: &str, cursor: usize, flags: InputTextFlags) -> usize {
    let mut idx = clamp_char_boundary(s, cursor);
    if idx == 0 {
        return 0;
    }
    idx = prev_char_boundary(s, idx);
    while idx > 0 && !is_word_boundary_from_right_ex(s, idx, flags) {
        idx = prev_char_boundary(s, idx);
    }
    idx
}

/// Computes the next UTF-8 word boundary strictly after `cursor` (or `s.len()`
/// if already at the end), using Dear ImGui's default
/// [`WordBreakMode::StartOfWord`] (`STB_TEXTEDIT_MOVEWORDRIGHT_WIN`).
#[inline]
pub fn next_word_boundary(s: &str, cursor: usize) -> usize {
    next_word_boundary_ex(s, cursor, InputTextFlags::NONE, WordBreakMode::StartOfWord)
}

/// Extended [`next_word_boundary`] honoring [`InputTextFlags::PASSWORD`] and
/// [`WordBreakMode`].
pub fn next_word_boundary_ex(
    s: &str,
    cursor: usize,
    flags: InputTextFlags,
    mode: WordBreakMode,
) -> usize {
    let len = s.len();
    let mut idx = clamp_char_boundary(s, cursor);
    if idx >= len {
        return len;
    }
    idx = next_char_boundary(s, idx);
    while idx < len {
        let is_boundary = match mode {
            WordBreakMode::StartOfWord => is_word_boundary_from_right_ex(s, idx, flags),
            WordBreakMode::EndOfWord => is_word_boundary_from_left_ex(s, idx, flags),
        };
        if is_boundary {
            break;
        }
        idx = next_char_boundary(s, idx);
    }
    idx.min(len)
}

/// Returns the `(start, end)` UTF-8 byte range of the contiguous run of
/// same-class characters (word, whitespace, or separator) containing `pos`.
///
/// When `pos == s.len()` on a non-empty string, selects the run ending at the
/// end of the string (matching standard double-click-at-EOL behavior).
#[inline]
pub fn word_range_at(s: &str, pos: usize) -> (usize, usize) {
    word_range_at_ex(s, pos, InputTextFlags::NONE)
}

/// Extended [`word_range_at`] honoring [`InputTextFlags::PASSWORD`].
///
/// When `PASSWORD` is set, returns `(0, s.len())` so double-clicking a masked
/// field never leaks word boundaries.
pub fn word_range_at_ex(s: &str, pos: usize, flags: InputTextFlags) -> (usize, usize) {
    if s.is_empty() {
        return (0, 0);
    }
    if flags.contains(InputTextFlags::PASSWORD) {
        return (0, s.len());
    }
    let clamped = clamp_char_boundary(s, pos);
    let anchor = if clamped < s.len() {
        clamped
    } else {
        prev_char_boundary(s, clamped)
    };
    let Some(anchor_ch) = curr_char_at(s, anchor) else {
        return (0, 0);
    };
    let class = classify_word_char(anchor_ch);

    let mut start = anchor;
    while start > 0 {
        let Some(prev) = prev_char_at(s, start) else {
            break;
        };
        if classify_word_char(prev) != class {
            break;
        }
        start = prev_char_boundary(s, start);
    }

    let mut end = next_char_boundary(s, anchor);
    while end < s.len() {
        let Some(curr) = curr_char_at(s, end) else {
            break;
        };
        if classify_word_char(curr) != class {
            break;
        }
        end = next_char_boundary(s, end);
    }

    (start, end)
}

/// Selects the word run at `pos` into `(select_start, cursor)` and returns the
/// selected `(start, end)` byte range.
#[inline]
pub fn select_word_at(
    s: &str,
    pos: usize,
    cursor: &mut usize,
    select_start: &mut usize,
) -> (usize, usize) {
    select_word_at_ex(s, pos, cursor, select_start, InputTextFlags::NONE)
}

/// Extended [`select_word_at`] honoring [`InputTextFlags::PASSWORD`].
pub fn select_word_at_ex(
    s: &str,
    pos: usize,
    cursor: &mut usize,
    select_start: &mut usize,
    flags: InputTextFlags,
) -> (usize, usize) {
    let (start, end) = word_range_at_ex(s, pos, flags);
    *select_start = start;
    *cursor = end;
    (start, end)
}

/// Moves `cursor` left by one word boundary (`Ctrl+Left` / `Ctrl+Shift+Left`).
///
/// If `shift` is `false`, collapses `select_start` to the new `cursor`.
/// Returns `true` if `cursor` or `select_start` changed.
pub fn move_cursor_word_left(
    s: &str,
    cursor: &mut usize,
    select_start: &mut usize,
    shift: bool,
    flags: InputTextFlags,
) -> bool {
    let old_cursor = *cursor;
    let old_select_start = *select_start;
    let cur = clamp_char_boundary(s, *cursor);
    let sel = clamp_char_boundary(s, *select_start);
    let next = prev_word_boundary_ex(s, cur, flags);
    *cursor = next;
    *select_start = if shift { sel } else { next };
    *cursor != old_cursor || *select_start != old_select_start
}

/// Moves `cursor` right by one word boundary (`Ctrl+Right` /
/// `Ctrl+Shift+Right`) using [`WordBreakMode::StartOfWord`].
#[inline]
pub fn move_cursor_word_right(
    s: &str,
    cursor: &mut usize,
    select_start: &mut usize,
    shift: bool,
    flags: InputTextFlags,
) -> bool {
    move_cursor_word_right_ex(
        s,
        cursor,
        select_start,
        shift,
        flags,
        WordBreakMode::StartOfWord,
    )
}

/// Extended [`move_cursor_word_right`] accepting a [`WordBreakMode`].
///
/// Returns `true` if `cursor` or `select_start` changed.
pub fn move_cursor_word_right_ex(
    s: &str,
    cursor: &mut usize,
    select_start: &mut usize,
    shift: bool,
    flags: InputTextFlags,
    mode: WordBreakMode,
) -> bool {
    let old_cursor = *cursor;
    let old_select_start = *select_start;
    let cur = clamp_char_boundary(s, *cursor);
    let sel = clamp_char_boundary(s, *select_start);
    let next = next_word_boundary_ex(s, cur, flags, mode);
    *cursor = next;
    *select_start = if shift { sel } else { next };
    *cursor != old_cursor || *select_start != old_select_start
}

#[inline]
fn delete_selection(buf: &mut String, cursor: &mut usize, anchor: &mut usize) -> bool {
    if let Some((lo, hi)) = normalized_selection_range(buf, *cursor, *anchor) {
        buf.drain(lo..hi);
        *cursor = lo;
        *anchor = lo;
        true
    } else {
        false
    }
}

/// Deletes the active selection or the word immediately before `cursor`
/// (`Ctrl+Backspace`). Respects [`InputTextFlags::READ_ONLY`] and
/// [`InputTextFlags::PASSWORD`].
///
/// Returns `true` if `buf` was modified.
pub fn delete_word_left(
    buf: &mut String,
    cursor: &mut usize,
    select_start: &mut usize,
    flags: InputTextFlags,
) -> bool {
    if flags.contains(InputTextFlags::READ_ONLY) {
        return false;
    }
    if delete_selection(buf, cursor, select_start) {
        return true;
    }
    let cur = clamp_char_boundary(buf, *cursor);
    if cur == 0 {
        *cursor = 0;
        *select_start = 0;
        return false;
    }
    let prev = prev_word_boundary_ex(buf, cur, flags);
    if prev < cur {
        buf.drain(prev..cur);
        *cursor = prev;
        *select_start = prev;
        true
    } else {
        false
    }
}

/// Deletes the active selection or the word immediately after `cursor`
/// (`Ctrl+Delete`) using [`WordBreakMode::StartOfWord`].
#[inline]
pub fn delete_word_right(
    buf: &mut String,
    cursor: &mut usize,
    select_start: &mut usize,
    flags: InputTextFlags,
) -> bool {
    delete_word_right_ex(buf, cursor, select_start, flags, WordBreakMode::StartOfWord)
}

/// Extended [`delete_word_right`] accepting a [`WordBreakMode`]. Respects
/// [`InputTextFlags::READ_ONLY`] and [`InputTextFlags::PASSWORD`].
///
/// Returns `true` if `buf` was modified.
pub fn delete_word_right_ex(
    buf: &mut String,
    cursor: &mut usize,
    select_start: &mut usize,
    flags: InputTextFlags,
    mode: WordBreakMode,
) -> bool {
    if flags.contains(InputTextFlags::READ_ONLY) {
        return false;
    }
    if delete_selection(buf, cursor, select_start) {
        return true;
    }
    let cur = clamp_char_boundary(buf, *cursor);
    if cur >= buf.len() {
        *cursor = buf.len();
        *select_start = buf.len();
        return false;
    }
    let next = next_word_boundary_ex(buf, cur, flags, mode);
    if next > cur {
        buf.drain(cur..next);
        *cursor = cur;
        *select_start = cur;
        true
    } else {
        false
    }
}

/// Returns `true` when the word-movement modifier shortcut is active
/// (`Ctrl` held without `Alt`, matching `widgets.rs` shortcut handling).
#[inline]
pub fn is_word_move_shortcut(io: &Io) -> bool {
    io.key_ctrl && !io.key_alt
}

/// Handles `Ctrl+Left`, `Ctrl+Right`, `Ctrl+Shift+Left/Right`,
/// `Ctrl+Backspace`, and `Ctrl+Delete` against `io`, `buf`, `cursor`, and
/// `select_start` using [`WordBreakMode::StartOfWord`].
#[inline]
pub fn handle_input_text_word_keys(
    io: &Io,
    buf: &mut String,
    cursor: &mut usize,
    select_start: &mut usize,
    flags: InputTextFlags,
) -> InputTextWordResult {
    handle_input_text_word_keys_ex(
        io,
        buf,
        cursor,
        select_start,
        flags,
        WordBreakMode::StartOfWord,
    )
}

/// Extended [`handle_input_text_word_keys`] accepting a [`WordBreakMode`].
pub fn handle_input_text_word_keys_ex(
    io: &Io,
    buf: &mut String,
    cursor: &mut usize,
    select_start: &mut usize,
    flags: InputTextFlags,
    mode: WordBreakMode,
) -> InputTextWordResult {
    if !is_word_move_shortcut(io) {
        return InputTextWordResult::default();
    }
    let shift = io.key_shift;
    let mut result = InputTextWordResult::default();

    if io.is_key_pressed(Key::LeftArrow, true) {
        result.cursor_moved |= move_cursor_word_left(buf, cursor, select_start, shift, flags);
    }
    if io.is_key_pressed(Key::RightArrow, true) {
        result.cursor_moved |=
            move_cursor_word_right_ex(buf, cursor, select_start, shift, flags, mode);
    }
    if !flags.contains(InputTextFlags::READ_ONLY) {
        if io.is_key_pressed(Key::Backspace, true) {
            let old_c = *cursor;
            let old_s = *select_start;
            if delete_word_left(buf, cursor, select_start, flags) {
                result.text_changed = true;
                result.cursor_moved |= *cursor != old_c || *select_start != old_s;
            }
        }
        if io.is_key_pressed(Key::Delete, true) {
            let old_c = *cursor;
            let old_s = *select_start;
            if delete_word_right_ex(buf, cursor, select_start, flags, mode) {
                result.text_changed = true;
                result.cursor_moved |= *cursor != old_c || *select_start != old_s;
            }
        }
    }

    result
}

/// Convenience wrapper applying [`handle_input_text_word_keys`] directly to
/// `ctx.io`, `ctx.input_text_cursor`, and `ctx.input_text_select_start`, and
/// calling [`Context::mark_item_edited`] if the buffer changed.
pub fn handle_input_text_word_keys_ctx(
    ctx: &mut Context,
    buf: &mut String,
    flags: InputTextFlags,
) -> InputTextWordResult {
    let mut cursor = ctx.input_text_cursor;
    let mut select_start = ctx.input_text_select_start;
    let result = handle_input_text_word_keys(&ctx.io, buf, &mut cursor, &mut select_start, flags);
    ctx.input_text_cursor = cursor;
    ctx.input_text_select_start = select_start;
    if result.text_changed {
        ctx.mark_item_edited(ctx.input_text_id);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press_key(io: &mut Io, key: Key) {
        io.keys_down[key.index()] = true;
        io.keys_down_duration[key.index()] = 0.0;
    }

    #[test]
    fn prev_and_next_word_boundary_ascii_spaces() {
        let s = "foo bar baz";
        assert_eq!(prev_word_boundary(s, 0), 0);
        assert_eq!(prev_word_boundary(s, 2), 0);
        assert_eq!(prev_word_boundary(s, 4), 0);
        assert_eq!(prev_word_boundary(s, 6), 4);
        assert_eq!(prev_word_boundary(s, 8), 4);
        assert_eq!(prev_word_boundary(s, 11), 8);

        assert_eq!(next_word_boundary(s, 0), 4);
        assert_eq!(next_word_boundary(s, 3), 4);
        assert_eq!(next_word_boundary(s, 4), 8);
        assert_eq!(next_word_boundary(s, 8), 11);
        assert_eq!(next_word_boundary(s, 11), 11);
    }

    #[test]
    fn prev_and_next_word_boundary_multiple_spaces_and_edges() {
        let s = "   foo   bar   ";
        assert_eq!(prev_word_boundary(s, s.len()), 9);
        assert_eq!(prev_word_boundary(s, 9), 3);
        assert_eq!(prev_word_boundary(s, 3), 0);

        assert_eq!(next_word_boundary(s, 0), 3);
        assert_eq!(next_word_boundary(s, 3), 9);
        assert_eq!(next_word_boundary(s, 9), s.len());
        assert_eq!(next_word_boundary(s, 999), s.len());
        assert_eq!(prev_word_boundary("", 0), 0);
        assert_eq!(next_word_boundary("", 0), 0);
    }

    #[test]
    fn separators_and_consecutive_separators() {
        let s = "foo,,bar(baz)!";
        // Forward (StartOfWord): 0 -> 3 (,,) -> 5 (bar) -> 8 (() -> 9 (baz) -> 12 ()) -> 14
        assert_eq!(next_word_boundary(s, 0), 3);
        assert_eq!(next_word_boundary(s, 3), 5);
        assert_eq!(next_word_boundary(s, 5), 8);
        assert_eq!(next_word_boundary(s, 8), 9);
        assert_eq!(next_word_boundary(s, 9), 12);
        assert_eq!(next_word_boundary(s, 12), 14);

        // Backward: 14 -> 12 -> 9 -> 8 -> 5 -> 3 -> 0
        assert_eq!(prev_word_boundary(s, 14), 12);
        assert_eq!(prev_word_boundary(s, 12), 9);
        assert_eq!(prev_word_boundary(s, 9), 8);
        assert_eq!(prev_word_boundary(s, 8), 5);
        assert_eq!(prev_word_boundary(s, 5), 3);
        assert_eq!(prev_word_boundary(s, 3), 0);
    }

    #[test]
    fn end_of_word_mode() {
        let s = "foo bar,baz";
        assert_eq!(
            next_word_boundary_ex(s, 0, InputTextFlags::NONE, WordBreakMode::EndOfWord),
            3
        );
        assert_eq!(
            next_word_boundary_ex(s, 3, InputTextFlags::NONE, WordBreakMode::EndOfWord),
            7
        );
        assert_eq!(
            next_word_boundary_ex(s, 7, InputTextFlags::NONE, WordBreakMode::EndOfWord),
            8
        );
        assert_eq!(
            next_word_boundary_ex(s, 8, InputTextFlags::NONE, WordBreakMode::EndOfWord),
            11
        );
    }

    #[test]
    fn utf8_multibyte_boundaries_and_clamping() {
        let s = "héllo wörld, 日本語 🦀!";
        // 'h'(1) + 'é'(2) + 'l'(1) + 'l'(1) + 'o'(1) = 6, ' '(1) = 7
        assert_eq!(next_word_boundary(s, 0), 7);
        // Mid-codepoint offset inside 'é' (byte 2) clamps down to byte 1.
        assert_eq!(clamp_char_boundary(s, 2), 1);
        assert_eq!(prev_word_boundary(s, 2), 0);
        assert_eq!(next_word_boundary(s, 2), 7);

        let (lo, hi) = word_range_at(s, 2);
        assert_eq!(&s[lo..hi], "héllo");

        let jp_start = s.find("日本語").unwrap();
        let (lo, hi) = word_range_at(s, jp_start + 4); // inside '本'
        assert_eq!(&s[lo..hi], "日本語");

        let crab_start = s.find('🦀').unwrap();
        let (lo, hi) = word_range_at(s, crab_start + 2); // inside emoji
        assert_eq!(&s[lo..hi], "🦀");
        assert_eq!(next_word_boundary(s, crab_start), crab_start + '🦀'.len_utf8());
    }

    #[test]
    fn word_range_at_double_click_cases() {
        assert_eq!(word_range_at("", 0), (0, 0));
        let s = "foo_bar(baz)  end";
        let (a, b) = word_range_at(s, 0);
        assert_eq!(&s[a..b], "foo_bar");
        let (a, b) = word_range_at(s, 3);
        assert_eq!(&s[a..b], "foo_bar");
        let (a, b) = word_range_at(s, 7);
        assert_eq!(&s[a..b], "(");
        let (a, b) = word_range_at(s, 9);
        assert_eq!(&s[a..b], "baz");
        let (a, b) = word_range_at(s, 12);
        assert_eq!(&s[a..b], "  ");
        let (a, b) = word_range_at(s, s.len());
        assert_eq!(&s[a..b], "end");
    }

    #[test]
    fn password_flag_hides_word_boundaries() {
        let s = "my secret,pass";
        let flags = InputTextFlags::PASSWORD;
        assert_eq!(prev_word_boundary_ex(s, 5, flags), 4);
        assert_eq!(next_word_boundary_ex(s, 5, flags, WordBreakMode::StartOfWord), 6);
        assert_eq!(next_word_boundary_ex(s, 5, flags, WordBreakMode::EndOfWord), 6);
        assert_eq!(word_range_at_ex(s, 4, flags), (0, s.len()));

        let mut buf = String::from("a b");
        let mut cur = 3;
        let mut sel = 3;
        assert!(delete_word_left(&mut buf, &mut cur, &mut sel, flags));
        assert_eq!(buf, "a ");
        assert_eq!((cur, sel), (2, 2));
    }

    #[test]
    fn ctrl_arrow_and_shift_selection() {
        let s = "alpha beta gamma";
        let mut cur = 0;
        let mut sel = 0;
        let mut io = Io::new();
        io.key_ctrl = true;
        press_key(&mut io, Key::RightArrow);

        let mut buf = String::from(s);
        let res = handle_input_text_word_keys(&io, &mut buf, &mut cur, &mut sel, InputTextFlags::NONE);
        assert!(res.cursor_moved);
        assert!(!res.text_changed);
        assert_eq!((cur, sel), (6, 6));

        // Ctrl+Shift+Right extends selection while keeping anchor at 6.
        io.key_shift = true;
        let res = handle_input_text_word_keys(&io, &mut buf, &mut cur, &mut sel, InputTextFlags::NONE);
        assert!(res.cursor_moved);
        assert_eq!((sel, cur), (6, 11));
        assert_eq!(&buf[sel..cur], "beta ");

        // Ctrl+Alt+Arrow must NOT trigger word movement.
        let mut alt_io = Io::new();
        alt_io.key_ctrl = true;
        alt_io.key_alt = true;
        press_key(&mut alt_io, Key::LeftArrow);
        let res =
            handle_input_text_word_keys(&alt_io, &mut buf, &mut cur, &mut sel, InputTextFlags::NONE);
        assert!(!res.cursor_moved);
        assert_eq!((sel, cur), (6, 11));
    }

    #[test]
    fn ctrl_backspace_and_ctrl_delete_and_readonly() {
        let mut buf = String::from("one two three");
        let mut cur = buf.len();
        let mut sel = buf.len();
        let mut io = Io::new();
        io.key_ctrl = true;
        press_key(&mut io, Key::Backspace);

        let res = handle_input_text_word_keys(&io, &mut buf, &mut cur, &mut sel, InputTextFlags::NONE);
        assert!(res.text_changed);
        assert!(res.cursor_moved);
        assert_eq!(buf, "one two ");
        assert_eq!((cur, sel), (8, 8));

        // READ_ONLY blocks mutation.
        let res_ro =
            handle_input_text_word_keys(&io, &mut buf, &mut cur, &mut sel, InputTextFlags::READ_ONLY);
        assert!(!res_ro.text_changed);
        assert_eq!(buf, "one two ");

        // Ctrl+Delete from start removes first word and trailing space.
        let mut del_io = Io::new();
        del_io.key_ctrl = true;
        press_key(&mut del_io, Key::Delete);
        cur = 0;
        sel = 0;
        let res_del =
            handle_input_text_word_keys(&del_io, &mut buf, &mut cur, &mut sel, InputTextFlags::NONE);
        assert!(res_del.text_changed);
        assert!(!res_del.cursor_moved);
        assert_eq!(buf, "two ");
        assert_eq!((cur, sel), (0, 0));

        // Active selection is deleted instead of an extra word.
        sel = 0;
        cur = 3;
        assert!(delete_word_right(&mut buf, &mut cur, &mut sel, InputTextFlags::NONE));
        assert_eq!(buf, " ");
        assert_eq!((cur, sel), (0, 0));
    }

    #[test]
    fn context_wrapper_and_select_word_at() {
        let mut ctx = Context::new();
        let mut buf = String::from("hello world");
        let (lo, hi) = select_word_at(&buf, 7, &mut ctx.input_text_cursor, &mut ctx.input_text_select_start);
        assert_eq!(&buf[lo..hi], "world");
        assert_eq!((ctx.input_text_select_start, ctx.input_text_cursor), (6, 11));

        ctx.io.key_ctrl = true;
        press_key(&mut ctx.io, Key::Backspace);
        let res = handle_input_text_word_keys_ctx(&mut ctx, &mut buf, InputTextFlags::NONE);
        assert!(res.text_changed);
        assert!(res.cursor_moved);
        assert_eq!(buf, "hello ");
        assert_eq!((ctx.input_text_select_start, ctx.input_text_cursor), (6, 6));
    }
}
