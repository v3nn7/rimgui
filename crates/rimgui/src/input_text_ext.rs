// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended single-line and multi-line text input controller.
//!
//! Provides UTF-8 safe cursor navigation, word jumps, selection ranges,
//! clipboard cut/copy/paste helpers, a fixed-capacity undo/redo ring buffer,
//! and IME composition (preedit / commit / cancel) state management.

use std::collections::VecDeque;

/// Default maximum number of snapshots retained in [`UndoRing`].
pub const DEFAULT_UNDO_CAPACITY: usize = 64;

/// Ordered UTF-8 byte range `[start, end)` representing an active selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelectionRange {
    pub start: usize,
    pub end: usize,
}

impl SelectionRange {
    /// Creates an ordered selection range, swapping bounds if `a > b`.
    pub fn ordered(a: usize, b: usize) -> Self {
        if a <= b {
            Self { start: a, end: b }
        } else {
            Self { start: b, end: a }
        }
    }

    /// Returns the byte length of the selection.
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if the selection spans zero bytes.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Returns `true` if `byte_index` falls within `[start, end)`.
    pub fn contains(&self, byte_index: usize) -> bool {
        byte_index >= self.start && byte_index < self.end
    }
}

/// Snapshot of editor state stored inside [`UndoRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndoSnapshot {
    pub text: String,
    pub cursor: usize,
    pub selection_anchor: Option<usize>,
}

impl UndoSnapshot {
    pub fn new(text: String, cursor: usize, selection_anchor: Option<usize>) -> Self {
        Self {
            text,
            cursor,
            selection_anchor,
        }
    }
}

/// Fixed-capacity ring buffer storing undo/redo history snapshots.
///
/// The ring always keeps the current state at `cursor` (when non-empty).
/// Pushing a new snapshot after one or more undos discards the redo branch.
/// Pushing when full evicts the oldest snapshot in O(1) time.
#[derive(Debug, Clone)]
pub struct UndoRing {
    entries: VecDeque<UndoSnapshot>,
    capacity: usize,
    /// Index of the active snapshot within `entries`.
    cursor: usize,
}

impl UndoRing {
    /// Creates a new ring buffer with the given maximum snapshot capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity.min(256)),
            capacity,
            cursor: 0,
        }
    }

    /// Maximum number of snapshots this ring can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of snapshots currently stored in the ring.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no snapshots are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all snapshots from the ring.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.cursor = 0;
    }

    /// Resets the ring to contain only `initial` as the baseline state.
    pub fn reset(&mut self, initial: UndoSnapshot) {
        self.clear();
        if self.capacity > 0 {
            self.entries.push_back(initial);
            self.cursor = 0;
        }
    }

    /// Pushes a new snapshot, truncating any redo branch and evicting the oldest
    /// entry if the ring is already at capacity.
    pub fn push(&mut self, snapshot: UndoSnapshot) {
        if self.capacity == 0 {
            return;
        }
        if !self.entries.is_empty() {
            // Skip duplicate consecutive snapshots to keep history meaningful.
            if self.entries.get(self.cursor) == Some(&snapshot) {
                return;
            }
            let keep = self.cursor + 1;
            self.entries.truncate(keep);
        }
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(snapshot);
        self.cursor = self.entries.len() - 1;
    }

    /// Returns `true` if an undo step is available.
    pub fn can_undo(&self) -> bool {
        !self.entries.is_empty() && self.cursor > 0
    }

    /// Returns `true` if a redo step is available.
    pub fn can_redo(&self) -> bool {
        !self.entries.is_empty() && self.cursor + 1 < self.entries.len()
    }

    /// Moves one step back in history and returns a reference to that snapshot.
    pub fn undo(&mut self) -> Option<&UndoSnapshot> {
        if !self.can_undo() {
            return None;
        }
        self.cursor -= 1;
        self.entries.get(self.cursor)
    }

    /// Moves one step forward in history and returns a reference to that snapshot.
    pub fn redo(&mut self) -> Option<&UndoSnapshot> {
        if !self.can_redo() {
            return None;
        }
        self.cursor += 1;
        self.entries.get(self.cursor)
    }

    /// Returns the currently active snapshot, if any.
    pub fn current(&self) -> Option<&UndoSnapshot> {
        self.entries.get(self.cursor)
    }
}

impl Default for UndoRing {
    fn default() -> Self {
        Self::new(DEFAULT_UNDO_CAPACITY)
    }
}

/// UTF-8 safe byte range describing the cursor or highlight inside IME preedit text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImeCursorRange {
    pub start: usize,
    pub end: usize,
}

impl ImeCursorRange {
    /// Creates an ordered IME cursor range clamped to valid UTF-8 boundaries in `preedit`.
    pub fn clamped(preedit: &str, start: usize, end: usize) -> Self {
        let a = clamp_to_char_boundary(preedit, start);
        let b = clamp_to_char_boundary(preedit, end);
        if a <= b {
            Self { start: a, end: b }
        } else {
            Self { start: b, end: a }
        }
    }
}

/// Tracks active IME composition (preedit string, cursor range, commit/cancel lifecycle).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImeState {
    active: bool,
    preedit: String,
    cursor_range: Option<ImeCursorRange>,
}

impl ImeState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if an IME composition session is currently active.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Returns the current preedit string (empty when inactive).
    pub fn preedit(&self) -> &str {
        &self.preedit
    }

    /// Returns the cursor/highlight range within `preedit`, if provided by the IME.
    pub fn cursor_range(&self) -> Option<ImeCursorRange> {
        self.cursor_range
    }

    /// Begins an IME composition session without changing existing preedit if already active.
    pub fn start(&mut self) {
        self.active = true;
    }

    /// Updates the preedit string and optional cursor range (clamped to UTF-8 boundaries).
    /// Automatically activates composition.
    pub fn update(&mut self, preedit: &str, cursor_range: Option<(usize, usize)>) {
        self.active = true;
        self.preedit.clear();
        self.preedit.push_str(preedit);
        self.cursor_range =
            cursor_range.map(|(start, end)| ImeCursorRange::clamped(&self.preedit, start, end));
    }

    /// Cancels the active composition and discards any preedit text.
    pub fn cancel(&mut self) {
        self.active = false;
        self.preedit.clear();
        self.cursor_range = None;
    }

    /// Ends the active composition and returns the preedit text for committing.
    pub fn take_commit(&mut self) -> Option<String> {
        if !self.active {
            return None;
        }
        self.active = false;
        self.cursor_range = None;
        let text = std::mem::take(&mut self.preedit);
        if text.is_empty() { None } else { Some(text) }
    }
}

/// Logical key inputs handled by [`InputTextController::handle_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKey {
    Left,
    Right,
    Home,
    End,
    Backspace,
    Delete,
    SelectAll,
    Copy,
    Cut,
    Undo,
    Redo,
    Char(char),
}

/// Modifier flags accompanying an [`InputKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InputModifiers {
    pub shift: bool,
    pub ctrl: bool,
}

impl InputModifiers {
    pub const NONE: Self = Self {
        shift: false,
        ctrl: false,
    };
    pub const SHIFT: Self = Self {
        shift: true,
        ctrl: false,
    };
    pub const CTRL: Self = Self {
        shift: false,
        ctrl: true,
    };
    pub const CTRL_SHIFT: Self = Self {
        shift: true,
        ctrl: true,
    };
}

/// Side effect returned by [`InputTextController::handle_key`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputAction {
    /// No buffer mutation or clipboard output occurred (navigation or no-op).
    None,
    /// The text buffer or IME state changed.
    Changed,
    /// Caller should write this text to the OS clipboard.
    ClipboardCopy(String),
    /// Caller should write this text to the OS clipboard; text was already removed.
    ClipboardCut(String),
}

/// Self-contained UTF-8 safe text input state controller.
#[derive(Debug, Clone)]
pub struct InputTextController {
    text: String,
    /// Current cursor byte offset (always on a valid UTF-8 char boundary in `text`).
    cursor: usize,
    /// Selection anchor byte offset (always on a valid UTF-8 char boundary when `Some`).
    selection_anchor: Option<usize>,
    undo: UndoRing,
    ime: ImeState,
    /// Optional maximum byte length enforced on insertions/pastes/commits.
    max_bytes: Option<usize>,
}

impl Default for InputTextController {
    fn default() -> Self {
        Self::new()
    }
}

impl InputTextController {
    /// Creates an empty controller with the default undo ring capacity.
    pub fn new() -> Self {
        Self::with_text_and_capacity("", DEFAULT_UNDO_CAPACITY)
    }

    /// Creates a controller initialized with `text`, cursor placed at the end.
    pub fn with_text(text: impl Into<String>) -> Self {
        Self::with_text_and_capacity(text, DEFAULT_UNDO_CAPACITY)
    }

    /// Creates an empty controller with a custom undo ring capacity.
    pub fn with_undo_capacity(capacity: usize) -> Self {
        Self::with_text_and_capacity("", capacity)
    }

    /// Creates a controller with initial text and custom undo ring capacity.
    pub fn with_text_and_capacity(text: impl Into<String>, undo_capacity: usize) -> Self {
        let text = text.into();
        let cursor = text.len();
        let mut undo = UndoRing::new(undo_capacity);
        undo.reset(UndoSnapshot::new(text.clone(), cursor, None));
        Self {
            text,
            cursor,
            selection_anchor: None,
            undo,
            ime: ImeState::new(),
            max_bytes: None,
        }
    }

    /// Returns the committed text buffer.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the cursor byte offset in `text`.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Returns the cursor position counted in Unicode scalar values (`char`s).
    pub fn cursor_char_index(&self) -> usize {
        self.text[..self.cursor].chars().count()
    }

    /// Returns the optional maximum byte length limit.
    pub fn max_bytes(&self) -> Option<usize> {
        self.max_bytes
    }

    /// Sets an optional maximum byte length limit for subsequent edits.
    /// Does not retroactively truncate existing text.
    pub fn set_max_bytes(&mut self, max_bytes: Option<usize>) {
        self.max_bytes = max_bytes;
    }

    /// Replaces the entire buffer, cancels IME, moves cursor to end, and records undo.
    pub fn set_text(&mut self, text: impl Into<String>) {
        self.ime.cancel();
        let mut next = text.into();
        if let Some(limit) = self.max_bytes {
            let end = clamp_to_char_boundary(&next, limit);
            next.truncate(end);
        }
        self.text = next;
        self.cursor = self.text.len();
        self.selection_anchor = None;
        self.record_undo();
    }

    /// Clears all text, cancels IME, resets cursor/selection, and records undo.
    pub fn clear(&mut self) {
        if !self.text.is_empty() || self.ime.is_active() {
            self.ime.cancel();
            self.text.clear();
            self.cursor = 0;
            self.selection_anchor = None;
            self.record_undo();
        }
    }

    // --- Selection helpers ---

    /// Returns the ordered active selection range if non-empty.
    pub fn selection(&self) -> Option<SelectionRange> {
        let anchor = self.selection_anchor?;
        let range = SelectionRange::ordered(anchor, self.cursor);
        if range.is_empty() { None } else { Some(range) }
    }

    /// Returns `true` if a non-empty selection is currently active.
    pub fn has_selection(&self) -> bool {
        self.selection().is_some()
    }

    /// Returns the currently selected UTF-8 slice, if any.
    pub fn selected_text(&self) -> Option<&str> {
        let range = self.selection()?;
        Some(&self.text[range.start..range.end])
    }

    /// Selects the entire text buffer (Ctrl+A).
    pub fn select_all(&mut self) {
        if self.text.is_empty() {
            self.cursor = 0;
            self.selection_anchor = None;
        } else {
            self.selection_anchor = Some(0);
            self.cursor = self.text.len();
        }
    }

    /// Sets selection explicitly using byte offsets (clamped to UTF-8 char boundaries).
    pub fn select_range(&mut self, anchor: usize, cursor: usize) {
        let a = clamp_to_char_boundary(&self.text, anchor);
        let c = clamp_to_char_boundary(&self.text, cursor);
        self.cursor = c;
        self.selection_anchor = if a == c { None } else { Some(a) };
    }

    /// Clears the selection anchor without moving the cursor.
    pub fn clear_selection(&mut self) {
        self.selection_anchor = None;
    }

    /// Collapses an active selection to its left (start) edge.
    pub fn collapse_selection_to_start(&mut self) {
        if let Some(range) = self.selection() {
            self.cursor = range.start;
        }
        self.selection_anchor = None;
    }

    /// Collapses an active selection to its right (end) edge.
    pub fn collapse_selection_to_end(&mut self) {
        if let Some(range) = self.selection() {
            self.cursor = range.end;
        }
        self.selection_anchor = None;
    }

    // --- Cursor movement ---

    /// Moves the cursor to `byte_pos` (clamped to a valid UTF-8 boundary).
    /// When `extend_selection` is `true`, keeps or starts the selection anchor.
    pub fn set_cursor(&mut self, byte_pos: usize, extend_selection: bool) {
        let target = clamp_to_char_boundary(&self.text, byte_pos);
        if extend_selection {
            if self.selection_anchor.is_none() {
                self.selection_anchor = Some(self.cursor);
            }
            self.cursor = target;
            if self.selection_anchor == Some(self.cursor) {
                self.selection_anchor = None;
            }
        } else {
            self.cursor = target;
            self.selection_anchor = None;
        }
    }

    /// Moves the cursor one Unicode scalar value to the left.
    pub fn move_left(&mut self, extend_selection: bool) {
        if !extend_selection && let Some(range) = self.selection() {
            self.cursor = range.start;
            self.selection_anchor = None;
            return;
        }
        let target = prev_char_boundary(&self.text, self.cursor);
        self.set_cursor(target, extend_selection);
    }

    /// Moves the cursor one Unicode scalar value to the right.
    pub fn move_right(&mut self, extend_selection: bool) {
        if !extend_selection && let Some(range) = self.selection() {
            self.cursor = range.end;
            self.selection_anchor = None;
            return;
        }
        let target = next_char_boundary(&self.text, self.cursor);
        self.set_cursor(target, extend_selection);
    }

    /// Jumps the cursor left to the start of the previous word.
    pub fn move_word_left(&mut self, extend_selection: bool) {
        let target = prev_word_boundary(&self.text, self.cursor);
        self.set_cursor(target, extend_selection);
    }

    /// Jumps the cursor right to the end of the next word.
    pub fn move_word_right(&mut self, extend_selection: bool) {
        let target = next_word_boundary(&self.text, self.cursor);
        self.set_cursor(target, extend_selection);
    }

    /// Moves the cursor to the start of the current line (or index 0 for single-line text).
    pub fn move_home(&mut self, extend_selection: bool) {
        let line_start = self.text[..self.cursor]
            .rfind('\n')
            .map_or(0, |idx| idx + 1);
        self.set_cursor(line_start, extend_selection);
    }

    /// Moves the cursor to the end of the current line (or `text.len()` for single-line text).
    pub fn move_end(&mut self, extend_selection: bool) {
        let line_end = self.text[self.cursor..]
            .find('\n')
            .map_or(self.text.len(), |rel| self.cursor + rel);
        self.set_cursor(line_end, extend_selection);
    }

    /// Moves the cursor to the very start of the buffer (byte 0).
    pub fn move_doc_start(&mut self, extend_selection: bool) {
        self.set_cursor(0, extend_selection);
    }

    /// Moves the cursor to the very end of the buffer (`text.len()`).
    pub fn move_doc_end(&mut self, extend_selection: bool) {
        self.set_cursor(self.text.len(), extend_selection);
    }

    // --- Editing ---

    /// Inserts `s` at the cursor (replacing any active selection), enforcing `max_bytes`
    /// on a valid UTF-8 char boundary. Cancels any active IME preedit.
    /// Returns `true` if the buffer changed.
    pub fn insert_str(&mut self, s: &str) -> bool {
        self.ime.cancel();
        let had_selection = self.selection().is_some();
        if s.is_empty() && !had_selection {
            return false;
        }
        let insert_at = if let Some(range) = self.selection() {
            self.text.replace_range(range.start..range.end, "");
            self.selection_anchor = None;
            range.start
        } else {
            self.cursor
        };

        let to_insert = self.fit_to_max_bytes(s);
        if to_insert.is_empty() {
            self.cursor = insert_at;
            if had_selection {
                self.record_undo();
                return true;
            }
            return false;
        }

        self.text.insert_str(insert_at, to_insert);
        self.cursor = insert_at + to_insert.len();
        self.record_undo();
        true
    }

    /// Inserts a single Unicode scalar value at the cursor.
    pub fn insert_char(&mut self, ch: char) -> bool {
        let mut buf = [0u8; 4];
        self.insert_str(ch.encode_utf8(&mut buf))
    }

    /// Deletes the active selection, if any. Returns `true` if text was removed.
    pub fn delete_selection(&mut self) -> bool {
        let Some(range) = self.selection() else {
            return false;
        };
        self.ime.cancel();
        self.text.replace_range(range.start..range.end, "");
        self.cursor = range.start;
        self.selection_anchor = None;
        self.record_undo();
        true
    }

    /// Deletes the active selection or the previous Unicode scalar value.
    pub fn backspace(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        if self.cursor == 0 {
            return false;
        }
        self.ime.cancel();
        let prev = prev_char_boundary(&self.text, self.cursor);
        self.text.replace_range(prev..self.cursor, "");
        self.cursor = prev;
        self.record_undo();
        true
    }

    /// Deletes the active selection or the next Unicode scalar value.
    pub fn delete(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        if self.cursor >= self.text.len() {
            return false;
        }
        self.ime.cancel();
        let next = next_char_boundary(&self.text, self.cursor);
        self.text.replace_range(self.cursor..next, "");
        self.record_undo();
        true
    }

    /// Deletes the active selection or from the previous word boundary to the cursor.
    pub fn delete_word_left(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        let target = prev_word_boundary(&self.text, self.cursor);
        if target == self.cursor {
            return false;
        }
        self.ime.cancel();
        self.text.replace_range(target..self.cursor, "");
        self.cursor = target;
        self.record_undo();
        true
    }

    /// Deletes the active selection or from the cursor to the next word boundary.
    pub fn delete_word_right(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        let target = next_word_boundary(&self.text, self.cursor);
        if target == self.cursor {
            return false;
        }
        self.ime.cancel();
        self.text.replace_range(self.cursor..target, "");
        self.record_undo();
        true
    }

    // --- Clipboard helpers ---

    /// Returns a copy of the selected text, or `None` when no selection is active.
    pub fn copy(&self) -> Option<String> {
        self.selected_text().map(str::to_owned)
    }

    /// Removes and returns the selected text, or `None` when no selection is active.
    pub fn cut(&mut self) -> Option<String> {
        let range = self.selection()?;
        self.ime.cancel();
        let removed = self.text[range.start..range.end].to_owned();
        self.text.replace_range(range.start..range.end, "");
        self.cursor = range.start;
        self.selection_anchor = None;
        self.record_undo();
        Some(removed)
    }

    /// Pastes clipboard text at the cursor, replacing any active selection and
    /// respecting `max_bytes` on a UTF-8 char boundary.
    pub fn paste(&mut self, clipboard: &str) -> bool {
        self.insert_str(clipboard)
    }

    // --- Undo / Redo ---

    /// Returns `true` if undo is currently available.
    pub fn can_undo(&self) -> bool {
        self.undo.can_undo()
    }

    /// Returns `true` if redo is currently available.
    pub fn can_redo(&self) -> bool {
        self.undo.can_redo()
    }

    /// Reverts to the previous snapshot in the undo ring.
    pub fn undo(&mut self) -> bool {
        let Some(snapshot) = self.undo.undo().cloned() else {
            return false;
        };
        self.ime.cancel();
        self.apply_snapshot(snapshot);
        true
    }

    /// Re-applies the next snapshot in the undo ring.
    pub fn redo(&mut self) -> bool {
        let Some(snapshot) = self.undo.redo().cloned() else {
            return false;
        };
        self.ime.cancel();
        self.apply_snapshot(snapshot);
        true
    }

    /// Clears undo/redo history and keeps the current state as the new baseline.
    pub fn clear_history(&mut self) {
        self.undo
            .reset(UndoSnapshot::new(self.text.clone(), self.cursor, self.selection_anchor));
    }

    /// Returns direct read-only access to the underlying undo ring.
    pub fn undo_ring(&self) -> &UndoRing {
        &self.undo
    }

    // --- IME composition ---

    /// Returns read-only access to the current IME state.
    pub fn ime(&self) -> &ImeState {
        &self.ime
    }

    /// Returns `true` if IME composition is active.
    pub fn ime_is_composing(&self) -> bool {
        self.ime.is_active()
    }

    /// Begins an IME composition session.
    pub fn ime_start(&mut self) {
        self.ime.start();
    }

    /// Updates the IME preedit string and optional cursor range inside preedit.
    pub fn ime_update(&mut self, preedit: &str, cursor_range: Option<(usize, usize)>) {
        self.ime.update(preedit, cursor_range);
    }

    /// Commits `text` from IME, ends composition, replaces any active selection,
    /// and records an undo snapshot.
    pub fn ime_commit(&mut self, text: &str) -> bool {
        self.ime.cancel();
        if text.is_empty() {
            return false;
        }
        self.insert_str(text)
    }

    /// Commits the current preedit string (if active and non-empty) and ends composition.
    pub fn ime_commit_preedit(&mut self) -> bool {
        match self.ime.take_commit() {
            Some(committed) => self.insert_str(&committed),
            None => false,
        }
    }

    /// Cancels the active IME composition without modifying the committed buffer.
    pub fn ime_cancel(&mut self) {
        self.ime.cancel();
    }

    /// Returns the display text with any active IME preedit spliced at the cursor
    /// (or replacing the active selection).
    pub fn composed_text(&self) -> String {
        if !self.ime.is_active() || self.ime.preedit().is_empty() {
            return self.text.clone();
        }
        let (start, end) = match self.selection() {
            Some(range) => (range.start, range.end),
            None => (self.cursor, self.cursor),
        };
        let preedit = self.ime.preedit();
        let mut out = String::with_capacity(self.text.len() - (end - start) + preedit.len());
        out.push_str(&self.text[..start]);
        out.push_str(preedit);
        out.push_str(&self.text[end..]);
        out
    }

    // --- High-level key dispatch ---

    /// Dispatches a logical key press with modifiers and returns any side effect.
    pub fn handle_key(&mut self, key: InputKey, mods: InputModifiers) -> InputAction {
        match key {
            InputKey::Left => {
                if mods.ctrl {
                    self.move_word_left(mods.shift);
                } else {
                    self.move_left(mods.shift);
                }
                InputAction::None
            }
            InputKey::Right => {
                if mods.ctrl {
                    self.move_word_right(mods.shift);
                } else {
                    self.move_right(mods.shift);
                }
                InputAction::None
            }
            InputKey::Home => {
                if mods.ctrl {
                    self.move_doc_start(mods.shift);
                } else {
                    self.move_home(mods.shift);
                }
                InputAction::None
            }
            InputKey::End => {
                if mods.ctrl {
                    self.move_doc_end(mods.shift);
                } else {
                    self.move_end(mods.shift);
                }
                InputAction::None
            }
            InputKey::Backspace => {
                let changed = if mods.ctrl {
                    self.delete_word_left()
                } else {
                    self.backspace()
                };
                if changed {
                    InputAction::Changed
                } else {
                    InputAction::None
                }
            }
            InputKey::Delete => {
                let changed = if mods.ctrl {
                    self.delete_word_right()
                } else {
                    self.delete()
                };
                if changed {
                    InputAction::Changed
                } else {
                    InputAction::None
                }
            }
            InputKey::SelectAll => {
                self.select_all();
                InputAction::None
            }
            InputKey::Copy => match self.copy() {
                Some(text) => InputAction::ClipboardCopy(text),
                None => InputAction::None,
            },
            InputKey::Cut => match self.cut() {
                Some(text) => InputAction::ClipboardCut(text),
                None => InputAction::None,
            },
            InputKey::Undo => {
                if self.undo() {
                    InputAction::Changed
                } else {
                    InputAction::None
                }
            }
            InputKey::Redo => {
                if self.redo() {
                    InputAction::Changed
                } else {
                    InputAction::None
                }
            }
            InputKey::Char(ch) => {
                if self.insert_char(ch) {
                    InputAction::Changed
                } else {
                    InputAction::None
                }
            }
        }
    }

    // --- Internal helpers ---

    fn record_undo(&mut self) {
        self.undo.push(UndoSnapshot::new(
            self.text.clone(),
            self.cursor,
            self.selection_anchor,
        ));
    }

    fn apply_snapshot(&mut self, snapshot: UndoSnapshot) {
        let cursor = clamp_to_char_boundary(&snapshot.text, snapshot.cursor);
        let anchor = snapshot
            .selection_anchor
            .map(|a| clamp_to_char_boundary(&snapshot.text, a))
            .filter(|&a| a != cursor);
        self.text = snapshot.text;
        self.cursor = cursor;
        self.selection_anchor = anchor;
    }

    fn fit_to_max_bytes<'a>(&self, s: &'a str) -> &'a str {
        let Some(limit) = self.max_bytes else {
            return s;
        };
        let remaining = limit.saturating_sub(self.text.len());
        let end = clamp_to_char_boundary(s, remaining);
        &s[..end]
    }
}

/// Clamps `byte_idx` down to the nearest valid UTF-8 char boundary in `s`.
pub fn clamp_to_char_boundary(s: &str, byte_idx: usize) -> usize {
    let mut idx = byte_idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Returns the byte offset of the previous UTF-8 char boundary before `byte_idx`.
pub fn prev_char_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = clamp_to_char_boundary(s, byte_idx);
    if idx == 0 {
        return 0;
    }
    s[..idx]
        .char_indices()
        .next_back()
        .map_or(0, |(pos, _)| pos)
}

/// Returns the byte offset of the next UTF-8 char boundary after `byte_idx`.
pub fn next_char_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = clamp_to_char_boundary(s, byte_idx);
    if idx >= s.len() {
        return s.len();
    }
    s[idx..]
        .chars()
        .next()
        .map_or(s.len(), |ch| idx + ch.len_utf8())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Word,
    Whitespace,
    Punctuation,
}

fn classify_char(ch: char) -> CharClass {
    if ch.is_alphanumeric() || ch == '_' {
        CharClass::Word
    } else if ch.is_whitespace() {
        CharClass::Whitespace
    } else {
        CharClass::Punctuation
    }
}

/// Returns the byte offset of the previous word boundary before `byte_idx`.
///
/// Skips trailing whitespace, then consumes a contiguous run of either word
/// characters (`alphanumeric` / `_`) or punctuation characters.
pub fn prev_word_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = clamp_to_char_boundary(s, byte_idx);
    if idx == 0 {
        return 0;
    }
    let mut iter = s[..idx].char_indices().rev();
    let mut pos = idx;
    let mut target_class: Option<CharClass> = None;

    while let Some((i, ch)) = iter.next() {
        let class = classify_char(ch);
        match target_class {
            None => {
                if class != CharClass::Whitespace {
                    target_class = Some(class);
                }
                pos = i;
            }
            Some(tc) if class == tc => {
                pos = i;
            }
            Some(_) => break,
        }
    }
    pos
}

/// Returns the byte offset of the next word boundary after `byte_idx`.
///
/// Skips leading whitespace, then consumes a contiguous run of either word
/// characters (`alphanumeric` / `_`) or punctuation characters.
pub fn next_word_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = clamp_to_char_boundary(s, byte_idx);
    if idx >= s.len() {
        return s.len();
    }
    let mut pos = idx;
    let mut target_class: Option<CharClass> = None;

    for (rel, ch) in s[idx..].char_indices() {
        let class = classify_char(ch);
        match target_class {
            None => {
                if class != CharClass::Whitespace {
                    target_class = Some(class);
                }
                pos = idx + rel + ch.len_utf8();
            }
            Some(tc) if class == tc => {
                pos = idx + rel + ch.len_utf8();
            }
            Some(_) => break,
        }
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_char_boundary_helpers() {
        let s = "aé中🦀z";
        // byte layout: 'a' (0..1), 'é' (1..3), '中' (3..6), '🦀' (6..10), 'z' (10..11)
        assert_eq!(clamp_to_char_boundary(s, 0), 0);
        assert_eq!(clamp_to_char_boundary(s, 2), 1);
        assert_eq!(clamp_to_char_boundary(s, 4), 3);
        assert_eq!(clamp_to_char_boundary(s, 9), 6);
        assert_eq!(clamp_to_char_boundary(s, 99), 11);

        assert_eq!(prev_char_boundary(s, 11), 10);
        assert_eq!(prev_char_boundary(s, 10), 6);
        assert_eq!(prev_char_boundary(s, 6), 3);
        assert_eq!(prev_char_boundary(s, 3), 1);
        assert_eq!(prev_char_boundary(s, 1), 0);
        assert_eq!(prev_char_boundary(s, 0), 0);

        assert_eq!(next_char_boundary(s, 0), 1);
        assert_eq!(next_char_boundary(s, 1), 3);
        assert_eq!(next_char_boundary(s, 3), 6);
        assert_eq!(next_char_boundary(s, 6), 10);
        assert_eq!(next_char_boundary(s, 10), 11);
        assert_eq!(next_char_boundary(s, 11), 11);
    }

    #[test]
    fn cursor_movement_utf8_safe() {
        let mut ctrl = InputTextController::with_text("héllo 🌍!");
        assert_eq!(ctrl.cursor(), ctrl.text().len());
        assert_eq!(ctrl.cursor_char_index(), 8);

        ctrl.move_left(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "!");
        ctrl.move_left(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "🌍!");
        ctrl.move_right(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "!");

        ctrl.move_home(false);
        assert_eq!(ctrl.cursor(), 0);
        ctrl.move_right(false);
        ctrl.move_right(false);
        assert_eq!(ctrl.cursor(), 3); // after "hé"
        ctrl.move_end(false);
        assert_eq!(ctrl.cursor(), ctrl.text().len());
    }

    #[test]
    fn multiline_home_end_and_doc_bounds() {
        let mut ctrl = InputTextController::with_text("line1\nline2\nline3");
        // Move into line2
        ctrl.set_cursor(8, false); // "li|ne2"
        ctrl.move_home(false);
        assert_eq!(ctrl.cursor(), 6);
        ctrl.move_end(false);
        assert_eq!(ctrl.cursor(), 11);
        ctrl.move_doc_start(false);
        assert_eq!(ctrl.cursor(), 0);
        ctrl.move_doc_end(false);
        assert_eq!(ctrl.cursor(), ctrl.text().len());
    }

    #[test]
    fn word_jump_navigation_and_deletion() {
        let mut ctrl = InputTextController::with_text("hello_world  foo-bar");
        ctrl.move_word_left(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "bar");
        ctrl.move_word_left(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "-bar");
        ctrl.move_word_left(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "foo-bar");
        ctrl.move_word_left(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "hello_world  foo-bar");

        ctrl.move_word_right(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "  foo-bar");
        ctrl.move_word_right(false);
        assert_eq!(&ctrl.text()[ctrl.cursor()..], "-bar");

        assert!(ctrl.delete_word_right());
        assert_eq!(ctrl.text(), "hello_world  foobar");
        assert!(ctrl.delete_word_right());
        assert_eq!(ctrl.text(), "hello_world  foo");
        assert!(ctrl.delete_word_left());
        assert_eq!(ctrl.text(), "hello_world  ");
        assert!(ctrl.delete_word_left());
        assert_eq!(ctrl.text(), "");
    }

    #[test]
    fn selection_shift_arrows_and_select_all() {
        let mut ctrl = InputTextController::with_text("rust🦀gui");
        ctrl.move_home(false);

        ctrl.handle_key(InputKey::Right, InputModifiers::SHIFT);
        ctrl.handle_key(InputKey::Right, InputModifiers::SHIFT);
        ctrl.handle_key(InputKey::Right, InputModifiers::SHIFT);
        ctrl.handle_key(InputKey::Right, InputModifiers::SHIFT);
        assert_eq!(ctrl.selected_text(), Some("rust"));

        // Shift+Right crosses the 4-byte emoji cleanly.
        ctrl.handle_key(InputKey::Right, InputModifiers::SHIFT);
        assert_eq!(ctrl.selected_text(), Some("rust🦀"));

        // Unshifted Left collapses to selection start.
        ctrl.handle_key(InputKey::Left, InputModifiers::NONE);
        assert!(!ctrl.has_selection());
        assert_eq!(ctrl.cursor(), 0);

        // Ctrl+A selects all.
        ctrl.handle_key(InputKey::SelectAll, InputModifiers::CTRL);
        assert_eq!(ctrl.selected_text(), Some("rust🦀gui"));

        // Empty buffer select_all leaves no selection.
        ctrl.clear();
        ctrl.select_all();
        assert!(!ctrl.has_selection());
    }

    #[test]
    fn clipboard_copy_cut_paste_and_max_bytes() {
        let mut ctrl = InputTextController::with_text("hello world");
        ctrl.select_range(6, 11);
        assert_eq!(ctrl.copy().as_deref(), Some("world"));
        assert_eq!(ctrl.text(), "hello world");

        assert_eq!(
            ctrl.handle_key(InputKey::Cut, InputModifiers::CTRL),
            InputAction::ClipboardCut("world".to_owned())
        );
        assert_eq!(ctrl.text(), "hello ");
        assert_eq!(ctrl.cursor(), 6);

        assert!(ctrl.paste("🦀!"));
        assert_eq!(ctrl.text(), "hello 🦀!");

        // Enforce max_bytes without splitting multi-byte UTF-8.
        let mut limited = InputTextController::with_text("ab");
        limited.set_max_bytes(Some(5));
        assert!(!limited.paste("🦀z")); // '🦀' is 4 bytes, does not fit in 3 remaining bytes.
        assert_eq!(limited.text(), "ab");
        assert!(limited.paste("éé")); // first 'é' (2 bytes) fits in 3 remaining bytes; second does not.
        assert_eq!(limited.text(), "abé");
    }

    #[test]
    fn undo_redo_history_ring_wrap_and_branch_invalidation() {
        let mut ctrl = InputTextController::with_text_and_capacity("", 3);
        assert!(!ctrl.can_undo());
        assert!(!ctrl.can_redo());

        ctrl.insert_str("a"); // ring: ["", "a"]
        ctrl.insert_str("b"); // ring: ["", "a", "ab"]
        ctrl.insert_str("c"); // ring wraps: ["a", "ab", "abc"]
        assert_eq!(ctrl.text(), "abc");
        assert_eq!(ctrl.undo_ring().len(), 3);

        assert!(ctrl.undo());
        assert_eq!(ctrl.text(), "ab");
        assert!(ctrl.can_redo());

        assert!(ctrl.undo());
        assert_eq!(ctrl.text(), "a");
        assert!(!ctrl.can_undo()); // "" was evicted when ring wrapped at capacity 3

        assert!(ctrl.redo());
        assert_eq!(ctrl.text(), "ab");

        // New edit truncates redo branch ("abc").
        ctrl.insert_str("X");
        assert_eq!(ctrl.text(), "abX");
        assert!(!ctrl.can_redo());
        assert!(ctrl.undo());
        assert_eq!(ctrl.text(), "ab");
    }

    #[test]
    fn undo_redo_zero_capacity_ring() {
        let mut ring = UndoRing::new(0);
        ring.push(UndoSnapshot::new("abc".into(), 3, None));
        assert!(ring.is_empty());
        assert!(!ring.can_undo());
        assert!(!ring.can_redo());
        assert!(ring.undo().is_none());
        assert!(ring.redo().is_none());
    }

    #[test]
    fn ime_preedit_commit_and_cancel_transitions() {
        let mut ctrl = InputTextController::with_text("hi ");
        ctrl.ime_start();
        assert!(ctrl.ime_is_composing());
        assert_eq!(ctrl.composed_text(), "hi ");

        // Update preedit with mid-codepoint cursor range -> must clamp safely.
        ctrl.ime_update("かな", Some((1, 4)));
        assert_eq!(ctrl.ime().preedit(), "かな");
        assert_eq!(
            ctrl.ime().cursor_range(),
            Some(ImeCursorRange { start: 0, end: 3 })
        );
        assert_eq!(ctrl.composed_text(), "hi かな");
        assert_eq!(ctrl.text(), "hi "); // committed text unchanged during preedit

        // Cancel discards preedit without modifying buffer or undo history.
        ctrl.ime_cancel();
        assert!(!ctrl.ime_is_composing());
        assert_eq!(ctrl.composed_text(), "hi ");
        assert!(!ctrl.can_undo());

        // Commit replaces selection and records undo.
        ctrl.select_range(0, 2); // select "hi"
        ctrl.ime_update("日本", Some((0, 6)));
        assert_eq!(ctrl.composed_text(), "日本 ");
        assert!(ctrl.ime_commit_preedit());
        assert!(!ctrl.ime_is_composing());
        assert_eq!(ctrl.text(), "日本 ");
        assert!(ctrl.undo());
        assert_eq!(ctrl.text(), "hi ");
    }

    #[test]
    fn ime_direct_commit_and_editing_cancellation() {
        let mut ctrl = InputTextController::with_text("base");
        ctrl.ime_update("pre", None);
        assert!(ctrl.ime_is_composing());

        assert!(ctrl.ime_commit("確定"));
        assert!(!ctrl.ime_is_composing());
        assert_eq!(ctrl.text(), "base確定");

        ctrl.ime_update("draft", None);
        assert!(ctrl.backspace());
        assert!(!ctrl.ime_is_composing());
        assert_eq!(ctrl.text(), "base確");
    }

    #[test]
    fn handle_key_dispatch_end_to_end() {
        let mut ctrl = InputTextController::new();
        assert_eq!(
            ctrl.handle_key(InputKey::Char('a'), InputModifiers::NONE),
            InputAction::Changed
        );
        assert_eq!(
            ctrl.handle_key(InputKey::Char('b'), InputModifiers::NONE),
            InputAction::Changed
        );
        assert_eq!(ctrl.text(), "ab");

        assert_eq!(
            ctrl.handle_key(InputKey::Undo, InputModifiers::CTRL),
            InputAction::Changed
        );
        assert_eq!(ctrl.text(), "a");

        assert_eq!(
            ctrl.handle_key(InputKey::Redo, InputModifiers::CTRL),
            InputAction::Changed
        );
        assert_eq!(ctrl.text(), "ab");

        assert_eq!(
            ctrl.handle_key(InputKey::SelectAll, InputModifiers::CTRL),
            InputAction::None
        );
        assert_eq!(
            ctrl.handle_key(InputKey::Copy, InputModifiers::CTRL),
            InputAction::ClipboardCopy("ab".to_owned())
        );
        assert_eq!(
            ctrl.handle_key(InputKey::Backspace, InputModifiers::NONE),
            InputAction::Changed
        );
        assert_eq!(ctrl.text(), "");
    }
}
