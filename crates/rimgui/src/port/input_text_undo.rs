// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Zero-allocation fixed-capacity Undo/Redo ring buffer for `InputText`.
//!
//! Matches Dear ImGui's `stb_textedit` (`StbUndoRecord` / `StbUndoState`) double-ended
//! storage model with UTF-8 byte offsets:
//! - Undo records grow upward from `0..undo_point`.
//! - Redo records grow downward from `redo_point..REC_CAP`.
//! - Deleted bytes for undo grow upward from `0..undo_char_point`.
//! - Deleted bytes for redo grow downward from `redo_char_point..CHAR_CAP`.
//!
//! Consecutive typing inserts, consecutive backspaces, and consecutive forward deletes
//! coalesce into single undo entries unless broken by [`UndoState::break_coalescing`] or
//! a non-contiguous edit.

use crate::internal::Io;
use crate::types::{InputTextFlags, Key};

/// Default maximum number of undo/redo records (`STB_TEXTEDIT_UNDOSTATECOUNT`).
pub const UNDO_STATE_COUNT: usize = 99;

/// Default maximum number of deleted UTF-8 bytes stored (`STB_TEXTEDIT_UNDOCHARCOUNT`).
pub const UNDO_CHAR_COUNT: usize = 999;

/// Sentinel value for [`UndoRecord::char_storage`] when a record stores no deleted bytes.
pub const NO_CHAR_STORAGE: u32 = u32::MAX;

/// Direction of an undo/redo history step (`Ctrl+Z`, `Ctrl+Y`, `Ctrl+Shift+Z`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UndoAction {
    /// Revert the most recent edit (`Ctrl+Z`).
    Undo,
    /// Re-apply the most recently undone edit (`Ctrl+Y` or `Ctrl+Shift+Z`).
    Redo,
}

/// Kind of edit stored in an [`UndoRecord`], used to govern edit coalescing.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum UndoKind {
    #[default]
    None,
    /// Inserted text (e.g., typing or paste).
    Insert,
    /// Backward deletion (Backspace key).
    Backspace,
    /// Forward deletion (Delete key).
    Delete,
    /// Replaced a range of text with new text.
    Replace,
}

/// Single entry in the undo/redo record stack (`ImStb::StbUndoRecord`).
///
/// All offsets and lengths are UTF-8 byte offsets/lengths into the edited `String`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UndoRecord {
    /// Byte offset where the edit begins.
    pub where_pos: u32,
    /// Byte length inserted by this edit (deleted when this record is applied).
    pub insert_length: u32,
    /// Byte length deleted by this edit (re-inserted when this record is applied).
    pub delete_length: u32,
    /// Byte offset into `undo_char`, or [`NO_CHAR_STORAGE`] if `delete_length == 0`.
    pub char_storage: u32,
    /// Edit category used for coalescing decisions.
    pub kind: UndoKind,
    /// Whether subsequent matching edits may merge into this record.
    pub coalesce: bool,
}

impl UndoRecord {
    /// Empty placeholder record.
    pub const EMPTY: Self = Self {
        where_pos: 0,
        insert_length: 0,
        delete_length: 0,
        char_storage: NO_CHAR_STORAGE,
        kind: UndoKind::None,
        coalesce: false,
    };

    /// Creates an empty placeholder record.
    #[inline]
    pub const fn new_empty() -> Self {
        Self::EMPTY
    }

    /// Returns `true` if this record represents no edit.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.insert_length == 0 && self.delete_length == 0
    }
}

/// Outcome returned after applying an undo or redo step to a text buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UndoResult {
    /// The action that was applied.
    pub action: UndoAction,
    /// Recommended new caret position (UTF-8 byte offset).
    pub cursor: usize,
    /// Recommended new selection anchor (UTF-8 byte offset, equal to `cursor`).
    pub select_start: usize,
}

/// Fixed-capacity, zero-allocation undo/redo ring buffer (`ImStb::StbUndoState`).
///
/// Uses inline arrays so no heap allocations occur on construction or during editing.
#[derive(Clone, Debug)]
pub struct UndoState<
    const REC_CAP: usize = UNDO_STATE_COUNT,
    const CHAR_CAP: usize = UNDO_CHAR_COUNT,
> {
    undo_rec: [UndoRecord; REC_CAP],
    undo_char: [u8; CHAR_CAP],
    /// Number of active undo records (`0..undo_point`).
    undo_point: usize,
    /// Starting index of active redo records (`redo_point..REC_CAP`).
    redo_point: usize,
    /// End offset of undo deleted-byte storage (`0..undo_char_point`).
    undo_char_point: usize,
    /// Start offset of redo deleted-byte storage (`redo_char_point..CHAR_CAP`).
    redo_char_point: usize,
}

/// Default `InputText` undo state matching Dear ImGui's capacities (99 records, 999 bytes).
pub type InputTextUndoState = UndoState<UNDO_STATE_COUNT, UNDO_CHAR_COUNT>;

impl<const REC_CAP: usize, const CHAR_CAP: usize> Default for UndoState<REC_CAP, CHAR_CAP> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const REC_CAP: usize, const CHAR_CAP: usize> UndoState<REC_CAP, CHAR_CAP> {
    /// Creates an empty undo/redo state with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            undo_rec: [UndoRecord::EMPTY; REC_CAP],
            undo_char: [0u8; CHAR_CAP],
            undo_point: 0,
            redo_point: REC_CAP,
            undo_char_point: 0,
            redo_char_point: CHAR_CAP,
        }
    }

    /// Clears both undo and redo history.
    #[inline]
    pub fn clear(&mut self) {
        self.undo_point = 0;
        self.redo_point = REC_CAP;
        self.undo_char_point = 0;
        self.redo_char_point = CHAR_CAP;
    }

    /// Clears only the undo stack while preserving redo entries.
    #[inline]
    pub fn clear_undo(&mut self) {
        self.undo_point = 0;
        self.undo_char_point = 0;
    }

    /// Discards the entire redo stack (`stb_textedit_flush_redo`).
    #[inline]
    pub fn flush_redo(&mut self) {
        self.redo_point = REC_CAP;
        self.redo_char_point = CHAR_CAP;
    }

    /// Seals the most recent undo record so the next edit starts a fresh record.
    ///
    /// Call on caret movement, mouse click, focus change, or word/line boundaries.
    #[inline]
    pub fn break_coalescing(&mut self) {
        if self.undo_point > 0 {
            self.undo_rec[self.undo_point - 1].coalesce = false;
        }
    }

    /// Returns `true` if at least one undo step is available.
    #[inline]
    pub const fn can_undo(&self) -> bool {
        self.undo_point > 0
    }

    /// Returns `true` if at least one redo step is available.
    #[inline]
    pub const fn can_redo(&self) -> bool {
        self.redo_point < REC_CAP
    }

    /// Returns the number of undo records currently stored.
    #[inline]
    pub const fn undo_count(&self) -> usize {
        self.undo_point
    }

    /// Returns the number of redo records currently stored.
    #[inline]
    pub const fn redo_count(&self) -> usize {
        REC_CAP - self.redo_point
    }

    /// Returns the number of deleted UTF-8 bytes currently held for undo.
    #[inline]
    pub const fn undo_char_used(&self) -> usize {
        self.undo_char_point
    }

    /// Returns the number of deleted UTF-8 bytes currently held for redo.
    #[inline]
    pub const fn redo_char_used(&self) -> usize {
        CHAR_CAP - self.redo_char_point
    }

    /// Returns the most recent undo record, if any.
    #[inline]
    pub const fn top_undo(&self) -> Option<&UndoRecord> {
        if self.undo_point > 0 {
            Some(&self.undo_rec[self.undo_point - 1])
        } else {
            None
        }
    }

    /// Returns the next redo record to be applied, if any.
    #[inline]
    pub const fn top_redo(&self) -> Option<&UndoRecord> {
        if self.redo_point < REC_CAP {
            Some(&self.undo_rec[self.redo_point])
        } else {
            None
        }
    }

    /// Records a coalescible text insertion of `inserted_len` bytes at `where_pos`.
    ///
    /// Returns `true` if recorded (or coalesced into the top undo entry).
    #[inline]
    pub fn record_insert(&mut self, where_pos: usize, inserted_len: usize) -> bool {
        self.record_insert_ex(where_pos, inserted_len, true)
    }

    /// Records a text insertion of `inserted_len` bytes at `where_pos`.
    ///
    /// When `coalesce` is `true`, contiguous typing inserts merge into the previous
    /// coalescible [`UndoKind::Insert`] record.
    pub fn record_insert_ex(
        &mut self,
        where_pos: usize,
        inserted_len: usize,
        coalesce: bool,
    ) -> bool {
        if inserted_len == 0 || REC_CAP == 0 {
            return false;
        }
        let (Ok(where_u32), Ok(len_u32)) = (u32::try_from(where_pos), u32::try_from(inserted_len))
        else {
            self.clear();
            return false;
        };
        if where_u32.checked_add(len_u32).is_none() {
            self.clear();
            return false;
        }

        self.flush_redo();

        if coalesce && self.undo_point > 0 {
            let prev = &mut self.undo_rec[self.undo_point - 1];
            if prev.coalesce
                && prev.kind == UndoKind::Insert
                && prev.delete_length == 0
                && prev.where_pos.checked_add(prev.insert_length) == Some(where_u32)
                && let Some(new_len) = prev.insert_length.checked_add(len_u32)
            {
                prev.insert_length = new_len;
                return true;
            }
        }

        while self.undo_point >= self.redo_point {
            if self.undo_point == 0 {
                return false;
            }
            self.discard_undo();
        }

        self.undo_rec[self.undo_point] = UndoRecord {
            where_pos: where_u32,
            insert_length: len_u32,
            delete_length: 0,
            char_storage: NO_CHAR_STORAGE,
            kind: UndoKind::Insert,
            coalesce,
        };
        self.undo_point += 1;
        true
    }

    /// Records a coalescible backward deletion (Backspace) at `where_pos`.
    #[inline]
    pub fn record_backspace(&mut self, where_pos: usize, deleted: &str) -> bool {
        self.record_delete_ex(where_pos, deleted, UndoKind::Backspace, true)
    }

    /// Records a coalescible forward deletion (Delete) at `where_pos`.
    #[inline]
    pub fn record_forward_delete(&mut self, where_pos: usize, deleted: &str) -> bool {
        self.record_delete_ex(where_pos, deleted, UndoKind::Delete, true)
    }

    /// Records a deletion of `deleted` at `where_pos` with default coalescing for
    /// [`UndoKind::Backspace`] and [`UndoKind::Delete`].
    #[inline]
    pub fn record_delete(&mut self, where_pos: usize, deleted: &str, kind: UndoKind) -> bool {
        let coalesce = matches!(kind, UndoKind::Backspace | UndoKind::Delete);
        self.record_delete_ex(where_pos, deleted, kind, coalesce)
    }

    /// Records a deletion of `deleted` at `where_pos`, optionally coalescing consecutive
    /// backspace or forward-delete edits into a single undo entry.
    ///
    /// If `deleted.len() > CHAR_CAP`, history is cleared to prevent stale offsets and
    /// `false` is returned.
    pub fn record_delete_ex(
        &mut self,
        where_pos: usize,
        deleted: &str,
        kind: UndoKind,
        coalesce: bool,
    ) -> bool {
        if deleted.is_empty() {
            return false;
        }
        let del_bytes = deleted.as_bytes();
        let del_len = del_bytes.len();
        if REC_CAP == 0 || del_len > CHAR_CAP {
            self.clear();
            return false;
        }
        let (Ok(where_u32), Ok(len_u32)) = (u32::try_from(where_pos), u32::try_from(del_len)) else {
            self.clear();
            return false;
        };
        if where_u32.checked_add(len_u32).is_none() {
            self.clear();
            return false;
        }

        self.flush_redo();

        if coalesce && self.undo_point > 0 && matches!(kind, UndoKind::Backspace | UndoKind::Delete)
        {
            let top = self.undo_rec[self.undo_point - 1];
            let match_backspace = kind == UndoKind::Backspace
                && top.kind == UndoKind::Backspace
                && where_u32.checked_add(len_u32) == Some(top.where_pos);
            let match_forward = kind == UndoKind::Delete
                && top.kind == UndoKind::Delete
                && where_u32 == top.where_pos;

            if top.coalesce
                && top.insert_length == 0
                && top.char_storage != NO_CHAR_STORAGE
                && (match_backspace || match_forward)
                && (top.delete_length as usize).saturating_add(del_len) <= CHAR_CAP
            {
                // Make space without evicting the top record we are coalescing into.
                while self.undo_char_point + del_len > self.redo_char_point && self.undo_point > 1 {
                    self.discard_undo();
                }
                if self.undo_char_point + del_len <= self.redo_char_point {
                    let idx = self.undo_point - 1;
                    let cs = self.undo_rec[idx].char_storage as usize;
                    let old_len = self.undo_rec[idx].delete_length as usize;
                    debug_assert_eq!(cs + old_len, self.undo_char_point);
                    if match_backspace {
                        self.undo_char.copy_within(cs..cs + old_len, cs + del_len);
                        self.undo_char[cs..cs + del_len].copy_from_slice(del_bytes);
                        self.undo_rec[idx].where_pos = where_u32;
                    } else {
                        self.undo_char[self.undo_char_point..self.undo_char_point + del_len]
                            .copy_from_slice(del_bytes);
                    }
                    self.undo_char_point += del_len;
                    self.undo_rec[idx].delete_length += len_u32;
                    return true;
                }
            }
        }

        while self.undo_point >= self.redo_point {
            if self.undo_point == 0 {
                return false;
            }
            self.discard_undo();
        }
        while self.undo_char_point + del_len > self.redo_char_point && self.undo_point > 0 {
            self.discard_undo();
        }

        let cs = self.undo_char_point;
        self.undo_char[cs..cs + del_len].copy_from_slice(del_bytes);
        self.undo_char_point += del_len;
        self.undo_rec[self.undo_point] = UndoRecord {
            where_pos: where_u32,
            insert_length: 0,
            delete_length: len_u32,
            char_storage: cs as u32,
            kind,
            coalesce,
        };
        self.undo_point += 1;
        true
    }

    /// Records a non-coalescing replacement of `deleted` by `inserted_len` bytes at `where_pos`.
    ///
    /// Matches `stb_text_makeundo_replace` for paste, cut-and-type, or selection overwrite.
    pub fn record_replace(&mut self, where_pos: usize, deleted: &str, inserted_len: usize) -> bool {
        if deleted.is_empty() {
            return self.record_insert_ex(where_pos, inserted_len, false);
        }
        if inserted_len == 0 {
            return self.record_delete_ex(where_pos, deleted, UndoKind::Replace, false);
        }
        let del_bytes = deleted.as_bytes();
        let del_len = del_bytes.len();
        if REC_CAP == 0 || del_len > CHAR_CAP {
            self.clear();
            return false;
        }
        let (Ok(where_u32), Ok(del_u32), Ok(ins_u32)) = (
            u32::try_from(where_pos),
            u32::try_from(del_len),
            u32::try_from(inserted_len),
        ) else {
            self.clear();
            return false;
        };
        if where_u32.checked_add(ins_u32).is_none() || where_u32.checked_add(del_u32).is_none() {
            self.clear();
            return false;
        }

        self.flush_redo();

        while self.undo_point >= self.redo_point {
            if self.undo_point == 0 {
                return false;
            }
            self.discard_undo();
        }
        while self.undo_char_point + del_len > self.redo_char_point && self.undo_point > 0 {
            self.discard_undo();
        }

        let cs = self.undo_char_point;
        self.undo_char[cs..cs + del_len].copy_from_slice(del_bytes);
        self.undo_char_point += del_len;
        self.undo_rec[self.undo_point] = UndoRecord {
            where_pos: where_u32,
            insert_length: ins_u32,
            delete_length: del_u32,
            char_storage: cs as u32,
            kind: UndoKind::Replace,
            coalesce: false,
        };
        self.undo_point += 1;
        true
    }

    /// Reverts the most recent edit on `buf` with no byte-length limit.
    #[inline]
    pub fn undo(&mut self, buf: &mut String) -> Option<UndoResult> {
        self.undo_with_max_len(buf, 0)
    }

    /// Reverts the most recent edit on `buf`, respecting `max_len` (`0` = unlimited).
    ///
    /// Returns `None` without mutating `buf` or history if no undo record exists, if the
    /// record no longer aligns with valid UTF-8 boundaries in `buf`, or if restoring it
    /// would exceed `max_len`.
    pub fn undo_with_max_len(&mut self, buf: &mut String, max_len: usize) -> Option<UndoResult> {
        if self.undo_point == 0 {
            return None;
        }
        let rec = self.undo_rec[self.undo_point - 1];
        let start = rec.where_pos as usize;
        let ins_len = rec.insert_length as usize;
        let del_len = rec.delete_length as usize;
        let end = start.checked_add(ins_len)?;

        if end > buf.len() || !buf.is_char_boundary(start) || !buf.is_char_boundary(end) {
            return None;
        }
        let new_len = (buf.len() - ins_len).checked_add(del_len)?;
        if max_len > 0 && new_len > max_len {
            return None;
        }

        // Copy restored bytes to stack scratch buffer so redo storage can safely reuse space.
        let mut restore = [0u8; CHAR_CAP];
        if del_len > 0 {
            if rec.char_storage == NO_CHAR_STORAGE || del_len > CHAR_CAP {
                return None;
            }
            let cs = rec.char_storage as usize;
            let cs_end = cs.checked_add(del_len)?;
            if cs_end > self.undo_char_point {
                return None;
            }
            debug_assert_eq!(cs_end, self.undo_char_point);
            restore[..del_len].copy_from_slice(&self.undo_char[cs..cs_end]);
            if core::str::from_utf8(&restore[..del_len]).is_err() {
                return None;
            }
        }

        // Pop undo record.
        self.undo_point -= 1;
        self.undo_rec[self.undo_point] = UndoRecord::EMPTY;
        if del_len > 0 {
            self.undo_char_point -= del_len;
        }

        // Push inverse record onto redo stack if its saved bytes fit within CHAR_CAP.
        if ins_len <= CHAR_CAP {
            while self.redo_point <= self.undo_point {
                if self.redo_point < REC_CAP {
                    self.discard_redo();
                } else {
                    self.discard_undo();
                }
            }
            while self.undo_char_point + ins_len > self.redo_char_point {
                if self.redo_point < REC_CAP {
                    self.discard_redo();
                } else if self.undo_point > 0 {
                    self.discard_undo();
                } else {
                    break;
                }
            }
            if self.redo_point > self.undo_point
                && self.undo_char_point + ins_len <= self.redo_char_point
            {
                let redo_cs = if ins_len > 0 {
                    let new_rcp = self.redo_char_point - ins_len;
                    self.undo_char[new_rcp..self.redo_char_point]
                        .copy_from_slice(&buf.as_bytes()[start..end]);
                    self.redo_char_point = new_rcp;
                    new_rcp as u32
                } else {
                    NO_CHAR_STORAGE
                };
                self.redo_point -= 1;
                self.undo_rec[self.redo_point] = UndoRecord {
                    where_pos: rec.where_pos,
                    insert_length: rec.delete_length,
                    delete_length: rec.insert_length,
                    char_storage: redo_cs,
                    kind: rec.kind,
                    coalesce: false,
                };
            } else {
                self.flush_redo();
            }
        } else {
            self.flush_redo();
        }

        // Already validated above for del_len > 0; empty slice is always valid UTF-8.
        let restore_str = core::str::from_utf8(&restore[..del_len]).unwrap_or("");
        buf.replace_range(start..end, restore_str);
        let cursor = start + del_len;
        Some(UndoResult {
            action: UndoAction::Undo,
            cursor,
            select_start: cursor,
        })
    }

    /// Re-applies the most recently undone edit on `buf` with no byte-length limit.
    #[inline]
    pub fn redo(&mut self, buf: &mut String) -> Option<UndoResult> {
        self.redo_with_max_len(buf, 0)
    }

    /// Re-applies the most recently undone edit on `buf`, respecting `max_len` (`0` = unlimited).
    ///
    /// Returns `None` without mutating `buf` or history if no redo record exists, if the
    /// record no longer aligns with valid UTF-8 boundaries in `buf`, or if applying it
    /// would exceed `max_len`.
    pub fn redo_with_max_len(&mut self, buf: &mut String, max_len: usize) -> Option<UndoResult> {
        if self.redo_point >= REC_CAP {
            return None;
        }
        let rec = self.undo_rec[self.redo_point];
        let start = rec.where_pos as usize;
        let ins_len = rec.insert_length as usize;
        let del_len = rec.delete_length as usize;
        let end = start.checked_add(ins_len)?;

        if end > buf.len() || !buf.is_char_boundary(start) || !buf.is_char_boundary(end) {
            return None;
        }
        let new_len = (buf.len() - ins_len).checked_add(del_len)?;
        if max_len > 0 && new_len > max_len {
            return None;
        }

        let mut restore = [0u8; CHAR_CAP];
        if del_len > 0 {
            if rec.char_storage == NO_CHAR_STORAGE || del_len > CHAR_CAP {
                return None;
            }
            let cs = rec.char_storage as usize;
            let cs_end = cs.checked_add(del_len)?;
            if cs < self.redo_char_point || cs_end > CHAR_CAP {
                return None;
            }
            debug_assert_eq!(cs, self.redo_char_point);
            restore[..del_len].copy_from_slice(&self.undo_char[cs..cs_end]);
            if core::str::from_utf8(&restore[..del_len]).is_err() {
                return None;
            }
        }

        // Pop redo record.
        self.undo_rec[self.redo_point] = UndoRecord::EMPTY;
        self.redo_point += 1;
        if del_len > 0 {
            self.redo_char_point += del_len;
        }

        // Push inverse record back onto undo stack if its saved bytes fit within CHAR_CAP.
        if ins_len <= CHAR_CAP {
            while self.undo_char_point + ins_len > self.redo_char_point {
                if self.undo_point > 0 {
                    self.discard_undo();
                } else if self.redo_point < REC_CAP {
                    self.discard_redo();
                } else {
                    break;
                }
            }
            if self.undo_point < self.redo_point
                && self.undo_char_point + ins_len <= self.redo_char_point
            {
                let undo_cs = if ins_len > 0 {
                    let cs = self.undo_char_point;
                    self.undo_char[cs..cs + ins_len].copy_from_slice(&buf.as_bytes()[start..end]);
                    self.undo_char_point += ins_len;
                    cs as u32
                } else {
                    NO_CHAR_STORAGE
                };
                self.undo_rec[self.undo_point] = UndoRecord {
                    where_pos: rec.where_pos,
                    insert_length: rec.delete_length,
                    delete_length: rec.insert_length,
                    char_storage: undo_cs,
                    kind: rec.kind,
                    coalesce: false,
                };
                self.undo_point += 1;
            } else {
                self.clear_undo();
            }
        } else {
            self.clear_undo();
        }

        let restore_str = core::str::from_utf8(&restore[..del_len]).unwrap_or("");
        buf.replace_range(start..end, restore_str);
        let cursor = start + del_len;
        Some(UndoResult {
            action: UndoAction::Redo,
            cursor,
            select_start: cursor,
        })
    }

    /// Applies an [`UndoAction`] to `buf` with no byte-length limit.
    #[inline]
    pub fn apply(&mut self, action: UndoAction, buf: &mut String) -> Option<UndoResult> {
        self.apply_with_max_len(action, buf, 0)
    }

    /// Applies an [`UndoAction`] to `buf`, respecting `max_len` (`0` = unlimited).
    #[inline]
    pub fn apply_with_max_len(
        &mut self,
        action: UndoAction,
        buf: &mut String,
        max_len: usize,
    ) -> Option<UndoResult> {
        match action {
            UndoAction::Undo => self.undo_with_max_len(buf, max_len),
            UndoAction::Redo => self.redo_with_max_len(buf, max_len),
        }
    }

    /// Processes `Ctrl+Z`, `Ctrl+Y`, and `Ctrl+Shift+Z` from [`Io`] and applies the action.
    ///
    /// Suppressed when [`InputTextFlags::READ_ONLY`] or [`InputTextFlags::PASSWORD`] is set.
    /// Updates `cursor` and `select_start` when an action is successfully applied.
    pub fn handle_io(
        &mut self,
        io: &Io,
        buf: &mut String,
        cursor: &mut usize,
        select_start: &mut usize,
        max_len: usize,
        flags: InputTextFlags,
    ) -> Option<UndoAction> {
        if flags.contains(InputTextFlags::READ_ONLY) || flags.contains(InputTextFlags::PASSWORD) {
            return None;
        }
        let action = detect_shortcut(io)?;
        let res = self.apply_with_max_len(action, buf, max_len)?;
        *cursor = res.cursor;
        *select_start = res.select_start;
        Some(res.action)
    }

    /// Drops the oldest undo record (`undo_rec[0]`) and compacts undo char storage.
    fn discard_undo(&mut self) {
        if self.undo_point == 0 {
            return;
        }
        let dropped = self.undo_rec[0];
        let drop_chars = dropped.delete_length as usize;
        if drop_chars > 0 && dropped.char_storage != NO_CHAR_STORAGE {
            debug_assert_eq!(dropped.char_storage, 0);
            debug_assert!(drop_chars <= self.undo_char_point);
            self.undo_char.copy_within(drop_chars..self.undo_char_point, 0);
            self.undo_char_point -= drop_chars;
            for rec in &mut self.undo_rec[1..self.undo_point] {
                if rec.char_storage != NO_CHAR_STORAGE {
                    rec.char_storage -= dropped.delete_length;
                }
            }
        }
        self.undo_rec.copy_within(1..self.undo_point, 0);
        self.undo_point -= 1;
        self.undo_rec[self.undo_point] = UndoRecord::EMPTY;
    }

    /// Drops the oldest redo record (`undo_rec[REC_CAP - 1]`) and compacts redo char storage.
    fn discard_redo(&mut self) {
        if self.redo_point >= REC_CAP {
            return;
        }
        let last = REC_CAP - 1;
        let dropped = self.undo_rec[last];
        let drop_chars = dropped.delete_length as usize;
        if drop_chars > 0 && dropped.char_storage != NO_CHAR_STORAGE {
            let end = CHAR_CAP - drop_chars;
            debug_assert!(self.redo_char_point <= end);
            self.undo_char
                .copy_within(self.redo_char_point..end, self.redo_char_point + drop_chars);
            self.redo_char_point += drop_chars;
            for rec in &mut self.undo_rec[self.redo_point..last] {
                if rec.char_storage != NO_CHAR_STORAGE {
                    rec.char_storage += dropped.delete_length;
                }
            }
        }
        self.undo_rec
            .copy_within(self.redo_point..last, self.redo_point + 1);
        self.undo_rec[self.redo_point] = UndoRecord::EMPTY;
        self.redo_point += 1;
    }
}

/// Detects an undo/redo keyboard shortcut from [`Io`] matching Dear ImGui:
/// - `Ctrl+Z` (without `Shift`/`Alt`) -> [`UndoAction::Undo`]
/// - `Ctrl+Y` (without `Shift`/`Alt`) -> [`UndoAction::Redo`]
/// - `Ctrl+Shift+Z` (without `Alt`) -> [`UndoAction::Redo`]
///
/// Key repeat is enabled so holding the chord steps continuously through history.
pub fn detect_shortcut(io: &Io) -> Option<UndoAction> {
    if !io.key_ctrl || io.key_alt {
        return None;
    }
    if io.is_key_pressed(Key::Z, true) {
        return Some(if io.key_shift {
            UndoAction::Redo
        } else {
            UndoAction::Undo
        });
    }
    if !io.key_shift && io.is_key_pressed(Key::Y, true) {
        return Some(UndoAction::Redo);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press_key(io: &mut Io, key: Key) {
        io.keys_down[key.index()] = true;
        io.keys_down_duration[key.index()] = 0.0;
    }

    #[test]
    fn empty_state_basics() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::from("hello");
        assert!(!st.can_undo());
        assert!(!st.can_redo());
        assert_eq!(st.undo_count(), 0);
        assert_eq!(st.redo_count(), 0);
        assert_eq!(st.undo_char_used(), 0);
        assert_eq!(st.redo_char_used(), 0);
        assert!(st.top_undo().is_none());
        assert!(st.top_redo().is_none());
        assert!(st.undo(&mut buf).is_none());
        assert!(st.redo(&mut buf).is_none());
        assert_eq!(buf, "hello");
    }

    #[test]
    fn coalesced_typing_insert_undo_redo() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::new();

        for (i, ch) in ['h', 'e', 'l', 'l', 'o'].into_iter().enumerate() {
            buf.push(ch);
            assert!(st.record_insert(i, ch.len_utf8()));
        }
        assert_eq!(st.undo_count(), 1);
        assert_eq!(st.top_undo().unwrap().insert_length, 5);

        let r = st.undo(&mut buf).unwrap();
        assert_eq!(r.action, UndoAction::Undo);
        assert_eq!(r.cursor, 0);
        assert_eq!(r.select_start, 0);
        assert_eq!(buf, "");
        assert!(!st.can_undo());
        assert!(st.can_redo());

        let r = st.redo(&mut buf).unwrap();
        assert_eq!(r.action, UndoAction::Redo);
        assert_eq!(r.cursor, 5);
        assert_eq!(buf, "hello");
        assert!(st.can_undo());
        assert!(!st.can_redo());
    }

    #[test]
    fn break_coalescing_and_non_contiguous_insert() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::new();

        buf.push_str("ab");
        st.record_insert(0, 2);
        st.break_coalescing();
        buf.push_str("cd");
        st.record_insert(2, 2);
        assert_eq!(st.undo_count(), 2);

        // Non-contiguous insert in middle creates a third record.
        buf.insert(1, 'X');
        st.record_insert(1, 1);
        assert_eq!(st.undo_count(), 3);

        st.undo(&mut buf);
        assert_eq!(buf, "abcd");
        st.undo(&mut buf);
        assert_eq!(buf, "ab");
        st.undo(&mut buf);
        assert_eq!(buf, "");
    }

    #[test]
    fn new_edit_flushes_redo_stack() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::from("abc");
        st.record_insert(0, 3);
        st.undo(&mut buf);
        assert!(st.can_redo());

        buf.push('z');
        st.record_insert(0, 1);
        assert!(!st.can_redo());
        assert_eq!(st.redo_count(), 0);
        assert_eq!(st.redo_char_used(), 0);
    }

    #[test]
    fn coalesced_backspace_and_forward_delete() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::from("abcdef");

        // Backspace 'f', 'e', 'd' -> coalesces into one record at pos 3 deleting "def".
        buf.pop();
        st.record_backspace(5, "f");
        buf.pop();
        st.record_backspace(4, "e");
        buf.pop();
        st.record_backspace(3, "d");
        assert_eq!(buf, "abc");
        assert_eq!(st.undo_count(), 1);
        assert_eq!(st.undo_char_used(), 3);

        // Forward delete 'a', 'b' at pos 0 -> separate coalesced record deleting "ab".
        buf.remove(0);
        st.record_forward_delete(0, "a");
        buf.remove(0);
        st.record_forward_delete(0, "b");
        assert_eq!(buf, "c");
        assert_eq!(st.undo_count(), 2);

        let r = st.undo(&mut buf).unwrap();
        assert_eq!(buf, "abc");
        assert_eq!(r.cursor, 2);

        let r = st.undo(&mut buf).unwrap();
        assert_eq!(buf, "abcdef");
        assert_eq!(r.cursor, 6);

        let r = st.redo(&mut buf).unwrap();
        assert_eq!(buf, "abc");
        assert_eq!(r.cursor, 3);

        let r = st.redo(&mut buf).unwrap();
        assert_eq!(buf, "c");
        assert_eq!(r.cursor, 0);
    }

    #[test]
    fn backspace_and_forward_delete_do_not_coalesce_together() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::from("abc");

        // Backspace 'b' at pos 1, then forward-delete 'c' at pos 1.
        buf.remove(1);
        st.record_backspace(1, "b");
        buf.remove(1);
        st.record_forward_delete(1, "c");
        assert_eq!(buf, "a");
        assert_eq!(st.undo_count(), 2);

        st.undo(&mut buf);
        assert_eq!(buf, "ac");
        st.undo(&mut buf);
        assert_eq!(buf, "abc");
    }

    #[test]
    fn replace_and_utf8_multibyte_roundtrip() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::from("héllo 🦀!");
        let range_start = "héllo ".len();
        let old = "🦀";
        let new = "世界";
        buf.replace_range(range_start..range_start + old.len(), new);
        assert!(st.record_replace(range_start, old, new.len()));
        assert_eq!(buf, "héllo 世界!");

        let r = st.undo(&mut buf).unwrap();
        assert_eq!(buf, "héllo 🦀!");
        assert_eq!(r.cursor, range_start + old.len());

        let r = st.redo(&mut buf).unwrap();
        assert_eq!(buf, "héllo 世界!");
        assert_eq!(r.cursor, range_start + new.len());
    }

    #[test]
    fn record_capacity_evicts_oldest() {
        let mut st: UndoState<3, 32> = UndoState::new();
        let mut buf = String::new();

        for i in 0..5 {
            let s = format!("{}", i);
            let pos = buf.len();
            buf.push_str(&s);
            st.record_insert_ex(pos, s.len(), false);
        }
        assert_eq!(st.undo_count(), 3);

        st.undo(&mut buf);
        assert_eq!(buf, "0123");
        st.undo(&mut buf);
        assert_eq!(buf, "012");
        st.undo(&mut buf);
        assert_eq!(buf, "01");
        assert!(!st.can_undo());
    }

    #[test]
    fn char_capacity_eviction_and_coalesce_limit() {
        let mut st: UndoState<8, 10> = UndoState::new();
        let mut buf = String::from("abcdefghijkl");

        // Delete 5 bytes ("hijkl"), then 4 bytes ("defg") -> 9/10 bytes used.
        buf.truncate(7);
        assert!(st.record_delete_ex(7, "hijkl", UndoKind::Delete, false));
        buf.truncate(3);
        assert!(st.record_delete_ex(3, "defg", UndoKind::Backspace, true));
        assert_eq!(st.undo_count(), 2);
        assert_eq!(st.undo_char_used(), 9);

        // Coalescing 2 more bytes ("bc") evicts the oldest record ("hijkl") and keeps "bcdefg".
        buf.drain(1..3);
        assert!(st.record_backspace(1, "bc"));
        assert_eq!(buf, "a");
        assert_eq!(st.undo_count(), 1);
        assert_eq!(st.undo_char_used(), 6);

        st.undo(&mut buf);
        assert_eq!(buf, "abcdefg");
        assert!(!st.can_undo());
    }

    #[test]
    fn oversized_delete_clears_history_and_oversized_insert_flushes_redo() {
        let mut st: UndoState<4, 4> = UndoState::new();
        st.record_insert(0, 2);
        assert!(st.can_undo());

        // Delete larger than CHAR_CAP clears state safely.
        assert!(!st.record_delete(0, "12345", UndoKind::Delete));
        assert!(!st.can_undo());
        assert!(!st.can_redo());

        // Insert larger than CHAR_CAP can undo, flushing redo safely.
        let mut big = String::from("0123456789");
        assert!(st.record_insert(0, big.len()));
        let r = st.undo(&mut big).unwrap();
        assert_eq!(big, "");
        assert_eq!(r.cursor, 0);
        assert!(!st.can_redo());
    }

    #[test]
    fn max_len_and_stale_offset_guards() {
        let mut st = InputTextUndoState::new();
        let mut buf = String::from("hello");
        st.record_delete(5, " world", UndoKind::Delete);

        // Restoring 11 bytes rejected when max_len == 8.
        assert!(st.undo_with_max_len(&mut buf, 8).is_none());
        assert_eq!(buf, "hello");
        assert!(st.can_undo());

        // Allowed when max_len == 11.
        assert!(st.undo_with_max_len(&mut buf, 11).is_some());
        assert_eq!(buf, "hello world");

        // Stale external mutation fails safely without panicking.
        buf.truncate(2);
        assert!(st.redo(&mut buf).is_none());
        assert_eq!(buf, "he");
    }

    #[test]
    fn shortcut_detection_and_handle_io_flags() {
        let mut io = Io::new();
        io.key_ctrl = true;
        press_key(&mut io, Key::Z);
        assert_eq!(detect_shortcut(&io), Some(UndoAction::Undo));

        io.key_shift = true;
        assert_eq!(detect_shortcut(&io), Some(UndoAction::Redo));

        io.key_alt = true;
        assert_eq!(detect_shortcut(&io), None);

        let mut io_y = Io::new();
        io_y.key_ctrl = true;
        press_key(&mut io_y, Key::Y);
        assert_eq!(detect_shortcut(&io_y), Some(UndoAction::Redo));
        io_y.key_shift = true;
        assert_eq!(detect_shortcut(&io_y), None);

        let mut io_plain = Io::new();
        press_key(&mut io_plain, Key::Z);
        assert_eq!(detect_shortcut(&io_plain), None);

        // handle_io respects READ_ONLY and PASSWORD.
        let mut st = InputTextUndoState::new();
        let mut buf = String::from("hi");
        st.record_insert(0, 2);
        let mut cursor = 2;
        let mut select_start = 2;
        let mut io_z = Io::new();
        io_z.key_ctrl = true;
        press_key(&mut io_z, Key::Z);

        assert_eq!(
            st.handle_io(
                &io_z,
                &mut buf,
                &mut cursor,
                &mut select_start,
                0,
                InputTextFlags::READ_ONLY,
            ),
            None
        );
        assert_eq!(
            st.handle_io(
                &io_z,
                &mut buf,
                &mut cursor,
                &mut select_start,
                0,
                InputTextFlags::PASSWORD,
            ),
            None
        );
        assert_eq!(buf, "hi");

        assert_eq!(
            st.handle_io(
                &io_z,
                &mut buf,
                &mut cursor,
                &mut select_start,
                0,
                InputTextFlags::NONE,
            ),
            Some(UndoAction::Undo)
        );
        assert_eq!(buf, "");
        assert_eq!(cursor, 0);
        assert_eq!(select_start, 0);
    }

    #[test]
    fn zero_capacity_state_never_panics() {
        let mut st: UndoState<0, 0> = UndoState::new();
        let mut buf = String::from("abc");
        assert!(!st.record_insert(0, 1));
        assert!(!st.record_backspace(0, "a"));
        assert!(!st.record_replace(0, "a", 1));
        assert!(st.undo(&mut buf).is_none());
        assert!(st.redo(&mut buf).is_none());
        assert_eq!(buf, "abc");
    }

    #[test]
    fn redo_eviction_and_replace_overlap_in_tiny_buffer() {
        let mut st: UndoState<4, 6> = UndoState::new();
        let mut buf = String::from("12345");
        // Popping "abc" (3 bytes) into the stack scratch buffer frees all 6 bytes before
        // storing "12345" (5 bytes) in redo storage, so both undo and redo succeed cleanly.
        assert!(st.record_replace(0, "abc", 5));
        let r = st.undo(&mut buf).unwrap();
        assert_eq!(buf, "abc");
        assert_eq!(r.cursor, 3);
        assert!(st.can_redo());
        assert_eq!(st.redo_char_used(), 5);
        let r = st.redo(&mut buf).unwrap();
        assert_eq!(buf, "12345");
        assert_eq!(r.cursor, 5);
        assert_eq!(st.undo_char_used(), 3);

        // When inserted bytes exceed CHAR_CAP (7 > 6), undo still restores "ab" and flushes redo.
        let mut st_big: UndoState<4, 6> = UndoState::new();
        let mut buf_big = String::from("1234567");
        assert!(st_big.record_replace(0, "ab", 7));
        let r = st_big.undo(&mut buf_big).unwrap();
        assert_eq!(buf_big, "ab");
        assert_eq!(r.cursor, 2);
        assert!(!st_big.can_redo());

        // Normal fit within CHAR_CAP = 6 with undo/redo roundtrip.
        let mut st2: UndoState<4, 6> = UndoState::new();
        let mut buf2 = String::from("xy");
        assert!(st2.record_replace(0, "abcd", 2));
        // Now undo stores "abcd" (4 bytes), buf has "xy" (2 bytes). 4 + 2 == 6 fits!
        st2.undo(&mut buf2);
        assert_eq!(buf2, "abcd");
        assert_eq!(st2.redo_char_used(), 2);
        st2.redo(&mut buf2);
        assert_eq!(buf2, "xy");
        assert_eq!(st2.undo_char_used(), 4);
    }
}
