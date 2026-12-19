// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Generic bounded undo/redo stack with edit coalescing and an immediate-mode
//! history panel.

use core::fmt::Write;

use crate::context::Context;
use crate::types::{Col, StackFmt, Vec2};
use crate::widgets::{begin_list_box, end_list_box, selectable, text, text_disabled};

/// Default maximum number of undo entries retained by [`UndoStack`].
pub const DEFAULT_MAX_DEPTH: usize = 64;

/// A single snapshot stored in an [`UndoStack`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UndoEntry<T> {
    /// Human-readable description of the edit (displayed in the history panel).
    pub label: String,
    /// Non-zero key used to coalesce consecutive edits of the same control.
    /// A value of `0` disables coalescing.
    pub merge_key: u64,
    /// Stored state snapshot (before-state in the undo stack, after-state in
    /// the redo stack).
    pub value: T,
}

/// Bounded undo/redo history stack storing state snapshots of type `T`.
///
/// Each pushed entry stores the state snapshot *before* an edit is applied.
/// Calling [`UndoStack::undo`] with the current state returns the previous
/// snapshot and moves the current state onto the redo stack.
#[derive(Clone, Debug)]
pub struct UndoStack<T: Clone> {
    undo_stack: Vec<UndoEntry<T>>,
    redo_stack: Vec<UndoEntry<T>>,
    max_depth: usize,
}

impl<T: Clone> Default for UndoStack<T> {
    #[inline]
    fn default() -> Self {
        Self::new(DEFAULT_MAX_DEPTH)
    }
}

impl<T: Clone> UndoStack<T> {
    /// Creates a new empty undo stack retaining at most `max_depth` undo
    /// entries.
    ///
    /// A `max_depth` of `0` is permitted and effectively disables recording.
    #[inline]
    pub fn new(max_depth: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_depth,
        }
    }

    /// Returns the configured maximum number of undo entries.
    #[inline]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Updates the maximum undo depth, discarding the oldest undo entries if
    /// the current history exceeds `max_depth`.
    pub fn set_max_depth(&mut self, max_depth: usize) {
        self.max_depth = max_depth;
        self.trim_undo();
    }

    /// Returns the number of entries available to undo.
    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Returns the number of entries available to redo.
    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Returns `true` if at least one undo step is available.
    #[inline]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns `true` if at least one redo step is available.
    #[inline]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Clears both the undo and redo stacks.
    #[inline]
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Returns the label of the next edit that [`undo`](Self::undo) will
    /// revert, if any.
    #[inline]
    pub fn undo_label(&self) -> Option<&str> {
        self.undo_stack.last().map(|e| e.label.as_str())
    }

    /// Returns the label of the next edit that [`redo`](Self::redo) will
    /// reapply, if any.
    #[inline]
    pub fn redo_label(&self) -> Option<&str> {
        self.redo_stack.last().map(|e| e.label.as_str())
    }

    /// Pushes a non-coalescing snapshot onto the undo stack and clears any
    /// redo history.
    pub fn push(&mut self, label: impl Into<String>, value: T) {
        self.push_coalesced(label, 0, value);
    }

    /// Pushes a snapshot onto the undo stack with an optional coalescing key
    /// and clears any redo history.
    ///
    /// If `merge_key != 0` and the most recent undo entry shares the exact same
    /// `merge_key`, the two edits are merged: the original snapshot value is
    /// preserved (so a single undo reverts the entire gesture) while the entry's
    /// label is updated to `label`.
    pub fn push_coalesced(&mut self, label: impl Into<String>, merge_key: u64, value: T) {
        // Any new edit branches history and invalidates redo entries.
        self.redo_stack.clear();

        if self.max_depth == 0 {
            return;
        }

        if merge_key != 0 {
            if let Some(top) = self.undo_stack.last_mut() {
                if top.merge_key == merge_key {
                    top.label = label.into();
                    return;
                }
            }
        }

        self.undo_stack.push(UndoEntry {
            label: label.into(),
            merge_key,
            value,
        });
        self.trim_undo();
    }

    /// Reverts the most recent edit, storing `current` on the redo stack and
    /// returning the previous snapshot.
    ///
    /// Returns `None` if there is nothing to undo.
    pub fn undo(&mut self, current: T) -> Option<T> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(UndoEntry {
            label: prev.label,
            merge_key: prev.merge_key,
            value: current,
        });
        Some(prev.value)
    }

    /// Reapplies the most recently undone edit, storing `current` on the undo
    /// stack and returning the restored snapshot.
    ///
    /// Returns `None` if there is nothing to redo.
    pub fn redo(&mut self, current: T) -> Option<T> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(UndoEntry {
            label: next.label,
            merge_key: next.merge_key,
            value: current,
        });
        Some(next.value)
    }

    /// Returns all entry labels in chronological order: oldest undo entry
    /// first, followed by the redo entries from next-to-redo to furthest.
    pub fn history_labels(&self) -> Vec<&str> {
        let mut labels = Vec::with_capacity(self.undo_stack.len() + self.redo_stack.len());
        for entry in &self.undo_stack {
            labels.push(entry.label.as_str());
        }
        for entry in self.redo_stack.iter().rev() {
            labels.push(entry.label.as_str());
        }
        labels
    }

    fn trim_undo(&mut self) {
        if self.undo_stack.len() > self.max_depth {
            let excess = self.undo_stack.len() - self.max_depth;
            self.undo_stack.drain(0..excess);
        }
    }
}

/// Draws a scrollable undo/redo history panel without per-frame heap
/// allocations.
///
/// Entries at index `i < current_idx` represent applied (undoable) steps,
/// `i == current_idx` is highlighted as the active step, and `i > current_idx`
/// are dimmed as future (redoable) steps.
///
/// Returns `Some(index)` if the user clicks an entry in the list.
pub fn draw_undo_history_panel(
    ctx: &mut Context,
    labels: &[&str],
    current_idx: usize,
) -> Option<usize> {
    let mut header = StackFmt::<64>::new();
    let _ = write!(header, "History ({})", labels.len());
    text(ctx, header.as_str());

    if labels.is_empty() {
        text_disabled(ctx, "No history entries");
        return None;
    }

    let mut clicked = None;
    if begin_list_box(ctx, "##undo_history", Vec2::ZERO) {
        let disabled_col = ctx.style.color(Col::TextDisabled);
        let mut line = StackFmt::<128>::new();

        for (i, label) in labels.iter().enumerate() {
            let id = i32::try_from(i).unwrap_or(i32::MAX);
            ctx.push_id_int(id);

            let is_current = i == current_idx;
            let is_redo = i > current_idx;

            line.clear();
            let prefix = if is_current { "> " } else { "  " };
            let _ = write!(line, "{prefix}{label}");

            if is_redo {
                ctx.push_style_color(Col::Text, disabled_col);
            }
            if selectable(ctx, line.as_str(), is_current) {
                clicked = Some(i);
            }
            if is_redo {
                ctx.pop_style_color(1);
            }

            ctx.pop_id();
        }

        end_list_box(ctx);
    }

    clicked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stack_basics() {
        let mut stack = UndoStack::<i32>::new(8);
        assert_eq!(stack.max_depth(), 8);
        assert!(!stack.can_undo());
        assert!(!stack.can_redo());
        assert_eq!(stack.undo_len(), 0);
        assert_eq!(stack.redo_len(), 0);
        assert_eq!(stack.undo_label(), None);
        assert_eq!(stack.redo_label(), None);
        assert_eq!(stack.undo(0), None);
        assert_eq!(stack.redo(0), None);
        assert!(stack.history_labels().is_empty());
    }

    #[test]
    fn default_uses_default_max_depth() {
        let stack = UndoStack::<i32>::default();
        assert_eq!(stack.max_depth(), DEFAULT_MAX_DEPTH);
    }

    #[test]
    fn push_undo_redo_round_trip() {
        let mut stack = UndoStack::new(16);
        let mut doc = 0;

        stack.push("set 1", doc);
        doc = 1;
        stack.push("set 2", doc);
        doc = 2;
        stack.push("set 3", doc);
        doc = 3;

        assert_eq!(stack.undo_len(), 3);
        assert_eq!(stack.redo_len(), 0);
        assert!(stack.can_undo());
        assert!(!stack.can_redo());
        assert_eq!(stack.undo_label(), Some("set 3"));
        assert_eq!(stack.history_labels(), vec!["set 1", "set 2", "set 3"]);

        doc = stack.undo(doc).unwrap();
        assert_eq!(doc, 2);
        assert_eq!(stack.undo_label(), Some("set 2"));
        assert_eq!(stack.redo_label(), Some("set 3"));
        assert_eq!(stack.history_labels(), vec!["set 1", "set 2", "set 3"]);

        doc = stack.undo(doc).unwrap();
        assert_eq!(doc, 1);
        assert_eq!(stack.history_labels(), vec!["set 1", "set 2", "set 3"]);

        doc = stack.undo(doc).unwrap();
        assert_eq!(doc, 0);
        assert!(!stack.can_undo());
        assert!(stack.can_redo());
        assert_eq!(stack.undo(doc), None);
        assert_eq!(stack.history_labels(), vec!["set 1", "set 2", "set 3"]);

        doc = stack.redo(doc).unwrap();
        assert_eq!(doc, 1);
        doc = stack.redo(doc).unwrap();
        assert_eq!(doc, 2);
        doc = stack.redo(doc).unwrap();
        assert_eq!(doc, 3);
        assert!(!stack.can_redo());
        assert_eq!(stack.redo(doc), None);
    }

    #[test]
    fn coalesces_consecutive_same_nonzero_merge_key() {
        let mut stack = UndoStack::new(16);
        let mut x = 0.0_f32;

        // Simulated slider drag: 0 -> 1 -> 2 -> 3
        stack.push_coalesced("Drag X (1)", 42, x);
        x = 1.0;
        stack.push_coalesced("Drag X (2)", 42, x);
        x = 2.0;
        stack.push_coalesced("Drag X (3)", 42, x);
        x = 3.0;

        assert_eq!(stack.undo_len(), 1);
        assert_eq!(stack.undo_label(), Some("Drag X (3)"));

        // Single undo restores the original value before the gesture.
        x = stack.undo(x).unwrap();
        assert_eq!(x, 0.0);
        assert!(!stack.can_undo());
        assert_eq!(stack.redo_len(), 1);

        // Single redo restores the final value after the gesture.
        x = stack.redo(x).unwrap();
        assert_eq!(x, 3.0);
    }

    #[test]
    fn zero_merge_key_never_coalesces() {
        let mut stack = UndoStack::new(16);
        stack.push_coalesced("Step A", 0, 1);
        stack.push_coalesced("Step B", 0, 2);
        stack.push_coalesced("Step C", 0, 3);

        assert_eq!(stack.undo_len(), 3);
        assert_eq!(stack.history_labels(), vec!["Step A", "Step B", "Step C"]);
    }

    #[test]
    fn different_or_non_consecutive_merge_keys_do_not_coalesce() {
        let mut stack = UndoStack::new(16);
        stack.push_coalesced("Move X", 1, 10);
        stack.push_coalesced("Move Y", 2, 20);
        stack.push_coalesced("Move X again", 1, 30);

        assert_eq!(stack.undo_len(), 3);
        assert_eq!(
            stack.history_labels(),
            vec!["Move X", "Move Y", "Move X again"]
        );
        assert_eq!(stack.undo(40), Some(30));
        assert_eq!(stack.undo(30), Some(20));
        assert_eq!(stack.undo(20), Some(10));
    }

    #[test]
    fn branching_push_clears_redo_stack() {
        let mut stack = UndoStack::new(16);
        let mut doc = 0;

        stack.push("A", doc);
        doc = 1;
        stack.push("B", doc);
        doc = 2;
        stack.push("C", doc);
        doc = 3;

        doc = stack.undo(doc).unwrap();
        assert_eq!(doc, 2);
        doc = stack.undo(doc).unwrap();
        assert_eq!(doc, 1);
        assert_eq!(stack.redo_len(), 2);

        stack.push("D", doc);
        assert_eq!(stack.redo_len(), 0);
        assert!(!stack.can_redo());
        assert_eq!(stack.redo(99), None);
        assert_eq!(stack.history_labels(), vec!["A", "D"]);
    }

    #[test]
    fn coalesced_branch_clears_redo_stack() {
        let mut stack = UndoStack::new(16);
        let mut doc = 0;

        stack.push_coalesced("Slide 1", 7, doc);
        doc = 10;
        stack.push("Commit", doc);
        doc = 20;

        doc = stack.undo(doc).unwrap();
        assert_eq!(doc, 10);
        assert_eq!(stack.redo_len(), 1);

        // Coalesces onto "Slide 1" and must still invalidate redo history.
        stack.push_coalesced("Slide 2", 7, doc);
        assert_eq!(stack.undo_len(), 1);
        assert_eq!(stack.undo_label(), Some("Slide 2"));
        assert_eq!(stack.redo_len(), 0);
        assert!(!stack.can_redo());
        assert_eq!(stack.undo(15), Some(0));
    }

    #[test]
    fn depth_cap_evicts_oldest_entries() {
        let mut stack = UndoStack::new(3);
        stack.push("1", 1);
        stack.push("2", 2);
        stack.push("3", 3);
        stack.push("4", 4);
        stack.push("5", 5);

        assert_eq!(stack.undo_len(), 3);
        assert_eq!(stack.history_labels(), vec!["3", "4", "5"]);

        assert_eq!(stack.undo(6), Some(5));
        assert_eq!(stack.undo(5), Some(4));
        assert_eq!(stack.undo(4), Some(3));
        assert_eq!(stack.undo(3), None);
    }

    #[test]
    fn set_max_depth_trims_oldest_entries() {
        let mut stack = UndoStack::new(5);
        for i in 0..5 {
            stack.push(format!("e{i}"), i);
        }
        stack.set_max_depth(2);
        assert_eq!(stack.max_depth(), 2);
        assert_eq!(stack.undo_len(), 2);
        assert_eq!(stack.history_labels(), vec!["e3", "e4"]);
    }

    #[test]
    fn zero_max_depth_disables_recording() {
        let mut stack = UndoStack::new(0);
        stack.push("ignored", 1);
        stack.push_coalesced("also ignored", 9, 2);
        assert!(!stack.can_undo());
        assert!(!stack.can_redo());
        assert_eq!(stack.undo_len(), 0);
        assert_eq!(stack.undo(2), None);
    }

    #[test]
    fn clear_empties_both_stacks() {
        let mut stack = UndoStack::new(8);
        stack.push("A", 1);
        stack.push("B", 2);
        let _ = stack.undo(3);
        assert!(stack.can_undo());
        assert!(stack.can_redo());

        stack.clear();
        assert!(!stack.can_undo());
        assert!(!stack.can_redo());
        assert_eq!(stack.undo_len(), 0);
        assert_eq!(stack.redo_len(), 0);
        assert!(stack.history_labels().is_empty());
    }
}
