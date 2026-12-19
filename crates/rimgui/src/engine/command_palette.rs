// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Zero-allocation game-engine command palette (`Ctrl+P` / `Ctrl+Shift+P`).
//!
//! Renders as a centered modal popup using a fixed stack buffer for top-ranked
//! fuzzy matches, keyboard navigation (`Up`/`Down`/`PageUp`/`PageDown`/`Enter`/`Escape`),
//! mouse hover/click selection, and MRU recency sorting.

use core::fmt::Write as _;

use crate::context::Context;
use crate::internal::ActiveIdSource;
use crate::types::{
    ButtonFlags, Col, Color, Cond, DrawFlags, Id, InputTextFlags, Key, MouseButton, Rect,
    StackFmt, StyleVar, Vec2, WindowFlags, hash_str,
};
use crate::widgets::{button_behavior, input_text_hint_ex, separator};

/// Maximum number of top-ranked matches retained on the stack per frame.
pub const MAX_VISIBLE_MATCHES: usize = 64;

/// Maximum number of rows visible simultaneously inside the modal viewport.
const MAX_VISIBLE_ROWS: usize = 10;

/// Maximum number of MRU command IDs retained in [`CommandPaletteState::recent_ids`].
pub const MAX_RECENT_IDS: usize = 16;

/// Maximum byte length allowed in the search query input field.
const MAX_QUERY_LEN: usize = 128;

/// Maximum candidate start positions explored when optimizing a fuzzy match.
const MAX_START_CANDIDATES: usize = 8;

/// Popup window identifier for the modal command palette.
const PALETTE_POPUP_NAME: &str = "##rimgui_command_palette";

/// Widget identifier for the search input box.
const QUERY_INPUT_ID: &str = "##cmd_palette_query";

/// A single registered action shown in the command palette.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CommandEntry {
    pub id: u32,
    pub title: &'static str,
    pub shortcut: &'static str,
    pub category: &'static str,
}

/// Persistent UI state for the command palette.
#[derive(Clone, Debug, Default)]
pub struct CommandPaletteState {
    pub open: bool,
    pub query: String,
    pub selected_idx: usize,
    /// Most-recently-used command IDs (`recent_ids[0]` is most recent).
    pub recent_ids: Vec<u32>,
    pub entries: Vec<CommandEntry>,
}

/// A stack-allocated match record produced while filtering entries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ScoredMatch {
    entry_idx: usize,
    score: i32,
    /// Lower is more recent; `usize::MAX` means not in `recent_ids`.
    recent_rank: usize,
}

impl Default for ScoredMatch {
    #[inline]
    fn default() -> Self {
        Self {
            entry_idx: 0,
            score: i32::MIN,
            recent_rank: usize::MAX,
        }
    }
}

impl CommandPaletteState {
    /// Creates a closed command palette populated with `entries`.
    pub fn new(entries: Vec<CommandEntry>) -> Self {
        Self {
            open: false,
            query: String::with_capacity(MAX_QUERY_LEN),
            selected_idx: 0,
            recent_ids: Vec::with_capacity(MAX_RECENT_IDS),
            entries,
        }
    }

    /// Opens the palette, clears the query (preserving capacity), and resets selection.
    pub fn open(&mut self) {
        self.open = true;
        self.query.clear();
        self.selected_idx = 0;
    }

    /// Closes the palette, clears the query (preserving capacity), and resets selection.
    pub fn close(&mut self) {
        self.open = false;
        self.query.clear();
        self.selected_idx = 0;
    }

    /// Toggles the palette open/closed, resetting query and selection on transition.
    pub fn toggle(&mut self) {
        if self.open {
            self.close();
        } else {
            self.open();
        }
    }

    /// Moves `id` to the front of `recent_ids` (MRU order), capped at [`MAX_RECENT_IDS`].
    pub fn record_recent(&mut self, id: u32) {
        if let Some(pos) = self.recent_ids.iter().position(|&r| r == id) {
            self.recent_ids.remove(pos);
        }
        if self.recent_ids.len() >= MAX_RECENT_IDS {
            self.recent_ids.pop();
        }
        self.recent_ids.insert(0, id);
    }

    /// Moves `selected_idx` by `delta` with wrap-around when stepping by ±1
    /// and clamping for larger page jumps.
    pub fn move_selection(&mut self, delta: isize, match_count: usize) {
        if match_count == 0 {
            self.selected_idx = 0;
            return;
        }
        let current = self.selected_idx.min(match_count - 1);
        if delta == -1 {
            self.selected_idx = if current == 0 {
                match_count - 1
            } else {
                current - 1
            };
        } else if delta == 1 {
            self.selected_idx = if current + 1 >= match_count {
                0
            } else {
                current + 1
            };
        } else if delta < 0 {
            let step = delta.unsigned_abs();
            self.selected_idx = current.saturating_sub(step);
        } else if delta > 0 {
            let step = delta as usize;
            self.selected_idx = current.saturating_add(step).min(match_count - 1);
        }
    }

    #[inline]
    fn recent_rank(&self, id: u32) -> usize {
        self.recent_ids
            .iter()
            .position(|&r| r == id)
            .unwrap_or(usize::MAX)
    }

    /// Filters and ranks `self.entries` into the caller-supplied stack buffer `out`.
    ///
    /// Returns `(shown_count, total_matches)` with zero heap allocation.
    fn collect_top_matches(&self, out: &mut [ScoredMatch]) -> (usize, usize) {
        let cap = out.len();
        if cap == 0 || self.entries.is_empty() {
            return (0, 0);
        }

        let trimmed = self.query.trim();
        let query_empty = trimmed.is_empty();
        let mut shown = 0usize;
        let mut total = 0usize;

        for (entry_idx, entry) in self.entries.iter().enumerate() {
            let score = if query_empty {
                Some(0)
            } else {
                score_entry(trimmed, entry)
            };
            let Some(score) = score else {
                continue;
            };
            total += 1;

            let item = ScoredMatch {
                entry_idx,
                score,
                recent_rank: self.recent_rank(entry.id),
            };

            // Find insertion index keeping `out[..shown]` sorted best-first.
            let mut insert_at = shown;
            for i in 0..shown {
                if compare_scored_better(item, out[i], query_empty) {
                    insert_at = i;
                    break;
                }
            }

            if insert_at < cap {
                let end = if shown < cap { shown } else { cap - 1 };
                let mut i = end;
                while i > insert_at {
                    out[i] = out[i - 1];
                    i -= 1;
                }
                out[insert_at] = item;
                if shown < cap {
                    shown += 1;
                }
            }
        }

        (shown, total)
    }
}

/// Returns `true` when `a` should appear before `b` in the palette list.
#[inline]
fn compare_scored_better(a: ScoredMatch, b: ScoredMatch, query_empty: bool) -> bool {
    if query_empty {
        // Recent commands always come first in MRU order when query is empty.
        if a.recent_rank != b.recent_rank {
            return a.recent_rank < b.recent_rank;
        }
        return a.entry_idx < b.entry_idx;
    }

    if a.score != b.score {
        return a.score > b.score;
    }
    if a.recent_rank != b.recent_rank {
        return a.recent_rank < b.recent_rank;
    }
    a.entry_idx < b.entry_idx
}

/// Zero-alloc case-folding helper for a single Unicode scalar value.
#[inline]
fn fold_char(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        c.to_lowercase().next().unwrap_or(c)
    }
}

#[inline]
fn is_separator(c: char) -> bool {
    matches!(c, ' ' | '_' | '-' | '/' | ':' | '.' | '\\')
}

#[inline]
fn is_word_boundary(prev: Option<char>, curr: char) -> bool {
    match prev {
        None => true,
        Some(p) => {
            is_separator(p) || (p.is_ascii_lowercase() && curr.is_ascii_uppercase())
        }
    }
}

/// Zero-alloc fuzzy match scorer (Sublime / VS Code style).
///
/// Returns `None` if `query` is not a case-insensitive subsequence of `candidate`.
/// Empty or whitespace-only queries return `Some(0)`.
pub fn fuzzy_score(query: &str, candidate: &str) -> Option<i32> {
    let q = query.trim();
    if q.is_empty() {
        return Some(0);
    }
    if candidate.is_empty() {
        return None;
    }

    let first_q_raw = q.chars().next()?;
    let first_q_fold = fold_char(first_q_raw);

    // Collect up to MAX_START_CANDIDATES byte offsets matching the first query char.
    // Also check feasibility in a single linear pass so non-matches return None immediately.
    let mut starts = [0usize; MAX_START_CANDIDATES];
    let mut start_count = 0usize;
    let mut q_iter = q.chars().map(fold_char);
    let mut next_q = q_iter.next();
    let mut cand_char_len = 0usize;

    for (byte_idx, c) in candidate.char_indices() {
        cand_char_len += 1;
        let cf = fold_char(c);
        if cf == first_q_fold && start_count < MAX_START_CANDIDATES {
            starts[start_count] = byte_idx;
            start_count += 1;
        }
        if let Some(target) = next_q
            && cf == target
        {
            next_q = q_iter.next();
        }
    }

    if next_q.is_some() {
        return None;
    }

    // Track exact / prefix bonus (case-insensitive, zero-alloc).
    let mut exact_match = true;
    let mut prefix_match = true;
    {
        let mut qi = q.chars().map(fold_char);
        let mut ci = candidate.chars().map(fold_char);
        loop {
            match (qi.next(), ci.next()) {
                (Some(a), Some(b)) => {
                    if a != b {
                        exact_match = false;
                        prefix_match = false;
                        break;
                    }
                }
                (None, None) => break,
                (None, Some(_)) => {
                    exact_match = false;
                    break;
                }
                (Some(_), None) => {
                    exact_match = false;
                    prefix_match = false;
                    break;
                }
            }
        }
    }

    let mut best_score = i32::MIN;
    for &start_byte in &starts[..start_count] {
        if let Some(s) = score_from_offset(q, candidate, start_byte)
            && s > best_score
        {
            best_score = s;
        }
    }

    if best_score == i32::MIN {
        return None;
    }

    if exact_match {
        best_score += 50;
    } else if prefix_match {
        best_score += 25;
    }

    // Mild length penalty so tighter matches win ties (e.g. "Save" > "Save All").
    best_score -= (cand_char_len.min(80) as i32) / 4;
    Some(best_score)
}

/// Evaluates a greedy subsequence match beginning at `start_byte` in `candidate`.
fn score_from_offset(query: &str, candidate: &str, start_byte: usize) -> Option<i32> {
    let mut q_iter = query.chars();
    let mut current_q = q_iter.next()?;
    let mut current_q_fold = fold_char(current_q);

    // Find the character immediately preceding `start_byte` for word-boundary detection.
    let mut prev_char = candidate[..start_byte].chars().next_back();
    let start_char_idx = candidate[..start_byte].chars().count();
    let mut score = -((start_char_idx.min(12)) as i32);

    let mut streak = 0i32;
    let mut prev_matched = false;
    let mut matched_any = false;
    let mut gap = 0i32;

    for (rel_idx, c) in candidate[start_byte..].chars().enumerate() {
        let cf = fold_char(c);
        if cf == current_q_fold {
            let abs_idx = start_char_idx + rel_idx;
            score += 1; // Base match.
            if c == current_q {
                score += 1; // Exact case match bonus.
            }
            if is_word_boundary(prev_char, c) {
                score += 12;
            }
            if abs_idx == 0 {
                score += 6;
            }
            if prev_matched {
                streak += 1;
                score += 8 + streak.min(4) * 2;
            } else {
                streak = 0;
                if matched_any && gap > 0 {
                    score -= gap.min(8);
                }
            }
            prev_matched = true;
            matched_any = true;
            gap = 0;

            match q_iter.next() {
                Some(nq) => {
                    current_q = nq;
                    current_q_fold = fold_char(nq);
                }
                None => {
                    return Some(score);
                }
            }
        } else {
            prev_matched = false;
            streak = 0;
            if matched_any {
                gap += 1;
            }
        }
        prev_char = Some(c);
    }

    None
}

/// Scores a command entry against `query` across `title`, `category`, and
/// the virtual `"<category> <title>"` combination without heap allocation.
fn score_entry(query: &str, entry: &CommandEntry) -> Option<i32> {
    let mut best = fuzzy_score(query, entry.title);
    if !entry.category.is_empty() {
        if let Some(cat_score) = fuzzy_score(query, entry.category) {
            let adjusted = cat_score - 6;
            best = Some(best.map_or(adjusted, |b| b.max(adjusted)));
        }
        if best.is_none()
            && let Some(combo_score) = fuzzy_score_pair(query, entry.category, entry.title)
        {
            best = Some(combo_score - 4);
        }
    }
    best
}

/// Zero-alloc subsequence scorer across `first`, `' '`, `second`.
fn fuzzy_score_pair(query: &str, first: &str, second: &str) -> Option<i32> {
    let mut q_iter = query.chars();
    let mut current_q = q_iter.next()?;
    let mut current_q_fold = fold_char(current_q);

    let mut score = 0i32;
    let mut prev_char: Option<char> = None;
    let mut prev_matched = false;
    let mut matched_any = false;
    let mut streak = 0i32;
    let mut gap = 0i32;

    let mut step = |c: char| -> Option<i32> {
        let cf = fold_char(c);
        if cf == current_q_fold {
            score += 1;
            if c == current_q {
                score += 1;
            }
            if is_word_boundary(prev_char, c) {
                score += 12;
            }
            if prev_matched {
                streak += 1;
                score += 8 + streak.min(4) * 2;
            } else {
                streak = 0;
                if matched_any && gap > 0 {
                    score -= gap.min(8);
                }
            }
            prev_matched = true;
            matched_any = true;
            gap = 0;
            prev_char = Some(c);
            match q_iter.next() {
                Some(nq) => {
                    current_q = nq;
                    current_q_fold = fold_char(nq);
                    None
                }
                None => Some(score),
            }
        } else {
            prev_matched = false;
            streak = 0;
            if matched_any {
                gap += 1;
            }
            prev_char = Some(c);
            None
        }
    };

    for c in first.chars() {
        if let Some(s) = step(c) {
            return Some(s);
        }
    }
    if let Some(s) = step(' ') {
        return Some(s);
    }
    for c in second.chars() {
        if let Some(s) = step(c) {
            return Some(s);
        }
    }
    None
}

/// Scales the alpha channel of a theme color without allocation.
#[inline]
fn col_with_alpha(ctx: &Context, col: Col, alpha_mul: f32) -> u32 {
    let mut v = ctx.style.colors[col.index()];
    v.w = (v.w * alpha_mul).clamp(0.0, 1.0);
    Color::from_vec4(v).to_u32()
}

/// Draws the command palette modal popup and handles `Ctrl+P` / `Ctrl+Shift+P`,
/// keyboard navigation (`Up`/`Down`/`PageUp`/`PageDown`/`Enter`/`Escape`),
/// and mouse selection.
///
/// Returns `Some(command_id)` on the frame a command is executed, or `None` otherwise.
/// Performs zero heap allocations during filtering and rendering.
pub fn draw_command_palette(ctx: &mut Context, state: &mut CommandPaletteState) -> Option<u32> {
    // Global toggle shortcut: Ctrl+P or Ctrl+Shift+P.
    let mut opened_this_frame = false;
    if ctx.io.key_ctrl && !ctx.io.key_alt && ctx.io.is_key_pressed(Key::P, false) {
        if state.open {
            state.close();
            if ctx.is_popup_open(PALETTE_POPUP_NAME) {
                ctx.close_current_popup();
            }
            ctx.clear_active_id();
            ctx.input_text_id = Id::INVALID;
            return None;
        }
        state.open();
        opened_this_frame = true;
    }

    if !state.open {
        if ctx.is_popup_open(PALETTE_POPUP_NAME) {
            ctx.close_current_popup();
        }
        return None;
    }

    if !ctx.is_popup_open(PALETTE_POPUP_NAME) {
        ctx.open_popup(PALETTE_POPUP_NAME);
    }

    let disp = ctx.io.display_size;
    let palette_w = (disp.x * 0.52).clamp(360.0, 620.0);
    let pad_x = 12.0;
    let pad_y = 10.0;
    let content_w = (palette_w - pad_x * 2.0).max(200.0);
    let center_pos = Vec2::new(disp.x * 0.5, disp.y * 0.38);

    ctx.set_next_window_pos_ex(center_pos, Cond::ALWAYS, Vec2::new(0.5, 0.5));
    ctx.set_next_window_size(Vec2::new(palette_w, 0.0), Cond::ALWAYS);
    ctx.push_style_var_vec2(StyleVar::WindowPadding, Vec2::new(pad_x, pad_y));
    ctx.push_style_var_float(StyleVar::WindowRounding, 8.0);
    ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(6.0, 6.0));
    ctx.push_style_var_vec2(StyleVar::FramePadding, Vec2::new(8.0, 6.0));
    ctx.push_style_var_float(StyleVar::FrameRounding, 5.0);

    let modal_flags = WindowFlags::NO_TITLE_BAR
        | WindowFlags::NO_RESIZE
        | WindowFlags::NO_MOVE
        | WindowFlags::NO_SCROLLBAR
        | WindowFlags::NO_COLLAPSE
        | WindowFlags::NO_SAVED_SETTINGS;

    let mut executed_id: Option<u32> = None;
    let mut should_close = false;

    if ctx.begin_popup_modal(PALETTE_POPUP_NAME, None, modal_flags) {
        let popup_win_idx = ctx.current_window_idx;
        let appearing = ctx.current_window().appearing || opened_this_frame;
        let font_h = ctx.fonts.font_size;

        // Enforce fixed modal width even though begin_popup_modal enables ALWAYS_AUTO_RESIZE.
        ctx.dummy(Vec2::new(content_w, 0.0));

        // 1. Header bar ("Command Palette" + subtle shortcut hint).
        {
            let pos = ctx.get_cursor_screen_pos();
            let dl_idx = ctx.current_window().draw_list_idx;
            let text_col = ctx.get_color_u32(Col::Text);
            let muted_col = ctx.get_color_u32(Col::TextDisabled);
            let title = "Command Palette";
            let hint = "Ctrl+Shift+P";
            let hint_w = ctx.fonts.calc_text_size(hint).x;
            ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, pos, text_col, title);
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(pos.x + content_w - hint_w, pos.y),
                muted_col,
                hint,
            );
            ctx.set_cursor_screen_pos(Vec2::new(pos.x, pos.y + font_h + 2.0));
            ctx.dummy(Vec2::new(content_w, 0.0));
        }

        // 2. Search input (auto-focused when appearing).
        let input_id = ctx.current_window().get_id_str(QUERY_INPUT_ID);
        if appearing {
            ctx.set_active_id(input_id, popup_win_idx);
            ctx.active_id_source = ActiveIdSource::Keyboard;
            ctx.input_text_id = input_id;
            ctx.input_text_cursor = state.query.len();
            ctx.input_text_select_start = 0;
        }

        let prev_query_hash = hash_str(state.query.as_bytes(), 0);
        ctx.set_next_item_width(content_w);
        let enter_from_input = input_text_hint_ex(
            ctx,
            QUERY_INPUT_ID,
            "Type a command...",
            &mut state.query,
            MAX_QUERY_LEN,
            InputTextFlags::ENTER_RETURNS_TRUE | InputTextFlags::AUTO_SELECT_ALL,
        );
        let query_changed = hash_str(state.query.as_bytes(), 0) != prev_query_hash;
        if query_changed {
            state.selected_idx = 0;
        }

        // 3. Zero-alloc fuzzy filter & rank into a fixed stack buffer.
        let mut matches = [ScoredMatch::default(); MAX_VISIBLE_MATCHES];
        let (shown_count, total_matches) = state.collect_top_matches(&mut matches);

        if shown_count == 0 {
            state.selected_idx = 0;
        } else if state.selected_idx >= shown_count {
            state.selected_idx = shown_count - 1;
        }

        // 4. Keyboard navigation & confirmation.
        if ctx.io.is_key_pressed(Key::Escape, false) {
            should_close = true;
        } else {
            if ctx.io.is_key_pressed(Key::UpArrow, true) {
                state.move_selection(-1, shown_count);
            }
            if ctx.io.is_key_pressed(Key::DownArrow, true) {
                state.move_selection(1, shown_count);
            }
            if ctx.io.is_key_pressed(Key::PageUp, true) {
                state.move_selection(-(MAX_VISIBLE_ROWS as isize), shown_count);
            }
            if ctx.io.is_key_pressed(Key::PageDown, true) {
                state.move_selection(MAX_VISIBLE_ROWS as isize, shown_count);
            }

            let enter_pressed = !opened_this_frame
                && (enter_from_input
                    || ctx.io.is_key_pressed(Key::Enter, false)
                    || ctx.io.is_key_pressed(Key::KeyPadEnter, false));
            if enter_pressed && shown_count > 0 {
                let chosen = matches[state.selected_idx];
                executed_id = Some(state.entries[chosen.entry_idx].id);
                should_close = true;
            }
        }

        separator(ctx);

        // 5. Command result list (windowed around selected_idx, zero allocations).
        let row_h = (font_h + 12.0).max(26.0);
        let query_empty = state.query.trim().is_empty();
        let mouse_moved = ctx.io.mouse_delta.x != 0.0 || ctx.io.mouse_delta.y != 0.0;

        let text_col = ctx.get_color_u32(Col::Text);
        let muted_col = ctx.get_color_u32(Col::TextDisabled);
        let sel_bg = col_with_alpha(ctx, Col::HeaderActive, 0.90);
        let hov_bg = col_with_alpha(ctx, Col::HeaderHovered, 0.55);
        let accent_col = ctx.get_color_u32(Col::CheckMark);
        let badge_bg = col_with_alpha(ctx, Col::FrameBg, 0.95);
        let badge_border = col_with_alpha(ctx, Col::Border, 0.70);

        if shown_count == 0 {
            let pos = ctx.get_cursor_screen_pos();
            let dl_idx = ctx.current_window().draw_list_idx;
            let empty_msg = "No matching commands";
            let msg_w = ctx.fonts.calc_text_size(empty_msg).x;
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(pos.x + (content_w - msg_w) * 0.5, pos.y + (row_h - font_h) * 0.5),
                muted_col,
                empty_msg,
            );
            ctx.dummy(Vec2::new(content_w, row_h));
        } else {
            let window_start = if state.selected_idx >= MAX_VISIBLE_ROWS {
                state.selected_idx - MAX_VISIBLE_ROWS + 1
            } else {
                0
            };
            let window_end = (window_start + MAX_VISIBLE_ROWS).min(shown_count);

            for (row_idx, item) in matches
                .iter()
                .enumerate()
                .take(window_end)
                .skip(window_start)
            {
                let entry = state.entries[item.entry_idx];
                let row_pos = ctx.get_cursor_screen_pos();
                let row_bb = Rect::from_pos_size(row_pos, Vec2::new(content_w, row_h));
                let row_id = ctx.current_window().get_id_int(item.entry_idx as i32);

                ctx.item_size(Vec2::new(content_w, row_h), 0.0);
                if !ctx.item_add(row_bb, row_id) {
                    continue;
                }

                let (pressed, hovered, _held) =
                    button_behavior(ctx, row_bb, row_id, ButtonFlags::NONE);
                if hovered && mouse_moved {
                    state.selected_idx = row_idx;
                }
                if pressed {
                    executed_id = Some(entry.id);
                    should_close = true;
                }

                let is_selected = row_idx == state.selected_idx;
                let dl_idx = ctx.current_window().draw_list_idx;

                if is_selected {
                    ctx.draw_lists[dl_idx].add_rect_filled_ex(
                        row_bb.min,
                        row_bb.max,
                        sel_bg,
                        4.0,
                        DrawFlags::ROUND_CORNERS_ALL,
                    );
                    // Crisp left selection indicator bar.
                    ctx.draw_lists[dl_idx].add_rect_filled(
                        Vec2::new(row_bb.min.x, row_bb.min.y + 4.0),
                        Vec2::new(row_bb.min.x + 3.0, row_bb.max.y - 4.0),
                        accent_col,
                    );
                } else if hovered {
                    ctx.draw_lists[dl_idx].add_rect_filled_ex(
                        row_bb.min,
                        row_bb.max,
                        hov_bg,
                        4.0,
                        DrawFlags::ROUND_CORNERS_ALL,
                    );
                }

                // Text baseline vertically centered inside the row.
                let text_y = row_bb.min.y + (row_h - font_h) * 0.5;
                let mut cur_x = row_bb.min.x + 10.0;

                // Category prefix in muted text.
                if !entry.category.is_empty() {
                    let cat_w = ctx.fonts.calc_text_size(entry.category).x;
                    ctx.draw_lists[dl_idx].add_text_with_atlas(
                        &ctx.fonts,
                        Vec2::new(cur_x, text_y),
                        muted_col,
                        entry.category,
                    );
                    cur_x += cat_w;
                    let sep_w = ctx.fonts.calc_text_size(": ").x;
                    ctx.draw_lists[dl_idx].add_text_with_atlas(
                        &ctx.fonts,
                        Vec2::new(cur_x, text_y),
                        muted_col,
                        ": ",
                    );
                    cur_x += sep_w;
                }

                // Command title.
                ctx.draw_lists[dl_idx].add_text_with_atlas(
                    &ctx.fonts,
                    Vec2::new(cur_x, text_y),
                    text_col,
                    entry.title,
                );

                // Right-aligned keycap shortcut badge + optional "recent" tag.
                let mut right_x = row_bb.max.x - 8.0;
                if !entry.shortcut.is_empty() {
                    let sc_w = ctx.fonts.calc_text_size(entry.shortcut).x;
                    let cap_pad_x = 6.0;
                    let cap_pad_y = 2.0;
                    let cap_min = Vec2::new(
                        right_x - sc_w - cap_pad_x * 2.0,
                        text_y - cap_pad_y,
                    );
                    let cap_max = Vec2::new(right_x, text_y + font_h + cap_pad_y);
                    ctx.draw_lists[dl_idx].add_rect_filled_ex(
                        cap_min,
                        cap_max,
                        badge_bg,
                        3.0,
                        DrawFlags::ROUND_CORNERS_ALL,
                    );
                    ctx.draw_lists[dl_idx].add_rect_ex(
                        cap_min,
                        cap_max,
                        badge_border,
                        3.0,
                        DrawFlags::ROUND_CORNERS_ALL,
                        1.0,
                    );
                    ctx.draw_lists[dl_idx].add_text_with_atlas(
                        &ctx.fonts,
                        Vec2::new(cap_min.x + cap_pad_x, text_y),
                        muted_col,
                        entry.shortcut,
                    );
                    right_x = cap_min.x - 8.0;
                }

                if query_empty && item.recent_rank != usize::MAX {
                    let tag = "recent";
                    let tag_w = ctx.fonts.calc_text_size(tag).x;
                    ctx.draw_lists[dl_idx].add_text_with_atlas(
                        &ctx.fonts,
                        Vec2::new(right_x - tag_w, text_y),
                        muted_col,
                        tag,
                    );
                }
            }
        }

        // 6. Zero-alloc footer with key hints and match counter.
        separator(ctx);
        {
            let pos = ctx.get_cursor_screen_pos();
            let dl_idx = ctx.current_window().draw_list_idx;
            let footer_hint = "Up/Down Select  |  Enter Run  |  Esc Close";
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                pos,
                muted_col,
                footer_hint,
            );

            let mut count_fmt = StackFmt::<32>::new();
            if total_matches > shown_count {
                let _ = write!(count_fmt, "{shown_count}/{total_matches}");
            } else {
                let _ = write!(count_fmt, "{total_matches}");
            }
            let count_str = count_fmt.as_str();
            let count_w = ctx.fonts.calc_text_size(count_str).x;
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(pos.x + content_w - count_w, pos.y),
                muted_col,
                count_str,
            );
            ctx.dummy(Vec2::new(content_w, font_h));
        }

        // Clicking outside the modal backdrop closes the palette.
        let popup_rect = ctx.current_window().rect();
        if !appearing
            && ctx.io.mouse_clicked[MouseButton::Left.index()]
            && !popup_rect.contains(ctx.io.mouse_pos)
        {
            should_close = true;
        }

        if should_close {
            if let Some(id) = executed_id {
                state.record_recent(id);
            }
            state.close();
            ctx.close_current_popup();
            ctx.clear_active_id();
            ctx.input_text_id = Id::INVALID;
        }

        ctx.end_popup();
    }

    ctx.pop_style_var(5);
    executed_id
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entries() -> Vec<CommandEntry> {
        vec![
            CommandEntry {
                id: 1,
                title: "Save Scene",
                shortcut: "Ctrl+S",
                category: "File",
            },
            CommandEntry {
                id: 2,
                title: "Save All",
                shortcut: "Ctrl+Shift+S",
                category: "File",
            },
            CommandEntry {
                id: 3,
                title: "Build Project",
                shortcut: "Ctrl+B",
                category: "Build",
            },
            CommandEntry {
                id: 4,
                title: "Toggle Wireframe",
                shortcut: "F3",
                category: "View",
            },
            CommandEntry {
                id: 5,
                title: "Open Inspector",
                shortcut: "Alt+I",
                category: "View",
            },
            CommandEntry {
                id: 6,
                title: "Bouncing Light",
                shortcut: "",
                category: "Scene",
            },
        ]
    }

    #[test]
    fn fuzzy_score_empty_and_non_matching() {
        assert_eq!(fuzzy_score("", "Save Scene"), Some(0));
        assert_eq!(fuzzy_score("   ", "Save Scene"), Some(0));
        assert_eq!(fuzzy_score("xyz", "Save Scene"), None);
        assert_eq!(fuzzy_score("ab", ""), None);
        assert_eq!(fuzzy_score("es", "Save"), None);
    }

    #[test]
    fn fuzzy_score_ranks_exact_prefix_boundary_and_case() {
        let exact = fuzzy_score("save", "Save").unwrap();
        let prefix = fuzzy_score("save", "Save All").unwrap();
        let mid = fuzzy_score("save", "Auto Save").unwrap();
        let scattered = fuzzy_score("save", "Subtle Archive View End").unwrap();
        assert!(exact > prefix, "exact={exact} should beat prefix={prefix}");
        assert!(prefix > mid, "prefix={prefix} should beat mid={mid}");
        assert!(mid > scattered, "mid={mid} should beat scattered={scattered}");

        let acronym = fuzzy_score("bp", "Build Project").unwrap();
        let non_boundary = fuzzy_score("bp", "Subspace").unwrap();
        assert!(
            acronym > non_boundary,
            "acronym={acronym} should beat non_boundary={non_boundary}"
        );

        let camel = fuzzy_score("rg", "RenderGraph").unwrap();
        assert!(camel > 0);
    }

    #[test]
    fn fuzzy_score_handles_unicode_case_folding() {
        assert!(fuzzy_score("za", "Zażółć").is_some());
        assert!(fuzzy_score("żół", "Zażółć").is_some());
    }

    #[test]
    fn state_selection_wraps_and_clamps() {
        let mut state = CommandPaletteState::new(sample_entries());

        // Empty list stays at 0.
        state.move_selection(1, 0);
        assert_eq!(state.selected_idx, 0);
        state.move_selection(-1, 0);
        assert_eq!(state.selected_idx, 0);

        // Wrap upward from 0 -> count - 1.
        state.move_selection(-1, 4);
        assert_eq!(state.selected_idx, 3);

        // Wrap downward from count - 1 -> 0.
        state.move_selection(1, 4);
        assert_eq!(state.selected_idx, 0);

        // Page jump clamps cleanly.
        state.move_selection(10, 4);
        assert_eq!(state.selected_idx, 3);
        state.move_selection(-10, 4);
        assert_eq!(state.selected_idx, 0);
    }

    #[test]
    fn state_recent_ids_mru_dedupe_and_cap() {
        let mut state = CommandPaletteState::new(sample_entries());
        state.record_recent(2);
        state.record_recent(5);
        state.record_recent(2);
        assert_eq!(state.recent_ids, vec![2, 5]);

        for id in 100..(100 + MAX_RECENT_IDS as u32 + 5) {
            state.record_recent(id);
        }
        assert_eq!(state.recent_ids.len(), MAX_RECENT_IDS);
        assert_eq!(state.recent_ids[0], 100 + MAX_RECENT_IDS as u32 + 4);
    }

    #[test]
    fn collect_top_matches_orders_recent_and_filters_by_category() {
        let mut state = CommandPaletteState::new(sample_entries());
        state.record_recent(4);
        state.record_recent(2);

        let mut buf = [ScoredMatch::default(); MAX_VISIBLE_MATCHES];
        let (shown, total) = state.collect_top_matches(&mut buf);
        assert_eq!(shown, 6);
        assert_eq!(total, 6);
        // Empty query puts MRU first: id 2 ("Save All"), then id 4 ("Toggle Wireframe").
        assert_eq!(state.entries[buf[0].entry_idx].id, 2);
        assert_eq!(state.entries[buf[1].entry_idx].id, 4);

        // Category + title pair matching.
        state.query = String::from("view wire");
        let (shown, total) = state.collect_top_matches(&mut buf);
        assert_eq!(total, 1);
        assert_eq!(shown, 1);
        assert_eq!(state.entries[buf[0].entry_idx].id, 4);
    }

    #[test]
    fn draw_palette_keyboard_navigation_enter_and_escape() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        let mut state = CommandPaletteState::new(sample_entries());

        // Closed palette returns None immediately.
        ctx.new_frame();
        assert_eq!(draw_command_palette(&mut ctx, &mut state), None);
        ctx.end_frame();
        assert!(!state.open);

        // Ctrl+P opens palette.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::P, true);
        ctx.new_frame();
        assert_eq!(draw_command_palette(&mut ctx, &mut state), None);
        ctx.end_frame();
        assert!(state.open);
        assert_eq!(state.selected_idx, 0);

        // Release Ctrl+P.
        ctx.add_key_event(Key::P, false);
        ctx.add_key_event(Key::LeftCtrl, false);
        ctx.new_frame();
        assert_eq!(draw_command_palette(&mut ctx, &mut state), None);
        ctx.end_frame();

        // DownArrow advances selection 0 -> 1 -> 2.
        ctx.add_key_event(Key::DownArrow, true);
        ctx.new_frame();
        assert_eq!(draw_command_palette(&mut ctx, &mut state), None);
        ctx.end_frame();
        assert_eq!(state.selected_idx, 1);

        ctx.add_key_event(Key::DownArrow, false);
        ctx.new_frame();
        draw_command_palette(&mut ctx, &mut state);
        ctx.end_frame();

        ctx.add_key_event(Key::DownArrow, true);
        ctx.new_frame();
        draw_command_palette(&mut ctx, &mut state);
        ctx.end_frame();
        assert_eq!(state.selected_idx, 2);

        // UpArrow moves selection 2 -> 1.
        ctx.add_key_event(Key::DownArrow, false);
        ctx.add_key_event(Key::UpArrow, true);
        ctx.new_frame();
        draw_command_palette(&mut ctx, &mut state);
        ctx.end_frame();
        assert_eq!(state.selected_idx, 1);

        // Enter executes entry #1 (id = 2, "Save All"), closes palette, records MRU.
        ctx.add_key_event(Key::UpArrow, false);
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        let fired = draw_command_palette(&mut ctx, &mut state);
        ctx.end_frame();
        assert_eq!(fired, Some(2));
        assert!(!state.open);
        assert_eq!(state.recent_ids.first().copied(), Some(2));
        assert!(state.query.is_empty());

        // Re-open with Ctrl+Shift+P, then close with Escape.
        ctx.add_key_event(Key::Enter, false);
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::LeftShift, true);
        ctx.add_key_event(Key::P, true);
        ctx.new_frame();
        assert_eq!(draw_command_palette(&mut ctx, &mut state), None);
        ctx.end_frame();
        assert!(state.open);

        ctx.add_key_event(Key::P, false);
        ctx.add_key_event(Key::LeftShift, false);
        ctx.add_key_event(Key::LeftCtrl, false);
        ctx.add_key_event(Key::Escape, true);
        ctx.new_frame();
        assert_eq!(draw_command_palette(&mut ctx, &mut state), None);
        ctx.end_frame();
        assert!(!state.open);
    }
}
