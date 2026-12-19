// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Faithful 1:1 Rust port of Dear ImGui's Demo Window helper models and renderers:
//! - [`DemoTextFilter`] (`ImGuiTextFilter`): comma-separated include/exclude filter
//! - [`ExampleAppConsole`] (`ExampleAppConsole`): simple console with command history & Tab completion
//! - [`ExampleAppLog`] (`ExampleAppLog`): flat-buffer log viewer with clipping & filtering
//! - [`PropertyEditorState`] / [`show_property_editor`] (`ShowExampleAppPropertyEditor`):
//!   two-column tree property editor rows with typed inline editors
//!
//! All state is explicitly owned by caller-supplied structs (no globals, no `Rc<RefCell<_>>`,
//! no raw pointers). Render hot loops reuse stack buffers (`StackFmt`) and index slices for zero
//! per-frame heap allocations after warmup.

use core::fmt::{self, Write as _};

use crate::context::Context;
use crate::tables::{
    TableColumnFlags, TableFlags, begin_table_ex, end_table, table_headers_row, table_next_column,
    table_next_row, table_setup_column_ex,
};
use crate::tabs_menus::menu_item;
use crate::types::{
    Col, Cond, Id, InputTextFlags, Key, StackFmt, StyleVar, Vec2, Vec4, WindowFlags,
};
use crate::widgets::{
    align_text_to_frame_padding, begin_combo, button, checkbox, color_edit3, color_edit4,
    drag_float, drag_float2, drag_float3, drag_int, end_combo, input_text, input_text_ex,
    selectable, separator, slider_float, small_button, text, text_disabled, text_unformatted,
    tree_node_ex, tree_pop,
};

// ---------------------------------------------------------------------------
// Internal zero-alloc string helpers
// ---------------------------------------------------------------------------

/// ASCII case-insensitive substring check matching Dear ImGui's `ImStristr`.
#[inline]
fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

/// ASCII case-insensitive prefix comparison matching Dear ImGui's `Strnicmp`.
#[inline]
fn starts_with_ascii_case_insensitive(haystack: &str, prefix: &str) -> bool {
    let h = haystack.as_bytes();
    let p = prefix.as_bytes();
    h.len() >= p.len() && h[..p.len()].eq_ignore_ascii_case(p)
}

#[inline]
fn clamp_char_boundary_down(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[inline]
fn clamp_char_boundary_up(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

// ---------------------------------------------------------------------------
// DemoTextFilter (1:1 ImGuiTextFilter)
// ---------------------------------------------------------------------------

/// Byte span into [`DemoTextFilter::input_buf`] representing a single comma-delimited token
/// (mirrors `ImGuiTextFilter::ImGuiTextRange` without raw pointers or per-token allocations).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TextRange {
    pub start: usize,
    pub end: usize,
}

impl TextRange {
    #[inline]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

/// Helper to parse and apply text filters (`ImGuiTextFilter`).
///
/// Syntax: comma-separated terms where a leading `'-'` excludes matching lines:
/// - `""` matches everything
/// - `"foo"` matches lines containing `foo` (ASCII case-insensitive)
/// - `"foo,-bar"` matches lines containing `foo` and NOT containing `bar`
/// - `"-debug"` matches lines NOT containing `debug`
#[derive(Clone, Debug, Default)]
pub struct DemoTextFilter {
    pub input_buf: String,
    pub filters: Vec<TextRange>,
    pub count_grep: usize,
}

impl DemoTextFilter {
    /// Creates an empty text filter.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a text filter initialized with `default_filter` and immediately parses it.
    pub fn with_filter(default_filter: &str) -> Self {
        let mut f = Self {
            input_buf: String::from(default_filter),
            filters: Vec::new(),
            count_grep: 0,
        };
        f.build();
        f
    }

    /// Replaces the filter expression and rebuilds parsed token ranges.
    pub fn set_filter(&mut self, filter: &str) {
        self.input_buf.clear();
        self.input_buf.push_str(filter);
        self.build();
    }

    /// Clears the filter string and all parsed token ranges.
    pub fn clear(&mut self) {
        self.input_buf.clear();
        self.filters.clear();
        self.count_grep = 0;
    }

    /// Returns `true` when at least one non-empty token is active.
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.filters.is_empty()
    }

    /// Re-parses `self.input_buf` into comma-separated trimmed byte ranges, reusing capacity.
    ///
    /// Matches `ImGuiTextFilter::Build`.
    pub fn build(&mut self) {
        self.filters.clear();
        self.count_grep = 0;

        let bytes = self.input_buf.as_bytes();
        let mut start = 0usize;
        while start <= bytes.len() {
            let mut end = start;
            while end < bytes.len() && bytes[end] != b',' {
                end += 1;
            }
            let mut tok_start = start;
            let mut tok_end = end;
            while tok_start < tok_end && bytes[tok_start].is_ascii_whitespace() {
                tok_start += 1;
            }
            while tok_end > tok_start && bytes[tok_end - 1].is_ascii_whitespace() {
                tok_end -= 1;
            }
            if tok_start < tok_end {
                self.filters.push(TextRange::new(tok_start, tok_end));
                if bytes[tok_start] != b'-' {
                    self.count_grep += 1;
                }
            }
            if end == bytes.len() {
                break;
            }
            start = end + 1;
        }
    }

    /// Returns `true` if `candidate` passes the current filter expression.
    ///
    /// Matches `ImGuiTextFilter::PassFilter` semantics with zero heap allocation,
    /// evaluating exclusion (`-term`) filters before inclusion filters so token
    /// order never allows an excluded substring to slip through.
    pub fn pass_filter(&self, candidate: &str) -> bool {
        if self.filters.is_empty() {
            return true;
        }
        let buf = &self.input_buf;

        // First pass: any matching exclusion term rejects the line.
        for range in &self.filters {
            if range.is_empty() || range.end > buf.len() {
                continue;
            }
            let s = clamp_char_boundary_up(buf, range.start);
            let e = clamp_char_boundary_down(buf, range.end);
            if s >= e {
                continue;
            }
            let term = &buf[s..e];
            if let Some(excluded) = term.strip_prefix('-')
                && !excluded.is_empty()
                && contains_ascii_case_insensitive(candidate, excluded)
            {
                return false;
            }
        }

        // Second pass: if no positive filters exist (CountGrep == 0), pass implicitly.
        if self.count_grep == 0 {
            return true;
        }
        for range in &self.filters {
            if range.is_empty() || range.end > buf.len() {
                continue;
            }
            let s = clamp_char_boundary_up(buf, range.start);
            let e = clamp_char_boundary_down(buf, range.end);
            if s >= e {
                continue;
            }
            let term = &buf[s..e];
            if !term.starts_with('-') && contains_ascii_case_insensitive(candidate, term) {
                return true;
            }
        }
        false
    }

    /// Renders the filter input widget with default label `"Filter (inc,-exc)"`.
    #[inline]
    pub fn draw(&mut self, ctx: &mut Context, label: &str) -> bool {
        self.draw_ex(ctx, label, 0.0)
    }

    /// Renders the filter input widget (`ImGuiTextFilter::Draw`).
    ///
    /// When `width != 0.0`, applies `set_next_item_width(width)` before the input field.
    pub fn draw_ex(&mut self, ctx: &mut Context, label: &str, width: f32) -> bool {
        if width != 0.0 {
            ctx.set_next_item_width(width);
        }
        let changed = input_text_ex(ctx, label, &mut self.input_buf, 256, InputTextFlags::NONE);
        if changed {
            self.build();
        }
        changed
    }
}

// ---------------------------------------------------------------------------
// ExampleAppConsole (1:1 Dear ImGui Simple Console with command history)
// ---------------------------------------------------------------------------

/// Result of pressing Tab completion on [`ExampleAppConsole`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CompletionOutcome {
    /// No registered command matched the current word prefix.
    NoMatch,
    /// Exactly one command matched and was inserted with a trailing space.
    UniqueMatch,
    /// Multiple commands matched; input extended to common prefix and candidates were logged.
    MultipleMatches(usize),
}

/// Persistent state and renderer for Dear ImGui's `ExampleAppConsole`.
///
/// Features:
/// - Scrollable, filterable, colorized output log (`[error]` in red, `# ` echoes in amber)
/// - Command history navigation (`UpArrow` / `DownArrow`) with deduplication
/// - Case-insensitive prefix Tab completion across `commands`
/// - Context menu (`Clear`), Options popup (`Auto-scroll`), and reusable footer input
#[derive(Clone, Debug)]
pub struct ExampleAppConsole {
    pub input_buf: String,
    pub items: Vec<String>,
    pub commands: Vec<&'static str>,
    pub history: Vec<String>,
    /// `None` means editing a fresh line (`-1` in C++ `ExampleAppConsole`);
    /// `Some(i)` indexes into `history`.
    pub history_pos: Option<usize>,
    pub filter: DemoTextFilter,
    pub auto_scroll: bool,
    pub scroll_to_bottom: bool,
    pub max_input_len: usize,
    /// Reusable candidate index buffer for Tab completion (zero alloc after warmup).
    match_indices: Vec<usize>,
}

impl Default for ExampleAppConsole {
    fn default() -> Self {
        Self::new()
    }
}

impl ExampleAppConsole {
    /// Maximum number of history entries displayed by the built-in `HISTORY` command.
    pub const HISTORY_DISPLAY_LIMIT: usize = 10;

    /// Constructs a new console pre-populated with Dear ImGui's default commands and greeting.
    pub fn new() -> Self {
        let mut console = Self {
            input_buf: String::new(),
            items: Vec::new(),
            commands: vec!["HELP", "HISTORY", "CLEAR", "CLASSIFY"],
            history: Vec::new(),
            history_pos: None,
            filter: DemoTextFilter::new(),
            auto_scroll: true,
            scroll_to_bottom: false,
            max_input_len: 256,
            match_indices: Vec::new(),
        };
        console.add_log("Welcome to RimGui!");
        console
    }

    /// Removes all output lines from the console log.
    pub fn clear_log(&mut self) {
        self.items.clear();
    }

    /// Appends a single line to the console output buffer.
    pub fn add_log(&mut self, line: &str) {
        self.items.push(String::from(line));
    }

    /// Appends a formatted line to the console output buffer.
    pub fn add_log_fmt(&mut self, args: fmt::Arguments<'_>) {
        let mut s = String::new();
        let _ = fmt::write(&mut s, args);
        self.items.push(s);
    }

    /// Executes a console command line, updating history and output (`ExecCommand`).
    pub fn exec_command(&mut self, command_line: &str) {
        let cmd = command_line.trim();
        let mut echo = String::with_capacity(cmd.len() + 2);
        echo.push_str("# ");
        echo.push_str(cmd);
        self.items.push(echo);

        // Insert into history, deduplicating case-insensitively (1:1 Dear ImGui).
        self.history_pos = None;
        if let Some(pos) = self
            .history
            .iter()
            .position(|entry| entry.eq_ignore_ascii_case(cmd))
        {
            self.history.remove(pos);
        }
        if !cmd.is_empty() {
            self.history.push(String::from(cmd));
        }

        // Dispatch built-in commands.
        if cmd.eq_ignore_ascii_case("CLEAR") {
            self.clear_log();
        } else if cmd.eq_ignore_ascii_case("HELP") {
            self.add_log("Commands:");
            let cmd_count = self.commands.len();
            for i in 0..cmd_count {
                let name = self.commands[i];
                let mut line = String::with_capacity(name.len() + 2);
                line.push_str("- ");
                line.push_str(name);
                self.items.push(line);
            }
        } else if cmd.eq_ignore_ascii_case("HISTORY") {
            let start = self.history.len().saturating_sub(Self::HISTORY_DISPLAY_LIMIT);
            for i in start..self.history.len() {
                let mut line = String::with_capacity(self.history[i].len() + 8);
                let _ = write!(&mut line, "{i:3}: {}", self.history[i]);
                self.items.push(line);
            }
        } else {
            self.add_log_fmt(format_args!("Unknown command: '{cmd}'"));
        }

        // Scroll to bottom on command execution (matches Dear ImGui behavior).
        self.scroll_to_bottom = true;
    }

    /// Steps backward in command history (`UpArrow` in `CallbackHistory`).
    pub fn history_prev(&mut self) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let prev = self.history_pos;
        let next = match prev {
            None => Some(self.history.len() - 1),
            Some(pos) if pos > 0 => Some(pos - 1),
            Some(pos) => Some(pos),
        };
        if prev != next {
            self.history_pos = next;
            self.apply_history_to_input();
            true
        } else {
            false
        }
    }

    /// Steps forward in command history (`DownArrow` in `CallbackHistory`).
    pub fn history_next(&mut self) -> bool {
        let Some(pos) = self.history_pos else {
            return false;
        };
        let next = if pos + 1 < self.history.len() {
            Some(pos + 1)
        } else {
            None
        };
        self.history_pos = next;
        self.apply_history_to_input();
        true
    }

    fn apply_history_to_input(&mut self) {
        self.input_buf.clear();
        if let Some(pos) = self.history_pos
            && let Some(entry) = self.history.get(pos)
        {
            self.input_buf.push_str(entry);
        }
    }

    /// Performs ASCII case-insensitive Tab completion on the trailing word in `input_buf`
    /// (`CallbackCompletion`).
    pub fn complete_command(&mut self) -> CompletionOutcome {
        let bytes = self.input_buf.as_bytes();
        let word_end = bytes.len();
        let mut word_start = word_end;
        while word_start > 0 {
            let b = bytes[word_start - 1];
            if b == b' ' || b == b'\t' || b == b',' || b == b';' {
                break;
            }
            word_start -= 1;
        }
        word_start = clamp_char_boundary_up(&self.input_buf, word_start);

        self.match_indices.clear();
        let word = &self.input_buf[word_start..word_end];
        for (idx, cmd) in self.commands.iter().enumerate() {
            if starts_with_ascii_case_insensitive(cmd, word) {
                self.match_indices.push(idx);
            }
        }

        match self.match_indices.len() {
            0 => {
                let mut msg = String::with_capacity(word.len() + 18);
                let _ = write!(&mut msg, "No match for \"{word}\"!");
                self.items.push(msg);
                self.scroll_to_bottom = true;
                CompletionOutcome::NoMatch
            }
            1 => {
                let matched = self.commands[self.match_indices[0]];
                self.input_buf.truncate(word_start);
                self.input_buf.push_str(matched);
                self.input_buf.push(' ');
                CompletionOutcome::UniqueMatch
            }
            count => {
                let first = self.commands[self.match_indices[0]].as_bytes();
                let mut match_len = word.len();
                'outer: while match_len < first.len() {
                    let c = first[match_len].to_ascii_uppercase();
                    for &mi in &self.match_indices[1..] {
                        let cand = self.commands[mi].as_bytes();
                        if match_len >= cand.len() || cand[match_len].to_ascii_uppercase() != c {
                            break 'outer;
                        }
                    }
                    match_len += 1;
                }
                if match_len > 0 && match_len <= first.len() {
                    let first_str = self.commands[self.match_indices[0]];
                    let safe_len = clamp_char_boundary_down(first_str, match_len);
                    self.input_buf.truncate(word_start);
                    self.input_buf.push_str(&first_str[..safe_len]);
                }

                self.add_log("Possible matches:");
                for i in 0..count {
                    let cmd = self.commands[self.match_indices[i]];
                    let mut line = String::with_capacity(cmd.len() + 2);
                    line.push_str("- ");
                    line.push_str(cmd);
                    self.items.push(line);
                }
                self.scroll_to_bottom = true;
                CompletionOutcome::MultipleMatches(count)
            }
        }
    }

    /// Renders the console inside its own top-level window (`ExampleAppConsole::Draw`).
    pub fn draw(&mut self, ctx: &mut Context, title: &str, open: &mut bool) {
        if !*open {
            return;
        }
        ctx.set_next_window_size(Vec2::new(520.0, 600.0), Cond::FIRST_USE_EVER);
        if !ctx.begin_ex(title, Some(open), WindowFlags::NONE) {
            ctx.end();
            return;
        }
        self.draw_contents(ctx);
        ctx.end();
    }

    /// Renders the console contents inside the currently active window or child region.
    pub fn draw_contents(&mut self, ctx: &mut Context) {
        // Right-click popup on title/header area to close or clear.
        if ctx.begin_popup_context_window(None) {
            if menu_item(ctx, "Clear", false) {
                self.clear_log();
            }
            ctx.end_popup();
        }

        text_disabled(
            ctx,
            "Enter 'HELP' for help. Up/Down for history, Tab for completion.",
        );

        if small_button(ctx, "Add Debug Text") {
            let n = self.items.len();
            self.add_log_fmt(format_args!("{n} some text"));
            self.add_log("some more text");
            self.add_log("display very important message here!");
        }
        ctx.same_line();
        if small_button(ctx, "Add Debug Error") {
            self.add_log("[error] something went wrong");
        }
        ctx.same_line();
        if small_button(ctx, "Clear") {
            self.clear_log();
        }
        ctx.same_line();
        if small_button(ctx, "Scroll to bottom") {
            self.scroll_to_bottom = true;
        }
        separator(ctx);

        // Options menu popup
        if ctx.begin_popup("Options") {
            checkbox(ctx, "Auto-scroll", &mut self.auto_scroll);
            ctx.end_popup();
        }

        // Options button + Filter input
        if button(ctx, "Options") {
            ctx.open_popup("Options");
        }
        ctx.same_line();
        self.filter
            .draw_ex(ctx, "Filter (\"incl,-excl\") (\"error\")", 180.0);
        separator(ctx);

        // Scrolling log region reserving space for footer separator + input line
        let footer_height = ctx.style.item_spacing.y + ctx.get_frame_height_with_spacing();
        if ctx.begin_child_ex(
            "ScrollingRegion",
            Vec2::new(0.0, -footer_height),
            false,
            WindowFlags::HORIZONTAL_SCROLLBAR,
        ) {
            if ctx.begin_popup_context_window(None) {
                if selectable(ctx, "Clear", false) {
                    self.clear_log();
                }
                ctx.end_popup();
            }

            // Tighten vertical spacing between log lines (1:1 Dear ImGui).
            let spacing_x = ctx.style.item_spacing.x;
            ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(spacing_x, 1.0));

            for item in &self.items {
                if !self.filter.pass_filter(item) {
                    continue;
                }
                let color = if item.contains("[error]") {
                    Some(Vec4::new(1.0, 0.4, 0.4, 1.0))
                } else if item.starts_with("# ") {
                    Some(Vec4::new(1.0, 0.8, 0.6, 1.0))
                } else {
                    None
                };
                if let Some(c) = color {
                    ctx.push_style_color(Col::Text, c);
                }
                text_unformatted(ctx, item);
                if color.is_some() {
                    ctx.pop_style_color(1);
                }
            }

            // Keep scroll pinned to bottom when requested or already near bottom with auto-scroll.
            let should_scroll = {
                let win = ctx.current_window();
                self.scroll_to_bottom
                    || (self.auto_scroll && win.scroll.y >= win.scroll_max.y - 1.0)
            };
            if should_scroll {
                let win = ctx.current_window_mut();
                win.scroll.y = win.scroll_max.y.max(0.0);
            }
            self.scroll_to_bottom = false;

            ctx.pop_style_var(1);
        }
        ctx.end_child();
        separator(ctx);

        // Command-line input
        let mut reclaim_focus = false;
        let input_flags = InputTextFlags::ENTER_RETURNS_TRUE;
        let enter_pressed = input_text_ex(
            ctx,
            "Input",
            &mut self.input_buf,
            self.max_input_len,
            input_flags,
        );
        let input_id = ctx.last_item_data.id;
        let input_active = ctx.is_item_active();

        if enter_pressed {
            // Reuse input_buf's heap allocation instead of cloning.
            let cmd = core::mem::take(&mut self.input_buf);
            self.exec_command(&cmd);
            self.input_buf = cmd;
            self.input_buf.clear();
            reclaim_focus = true;
        } else if input_active {
            let mut modified = false;
            if ctx.io.is_key_pressed(Key::UpArrow, true) {
                modified = self.history_prev();
            } else if ctx.io.is_key_pressed(Key::DownArrow, true) {
                modified = self.history_next();
            } else if ctx.io.is_key_pressed(Key::Tab, false) {
                self.complete_command();
                modified = true;
            }
            if modified {
                let end = self.input_buf.len();
                ctx.input_text_cursor = end;
                ctx.input_text_select_start = end;
            }
        }

        if reclaim_focus && input_id.is_valid() {
            let win_idx = ctx.current_window_idx;
            ctx.set_active_id(input_id, win_idx);
            ctx.input_text_id = input_id;
            ctx.input_text_cursor = 0;
            ctx.input_text_select_start = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// ExampleAppLog (1:1 Dear ImGui Log viewer with flat buffer + clipper)
// ---------------------------------------------------------------------------

/// High-efficiency log viewer backed by a single flat `String` buffer and line offset index
/// (1:1 port of Dear ImGui's `ExampleAppLog`).
///
/// When no text filter is active, rendering clips lines vertically to the visible viewport
/// using `ctx.dummy(...)`, avoiding drawing off-screen lines even for huge logs.
#[derive(Clone, Debug)]
pub struct ExampleAppLog {
    pub buf: String,
    pub filter: DemoTextFilter,
    /// Byte offset of each line start inside `buf` (mirrors `ImVector<int> LineOffsets`).
    pub line_offsets: Vec<usize>,
    pub auto_scroll: bool,
}

impl Default for ExampleAppLog {
    fn default() -> Self {
        Self::new()
    }
}

impl ExampleAppLog {
    /// Creates an empty log viewer with auto-scroll enabled.
    pub fn new() -> Self {
        let mut log = Self {
            buf: String::new(),
            filter: DemoTextFilter::new(),
            line_offsets: Vec::with_capacity(64),
            auto_scroll: true,
        };
        log.clear();
        log
    }

    /// Clears all log contents while retaining allocated buffer capacity.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.line_offsets.clear();
        self.line_offsets.push(0);
    }

    /// Appends arbitrary text (single or multi-line) and indexes any newly added line breaks.
    pub fn add_log(&mut self, text_str: &str) {
        let old_size = self.buf.len();
        self.buf.push_str(text_str);
        self.index_newlines_from(old_size);
    }

    /// Appends formatted text directly into the flat log buffer without intermediate allocation.
    pub fn add_log_fmt(&mut self, args: fmt::Arguments<'_>) {
        let old_size = self.buf.len();
        let _ = fmt::write(&mut self.buf, args);
        self.index_newlines_from(old_size);
    }

    fn index_newlines_from(&mut self, old_size: usize) {
        let bytes = self.buf.as_bytes();
        for (rel, &b) in bytes[old_size..].iter().enumerate() {
            if b == b'\n' {
                self.line_offsets.push(old_size + rel + 1);
            }
        }
    }

    /// Returns the number of logical lines stored in the buffer.
    #[inline]
    pub fn line_count(&self) -> usize {
        if self.buf.is_empty() {
            return 0;
        }
        if self.buf.ends_with('\n') {
            self.line_offsets.len().saturating_sub(1)
        } else {
            self.line_offsets.len()
        }
    }

    /// Returns the slice for line `idx` without trailing `\n` or `\r`.
    pub fn line(&self, idx: usize) -> Option<&str> {
        if idx >= self.line_count() {
            return None;
        }
        let raw_start = self.line_offsets[idx];
        let raw_end = if idx + 1 < self.line_offsets.len() {
            self.line_offsets[idx + 1].saturating_sub(1)
        } else {
            self.buf.len()
        };
        let start = clamp_char_boundary_up(&self.buf, raw_start);
        let end = clamp_char_boundary_down(&self.buf, raw_end);
        if start > end {
            return Some("");
        }
        let mut s = &self.buf[start..end];
        if let Some(stripped) = s.strip_suffix('\r') {
            s = stripped;
        }
        Some(s)
    }

    /// Renders the log viewer inside its own top-level window (`ExampleAppLog::Draw`).
    pub fn draw(&mut self, ctx: &mut Context, title: &str, open: &mut bool) {
        if !*open {
            return;
        }
        ctx.set_next_window_size(Vec2::new(500.0, 400.0), Cond::FIRST_USE_EVER);
        if !ctx.begin_ex(title, Some(open), WindowFlags::NONE) {
            ctx.end();
            return;
        }
        self.draw_contents(ctx);
        ctx.end();
    }

    /// Renders the log viewer controls and scrollable line view inside the current window.
    pub fn draw_contents(&mut self, ctx: &mut Context) {
        // Options popup
        if ctx.begin_popup("Options") {
            checkbox(ctx, "Auto-scroll", &mut self.auto_scroll);
            ctx.end_popup();
        }

        // Main toolbar
        if button(ctx, "Options") {
            ctx.open_popup("Options");
        }
        ctx.same_line();
        if button(ctx, "Clear") {
            self.clear();
        }
        ctx.same_line();
        if button(ctx, "Copy") {
            ctx.set_clipboard_text(&self.buf);
        }
        ctx.same_line();
        self.filter.draw_ex(ctx, "Filter", -100.0);

        separator(ctx);

        if ctx.begin_child_ex(
            "scrolling",
            Vec2::ZERO,
            false,
            WindowFlags::HORIZONTAL_SCROLLBAR,
        ) {
            let spacing_x = ctx.style.item_spacing.x;
            ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(spacing_x, 0.0));

            let total_lines = self.line_count();
            if self.filter.is_active() {
                // Filtered mode iterates all lines (matching ExampleAppLog::Draw).
                for idx in 0..total_lines {
                    if let Some(line_str) = self.line(idx)
                        && self.filter.pass_filter(line_str)
                    {
                        text_unformatted(ctx, line_str);
                    }
                }
            } else if total_lines > 0 {
                // Unfiltered mode clips strictly to the visible viewport (ImGuiListClipper).
                let line_height = ctx.fonts.font_size.max(1.0);
                let (scroll_y, view_h) = {
                    let win = ctx.current_window();
                    (win.scroll.y.max(0.0), win.inner_rect.height().max(line_height))
                };
                let display_start = (scroll_y / line_height).floor() as usize;
                let visible_count = (view_h / line_height).ceil() as usize + 1;
                let start = display_start.min(total_lines);
                let end = (start + visible_count).min(total_lines);

                if start > 0 {
                    ctx.dummy(Vec2::new(0.0, start as f32 * line_height));
                }
                for idx in start..end {
                    if let Some(line_str) = self.line(idx) {
                        text_unformatted(ctx, line_str);
                    }
                }
                if end < total_lines {
                    ctx.dummy(Vec2::new(0.0, (total_lines - end) as f32 * line_height));
                }
            }

            ctx.pop_style_var(1);

            // Auto-scroll when pinned at the bottom.
            if self.auto_scroll {
                let win = ctx.current_window_mut();
                if win.scroll.y >= win.scroll_max.y - 1.0 {
                    win.scroll.y = win.scroll_max.y.max(0.0);
                }
            }
        }
        ctx.end_child();
    }
}

// ---------------------------------------------------------------------------
// Property Editor (1:1 Dear ImGui ShowExampleAppPropertyEditor)
// ---------------------------------------------------------------------------

/// Typed value displayed and edited in the right-hand column of a Property Editor row.
#[derive(Clone, Debug)]
pub enum PropertyValue {
    Bool(bool),
    Int {
        value: i32,
        speed: f32,
        min: i32,
        max: i32,
    },
    Float {
        value: f32,
        speed: f32,
        min: f32,
        max: f32,
    },
    FloatSlider {
        value: f32,
        min: f32,
        max: f32,
    },
    Vec2 {
        value: [f32; 2],
        speed: f32,
        min: f32,
        max: f32,
    },
    Vec3 {
        value: [f32; 3],
        speed: f32,
        min: f32,
        max: f32,
    },
    Color3([f32; 3]),
    Color4([f32; 4]),
    Text {
        value: String,
        max_len: usize,
    },
    Enum {
        selected: usize,
        options: Vec<&'static str>,
    },
    ReadOnly(String),
}

/// Hierarchical row entry for [`show_property_editor`].
#[derive(Clone, Debug)]
pub struct PropertyItem {
    pub id: i32,
    pub name: String,
    pub default_open: bool,
    pub value: Option<PropertyValue>,
    pub children: Vec<PropertyItem>,
}

impl PropertyItem {
    /// Creates a leaf property row with an editable value.
    pub fn leaf(id: i32, name: impl Into<String>, value: PropertyValue) -> Self {
        Self {
            id,
            name: name.into(),
            default_open: false,
            value: Some(value),
            children: Vec::new(),
        }
    }

    /// Creates a collapsible group row containing child property rows.
    pub fn group(
        id: i32,
        name: impl Into<String>,
        default_open: bool,
        children: Vec<PropertyItem>,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            default_open,
            value: None,
            children,
        }
    }

    /// Returns `true` if this row or any descendant matches `filter`.
    pub fn matches_filter(&self, filter: &DemoTextFilter) -> bool {
        if !filter.is_active() || filter.pass_filter(&self.name) {
            return true;
        }
        self.children.iter().any(|c| c.matches_filter(filter))
    }
}

/// Persistent state for [`show_property_editor`].
#[derive(Clone, Debug, Default)]
pub struct PropertyEditorState {
    pub items: Vec<PropertyItem>,
    pub filter: DemoTextFilter,
    pub any_edited: bool,
}

impl PropertyEditorState {
    /// Creates an empty property editor state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a sample property tree mirroring Dear ImGui's `ShowExampleAppPropertyEditor`.
    pub fn new_sample() -> Self {
        let items = vec![
            PropertyItem::group(
                0,
                "Object 0",
                true,
                vec![
                    PropertyItem::leaf(
                        1,
                        "Name",
                        PropertyValue::Text {
                            value: String::from("MainCamera"),
                            max_len: 64,
                        },
                    ),
                    PropertyItem::leaf(2, "Visible", PropertyValue::Bool(true)),
                    PropertyItem::leaf(
                        3,
                        "Layer",
                        PropertyValue::Int {
                            value: 0,
                            speed: 0.2,
                            min: 0,
                            max: 31,
                        },
                    ),
                    PropertyItem::group(
                        4,
                        "Transform",
                        true,
                        vec![
                            PropertyItem::leaf(
                                5,
                                "Position",
                                PropertyValue::Vec3 {
                                    value: [0.0, 2.5, -5.0],
                                    speed: 0.1,
                                    min: -1000.0,
                                    max: 1000.0,
                                },
                            ),
                            PropertyItem::leaf(
                                6,
                                "Scale",
                                PropertyValue::Vec2 {
                                    value: [1.0, 1.0],
                                    speed: 0.05,
                                    min: 0.01,
                                    max: 100.0,
                                },
                            ),
                            PropertyItem::leaf(
                                7,
                                "FOV",
                                PropertyValue::FloatSlider {
                                    value: 60.0,
                                    min: 20.0,
                                    max: 120.0,
                                },
                            ),
                        ],
                    ),
                ],
            ),
            PropertyItem::group(
                10,
                "Object 1",
                false,
                vec![
                    PropertyItem::leaf(
                        11,
                        "Blend Mode",
                        PropertyValue::Enum {
                            selected: 0,
                            options: vec!["Opaque", "Alpha", "Additive"],
                        },
                    ),
                    PropertyItem::leaf(12, "Albedo", PropertyValue::Color3([0.85, 0.35, 0.22])),
                    PropertyItem::leaf(
                        13,
                        "Tint RGBA",
                        PropertyValue::Color4([0.25, 0.59, 0.98, 0.85]),
                    ),
                    PropertyItem::leaf(
                        14,
                        "Roughness",
                        PropertyValue::Float {
                            value: 0.45,
                            speed: 0.01,
                            min: 0.0,
                            max: 1.0,
                        },
                    ),
                    PropertyItem::leaf(
                        15,
                        "UUID",
                        PropertyValue::ReadOnly(String::from("9f8e-7d6c-5b4a")),
                    ),
                ],
            ),
        ];
        Self {
            items,
            filter: DemoTextFilter::new(),
            any_edited: false,
        }
    }
}

/// Renders the Property Editor in its own top-level window (`ShowExampleAppPropertyEditor`).
///
/// Returns `true` if any property value was modified during this frame.
pub fn show_property_editor(
    ctx: &mut Context,
    title: &str,
    open: &mut bool,
    state: &mut PropertyEditorState,
) -> bool {
    if !*open {
        state.any_edited = false;
        return false;
    }
    ctx.set_next_window_size(Vec2::new(430.0, 450.0), Cond::FIRST_USE_EVER);
    if !ctx.begin_ex(title, Some(open), WindowFlags::NONE) {
        ctx.end();
        state.any_edited = false;
        return false;
    }
    let edited = draw_property_editor_contents(ctx, state);
    ctx.end();
    edited
}

/// Renders the two-column Property Editor table inside the currently active window.
///
/// Returns `true` if any property value was modified during this frame.
pub fn draw_property_editor_contents(ctx: &mut Context, state: &mut PropertyEditorState) -> bool {
    state.filter.draw_ex(ctx, "Filter properties", 200.0);
    separator(ctx);

    let flags = TableFlags::BORDERS_OUTER | TableFlags::RESIZABLE | TableFlags::ROW_BG;
    let mut edited = false;

    ctx.push_style_var_vec2(StyleVar::FramePadding, Vec2::new(2.0, 2.0));
    if begin_table_ex(ctx, "split", 2, flags, Vec2::ZERO, 0.0) {
        table_setup_column_ex(
            ctx,
            "Property",
            TableColumnFlags::WIDTH_FIXED,
            180.0,
            Id::INVALID,
        );
        table_setup_column_ex(
            ctx,
            "Value",
            TableColumnFlags::WIDTH_STRETCH,
            1.0,
            Id::INVALID,
        );
        table_headers_row(ctx);

        for item in &mut state.items {
            if draw_property_row(ctx, item, &state.filter) {
                edited = true;
            }
        }
        end_table(ctx);
    }
    ctx.pop_style_var(1);

    state.any_edited = edited;
    edited
}

/// Renders a single [`PropertyItem`] row (and recursively its children when expanded).
///
/// Mirrors Dear ImGui's `ShowPlaceholderObject`. Returns `true` if any value changed.
pub fn draw_property_row(
    ctx: &mut Context,
    item: &mut PropertyItem,
    filter: &DemoTextFilter,
) -> bool {
    if !item.matches_filter(filter) {
        return false;
    }

    let mut changed = false;
    ctx.push_id_int(item.id);
    table_next_row(ctx);
    let _ = table_next_column(ctx);
    align_text_to_frame_padding(ctx);

    let has_children = !item.children.is_empty();
    let mut node_open = false;

    if has_children {
        let mut label_buf = StackFmt::<128>::new();
        let _ = write!(&mut label_buf, "{}##PropNode", item.name);
        node_open = tree_node_ex(ctx, label_buf.as_str(), item.default_open);
    } else {
        text(ctx, &item.name);
    }

    let _ = table_next_column(ctx);
    if let Some(value) = &mut item.value {
        ctx.set_next_item_width(-1.0);
        if draw_property_value(ctx, value) {
            changed = true;
        }
    } else {
        let mut summary = StackFmt::<64>::new();
        let _ = write!(&mut summary, "{} items", item.children.len());
        text_disabled(ctx, summary.as_str());
    }

    if node_open {
        for child in &mut item.children {
            if draw_property_row(ctx, child, filter) {
                changed = true;
            }
        }
        tree_pop(ctx);
    }

    ctx.pop_id();
    changed
}

/// Renders the inline editor widget for a single [`PropertyValue`] inside the current cell.
///
/// Returns `true` if the value was edited this frame.
pub fn draw_property_value(ctx: &mut Context, value: &mut PropertyValue) -> bool {
    match value {
        PropertyValue::Bool(v) => checkbox(ctx, "##v", v),
        PropertyValue::Int {
            value,
            speed,
            min,
            max,
        } => drag_int(ctx, "##v", value, *speed, *min, *max),
        PropertyValue::Float {
            value,
            speed,
            min,
            max,
        } => drag_float(ctx, "##v", value, *speed, *min, *max),
        PropertyValue::FloatSlider { value, min, max } => slider_float(ctx, "##v", value, *min, *max),
        PropertyValue::Vec2 {
            value,
            speed,
            min,
            max,
        } => drag_float2(ctx, "##v", value, *speed, *min, *max),
        PropertyValue::Vec3 {
            value,
            speed,
            min,
            max,
        } => drag_float3(ctx, "##v", value, *speed, *min, *max),
        PropertyValue::Color3(col) => color_edit3(ctx, "##v", col),
        PropertyValue::Color4(col) => color_edit4(ctx, "##v", col),
        PropertyValue::Text { value, max_len } => input_text(ctx, "##v", value, *max_len),
        PropertyValue::Enum { selected, options } => {
            let preview = options.get(*selected).copied().unwrap_or("");
            let mut changed = false;
            if begin_combo(ctx, "##v", preview) {
                for (i, &opt) in options.iter().enumerate() {
                    if selectable(ctx, opt, *selected == i) {
                        *selected = i;
                        changed = true;
                        ctx.close_current_popup();
                    }
                }
                end_combo(ctx);
            }
            changed
        }
        PropertyValue::ReadOnly(s) => {
            text_disabled(ctx, s);
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_filter_include_exclude_and_case_folding() {
        let f = DemoTextFilter::new();
        assert!(!f.is_active());
        assert!(f.pass_filter("anything"));

        let f = DemoTextFilter::with_filter("foo, bar, -baz");
        assert!(f.is_active());
        assert_eq!(f.count_grep, 2);
        assert!(f.pass_filter("Hello FOO world"));
        assert!(f.pass_filter("my bar item"));
        assert!(!f.pass_filter("foo and baz together"));
        assert!(!f.pass_filter("unrelated"));

        // Exclude-only filter passes everything that does not match an exclusion.
        let mut ex = DemoTextFilter::with_filter("-debug, -trace");
        assert_eq!(ex.count_grep, 0);
        assert!(ex.pass_filter("[info] started"));
        assert!(!ex.pass_filter("[DEBUG] verbose"));
        assert!(!ex.pass_filter("trace line"));

        ex.clear();
        assert!(!ex.is_active());
        assert!(ex.pass_filter("[DEBUG] verbose"));
    }

    #[test]
    fn text_filter_handles_empty_tokens_and_utf8() {
        let f = DemoTextFilter::with_filter(" , , error , , ");
        assert_eq!(f.filters.len(), 1);
        assert!(f.pass_filter("[ERROR] Zażółć gęślą jaźń"));
        assert!(!f.pass_filter("Zażółć gęślą jaźń"));
    }

    #[test]
    fn console_exec_history_and_deduplication() {
        let mut console = ExampleAppConsole::new();
        assert_eq!(console.items.len(), 1);

        console.exec_command("HELP");
        assert!(console.scroll_to_bottom);
        assert!(console.items.iter().any(|s| s == "- HELP"));
        assert!(console.items.iter().any(|s| s == "- CLASSIFY"));
        assert_eq!(console.history, vec!["HELP"]);

        console.exec_command("unknown_cmd");
        assert!(console.items.iter().any(|s| s.contains("Unknown command")));
        assert_eq!(console.history, vec!["HELP", "unknown_cmd"]);

        // Re-running case-insensitively moves entry to the end without duplicating.
        console.exec_command("help");
        assert_eq!(console.history, vec!["unknown_cmd", "help"]);

        console.exec_command("HISTORY");
        assert!(console.items.iter().any(|s| s.contains("help")));

        // History navigation: Up -> HISTORY, Up -> help, Up -> unknown_cmd, Up clamps, Down walks back to fresh line.
        assert!(console.history_prev());
        assert_eq!(console.input_buf, "HISTORY");
        assert!(console.history_prev());
        assert_eq!(console.input_buf, "help");
        assert!(console.history_prev());
        assert_eq!(console.input_buf, "unknown_cmd");
        assert!(!console.history_prev());
        assert_eq!(console.input_buf, "unknown_cmd");
        assert!(console.history_next());
        assert_eq!(console.input_buf, "help");
        assert!(console.history_next());
        assert_eq!(console.input_buf, "HISTORY");
        assert!(console.history_next());
        assert_eq!(console.input_buf, "");
        assert!(!console.history_next());

        console.exec_command("CLEAR");
        assert!(console.items.is_empty());
    }

    #[test]
    fn console_tab_completion_edge_cases() {
        let mut console = ExampleAppConsole::new();

        // Unique match inserts trailing space.
        console.input_buf = String::from("he");
        assert_eq!(console.complete_command(), CompletionOutcome::UniqueMatch);
        assert_eq!(console.input_buf, "HELP ");

        // Multiple matches extend common prefix ("CL" -> "CL") and list candidates.
        console.input_buf = String::from("c");
        assert_eq!(
            console.complete_command(),
            CompletionOutcome::MultipleMatches(2)
        );
        assert_eq!(console.input_buf, "CL");
        assert!(console.items.iter().any(|s| s == "- CLEAR"));
        assert!(console.items.iter().any(|s| s == "- CLASSIFY"));

        // No match logs error message and leaves input intact.
        console.input_buf = String::from("zzz");
        assert_eq!(console.complete_command(), CompletionOutcome::NoMatch);
        assert_eq!(console.input_buf, "zzz");
        assert!(
            console
                .items
                .iter()
                .any(|s| s.contains("No match for \"zzz\""))
        );

        // Completion respects leading separator characters.
        console.input_buf = String::from("arg;hi");
        assert_eq!(console.complete_command(), CompletionOutcome::UniqueMatch);
        assert_eq!(console.input_buf, "arg;HISTORY ");
    }

    #[test]
    fn log_viewer_flat_buffer_offsets_and_crlf() {
        let mut log = ExampleAppLog::new();
        assert_eq!(log.line_count(), 0);
        assert_eq!(log.line(0), None);

        log.add_log("alpha\nbeta\r\ngamma\n");
        assert_eq!(log.line_count(), 3);
        assert_eq!(log.line(0), Some("alpha"));
        assert_eq!(log.line(1), Some("beta"));
        assert_eq!(log.line(2), Some("gamma"));
        assert_eq!(log.line(3), None);

        // Partial line without trailing newline is still counted and readable.
        log.add_log_fmt(format_args!("delta {}", 42));
        assert_eq!(log.line_count(), 4);
        assert_eq!(log.line(3), Some("delta 42"));

        // UTF-8 multi-byte characters stay intact.
        log.add_log("\nzażółć gęślą jaźń");
        assert_eq!(log.line_count(), 5);
        assert_eq!(log.line(4), Some("zażółć gęślą jaźń"));

        log.clear();
        assert_eq!(log.line_count(), 0);
        assert!(log.buf.is_empty());
        assert_eq!(log.line_offsets, vec![0]);
    }

    #[test]
    fn all_demo_sections_render_valid_draw_data() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 800.0);

        let mut console_open = true;
        let mut console = ExampleAppConsole::new();
        console.add_log("[error] sample failure");
        console.exec_command("HELP");

        let mut log_open = true;
        let mut log = ExampleAppLog::new();
        for i in 0..80 {
            log.add_log_fmt(format_args!("[{i:04}] frame log message\n"));
        }

        let mut prop_open = true;
        let mut props = PropertyEditorState::new_sample();

        for _ in 0..3 {
            ctx.new_frame();
            console.draw(&mut ctx, "Example: Console", &mut console_open);
            log.draw(&mut ctx, "Example: Log", &mut log_open);
            let _ = show_property_editor(&mut ctx, "Example: Property editor", &mut prop_open, &mut props);
            let dd = ctx.render();
            assert!(dd.valid);
            assert!(!dd.commands.is_empty());
            for cmd in dd.commands {
                let end = cmd.idx_offset as usize + cmd.elem_count as usize;
                assert!(end <= dd.indices.len());
                for &idx in &dd.indices[cmd.idx_offset as usize..end] {
                    assert!((cmd.vtx_offset + idx) < dd.vertices.len() as u32);
                }
            }
        }
        assert!(console_open);
        assert!(log_open);
        assert!(prop_open);
    }

    #[test]
    fn property_filter_keeps_parent_when_descendant_matches() {
        let state = PropertyEditorState::new_sample();
        let filter = DemoTextFilter::with_filter("fov");
        assert!(state.items[0].matches_filter(&filter));
        assert!(!state.items[1].matches_filter(&filter));
    }
}
