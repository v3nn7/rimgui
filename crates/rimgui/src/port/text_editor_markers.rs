// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Code editor gutter, diagnostics, breakpoints, diff markers, indent guides,
//! squiggly underlines, and brace-based code folding.
//!
//! Designed to pair cleanly with `DrawList` and a text-buffer widget without
//! imposing a specific buffer representation. All line numbers and column
//! offsets are **0-based** internally; display formatting converts line
//! numbers to 1-based text right before rendering.
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`.

use core::cmp::Ordering;
use core::fmt;

use crate::draw::{DrawList, FontAtlas};
use crate::types::{
    DrawFlags, IM_COL32_A_MASK, Rect, Vec2, im_col32, im_col32_a, im_col32_b, im_col32_g,
    im_col32_r,
};

// ---------------------------------------------------------------------------
// Color helpers (local, zero-alloc)
// ---------------------------------------------------------------------------

#[inline]
const fn with_alpha(col: u32, alpha: u8) -> u32 {
    im_col32(im_col32_r(col), im_col32_g(col), im_col32_b(col), alpha)
}

#[inline]
fn scale_alpha(col: u32, factor: f32) -> u32 {
    let a = im_col32_a(col) as f32 * factor.clamp(0.0, 1.0);
    with_alpha(col, (a + 0.5).clamp(0.0, 255.0) as u8)
}

#[inline]
fn is_visible_col(col: u32) -> bool {
    (col & IM_COL32_A_MASK) != 0
}

#[inline]
fn is_finite_f32(v: f32) -> bool {
    v.is_finite()
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Severity level for a code diagnostic marker, ordered from least to most
/// severe so `Ord` / `max` directly pick the highest-priority diagnostic on a
/// given line.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiagnosticSeverity {
    /// Subtle suggestion or style hint.
    Hint = 0,
    /// Informational note.
    #[default]
    Info = 1,
    /// Non-fatal compiler or linter warning.
    Warning = 2,
    /// Fatal syntax, type, or build error.
    Error = 3,
}

impl DiagnosticSeverity {
    /// All severity variants in ascending severity order.
    pub const ALL: [Self; 4] = [Self::Hint, Self::Info, Self::Warning, Self::Error];

    /// Numeric priority rank (`0` for `Hint` .. `3` for `Error`).
    #[inline]
    pub const fn rank(self) -> u8 {
        self as u8
    }

    /// Lowercase human-readable label (`"hint"`, `"info"`, `"warning"`, `"error"`).
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hint => "hint",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }

    /// Compact single-letter tag suitable for narrow gutter badges.
    #[inline]
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Hint => "H",
            Self::Info => "I",
            Self::Warning => "W",
            Self::Error => "E",
        }
    }

    /// Returns `true` if `self` is [`Self::Error`].
    #[inline]
    pub const fn is_error(self) -> bool {
        matches!(self, Self::Error)
    }

    /// Returns `true` if `self` is at least as severe as `minimum`.
    #[inline]
    pub const fn is_at_least(self, minimum: Self) -> bool {
        self.rank() >= minimum.rank()
    }

    /// Default foreground color for squiggly underlines and icon accents on a
    /// dark editor background.
    #[inline]
    pub const fn default_color(self) -> u32 {
        match self {
            Self::Hint => im_col32(140, 175, 210, 220),
            Self::Info => im_col32(90, 175, 255, 255),
            Self::Warning => im_col32(235, 190, 65, 255),
            Self::Error => im_col32(240, 82, 82, 255),
        }
    }

    /// Default foreground color tuned for a light editor background.
    #[inline]
    pub const fn default_light_color(self) -> u32 {
        match self {
            Self::Hint => im_col32(75, 105, 145, 220),
            Self::Info => im_col32(20, 105, 200, 255),
            Self::Warning => im_col32(185, 120, 0, 255),
            Self::Error => im_col32(205, 35, 35, 255),
        }
    }

    /// Subtle translucent background tint for highlighting a line carrying a
    /// diagnostic of this severity.
    #[inline]
    pub const fn default_bg_tint(self) -> u32 {
        match self {
            Self::Hint => im_col32(140, 175, 210, 18),
            Self::Info => im_col32(90, 175, 255, 24),
            Self::Warning => im_col32(235, 190, 65, 28),
            Self::Error => im_col32(240, 82, 82, 34),
        }
    }
}

impl fmt::Display for DiagnosticSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// A single diagnostic attached to a line and half-open column span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiagnosticMarker {
    /// 0-based document line index.
    pub line: usize,
    /// 0-based start column (character or byte column matching caller metrics).
    pub col_start: usize,
    /// 0-based exclusive end column. When `col_end <= col_start`, the marker
    /// denotes a single-column caret diagnostic rendered with minimum width.
    pub col_end: usize,
    /// Diagnostic severity.
    pub severity: DiagnosticSeverity,
    /// Optional diagnostic code (e.g. `"E0308"` or `"unused_variables"`).
    pub code: Option<String>,
    /// Optional tool/analyzer source name (e.g. `"rustc"`, `"clippy"`).
    pub source: Option<String>,
    /// Human-readable message shown in tooltips or diagnostic lists.
    pub message: String,
}

impl DiagnosticMarker {
    /// Creates a diagnostic marker on `line` spanning `[col_start, col_end)`.
    pub fn new(
        line: usize,
        col_start: usize,
        col_end: usize,
        severity: DiagnosticSeverity,
        message: impl Into<String>,
    ) -> Self {
        Self {
            line,
            col_start,
            col_end,
            severity,
            code: None,
            source: None,
            message: message.into(),
        }
    }

    /// Creates an error marker spanning `[col_start, col_end)`.
    #[inline]
    pub fn error(
        line: usize,
        col_start: usize,
        col_end: usize,
        message: impl Into<String>,
    ) -> Self {
        Self::new(line, col_start, col_end, DiagnosticSeverity::Error, message)
    }

    /// Creates a warning marker spanning `[col_start, col_end)`.
    #[inline]
    pub fn warning(
        line: usize,
        col_start: usize,
        col_end: usize,
        message: impl Into<String>,
    ) -> Self {
        Self::new(
            line,
            col_start,
            col_end,
            DiagnosticSeverity::Warning,
            message,
        )
    }

    /// Creates an info marker spanning `[col_start, col_end)`.
    #[inline]
    pub fn info(
        line: usize,
        col_start: usize,
        col_end: usize,
        message: impl Into<String>,
    ) -> Self {
        Self::new(line, col_start, col_end, DiagnosticSeverity::Info, message)
    }

    /// Creates a hint marker spanning `[col_start, col_end)`.
    #[inline]
    pub fn hint(
        line: usize,
        col_start: usize,
        col_end: usize,
        message: impl Into<String>,
    ) -> Self {
        Self::new(line, col_start, col_end, DiagnosticSeverity::Hint, message)
    }

    /// Builder helper attaching an error/lint code.
    #[inline]
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    /// Builder helper attaching a source tool name.
    #[inline]
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Returns `true` if `col_end <= col_start`.
    #[inline]
    pub const fn is_point(&self) -> bool {
        self.col_end <= self.col_start
    }

    /// Returns a normalized `[start, end)` column range guaranteeing at least
    /// one column wide.
    #[inline]
    pub const fn effective_span(&self) -> (usize, usize) {
        if self.col_end > self.col_start {
            (self.col_start, self.col_end)
        } else {
            (self.col_start, self.col_start.saturating_add(1))
        }
    }

    /// Returns `true` if `(line, col)` falls inside this diagnostic's span.
    ///
    /// For point diagnostics (`col_end <= col_start`), matches the single
    /// column `col == col_start`.
    #[inline]
    pub const fn contains_pos(&self, line: usize, col: usize) -> bool {
        if line != self.line {
            return false;
        }
        let (start, end) = self.effective_span();
        col >= start && col < end
    }

    /// Formats a concise one-line summary for tooltips or status bars.
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(self.severity.label());
        if let Some(code) = &self.code {
            out.push('[');
            out.push_str(code);
            out.push(']');
        }
        if let Some(source) = &self.source {
            out.push_str(" (");
            out.push_str(source);
            out.push(')');
        }
        out.push_str(": ");
        out.push_str(&self.message);
        out
    }

    /// Returns the ordering key `(line, col_start, Reverse(severity), col_end)`
    /// for stable UI display.
    fn sort_cmp(&self, other: &Self) -> Ordering {
        self.line
            .cmp(&other.line)
            .then_with(|| self.col_start.cmp(&other.col_start))
            .then_with(|| other.severity.cmp(&self.severity))
            .then_with(|| self.col_end.cmp(&other.col_end))
    }
}

/// Aggregated counts of diagnostics by severity.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DiagnosticCounts {
    pub errors: usize,
    pub warnings: usize,
    pub infos: usize,
    pub hints: usize,
}

impl DiagnosticCounts {
    /// Total number of diagnostics across all severities.
    #[inline]
    pub const fn total(self) -> usize {
        self.errors + self.warnings + self.infos + self.hints
    }

    /// Increments the counter matching `severity`.
    #[inline]
    pub fn record(&mut self, severity: DiagnosticSeverity) {
        match severity {
            DiagnosticSeverity::Error => self.errors += 1,
            DiagnosticSeverity::Warning => self.warnings += 1,
            DiagnosticSeverity::Info => self.infos += 1,
            DiagnosticSeverity::Hint => self.hints += 1,
        }
    }

    /// Returns the highest severity with a non-zero count, if any.
    #[inline]
    pub const fn max_severity(self) -> Option<DiagnosticSeverity> {
        if self.errors > 0 {
            Some(DiagnosticSeverity::Error)
        } else if self.warnings > 0 {
            Some(DiagnosticSeverity::Warning)
        } else if self.infos > 0 {
            Some(DiagnosticSeverity::Info)
        } else if self.hints > 0 {
            Some(DiagnosticSeverity::Hint)
        } else {
            None
        }
    }
}

/// Sorted index of [`DiagnosticMarker`] values supporting fast binary-search
/// lookup by line, highest-severity queries, navigation, and edit-time line
/// shifting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiagnosticIndex {
    items: Vec<DiagnosticMarker>,
    counts: DiagnosticCounts,
}

impl DiagnosticIndex {
    /// Creates an empty diagnostic index.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            counts: DiagnosticCounts {
                errors: 0,
                warnings: 0,
                infos: 0,
                hints: 0,
            },
        }
    }

    /// Builds a sorted index from an arbitrary slice of diagnostics.
    pub fn from_markers(markers: Vec<DiagnosticMarker>) -> Self {
        let mut idx = Self {
            items: markers,
            counts: DiagnosticCounts::default(),
        };
        idx.rebuild();
        idx
    }

    /// Clears all stored diagnostics.
    #[inline]
    pub fn clear(&mut self) {
        self.items.clear();
        self.counts = DiagnosticCounts::default();
    }

    /// Replaces the index contents and re-sorts.
    pub fn replace_all(&mut self, markers: Vec<DiagnosticMarker>) {
        self.items = markers;
        self.rebuild();
    }

    /// Inserts a single diagnostic while maintaining sorted order.
    pub fn insert(&mut self, marker: DiagnosticMarker) {
        self.counts.record(marker.severity);
        let pos = self
            .items
            .binary_search_by(|m| m.sort_cmp(&marker))
            .unwrap_or_else(|e| e);
        self.items.insert(pos, marker);
    }

    /// Removes all diagnostics on `line` and returns the number removed.
    pub fn remove_line(&mut self, line: usize) -> usize {
        let before = self.items.len();
        self.items.retain(|m| m.line != line);
        let removed = before - self.items.len();
        if removed > 0 {
            self.recount();
        }
        removed
    }

    /// Returns all diagnostics in sorted order.
    #[inline]
    pub fn as_slice(&self) -> &[DiagnosticMarker] {
        &self.items
    }

    /// Returns `true` if no diagnostics are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns the total diagnostic count.
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns aggregated counts by severity.
    #[inline]
    pub const fn counts(&self) -> DiagnosticCounts {
        self.counts
    }

    /// Returns the contiguous slice of diagnostics located on `line`.
    pub fn on_line(&self, line: usize) -> &[DiagnosticMarker] {
        let start = self.items.partition_point(|m| m.line < line);
        let end = start + self.items[start..].partition_point(|m| m.line == line);
        &self.items[start..end]
    }

    /// Returns all diagnostics whose line falls in `[start_line, end_line)`.
    pub fn in_line_range(&self, start_line: usize, end_line: usize) -> &[DiagnosticMarker] {
        if end_line <= start_line {
            return &[];
        }
        let start = self.items.partition_point(|m| m.line < start_line);
        let end = start + self.items[start..].partition_point(|m| m.line < end_line);
        &self.items[start..end]
    }

    /// Returns the highest severity present on `line`, if any.
    pub fn max_severity_on_line(&self, line: usize) -> Option<DiagnosticSeverity> {
        self.on_line(line).iter().map(|m| m.severity).max()
    }

    /// Returns all diagnostics covering `(line, col)`.
    pub fn at_position(&self, line: usize, col: usize) -> Vec<&DiagnosticMarker> {
        self.on_line(line)
            .iter()
            .filter(|m| m.contains_pos(line, col))
            .collect()
    }

    /// Finds the next diagnostic at or after `(from_line, from_col)` with
    /// severity >= `min_severity`. Wraps around to the beginning when `wrap`
    /// is `true`.
    pub fn next_from(
        &self,
        from_line: usize,
        from_col: usize,
        min_severity: DiagnosticSeverity,
        wrap: bool,
    ) -> Option<&DiagnosticMarker> {
        if self.items.is_empty() {
            return None;
        }
        let after = self.items.iter().find(|m| {
            m.severity.is_at_least(min_severity)
                && (m.line > from_line || (m.line == from_line && m.col_start > from_col))
        });
        if after.is_some() || !wrap {
            return after;
        }
        self.items
            .iter()
            .find(|m| m.severity.is_at_least(min_severity))
    }

    /// Finds the previous diagnostic strictly before `(from_line, from_col)`
    /// with severity >= `min_severity`. Wraps around to the end when `wrap` is
    /// `true`.
    pub fn prev_from(
        &self,
        from_line: usize,
        from_col: usize,
        min_severity: DiagnosticSeverity,
        wrap: bool,
    ) -> Option<&DiagnosticMarker> {
        if self.items.is_empty() {
            return None;
        }
        let before = self.items.iter().rev().find(|m| {
            m.severity.is_at_least(min_severity)
                && (m.line < from_line || (m.line == from_line && m.col_start < from_col))
        });
        if before.is_some() || !wrap {
            return before;
        }
        self.items
            .iter()
            .rev()
            .find(|m| m.severity.is_at_least(min_severity))
    }

    /// Shifts diagnostic line numbers after an edit inserting (`delta > 0`) or
    /// removing (`delta < 0`) lines starting at `at_line`. Diagnostics strictly
    /// inside a deleted range are removed.
    pub fn shift_lines(&mut self, at_line: usize, delta: isize) {
        if delta == 0 || self.items.is_empty() {
            return;
        }
        if delta > 0 {
            let add = delta as usize;
            for m in &mut self.items {
                if m.line >= at_line {
                    m.line = m.line.saturating_add(add);
                }
            }
        } else {
            let remove = delta.unsigned_abs();
            let delete_end = at_line.saturating_add(remove);
            self.items.retain_mut(|m| {
                if m.line < at_line {
                    true
                } else if m.line < delete_end {
                    false
                } else {
                    m.line -= remove;
                    true
                }
            });
            self.recount();
        }
    }

    fn rebuild(&mut self) {
        self.items.sort_by(DiagnosticMarker::sort_cmp);
        self.recount();
    }

    fn recount(&mut self) {
        let mut counts = DiagnosticCounts::default();
        for m in &self.items {
            counts.record(m.severity);
        }
        self.counts = counts;
    }
}

/// Convenience helper finding the highest diagnostic severity on `line` from an
/// unsorted slice. Prefer [`DiagnosticIndex::max_severity_on_line`] when
/// rendering many lines per frame.
pub fn max_diagnostic_severity_on_line(
    diagnostics: &[DiagnosticMarker],
    line: usize,
) -> Option<DiagnosticSeverity> {
    diagnostics
        .iter()
        .filter(|d| d.line == line)
        .map(|d| d.severity)
        .max()
}

// ---------------------------------------------------------------------------
// Breakpoints
// ---------------------------------------------------------------------------

/// Visual state derived from a [`BreakpointEntry`]'s flags and metadata.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BreakpointState {
    /// Active, verified unconditional breakpoint (solid red dot).
    Active,
    /// Disabled breakpoint (hollow muted ring).
    Disabled,
    /// Enabled breakpoint with a condition expression (dot with inner mark).
    Conditional,
    /// Enabled logpoint that emits a message without pausing (diamond).
    Logpoint,
    /// Enabled breakpoint that could not be bound by the debugger yet.
    Unverified,
}

impl BreakpointState {
    /// Default color on a dark editor background.
    #[inline]
    pub const fn default_color(self) -> u32 {
        match self {
            Self::Active => im_col32(229, 62, 62, 255),
            Self::Disabled => im_col32(130, 130, 140, 200),
            Self::Conditional => im_col32(235, 130, 45, 255),
            Self::Logpoint => im_col32(150, 110, 235, 255),
            Self::Unverified => im_col32(150, 150, 160, 220),
        }
    }

    /// Default label describing the breakpoint state.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Disabled => "disabled",
            Self::Conditional => "conditional",
            Self::Logpoint => "logpoint",
            Self::Unverified => "unverified",
        }
    }
}

/// Debugger breakpoint entry anchored to a 0-based document line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BreakpointEntry {
    /// 0-based document line index.
    pub line: usize,
    /// Whether this breakpoint is currently enabled.
    pub enabled: bool,
    /// Whether the debugger verified/bound this line location.
    pub verified: bool,
    /// Optional boolean expression required for stopping.
    pub condition: Option<String>,
    /// Optional log template message (turns the entry into a logpoint).
    pub log_message: Option<String>,
    /// Optional hit count target (`None` = break on every hit).
    pub hit_count: Option<u32>,
}

impl BreakpointEntry {
    /// Creates an enabled, verified unconditional breakpoint on `line`.
    #[inline]
    pub const fn new(line: usize) -> Self {
        Self {
            line,
            enabled: true,
            verified: true,
            condition: None,
            log_message: None,
            hit_count: None,
        }
    }

    /// Creates a disabled breakpoint on `line`.
    #[inline]
    pub const fn disabled(line: usize) -> Self {
        Self {
            line,
            enabled: false,
            verified: true,
            condition: None,
            log_message: None,
            hit_count: None,
        }
    }

    /// Creates an enabled conditional breakpoint on `line`.
    pub fn conditional(line: usize, condition: impl Into<String>) -> Self {
        Self {
            line,
            enabled: true,
            verified: true,
            condition: Some(condition.into()),
            log_message: None,
            hit_count: None,
        }
    }

    /// Creates an enabled logpoint on `line`.
    pub fn logpoint(line: usize, log_message: impl Into<String>) -> Self {
        Self {
            line,
            enabled: true,
            verified: true,
            condition: None,
            log_message: Some(log_message.into()),
            hit_count: None,
        }
    }

    /// Builder helper setting the `verified` flag.
    #[inline]
    pub const fn with_verified(mut self, verified: bool) -> Self {
        self.verified = verified;
        self
    }

    /// Builder helper setting the hit count target.
    #[inline]
    pub const fn with_hit_count(mut self, hit_count: u32) -> Self {
        self.hit_count = Some(hit_count);
        self
    }

    /// Flips the `enabled` flag and returns the new value.
    #[inline]
    pub fn toggle_enabled(&mut self) -> bool {
        self.enabled = !self.enabled;
        self.enabled
    }

    /// Resolves the visual [`BreakpointState`] for gutter rendering.
    #[inline]
    pub fn state(&self) -> BreakpointState {
        if !self.enabled {
            BreakpointState::Disabled
        } else if !self.verified {
            BreakpointState::Unverified
        } else if self.log_message.as_ref().is_some_and(|s| !s.is_empty()) {
            BreakpointState::Logpoint
        } else if self.condition.as_ref().is_some_and(|s| !s.is_empty())
            || self.hit_count.is_some()
        {
            BreakpointState::Conditional
        } else {
            BreakpointState::Active
        }
    }
}

/// Sorted collection of unique-per-line [`BreakpointEntry`] items.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BreakpointList {
    entries: Vec<BreakpointEntry>,
}

impl BreakpointList {
    /// Creates an empty breakpoint list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns all entries sorted by line number.
    #[inline]
    pub fn as_slice(&self) -> &[BreakpointEntry] {
        &self.entries
    }

    /// Returns the total number of breakpoints.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of currently enabled breakpoints.
    pub fn enabled_count(&self) -> usize {
        self.entries.iter().filter(|b| b.enabled).count()
    }

    /// Clears all breakpoints.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Looks up the breakpoint on `line` via binary search.
    pub fn get(&self, line: usize) -> Option<&BreakpointEntry> {
        self.entries
            .binary_search_by_key(&line, |b| b.line)
            .ok()
            .map(|i| &self.entries[i])
    }

    /// Mutably looks up the breakpoint on `line` via binary search.
    pub fn get_mut(&mut self, line: usize) -> Option<&mut BreakpointEntry> {
        self.entries
            .binary_search_by_key(&line, |b| b.line)
            .ok()
            .map(|i| &mut self.entries[i])
    }

    /// Inserts or replaces the breakpoint at `entry.line`.
    pub fn set(&mut self, entry: BreakpointEntry) {
        match self.entries.binary_search_by_key(&entry.line, |b| b.line) {
            Ok(i) => self.entries[i] = entry,
            Err(i) => self.entries.insert(i, entry),
        }
    }

    /// Removes the breakpoint on `line`, returning it if present.
    pub fn remove(&mut self, line: usize) -> Option<BreakpointEntry> {
        self.entries
            .binary_search_by_key(&line, |b| b.line)
            .ok()
            .map(|i| self.entries.remove(i))
    }

    /// Toggles a breakpoint on `line`: removes it if present, inserts a new
    /// enabled breakpoint otherwise. Returns `true` if a breakpoint is now
    /// present on `line`.
    pub fn toggle(&mut self, line: usize) -> bool {
        match self.entries.binary_search_by_key(&line, |b| b.line) {
            Ok(i) => {
                self.entries.remove(i);
                false
            }
            Err(i) => {
                self.entries.insert(i, BreakpointEntry::new(line));
                true
            }
        }
    }

    /// Toggles the enabled state of an existing breakpoint on `line`.
    /// Returns the new enabled state, or `None` if no breakpoint exists there.
    pub fn toggle_enabled(&mut self, line: usize) -> Option<bool> {
        self.get_mut(line).map(BreakpointEntry::toggle_enabled)
    }

    /// Shifts breakpoint line numbers after inserting (`delta > 0`) or
    /// deleting (`delta < 0`) lines starting at `at_line`. Breakpoints inside
    /// a deleted range are dropped.
    pub fn shift_lines(&mut self, at_line: usize, delta: isize) {
        if delta == 0 || self.entries.is_empty() {
            return;
        }
        if delta > 0 {
            let add = delta as usize;
            for bp in &mut self.entries {
                if bp.line >= at_line {
                    bp.line = bp.line.saturating_add(add);
                }
            }
        } else {
            let remove = delta.unsigned_abs();
            let delete_end = at_line.saturating_add(remove);
            self.entries.retain_mut(|bp| {
                if bp.line < at_line {
                    true
                } else if bp.line < delete_end {
                    false
                } else {
                    bp.line -= remove;
                    true
                }
            });
        }
    }
}

/// Convenience linear lookup of a breakpoint on `line` in an arbitrary slice.
pub fn find_breakpoint(breakpoints: &[BreakpointEntry], line: usize) -> Option<&BreakpointEntry> {
    breakpoints.iter().find(|bp| bp.line == line)
}

// ---------------------------------------------------------------------------
// Diff gutter markers
// ---------------------------------------------------------------------------

/// Per-line VCS diff indicator rendered in the thin strip at the gutter edge.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiffLineKind {
    /// Line matches the base revision.
    #[default]
    Unchanged,
    /// Line was newly added relative to the base revision.
    Added,
    /// Line content was modified relative to the base revision.
    Modified,
    /// One or more lines were deleted immediately above this line.
    DeletedAbove,
    /// One or more lines were deleted immediately below this line.
    DeletedBelow,
}

impl DiffLineKind {
    /// Human-readable label.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::Added => "added",
            Self::Modified => "modified",
            Self::DeletedAbove => "deleted above",
            Self::DeletedBelow => "deleted below",
        }
    }

    /// Returns `true` if this marker represents any diff change.
    #[inline]
    pub const fn is_changed(self) -> bool {
        !matches!(self, Self::Unchanged)
    }

    /// Returns `true` if this marker indicates removed lines.
    #[inline]
    pub const fn is_deletion(self) -> bool {
        matches!(self, Self::DeletedAbove | Self::DeletedBelow)
    }

    /// Default diff bar color on a dark editor background.
    #[inline]
    pub const fn default_color(self) -> u32 {
        match self {
            Self::Unchanged => im_col32(0, 0, 0, 0),
            Self::Added => im_col32(82, 184, 108, 255),
            Self::Modified => im_col32(76, 154, 240, 255),
            Self::DeletedAbove | Self::DeletedBelow => im_col32(230, 86, 86, 255),
        }
    }

    /// Default diff bar color on a light editor background.
    #[inline]
    pub const fn default_light_color(self) -> u32 {
        match self {
            Self::Unchanged => im_col32(0, 0, 0, 0),
            Self::Added => im_col32(40, 148, 70, 255),
            Self::Modified => im_col32(28, 110, 210, 255),
            Self::DeletedAbove | Self::DeletedBelow => im_col32(205, 45, 45, 255),
        }
    }
}

/// Contiguous range of changed lines returned by [`diff_hunk_ranges`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DiffHunk {
    /// First 0-based line in the hunk.
    pub start_line: usize,
    /// Exclusive end 0-based line in the hunk.
    pub end_line: usize,
    /// Primary diff kind of the hunk.
    pub kind: DiffLineKind,
}

impl DiffHunk {
    /// Number of lines covered by this hunk.
    #[inline]
    pub const fn line_count(self) -> usize {
        self.end_line.saturating_sub(self.start_line)
    }
}

/// Groups adjacent non-unchanged diff markers of the same kind into contiguous
/// [`DiffHunk`] spans (useful for next/previous change navigation).
pub fn diff_hunk_ranges(markers: &[DiffLineKind]) -> Vec<DiffHunk> {
    let mut hunks = Vec::new();
    let mut i = 0;
    while i < markers.len() {
        let kind = markers[i];
        if !kind.is_changed() {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        // Deletion markers represent point boundaries and stay single-line.
        if !kind.is_deletion() {
            while i < markers.len() && markers[i] == kind {
                i += 1;
            }
        }
        hunks.push(DiffHunk {
            start_line: start,
            end_line: i,
            kind,
        });
    }
    hunks
}

/// Finds the first line of the next diff hunk strictly after `from_line`.
pub fn next_diff_hunk_line(markers: &[DiffLineKind], from_line: usize, wrap: bool) -> Option<usize> {
    let hunks = diff_hunk_ranges(markers);
    if hunks.is_empty() {
        return None;
    }
    if let Some(h) = hunks.iter().find(|h| h.start_line > from_line) {
        return Some(h.start_line);
    }
    if wrap {
        Some(hunks[0].start_line)
    } else {
        None
    }
}

/// Finds the first line of the previous diff hunk strictly before `from_line`.
pub fn prev_diff_hunk_line(markers: &[DiffLineKind], from_line: usize, wrap: bool) -> Option<usize> {
    let hunks = diff_hunk_ranges(markers);
    if hunks.is_empty() {
        return None;
    }
    if let Some(h) = hunks.iter().rev().find(|h| h.start_line < from_line) {
        return Some(h.start_line);
    }
    if wrap {
        hunks.last().map(|h| h.start_line)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Code folding
// ---------------------------------------------------------------------------

/// Syntactic category of a foldable region.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FoldKind {
    /// Matched `{ ... }` block.
    #[default]
    Brace,
    /// Matched `[ ... ]` block.
    Bracket,
    /// Matched `( ... )` block.
    Paren,
    /// Multi-line block comment `/* ... */`.
    Comment,
    /// Explicit `// #region` ... `// #endregion` marker pair.
    Region,
    /// User-defined or language-specific manual fold.
    Manual,
}

impl FoldKind {
    /// Short summary string shown inside a collapsed placeholder badge.
    #[inline]
    pub const fn placeholder(self) -> &'static str {
        match self {
            Self::Brace => "{ ... }",
            Self::Bracket => "[ ... ]",
            Self::Paren => "( ... )",
            Self::Comment => "/* ... */",
            Self::Region => "region ...",
            Self::Manual => "...",
        }
    }
}

/// Collapsible range of document lines `[start_line, end_line]` (inclusive).
///
/// When `collapsed` is `true`, `start_line` remains visible (showing the fold
/// header and a collapsed chevron) while every body line in
/// `(start_line + 1)..=end_line` is hidden.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldRegion {
    /// 0-based header line that remains visible when collapsed.
    pub start_line: usize,
    /// 0-based closing line (inclusive); hidden when collapsed.
    pub end_line: usize,
    /// 0-based nesting depth computed relative to enclosing fold regions.
    pub depth: u16,
    /// Current collapsed state.
    pub collapsed: bool,
    /// Syntactic source of the fold region.
    pub kind: FoldKind,
    /// Optional label (e.g., from `// #region Title`).
    pub label: Option<String>,
}

impl FoldRegion {
    /// Creates an expanded [`FoldKind::Brace`] fold covering
    /// `start_line..=end_line`.
    #[inline]
    pub const fn new(start_line: usize, end_line: usize) -> Self {
        Self {
            start_line,
            end_line,
            depth: 0,
            collapsed: false,
            kind: FoldKind::Brace,
            label: None,
        }
    }

    /// Creates a fold region with an explicit [`FoldKind`] and nesting depth.
    #[inline]
    pub const fn with_kind(
        start_line: usize,
        end_line: usize,
        kind: FoldKind,
        depth: u16,
    ) -> Self {
        Self {
            start_line,
            end_line,
            depth,
            collapsed: false,
            kind,
            label: None,
        }
    }

    /// Builder helper setting the initial `collapsed` state.
    #[inline]
    pub const fn set_collapsed(mut self, collapsed: bool) -> Self {
        self.collapsed = collapsed;
        self
    }

    /// Builder helper setting an optional region label.
    #[inline]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns `true` if `end_line > start_line` (folds at least one line).
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.end_line > self.start_line
    }

    /// Total number of lines spanned including both header and closing lines.
    #[inline]
    pub const fn span_lines(&self) -> usize {
        if self.end_line >= self.start_line {
            self.end_line - self.start_line + 1
        } else {
            0
        }
    }

    /// Number of lines hidden when this region is collapsed.
    #[inline]
    pub const fn hidden_line_count(&self) -> usize {
        self.end_line.saturating_sub(self.start_line)
    }

    /// Returns `true` if `line` lies in `[start_line, end_line]`.
    #[inline]
    pub const fn contains_line(&self, line: usize) -> bool {
        line >= self.start_line && line <= self.end_line
    }

    /// Returns `true` if `line` lies strictly in the collapsible body
    /// `(start_line + 1)..=end_line`.
    #[inline]
    pub const fn contains_body_line(&self, line: usize) -> bool {
        line > self.start_line && line <= self.end_line
    }

    /// Toggles `collapsed` and returns the new collapsed state.
    #[inline]
    pub fn toggle(&mut self) -> bool {
        self.collapsed = !self.collapsed;
        self.collapsed
    }

    /// Text displayed in a collapsed badge after the header line.
    #[inline]
    pub fn placeholder_text(&self) -> &str {
        self.label.as_deref().unwrap_or_else(|| self.kind.placeholder())
    }
}

/// Configuration for [`compute_brace_folds_ex`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BraceFoldOptions {
    /// Minimum inclusive span (`end_line - start_line`) required to emit a fold.
    /// A value of `1` folds any pair spanning at least two lines.
    pub min_line_span: usize,
    /// Ignore delimiters inside strings, char literals, and comments.
    pub ignore_strings_and_comments: bool,
    /// Support nested `/* /* ... */ */` block comments (Rust semantics).
    pub nested_block_comments: bool,
    /// Support Rust raw string literals `r"..."` and `r#"..."#`.
    pub rust_raw_strings: bool,
    /// Treat Rust lifetime syntax (`'a`, `'static`) as lifetimes rather than
    /// opening a character literal.
    pub rust_lifetimes: bool,
    /// Emit folds for multi-line `[ ... ]` pairs.
    pub fold_brackets: bool,
    /// Emit folds for multi-line `( ... )` pairs.
    pub fold_parens: bool,
    /// Emit folds for multi-line `/* ... */` block comments.
    pub fold_block_comments: bool,
    /// Emit folds for `// #region` ... `// #endregion` (or `// region` /
    /// `// endregion`) comment markers.
    pub fold_region_markers: bool,
}

impl Default for BraceFoldOptions {
    fn default() -> Self {
        Self {
            min_line_span: 1,
            ignore_strings_and_comments: true,
            nested_block_comments: true,
            rust_raw_strings: true,
            rust_lifetimes: true,
            fold_brackets: false,
            fold_parens: false,
            fold_block_comments: true,
            fold_region_markers: true,
        }
    }
}

/// Computes multi-line brace, block-comment, and `#region` fold regions using
/// [`BraceFoldOptions::default`].
pub fn compute_brace_folds(lines: &[&str]) -> Vec<FoldRegion> {
    compute_brace_folds_ex(lines, &BraceFoldOptions::default())
}

#[derive(Copy, Clone, Debug)]
struct OpenDelimiter {
    line: usize,
    kind: FoldKind,
}

#[derive(Clone, Debug)]
struct OpenRegion {
    line: usize,
    label: Option<String>,
}

/// Parses a `// #region [label]` or `// region [label]` directive.
fn parse_region_directive(comment_body: &str) -> Option<(bool, Option<String>)> {
    let trimmed = comment_body.trim_start();
    let trimmed = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if let Some(rest) = trimmed.strip_prefix("endregion") {
        if rest.is_empty() || rest.starts_with(char::is_whitespace) || rest.starts_with(':') {
            return Some((false, None));
        }
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("region") {
        if rest.is_empty() || rest.starts_with(char::is_whitespace) || rest.starts_with(':') {
            let label = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ':').trim();
            let opt = if label.is_empty() {
                None
            } else {
                Some(label.to_string())
            };
            return Some((true, opt));
        }
    }
    None
}

/// Checks whether a `'` at byte index `quote_idx` opens a character literal
/// rather than a Rust lifetime like `'a` or `'static`.
fn looks_like_char_literal(bytes: &[u8], quote_idx: usize, rust_lifetimes: bool) -> bool {
    let after = quote_idx + 1;
    if after >= bytes.len() {
        return false;
    }
    if !rust_lifetimes {
        return true;
    }
    // Escaped char literal like '\n', '\'', '\\', '\u{...}'.
    if bytes[after] == b'\\' {
        return true;
    }
    // Simple ASCII single-byte char literal like 'a' or '}'.
    if after + 1 < bytes.len() && bytes[after + 1] == b'\'' {
        return true;
    }
    // Multi-byte UTF-8 scalar literal like 'ą' or 'ł'.
    if bytes[after] >= 0x80 {
        let slice = &bytes[after..];
        if let Ok(s) = core::str::from_utf8(slice) {
            let mut chars = s.chars();
            if let (Some(_ch), Some('\'')) = (chars.next(), chars.next()) {
                return true;
            }
        }
    }
    // Otherwise assume Rust lifetime (e.g. 'a, 'static).
    false
}

/// Checks if `bytes[idx..]` begins a Rust raw string (`r"..."`, `r#"..."#`,
/// `br"..."`, `br#"..."#`) and returns `(content_start, hash_count)`.
fn match_rust_raw_string(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
    let r_pos = if bytes[idx] == b'r' {
        idx
    } else if bytes[idx] == b'b' && idx + 1 < bytes.len() && bytes[idx + 1] == b'r' {
        idx + 1
    } else {
        return None;
    };
    // Ensure `r` / `br` is not part of a larger identifier.
    if idx > 0 {
        let prev = bytes[idx - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' {
            return None;
        }
    }
    let mut p = r_pos + 1;
    let mut hashes = 0usize;
    while p < bytes.len() && bytes[p] == b'#' {
        hashes += 1;
        p += 1;
    }
    if p < bytes.len() && bytes[p] == b'"' {
        Some((p + 1, hashes))
    } else {
        None
    }
}

/// Computes multi-line fold regions with configurable lexical rules.
///
/// The returned regions are sorted by `(start_line, Reverse(end_line))` with
/// accurate nesting `depth` values computed via a sweep stack.
pub fn compute_brace_folds_ex(lines: &[&str], options: &BraceFoldOptions) -> Vec<FoldRegion> {
    let mut regions: Vec<FoldRegion> = Vec::new();
    let mut delim_stack: Vec<OpenDelimiter> = Vec::new();
    let mut region_stack: Vec<OpenRegion> = Vec::new();

    let mut block_comment_depth = 0usize;
    let mut block_comment_start: Option<usize> = None;
    let mut raw_string_hashes: Option<usize> = None;
    let mut in_normal_string = false;

    for (line_idx, line) in lines.iter().enumerate() {
        let bytes = line.as_bytes();
        let mut i = 0usize;

        while i < bytes.len() {
            // Inside a Rust raw string: search for closing `"` followed by exact hash count.
            if let Some(hashes) = raw_string_hashes {
                if bytes[i] == b'"' {
                    let mut matched = 0usize;
                    while matched < hashes
                        && i + 1 + matched < bytes.len()
                        && bytes[i + 1 + matched] == b'#'
                    {
                        matched += 1;
                    }
                    if matched == hashes {
                        raw_string_hashes = None;
                        i += 1 + hashes;
                        continue;
                    }
                }
                i += 1;
                continue;
            }

            // Inside a standard double-quoted string.
            if in_normal_string {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    in_normal_string = false;
                }
                i += 1;
                continue;
            }

            // Inside a block comment `/* ... */`.
            if block_comment_depth > 0 {
                if options.nested_block_comments
                    && bytes[i] == b'/'
                    && i + 1 < bytes.len()
                    && bytes[i + 1] == b'*'
                {
                    block_comment_depth += 1;
                    i += 2;
                    continue;
                }
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    block_comment_depth -= 1;
                    if block_comment_depth == 0 {
                        if options.fold_block_comments
                            && let Some(start) = block_comment_start.take()
                            && line_idx.saturating_sub(start) >= options.min_line_span
                        {
                            regions.push(FoldRegion::with_kind(
                                start,
                                line_idx,
                                FoldKind::Comment,
                                0,
                            ));
                        } else {
                            block_comment_start = None;
                        }
                    }
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }

            if options.ignore_strings_and_comments {
                // Line comment `// ...`
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    if options.fold_region_markers {
                        let body = &line[i + 2..];
                        if let Some((is_start, label)) = parse_region_directive(body) {
                            if is_start {
                                region_stack.push(OpenRegion {
                                    line: line_idx,
                                    label,
                                });
                            } else if let Some(open) = region_stack.pop()
                                && line_idx.saturating_sub(open.line) >= options.min_line_span
                            {
                                let mut r = FoldRegion::with_kind(
                                    open.line,
                                    line_idx,
                                    FoldKind::Region,
                                    0,
                                );
                                r.label = open.label;
                                regions.push(r);
                            }
                        }
                    }
                    break;
                }

                // Block comment open `/*`
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    block_comment_depth = 1;
                    block_comment_start = Some(line_idx);
                    i += 2;
                    continue;
                }

                // Rust raw string literal.
                if options.rust_raw_strings
                    && (bytes[i] == b'r' || bytes[i] == b'b')
                    && let Some((content_start, hashes)) = match_rust_raw_string(bytes, i)
                {
                    raw_string_hashes = Some(hashes);
                    i = content_start;
                    continue;
                }

                // Normal double-quoted string literal.
                if bytes[i] == b'"' {
                    in_normal_string = true;
                    i += 1;
                    continue;
                }

                // Character literal (skipping Rust lifetimes).
                if bytes[i] == b'\'' && looks_like_char_literal(bytes, i, options.rust_lifetimes) {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'\\' {
                        // Skip escaped char until closing quote on this line.
                        i += 1;
                        if i < bytes.len() {
                            i += 1;
                        }
                        while i < bytes.len() && bytes[i] != b'\'' {
                            i += 1;
                        }
                        if i < bytes.len() {
                            i += 1;
                        }
                    } else if i < bytes.len() {
                        // Advance past a single UTF-8 scalar.
                        let ch_len = if bytes[i] < 0x80 {
                            1
                        } else if bytes[i] < 0xE0 {
                            2
                        } else if bytes[i] < 0xF0 {
                            3
                        } else {
                            4
                        };
                        i = (i + ch_len).min(bytes.len());
                        if i < bytes.len() && bytes[i] == b'\'' {
                            i += 1;
                        }
                    }
                    continue;
                }
            }

            // Delimiter tracking.
            let b = bytes[i];
            match b {
                b'{' => delim_stack.push(OpenDelimiter {
                    line: line_idx,
                    kind: FoldKind::Brace,
                }),
                b'[' if options.fold_brackets => delim_stack.push(OpenDelimiter {
                    line: line_idx,
                    kind: FoldKind::Bracket,
                }),
                b'(' if options.fold_parens => delim_stack.push(OpenDelimiter {
                    line: line_idx,
                    kind: FoldKind::Paren,
                }),
                b'}' | b']' | b')' => {
                    let expected = match b {
                        b'}' => FoldKind::Brace,
                        b']' => {
                            if !options.fold_brackets {
                                i += 1;
                                continue;
                            }
                            FoldKind::Bracket
                        }
                        _ => {
                            if !options.fold_parens {
                                i += 1;
                                continue;
                            }
                            FoldKind::Paren
                        }
                    };
                    if let Some(pos) = delim_stack.iter().rposition(|d| d.kind == expected) {
                        let open = delim_stack.remove(pos);
                        // Also drop any unclosed inner delimiters opened after `open`.
                        delim_stack.truncate(pos);
                        if line_idx.saturating_sub(open.line) >= options.min_line_span {
                            regions.push(FoldRegion::with_kind(
                                open.line,
                                line_idx,
                                open.kind,
                                0,
                            ));
                        }
                    }
                }
                _ => {}
            }

            i += 1;
        }
    }

    // Sort so outer regions appear before inner regions starting on the same line.
    regions.sort_by(|a, b| {
        a.start_line
            .cmp(&b.start_line)
            .then_with(|| b.end_line.cmp(&a.end_line))
    });

    // Assign nesting depths using active enclosing end lines.
    let mut enclosing_ends: Vec<usize> = Vec::new();
    for region in &mut regions {
        enclosing_ends.retain(|&end| end >= region.start_line);
        region.depth = enclosing_ends.len().min(u16::MAX as usize) as u16;
        enclosing_ends.push(region.end_line);
    }

    regions
}

/// Computes the sorted list of visible 0-based document line indices given
/// `total_lines` and a slice of [`FoldRegion`] entries.
///
/// A collapsed outer fold hides all of its body lines even when nested inner
/// folds are marked expanded. Invalid or out-of-bounds fold regions are safely
/// clamped/ignored.
pub fn visible_line_map(total_lines: usize, folds: &[FoldRegion]) -> Vec<usize> {
    let mut out = Vec::with_capacity(total_lines);
    visible_line_map_into(total_lines, folds, &mut out);
    out
}

/// Zero-allocation-after-warmup variant of [`visible_line_map`] reusing `out`.
pub fn visible_line_map_into(total_lines: usize, folds: &[FoldRegion], out: &mut Vec<usize>) {
    out.clear();
    if total_lines == 0 {
        return;
    }

    // Collect collapsed valid ranges sorted by (start_line, Reverse(end_line)).
    let mut collapsed: Vec<(usize, usize)> = folds
        .iter()
        .filter(|f| f.collapsed && f.is_valid() && f.start_line < total_lines)
        .map(|f| (f.start_line, f.end_line.min(total_lines - 1)))
        .collect();

    if collapsed.is_empty() {
        out.extend(0..total_lines);
        return;
    }

    collapsed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

    // Sweep line-by-line while advancing past hidden intervals (handles nested,
    // adjacent, and overlapping collapsed ranges cleanly).
    let mut line = 0usize;
    let mut idx = 0usize;
    while line < total_lines {
        out.push(line);
        let mut jump_to = line + 1;
        while idx < collapsed.len() && collapsed[idx].0 < jump_to {
            let candidate = collapsed[idx].1.saturating_add(1);
            if candidate > jump_to {
                jump_to = candidate;
            }
            idx += 1;
        }
        line = jump_to;
    }
}

/// Binary-searches `visible_lines` (which must be strictly ascending) to map a
/// 0-based document line to its 0-based visual row index.
#[inline]
pub fn doc_line_to_visible(doc_line: usize, visible_lines: &[usize]) -> Option<usize> {
    visible_lines.binary_search(&doc_line).ok()
}

/// Maps a 0-based visual row index back to its 0-based document line index.
#[inline]
pub fn visible_to_doc_line(vis_line: usize, visible_lines: &[usize]) -> Option<usize> {
    visible_lines.get(vis_line).copied()
}

/// Maps a document line to the closest visible row (preferring the visible
/// fold header preceding `doc_line` when `doc_line` lies inside a collapsed
/// region).
pub fn nearest_visible_row(doc_line: usize, visible_lines: &[usize]) -> Option<usize> {
    if visible_lines.is_empty() {
        return None;
    }
    match visible_lines.binary_search(&doc_line) {
        Ok(idx) => Some(idx),
        Err(0) => Some(0),
        Err(idx) => Some(idx - 1),
    }
}

/// Returns the index of the fold region whose header is `line`, if any.
/// When multiple folds share the same start line, returns the outermost one.
pub fn fold_header_at_line(folds: &[FoldRegion], line: usize) -> Option<usize> {
    folds
        .iter()
        .enumerate()
        .filter(|(_, f)| f.start_line == line && f.is_valid())
        .max_by_key(|(_, f)| f.end_line)
        .map(|(idx, _)| idx)
}

/// Toggles the fold starting at `line`. Returns the new collapsed state, or
/// `None` if no valid fold starts at `line`.
pub fn toggle_fold_at_line(folds: &mut [FoldRegion], line: usize) -> Option<bool> {
    let idx = fold_header_at_line(folds, line)?;
    Some(folds[idx].toggle())
}

/// Collapses all valid fold regions.
pub fn collapse_all_folds(folds: &mut [FoldRegion]) {
    for f in folds {
        if f.is_valid() {
            f.collapsed = true;
        }
    }
}

/// Expands all fold regions.
pub fn expand_all_folds(folds: &mut [FoldRegion]) {
    for f in folds {
        f.collapsed = false;
    }
}

/// Collapses every valid fold whose nesting `depth >= min_depth` and expands
/// shallower folds.
pub fn collapse_folds_to_depth(folds: &mut [FoldRegion], min_depth: u16) {
    for f in folds {
        if f.is_valid() {
            f.collapsed = f.depth >= min_depth;
        }
    }
}

/// Expands every collapsed fold region whose body currently hides `line`.
/// Returns the number of regions expanded.
pub fn expand_folds_revealing_line(folds: &mut [FoldRegion], line: usize) -> usize {
    let mut expanded = 0usize;
    for f in folds {
        if f.collapsed && f.contains_body_line(line) {
            f.collapsed = false;
            expanded += 1;
        }
    }
    expanded
}

/// Transfers collapsed flags from `previous` onto `updated` by matching
/// `(start_line, kind)` pairs.
pub fn preserve_collapsed_states(previous: &[FoldRegion], updated: &mut [FoldRegion]) {
    for u in updated {
        if let Some(prev) = previous
            .iter()
            .find(|p| p.collapsed && p.start_line == u.start_line && p.kind == u.kind)
        {
            u.collapsed = prev.collapsed;
        }
    }
}

/// Returns `true` if `line` is hidden inside any collapsed fold region.
pub fn is_line_folded(folds: &[FoldRegion], line: usize) -> bool {
    folds
        .iter()
        .any(|f| f.collapsed && f.is_valid() && f.contains_body_line(line))
}

// ---------------------------------------------------------------------------
// Gutter layout & palette
// ---------------------------------------------------------------------------

/// Controls how line numbers are displayed in the gutter.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LineNumberMode {
    /// Standard 1-based absolute line numbers (`1, 2, 3, ...`).
    #[default]
    Absolute,
    /// Relative distance from the active cursor line (`0` on cursor line).
    Relative,
    /// Absolute number on the active cursor line, relative distance elsewhere.
    Hybrid,
}

/// Logical interactive column inside the editor gutter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GutterHitZone {
    /// Thin VCS diff bar strip.
    Diff,
    /// Breakpoint and diagnostic icon column.
    Sign,
    /// Line-number column.
    LineNumber,
    /// Code-folding chevron column.
    Fold,
}

/// Result of hit-testing a screen coordinate against a [`GutterLayout`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GutterHitResult {
    /// 0-based visual row inside the visible line map.
    pub visual_row: usize,
    /// 0-based document line corresponding to `visual_row`.
    pub doc_line: usize,
    /// Gutter sub-column hit by the pointer.
    pub zone: GutterHitZone,
}

/// Color palette for gutter chrome, line numbers, diagnostics, breakpoints,
/// diff bars, and fold guides.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GutterPalette {
    pub background: u32,
    pub active_line_bg: u32,
    pub border: u32,
    pub line_number: u32,
    pub line_number_active: u32,
    pub fold_chevron: u32,
    pub fold_chevron_collapsed: u32,
    pub fold_guide: u32,
    pub fold_guide_active: u32,
    pub diff_added: u32,
    pub diff_modified: u32,
    pub diff_deleted: u32,
    pub error: u32,
    pub warning: u32,
    pub info: u32,
    pub hint: u32,
    pub bp_active: u32,
    pub bp_disabled: u32,
    pub bp_conditional: u32,
    pub bp_logpoint: u32,
    pub bp_unverified: u32,
}

impl Default for GutterPalette {
    #[inline]
    fn default() -> Self {
        Self::dark()
    }
}

impl GutterPalette {
    /// Default dark editor gutter palette.
    pub const fn dark() -> Self {
        Self {
            background: im_col32(28, 30, 36, 255),
            active_line_bg: im_col32(42, 46, 56, 255),
            border: im_col32(55, 60, 72, 255),
            line_number: im_col32(118, 126, 142, 255),
            line_number_active: im_col32(220, 226, 236, 255),
            fold_chevron: im_col32(138, 146, 162, 220),
            fold_chevron_collapsed: im_col32(205, 212, 226, 255),
            fold_guide: im_col32(68, 74, 88, 180),
            fold_guide_active: im_col32(126, 144, 178, 255),
            diff_added: DiffLineKind::Added.default_color(),
            diff_modified: DiffLineKind::Modified.default_color(),
            diff_deleted: DiffLineKind::DeletedAbove.default_color(),
            error: DiagnosticSeverity::Error.default_color(),
            warning: DiagnosticSeverity::Warning.default_color(),
            info: DiagnosticSeverity::Info.default_color(),
            hint: DiagnosticSeverity::Hint.default_color(),
            bp_active: BreakpointState::Active.default_color(),
            bp_disabled: BreakpointState::Disabled.default_color(),
            bp_conditional: BreakpointState::Conditional.default_color(),
            bp_logpoint: BreakpointState::Logpoint.default_color(),
            bp_unverified: BreakpointState::Unverified.default_color(),
        }
    }

    /// Default light editor gutter palette.
    pub const fn light() -> Self {
        Self {
            background: im_col32(243, 244, 247, 255),
            active_line_bg: im_col32(228, 233, 242, 255),
            border: im_col32(208, 212, 222, 255),
            line_number: im_col32(120, 128, 142, 255),
            line_number_active: im_col32(34, 38, 48, 255),
            fold_chevron: im_col32(115, 122, 138, 220),
            fold_chevron_collapsed: im_col32(45, 52, 66, 255),
            fold_guide: im_col32(198, 204, 216, 200),
            fold_guide_active: im_col32(95, 118, 158, 255),
            diff_added: DiffLineKind::Added.default_light_color(),
            diff_modified: DiffLineKind::Modified.default_light_color(),
            diff_deleted: DiffLineKind::DeletedAbove.default_light_color(),
            error: DiagnosticSeverity::Error.default_light_color(),
            warning: DiagnosticSeverity::Warning.default_light_color(),
            info: DiagnosticSeverity::Info.default_light_color(),
            hint: DiagnosticSeverity::Hint.default_light_color(),
            bp_active: im_col32(205, 38, 38, 255),
            bp_disabled: im_col32(138, 142, 152, 200),
            bp_conditional: im_col32(200, 98, 15, 255),
            bp_logpoint: im_col32(112, 72, 196, 255),
            bp_unverified: im_col32(132, 136, 146, 220),
        }
    }

    /// Resolves the color for a diagnostic severity.
    #[inline]
    pub const fn severity_color(&self, severity: DiagnosticSeverity) -> u32 {
        match severity {
            DiagnosticSeverity::Error => self.error,
            DiagnosticSeverity::Warning => self.warning,
            DiagnosticSeverity::Info => self.info,
            DiagnosticSeverity::Hint => self.hint,
        }
    }

    /// Resolves the color for a breakpoint state.
    #[inline]
    pub const fn breakpoint_color(&self, state: BreakpointState) -> u32 {
        match state {
            BreakpointState::Active => self.bp_active,
            BreakpointState::Disabled => self.bp_disabled,
            BreakpointState::Conditional => self.bp_conditional,
            BreakpointState::Logpoint => self.bp_logpoint,
            BreakpointState::Unverified => self.bp_unverified,
        }
    }

    /// Resolves the color for a diff line marker.
    #[inline]
    pub const fn diff_color(&self, kind: DiffLineKind) -> u32 {
        match kind {
            DiffLineKind::Unchanged => im_col32(0, 0, 0, 0),
            DiffLineKind::Added => self.diff_added,
            DiffLineKind::Modified => self.diff_modified,
            DiffLineKind::DeletedAbove | DiffLineKind::DeletedBelow => self.diff_deleted,
        }
    }
}

/// Counts decimal digits required to display `total_lines` (minimum `min_digits`).
#[inline]
pub fn compute_digit_count(total_lines: usize, min_digits: usize) -> usize {
    let mut n = total_lines.max(1);
    let mut digits = 0usize;
    while n > 0 {
        digits += 1;
        n /= 10;
    }
    digits.max(min_digits.max(1))
}

/// Formats a non-negative integer into a caller-provided stack buffer with zero
/// heap allocation, returning the formatted UTF-8 slice.
pub fn format_line_number<'a>(number: usize, buf: &'a mut [u8; 20]) -> &'a str {
    if number == 0 {
        buf[19] = b'0';
        return "0";
    }
    let mut n = number;
    let mut pos = buf.len();
    while n > 0 && pos > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    // Safety-free conversion: all written bytes are ASCII digits.
    core::str::from_utf8(&buf[pos..]).unwrap_or("0")
}

/// Geometry descriptor for the editor gutter columns:
/// `[diff] [sign (breakpoints/diagnostics)] [line numbers] [fold chevrons] | text`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GutterLayout {
    pub show_diff: bool,
    pub show_sign: bool,
    pub show_line_numbers: bool,
    pub show_folds: bool,
    pub line_number_mode: LineNumberMode,
    pub diff_width: f32,
    pub sign_width: f32,
    pub line_number_pad_left: f32,
    pub line_number_pad_right: f32,
    pub line_number_width: f32,
    pub fold_width: f32,
    pub right_gap: f32,
    pub min_digits: usize,
    pub line_height: f32,
    pub diff_x: f32,
    pub sign_x: f32,
    pub line_number_x: f32,
    pub fold_x: f32,
    pub total_width: f32,
}

impl Default for GutterLayout {
    fn default() -> Self {
        Self::compute(100, 7.5, 16.0)
    }
}

impl GutterLayout {
    /// Builds a default layout sized for `total_lines`, monospace glyph advance
    /// `digit_width`, and row height `line_height`.
    pub fn compute(total_lines: usize, digit_width: f32, line_height: f32) -> Self {
        let mut layout = Self {
            show_diff: true,
            show_sign: true,
            show_line_numbers: true,
            show_folds: true,
            line_number_mode: LineNumberMode::Absolute,
            diff_width: 4.0,
            sign_width: 18.0,
            line_number_pad_left: 6.0,
            line_number_pad_right: 6.0,
            line_number_width: 0.0,
            fold_width: 16.0,
            right_gap: 6.0,
            min_digits: 3,
            line_height: line_height.max(1.0),
            diff_x: 0.0,
            sign_x: 0.0,
            line_number_x: 0.0,
            fold_x: 0.0,
            total_width: 0.0,
        };
        layout.recompute(total_lines, digit_width);
        layout
    }

    /// Recomputes column offsets and `total_width` after toggling columns or
    /// changing line count / font metrics.
    pub fn recompute(&mut self, total_lines: usize, digit_width: f32) {
        let dw = digit_width.max(1.0);
        let digits = compute_digit_count(total_lines, self.min_digits);
        let mut x = 0.0_f32;

        self.diff_x = x;
        if self.show_diff {
            x += self.diff_width.max(0.0);
        }

        self.sign_x = x;
        if self.show_sign {
            x += self.sign_width.max(0.0);
        }

        self.line_number_x = x;
        if self.show_line_numbers {
            self.line_number_width =
                self.line_number_pad_left.max(0.0) + digits as f32 * dw + self.line_number_pad_right.max(0.0);
            x += self.line_number_width;
        } else {
            self.line_number_width = 0.0;
        }

        self.fold_x = x;
        if self.show_folds {
            x += self.fold_width.max(0.0);
        }

        self.total_width = x;
    }

    /// X coordinate where code text begins relative to the gutter origin.
    #[inline]
    pub fn text_origin_x(&self, gutter_origin_x: f32) -> f32 {
        gutter_origin_x + self.total_width + self.right_gap.max(0.0)
    }

    /// Full bounding rectangle of the gutter panel.
    #[inline]
    pub fn total_rect(&self, origin: Vec2, height: f32) -> Rect {
        Rect {
            min: origin,
            max: Vec2::new(origin.x + self.total_width, origin.y + height.max(0.0)),
        }
    }

    /// Returns the horizontal span `[min_x, max_x]` (local to gutter origin) of
    /// a given [`GutterHitZone`], or `None` if that column is hidden.
    pub fn column_span(&self, zone: GutterHitZone) -> Option<(f32, f32)> {
        match zone {
            GutterHitZone::Diff if self.show_diff && self.diff_width > 0.0 => {
                Some((self.diff_x, self.diff_x + self.diff_width))
            }
            GutterHitZone::Sign if self.show_sign && self.sign_width > 0.0 => {
                Some((self.sign_x, self.sign_x + self.sign_width))
            }
            GutterHitZone::LineNumber
                if self.show_line_numbers && self.line_number_width > 0.0 =>
            {
                Some((self.line_number_x, self.line_number_x + self.line_number_width))
            }
            GutterHitZone::Fold if self.show_folds && self.fold_width > 0.0 => {
                Some((self.fold_x, self.fold_x + self.fold_width))
            }
            _ => None,
        }
    }

    /// Computes the display number string value for `doc_line` according to
    /// [`Self::line_number_mode`] and `active_line`.
    #[inline]
    pub const fn display_line_number(&self, doc_line: usize, active_line: Option<usize>) -> usize {
        match (self.line_number_mode, active_line) {
            (LineNumberMode::Absolute, _) | (_, None) => doc_line + 1,
            (LineNumberMode::Relative, Some(active)) => doc_line.abs_diff(active),
            (LineNumberMode::Hybrid, Some(active)) => {
                if doc_line == active {
                    doc_line + 1
                } else {
                    doc_line.abs_diff(active)
                }
            }
        }
    }

    /// Hit-tests screen position `pos` against the gutter columns and visible
    /// line map.
    pub fn hit_test(
        &self,
        pos: Vec2,
        origin: Vec2,
        viewport_height: f32,
        scroll_y: f32,
        visible_lines: &[usize],
    ) -> Option<GutterHitResult> {
        if visible_lines.is_empty() || self.line_height <= 0.0 || self.total_width <= 0.0 {
            return None;
        }
        let lx = pos.x - origin.x;
        let ly = pos.y - origin.y;
        if lx < 0.0 || lx >= self.total_width || ly < 0.0 || ly >= viewport_height {
            return None;
        }
        let zone = self.zone_at_local_x(lx)?;
        let content_y = ly + scroll_y.max(0.0);
        let visual_row = (content_y / self.line_height).floor() as usize;
        let doc_line = *visible_lines.get(visual_row)?;
        Some(GutterHitResult {
            visual_row,
            doc_line,
            zone,
        })
    }

    fn zone_at_local_x(&self, lx: f32) -> Option<GutterHitZone> {
        for zone in [
            GutterHitZone::Diff,
            GutterHitZone::Sign,
            GutterHitZone::LineNumber,
            GutterHitZone::Fold,
        ] {
            if let Some((x0, x1)) = self.column_span(zone)
                && lx >= x0
                && lx < x1
            {
                return Some(zone);
            }
        }
        None
    }
}

/// Statistics describing what [`draw_gutter`] emitted on a frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GutterDrawStats {
    pub lines_drawn: usize,
    pub diff_marks_drawn: usize,
    pub breakpoints_drawn: usize,
    pub diagnostic_icons_drawn: usize,
    pub fold_markers_drawn: usize,
    pub line_numbers_drawn: usize,
}

/// Optional borrowed inputs passed into [`draw_gutter`].
#[derive(Copy, Clone, Debug, Default)]
pub struct GutterData<'a> {
    /// Sorted or unsorted diagnostics.
    pub diagnostics: &'a [DiagnosticMarker],
    /// Optional indexed diagnostics for O(log N) per-line lookup.
    pub diagnostic_index: Option<&'a DiagnosticIndex>,
    /// Breakpoints anchored to 0-based document lines.
    pub breakpoints: &'a [BreakpointEntry],
    /// Per-document-line diff markers.
    pub diff_lines: &'a [DiffLineKind],
    /// Code-folding regions.
    pub folds: &'a [FoldRegion],
    /// 0-based active cursor line for highlighting and relative numbering.
    pub active_line: Option<usize>,
    /// 0-based hovered line (shows subtle fold chevron hints).
    pub hovered_line: Option<usize>,
}

impl<'a> GutterData<'a> {
    fn max_severity(&self, line: usize) -> Option<DiagnosticSeverity> {
        if let Some(idx) = self.diagnostic_index {
            idx.max_severity_on_line(line)
        } else {
            max_diagnostic_severity_on_line(self.diagnostics, line)
        }
    }
}

/// Renders the complete editor gutter (background, active-line band, diff bars,
/// breakpoints, diagnostic icons, right-aligned line numbers, fold chevrons,
/// fold scope guides, and divider border) into `draw_list`.
///
/// Only visible rows intersecting `[origin.y, origin.y + viewport_height]` are
/// emitted.
#[allow(clippy::too_many_arguments)]
pub fn draw_gutter(
    draw_list: &mut DrawList,
    atlas: &FontAtlas,
    layout: &GutterLayout,
    palette: &GutterPalette,
    origin: Vec2,
    viewport_height: f32,
    scroll_y: f32,
    visible_lines: &[usize],
    data: &GutterData<'_>,
) -> GutterDrawStats {
    let mut stats = GutterDrawStats::default();
    if layout.total_width <= 0.0 || viewport_height <= 0.0 || layout.line_height <= 0.0 {
        return stats;
    }

    let gutter_min = origin;
    let gutter_max = Vec2::new(origin.x + layout.total_width, origin.y + viewport_height);
    draw_list.push_clip_rect(gutter_min, gutter_max, true);

    // Background fill.
    draw_list.add_rect_filled(gutter_min, gutter_max, palette.background);

    // Visible row window.
    let scroll = scroll_y.max(0.0);
    let first_vis = (scroll / layout.line_height).floor() as usize;
    let max_vis = ((scroll + viewport_height) / layout.line_height).ceil() as usize + 1;
    let last_vis = max_vis.min(visible_lines.len());

    // Resolve hovered fold range for active guide highlighting.
    let hovered_fold = data
        .hovered_line
        .and_then(|ln| fold_header_at_line(data.folds, ln))
        .map(|i| &data.folds[i]);

    let mut num_buf = [0u8; 20];
    let digit_adv = atlas
        .glyph('0')
        .map_or(atlas.fallback_advance_x, |g| g.advance_x)
        .max(1.0);
    let text_y_offset = ((layout.line_height - atlas.font_size) * 0.5).floor();

    for (vis_row, &doc_line) in visible_lines.iter().enumerate().take(last_vis).skip(first_vis) {
        let row_y = (origin.y + vis_row as f32 * layout.line_height - scroll).floor();
        let row_y_end = row_y + layout.line_height;
        let row_center_y = row_y + layout.line_height * 0.5;
        stats.lines_drawn += 1;

        let is_active = data.active_line == Some(doc_line);
        if is_active && is_visible_col(palette.active_line_bg) {
            draw_list.add_rect_filled(
                Vec2::new(origin.x, row_y),
                Vec2::new(origin.x + layout.total_width, row_y_end),
                palette.active_line_bg,
            );
        }

        // 1. Diff strip.
        if layout.show_diff
            && let Some(&kind) = data.diff_lines.get(doc_line)
            && kind.is_changed()
        {
            let col = palette.diff_color(kind);
            if is_visible_col(col) {
                let x0 = origin.x + layout.diff_x;
                let w = layout.diff_width.max(2.0);
                match kind {
                    DiffLineKind::Added | DiffLineKind::Modified => {
                        draw_list.add_rect_filled(
                            Vec2::new(x0, row_y),
                            Vec2::new(x0 + w, row_y_end),
                            col,
                        );
                    }
                    DiffLineKind::DeletedAbove => {
                        let tri_h = (layout.line_height * 0.28).clamp(3.0, 6.0);
                        draw_list.add_triangle_filled(
                            Vec2::new(x0, row_y - tri_h * 0.5),
                            Vec2::new(x0 + w + 2.0, row_y),
                            Vec2::new(x0, row_y + tri_h * 0.5),
                            col,
                        );
                    }
                    DiffLineKind::DeletedBelow => {
                        let tri_h = (layout.line_height * 0.28).clamp(3.0, 6.0);
                        draw_list.add_triangle_filled(
                            Vec2::new(x0, row_y_end - tri_h * 0.5),
                            Vec2::new(x0 + w + 2.0, row_y_end),
                            Vec2::new(x0, row_y_end + tri_h * 0.5),
                            col,
                        );
                    }
                    DiffLineKind::Unchanged => {}
                }
                stats.diff_marks_drawn += 1;
            }
        }

        // 2. Sign column (breakpoints and diagnostic severity icons).
        if layout.show_sign {
            let sign_cx = origin.x + layout.sign_x + layout.sign_width * 0.5;
            let radius = (layout.sign_width.min(layout.line_height) * 0.30).clamp(2.5, 6.0);

            if let Some(bp) = find_breakpoint(data.breakpoints, doc_line) {
                draw_breakpoint_icon(
                    draw_list,
                    Vec2::new(sign_cx, row_center_y),
                    radius,
                    bp.state(),
                    palette,
                );
                stats.breakpoints_drawn += 1;
            } else if let Some(sev) = data.max_severity(doc_line) {
                draw_diagnostic_icon(
                    draw_list,
                    Vec2::new(sign_cx, row_center_y),
                    radius,
                    sev,
                    palette.severity_color(sev),
                );
                stats.diagnostic_icons_drawn += 1;
            }
        }

        // 3. Line numbers (right-aligned, zero-alloc stack formatting).
        if layout.show_line_numbers {
            let display_num = layout.display_line_number(doc_line, data.active_line);
            let text = format_line_number(display_num, &mut num_buf);
            let text_w = text.len() as f32 * digit_adv;
            let right_edge =
                origin.x + layout.line_number_x + layout.line_number_width - layout.line_number_pad_right;
            let tx = (right_edge - text_w).floor();
            let ty = row_y + text_y_offset;
            let col = if is_active {
                palette.line_number_active
            } else {
                palette.line_number
            };
            draw_list.add_text_with_atlas(atlas, Vec2::new(tx, ty), col, text);
            stats.line_numbers_drawn += 1;
        }

        // 4. Fold chevrons and vertical fold guide lines.
        if layout.show_folds {
            let fold_cx = origin.x + layout.fold_x + layout.fold_width * 0.5;
            if let Some(fold_idx) = fold_header_at_line(data.folds, doc_line) {
                let fold = &data.folds[fold_idx];
                let col = if fold.collapsed {
                    palette.fold_chevron_collapsed
                } else {
                    palette.fold_chevron
                };
                let half = (layout.fold_width.min(layout.line_height) * 0.24).clamp(2.5, 4.5);
                draw_fold_chevron(draw_list, Vec2::new(fold_cx, row_center_y), half, fold.collapsed, col);
                stats.fold_markers_drawn += 1;
            } else if let Some(active_fold) = hovered_fold
                && active_fold.contains_body_line(doc_line)
                && !active_fold.collapsed
            {
                let guide_col = palette.fold_guide_active;
                if doc_line == active_fold.end_line {
                    draw_list.add_line(
                        Vec2::new(fold_cx, row_y),
                        Vec2::new(fold_cx, row_center_y),
                        guide_col,
                        1.0,
                    );
                    draw_list.add_line(
                        Vec2::new(fold_cx, row_center_y),
                        Vec2::new(fold_cx + layout.fold_width * 0.28, row_center_y),
                        guide_col,
                        1.0,
                    );
                } else {
                    draw_list.add_line(
                        Vec2::new(fold_cx, row_y),
                        Vec2::new(fold_cx, row_y_end),
                        guide_col,
                        1.0,
                    );
                }
            }
        }
    }

    // Right separator border.
    if is_visible_col(palette.border) {
        let bx = (origin.x + layout.total_width - 1.0).floor();
        draw_list.add_line(
            Vec2::new(bx, origin.y),
            Vec2::new(bx, origin.y + viewport_height),
            palette.border,
            1.0,
        );
    }

    draw_list.pop_clip_rect();
    stats
}

fn draw_breakpoint_icon(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    state: BreakpointState,
    palette: &GutterPalette,
) {
    let col = palette.breakpoint_color(state);
    if !is_visible_col(col) {
        return;
    }
    match state {
        BreakpointState::Active => {
            draw_list.add_circle_filled_ex(center, radius, col, 12);
        }
        BreakpointState::Disabled | BreakpointState::Unverified => {
            draw_list.add_circle_ex(center, radius, col, 12, 1.5);
        }
        BreakpointState::Conditional => {
            draw_list.add_circle_filled_ex(center, radius, col, 12);
            let inner = (radius * 0.35).max(1.0);
            draw_list.add_circle_filled_ex(center, inner, palette.background, 8);
        }
        BreakpointState::Logpoint => {
            let pts = [
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x + radius, center.y),
                Vec2::new(center.x, center.y + radius),
                Vec2::new(center.x - radius, center.y),
            ];
            draw_list.add_convex_poly_filled(&pts, col);
        }
    }
}

fn draw_diagnostic_icon(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    severity: DiagnosticSeverity,
    col: u32,
) {
    if !is_visible_col(col) {
        return;
    }
    match severity {
        DiagnosticSeverity::Error => {
            draw_list.add_circle_filled_ex(center, radius, col, 12);
            let cross = radius * 0.45;
            let white = im_col32(255, 255, 255, 255);
            draw_list.add_line(
                Vec2::new(center.x - cross, center.y - cross),
                Vec2::new(center.x + cross, center.y + cross),
                white,
                1.2,
            );
            draw_list.add_line(
                Vec2::new(center.x + cross, center.y - cross),
                Vec2::new(center.x - cross, center.y + cross),
                white,
                1.2,
            );
        }
        DiagnosticSeverity::Warning => {
            draw_list.add_triangle_filled(
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x + radius, center.y + radius * 0.85),
                Vec2::new(center.x - radius, center.y + radius * 0.85),
                col,
            );
        }
        DiagnosticSeverity::Info => {
            draw_list.add_circle_ex(center, radius * 0.9, col, 12, 1.3);
            draw_list.add_circle_filled_ex(center, (radius * 0.32).max(1.0), col, 8);
        }
        DiagnosticSeverity::Hint => {
            draw_list.add_circle_filled_ex(center, (radius * 0.52).max(1.2), col, 8);
        }
    }
}

fn draw_fold_chevron(
    draw_list: &mut DrawList,
    center: Vec2,
    half: f32,
    collapsed: bool,
    col: u32,
) {
    if !is_visible_col(col) {
        return;
    }
    if collapsed {
        // Right-pointing triangle (▶).
        draw_list.add_triangle_filled(
            Vec2::new(center.x - half * 0.55, center.y - half),
            Vec2::new(center.x + half * 0.75, center.y),
            Vec2::new(center.x - half * 0.55, center.y + half),
            col,
        );
    } else {
        // Down-pointing triangle (▼).
        draw_list.add_triangle_filled(
            Vec2::new(center.x - half, center.y - half * 0.55),
            Vec2::new(center.x + half, center.y - half * 0.55),
            Vec2::new(center.x, center.y + half * 0.75),
            col,
        );
    }
}

// ---------------------------------------------------------------------------
// Squiggly / diagnostic underlines
// ---------------------------------------------------------------------------

/// Visual pattern for [`draw_squiggly_underline_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnderlinePattern {
    /// Smooth sinusoidal wave underline.
    #[default]
    Wave,
    /// Crisp triangular zigzag wave (classic IDE error underline).
    Zigzag,
    /// Repeating short dashes (subtle warnings/hints).
    Dashed,
    /// Repeating dots (style hints / unused symbols).
    Dotted,
    /// Straight solid underline.
    Solid,
}

/// Parameters controlling squiggly/diagnostic underline geometry.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SquiggleStyle {
    /// Pattern geometry.
    pub pattern: UnderlinePattern,
    /// Vertical peak-to-center amplitude in pixels.
    pub amplitude: f32,
    /// Horizontal wavelength / repeat period in pixels.
    pub wavelength: f32,
    /// Stroke thickness in pixels.
    pub thickness: f32,
    /// Horizontal phase offset in pixels.
    pub phase_offset: f32,
}

impl Default for SquiggleStyle {
    #[inline]
    fn default() -> Self {
        Self {
            pattern: UnderlinePattern::Zigzag,
            amplitude: 1.5,
            wavelength: 4.0,
            thickness: 1.1,
            phase_offset: 0.0,
        }
    }
}

impl SquiggleStyle {
    /// Returns a default underline style tailored to a [`DiagnosticSeverity`].
    #[inline]
    pub const fn for_severity(severity: DiagnosticSeverity) -> Self {
        match severity {
            DiagnosticSeverity::Error => Self {
                pattern: UnderlinePattern::Zigzag,
                amplitude: 1.6,
                wavelength: 4.0,
                thickness: 1.15,
                phase_offset: 0.0,
            },
            DiagnosticSeverity::Warning => Self {
                pattern: UnderlinePattern::Wave,
                amplitude: 1.4,
                wavelength: 5.0,
                thickness: 1.05,
                phase_offset: 0.0,
            },
            DiagnosticSeverity::Info => Self {
                pattern: UnderlinePattern::Dashed,
                amplitude: 0.0,
                wavelength: 5.0,
                thickness: 1.0,
                phase_offset: 0.0,
            },
            DiagnosticSeverity::Hint => Self {
                pattern: UnderlinePattern::Dotted,
                amplitude: 0.0,
                wavelength: 4.0,
                thickness: 1.0,
                phase_offset: 0.0,
            },
        }
    }
}

/// Draws a zigzag diagnostic squiggly underline spanning `[start_x, end_x]`
/// centered vertically at `baseline_y`.
///
/// Returns the number of polyline vertices (or segments for dashed/dotted)
/// emitted.
pub fn draw_squiggly_underline(
    draw_list: &mut DrawList,
    start_x: f32,
    end_x: f32,
    baseline_y: f32,
    col: u32,
) -> usize {
    draw_squiggly_underline_ex(
        draw_list,
        start_x,
        end_x,
        baseline_y,
        col,
        &SquiggleStyle::default(),
    )
}

/// Draws a configurable diagnostic underline (zigzag, sine wave, dashed,
/// dotted, or solid) spanning `[start_x, end_x]` at `baseline_y`.
pub fn draw_squiggly_underline_ex(
    draw_list: &mut DrawList,
    start_x: f32,
    end_x: f32,
    baseline_y: f32,
    col: u32,
    style: &SquiggleStyle,
) -> usize {
    if !is_visible_col(col)
        || !is_finite_f32(start_x)
        || !is_finite_f32(end_x)
        || !is_finite_f32(baseline_y)
        || end_x <= start_x
    {
        return 0;
    }

    let width = end_x - start_x;
    let thickness = style.thickness.max(0.5);
    let wavelength = style.wavelength.max(2.0);
    let amplitude = style.amplitude.max(0.0);

    match style.pattern {
        UnderlinePattern::Solid => {
            draw_list.add_line(
                Vec2::new(start_x, baseline_y),
                Vec2::new(end_x, baseline_y),
                col,
                thickness,
            );
            2
        }
        UnderlinePattern::Dashed => {
            let dash_len = (wavelength * 0.6).max(1.0);
            let mut x = start_x;
            let mut count = 0usize;
            while x < end_x {
                let seg_end = (x + dash_len).min(end_x);
                draw_list.add_line(
                    Vec2::new(x, baseline_y),
                    Vec2::new(seg_end, baseline_y),
                    col,
                    thickness,
                );
                count += 1;
                x += wavelength;
            }
            count
        }
        UnderlinePattern::Dotted => {
            let dot_r = (thickness * 0.65).clamp(0.75, 2.0);
            let mut x = start_x + dot_r;
            let mut count = 0usize;
            while x <= end_x {
                draw_list.add_circle_filled_ex(Vec2::new(x, baseline_y), dot_r, col, 6);
                count += 1;
                x += wavelength;
            }
            if count == 0 {
                draw_list.add_circle_filled_ex(
                    Vec2::new(start_x + width * 0.5, baseline_y),
                    dot_r,
                    col,
                    6,
                );
                count = 1;
            }
            count
        }
        UnderlinePattern::Zigzag => {
            let half_period = wavelength * 0.5;
            let tri_y = |x_pos: f32| -> f32 {
                let t = (x_pos - start_x) + style.phase_offset;
                let u = (t / wavelength).rem_euclid(1.0);
                let norm = if u < 0.5 {
                    u * 4.0 - 1.0
                } else {
                    3.0 - u * 4.0
                };
                baseline_y + norm * amplitude
            };
            let mut pts = Vec::with_capacity((width / half_period).ceil() as usize + 2);
            let mut x = start_x;
            while x < end_x {
                pts.push(Vec2::new(x, tri_y(x)));
                x += half_period;
            }
            pts.push(Vec2::new(end_x, tri_y(end_x)));
            draw_list.add_polyline(&pts, col, DrawFlags::NONE, thickness);
            pts.len()
        }
        UnderlinePattern::Wave => {
            let step_x = (wavelength * 0.25).max(1.0);
            let omega = core::f32::consts::TAU / wavelength;
            let mut pts = Vec::with_capacity((width / step_x).ceil() as usize + 2);
            let mut x = start_x;
            while x < end_x {
                let t = (x - start_x) + style.phase_offset;
                let y = baseline_y + (t * omega).sin() * amplitude;
                pts.push(Vec2::new(x, y));
                x += step_x;
            }
            let end_t = width + style.phase_offset;
            let end_y = baseline_y + (end_t * omega).sin() * amplitude;
            pts.push(Vec2::new(end_x, end_y));
            draw_list.add_polyline(&pts, col, DrawFlags::NONE, thickness);
            pts.len()
        }
    }
}

/// Renders squiggly underlines for all diagnostics located on `line`.
pub fn draw_diagnostic_squiggles_for_line(
    draw_list: &mut DrawList,
    diagnostics: &[DiagnosticMarker],
    line: usize,
    text_origin_x: f32,
    baseline_y: f32,
    char_width: f32,
    palette: &GutterPalette,
) -> usize {
    if char_width <= 0.0 || !is_finite_f32(char_width) {
        return 0;
    }
    let mut drawn = 0usize;
    for diag in diagnostics {
        if diag.line != line {
            continue;
        }
        let (c0, c1) = diag.effective_span();
        let x0 = text_origin_x + c0 as f32 * char_width;
        let x1 = text_origin_x + c1 as f32 * char_width;
        let col = palette.severity_color(diag.severity);
        let style = SquiggleStyle::for_severity(diag.severity);
        if draw_squiggly_underline_ex(draw_list, x0, x1, baseline_y, col, &style) > 0 {
            drawn += 1;
        }
    }
    drawn
}

// ---------------------------------------------------------------------------
// Indent guides
// ---------------------------------------------------------------------------

/// Visual and behavioral options for [`draw_indent_guides`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IndentGuideOptions {
    /// Spaces equivalent per tab stop (and per indent guide level).
    pub tab_width: usize,
    /// Stroke thickness of inactive indent guides.
    pub thickness: f32,
    /// Stroke thickness of the active enclosing indent scope guide.
    pub active_thickness: f32,
    /// Skip drawing the guide at column 0 (left margin).
    pub skip_level_zero: bool,
    /// Propagate indent level through blank/whitespace-only lines.
    pub bridge_blank_lines: bool,
    /// Maximum number of nested guide levels rendered per line.
    pub max_depth: usize,
    /// Highlight the enclosing block scope containing `active_line`.
    pub highlight_active_scope: bool,
}

impl Default for IndentGuideOptions {
    #[inline]
    fn default() -> Self {
        Self {
            tab_width: 4,
            thickness: 1.0,
            active_thickness: 1.25,
            skip_level_zero: false,
            bridge_blank_lines: true,
            max_depth: 32,
            highlight_active_scope: true,
        }
    }
}

/// A single vertical indent guide segment emitted by
/// [`collect_indent_guide_segments`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IndentGuideSegment {
    /// 0-based indent level (`1` = first indented column stop).
    pub level: usize,
    /// Visual starting row (inclusive).
    pub vis_row_start: usize,
    /// Visual ending row (exclusive).
    pub vis_row_end: usize,
    /// Screen-space X coordinate.
    pub x: f32,
    /// Screen-space top Y coordinate.
    pub y0: f32,
    /// Screen-space bottom Y coordinate.
    pub y1: f32,
    /// Whether this segment belongs to the active cursor's indent scope.
    pub is_active: bool,
}

/// Computes the visual leading column width of `line`, expanding `'\t'` to the
/// next multiple of `tab_width`. Returns `None` if `line` is empty or contains
/// only horizontal whitespace.
pub fn leading_whitespace_columns(line: &str, tab_width: usize) -> Option<usize> {
    let tw = tab_width.max(1);
    let mut cols = 0usize;
    for ch in line.chars() {
        match ch {
            ' ' => cols += 1,
            '\t' => {
                let rem = cols % tw;
                cols += tw - rem;
            }
            '\r' | '\n' => return None,
            _ => return Some(cols),
        }
    }
    None
}

/// Computes the integer indent level (`columns / tab_width`) of a line.
/// Blank lines return `None`.
pub fn compute_line_indent_level(line: &str, tab_width: usize) -> Option<usize> {
    let tw = tab_width.max(1);
    leading_whitespace_columns(line, tw).map(|cols| cols / tw)
}

/// Computes effective indent levels for every line in `lines`, optionally
/// bridging blank lines using the minimum of the nearest preceding and
/// following non-blank lines (matching VS Code / JetBrains indent guide rules).
pub fn compute_effective_indents(lines: &[&str], tab_width: usize, bridge_blank: bool) -> Vec<usize> {
    let tw = tab_width.max(1);
    let raw: Vec<Option<usize>> = lines
        .iter()
        .map(|l| compute_line_indent_level(l, tw))
        .collect();
    if !bridge_blank {
        return raw.into_iter().map(|v| v.unwrap_or(0)).collect();
    }

    let n = raw.len();
    let mut prev = vec![0usize; n];
    let mut last = 0usize;
    for i in 0..n {
        if let Some(lvl) = raw[i] {
            last = lvl;
            prev[i] = lvl;
        } else {
            prev[i] = last;
        }
    }

    let mut next = vec![0usize; n];
    let mut following = 0usize;
    for i in (0..n).rev() {
        if let Some(lvl) = raw[i] {
            following = lvl;
            next[i] = lvl;
        } else {
            next[i] = following;
        }
    }

    let mut result = Vec::with_capacity(n);
    for i in 0..n {
        if let Some(lvl) = raw[i] {
            result.push(lvl);
        } else {
            result.push(prev[i].min(next[i]));
        }
    }
    result
}

/// Finds the active indent scope `(level, start_doc_line, end_doc_line_exclusive)`
/// enclosing `active_line` based on `effective_indents`.
pub fn find_active_indent_scope(
    effective_indents: &[usize],
    active_line: usize,
) -> Option<(usize, usize, usize)> {
    let &lvl = effective_indents.get(active_line)?;
    if lvl == 0 {
        return None;
    }
    let mut start = active_line;
    while start > 0 && effective_indents[start - 1] >= lvl {
        start -= 1;
    }
    let mut end = active_line + 1;
    while end < effective_indents.len() && effective_indents[end] >= lvl {
        end += 1;
    }
    Some((lvl, start, end))
}

/// Collects merged vertical indent guide segments across `visible_lines`.
#[allow(clippy::too_many_arguments)]
pub fn collect_indent_guide_segments(
    lines: &[&str],
    visible_lines: &[usize],
    origin: Vec2,
    char_width: f32,
    line_height: f32,
    active_line: Option<usize>,
    options: &IndentGuideOptions,
) -> Vec<IndentGuideSegment> {
    if lines.is_empty()
        || visible_lines.is_empty()
        || char_width <= 0.0
        || line_height <= 0.0
        || options.tab_width == 0
    {
        return Vec::new();
    }

    let effective = compute_effective_indents(lines, options.tab_width, options.bridge_blank_lines);
    let active_scope = if options.highlight_active_scope {
        active_line.and_then(|ln| find_active_indent_scope(&effective, ln))
    } else {
        None
    };

    let min_level = if options.skip_level_zero { 2 } else { 1 };
    let max_level_seen = visible_lines
        .iter()
        .filter_map(|&doc_ln| effective.get(doc_ln).copied())
        .max()
        .unwrap_or(0)
        .min(options.max_depth);

    let mut segments = Vec::new();
    if max_level_seen < min_level {
        return segments;
    }

    for level in min_level..=max_level_seen {
        let col_offset = (level - 1) * options.tab_width;
        let x = (origin.x + col_offset as f32 * char_width).floor();

        let mut run_start: Option<usize> = None;
        let mut run_active = false;

        for (vis_row, &doc_ln) in visible_lines.iter().enumerate() {
            let eff = effective.get(doc_ln).copied().unwrap_or(0);
            let present = eff >= level;
            let is_active = active_scope.is_some_and(|(scope_lvl, s, e)| {
                level == scope_lvl && doc_ln >= s && doc_ln < e
            });

            match run_start {
                None if present => {
                    run_start = Some(vis_row);
                    run_active = is_active;
                }
                Some(rs) if !present => {
                    segments.push(IndentGuideSegment {
                        level,
                        vis_row_start: rs,
                        vis_row_end: vis_row,
                        x,
                        y0: origin.y + rs as f32 * line_height,
                        y1: origin.y + vis_row as f32 * line_height,
                        is_active: run_active,
                    });
                    run_start = None;
                }
                Some(rs) if is_active != run_active => {
                    segments.push(IndentGuideSegment {
                        level,
                        vis_row_start: rs,
                        vis_row_end: vis_row,
                        x,
                        y0: origin.y + rs as f32 * line_height,
                        y1: origin.y + vis_row as f32 * line_height,
                        is_active: run_active,
                    });
                    run_start = Some(vis_row);
                    run_active = is_active;
                }
                _ => {}
            }
        }

        if let Some(rs) = run_start {
            let end_row = visible_lines.len();
            segments.push(IndentGuideSegment {
                level,
                vis_row_start: rs,
                vis_row_end: end_row,
                x,
                y0: origin.y + rs as f32 * line_height,
                y1: origin.y + end_row as f32 * line_height,
                is_active: run_active,
            });
        }
    }

    segments
}

/// Renders vertical indent guides into `draw_list` for all lines in
/// `visible_lines`. Returns the number of vertical guide segments emitted.
#[allow(clippy::too_many_arguments)]
pub fn draw_indent_guides(
    draw_list: &mut DrawList,
    lines: &[&str],
    visible_lines: &[usize],
    origin: Vec2,
    char_width: f32,
    line_height: f32,
    col: u32,
    active_col: u32,
    active_line: Option<usize>,
    options: &IndentGuideOptions,
) -> usize {
    if !is_visible_col(col) && !is_visible_col(active_col) {
        return 0;
    }
    let segments = collect_indent_guide_segments(
        lines,
        visible_lines,
        origin,
        char_width,
        line_height,
        active_line,
        options,
    );
    let mut emitted = 0usize;
    for seg in segments {
        let (c, t) = if seg.is_active {
            (active_col, options.active_thickness.max(0.5))
        } else {
            (col, options.thickness.max(0.5))
        };
        if is_visible_col(c) {
            draw_list.add_line(Vec2::new(seg.x, seg.y0), Vec2::new(seg.x, seg.y1), c, t);
            emitted += 1;
        }
    }
    emitted
}

/// Renders dimmed translucent background tint strips across visible lines that
/// carry diagnostics. Returns the number of tinted rows emitted.
pub fn draw_diagnostic_line_highlights(
    draw_list: &mut DrawList,
    diagnostics: &[DiagnosticMarker],
    visible_lines: &[usize],
    origin: Vec2,
    row_width: f32,
    line_height: f32,
    scroll_y: f32,
    viewport_height: f32,
    alpha_scale: f32,
) -> usize {
    if diagnostics.is_empty() || row_width <= 0.0 || line_height <= 0.0 || viewport_height <= 0.0 {
        return 0;
    }
    let scroll = scroll_y.max(0.0);
    let first_vis = (scroll / line_height).floor() as usize;
    let last_vis = (((scroll + viewport_height) / line_height).ceil() as usize + 1)
        .min(visible_lines.len());
    let mut count = 0usize;
    for (vis_row, &doc_line) in visible_lines.iter().enumerate().take(last_vis).skip(first_vis) {
        if let Some(sev) = max_diagnostic_severity_on_line(diagnostics, doc_line) {
            let tint = scale_alpha(sev.default_bg_tint(), alpha_scale);
            if is_visible_col(tint) {
                let y0 = (origin.y + vis_row as f32 * line_height - scroll).floor();
                draw_list.add_rect_filled(
                    Vec2::new(origin.x, y0),
                    Vec2::new(origin.x + row_width, y0 + line_height),
                    tint,
                );
                count += 1;
            }
        }
    }
    count
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;

    fn assert_draw_list_valid(list: &DrawList) {
        for v in &list.vtx_buffer {
            assert!(v.pos[0].is_finite(), "vertex x must be finite");
            assert!(v.pos[1].is_finite(), "vertex y must be finite");
            assert!(v.uv[0].is_finite(), "vertex u must be finite");
            assert!(v.uv[1].is_finite(), "vertex v must be finite");
        }
        for cmd in &list.cmd_buffer {
            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &list.idx_buffer[start..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    fn make_digit_atlas() -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.font_size = 13.0;
        atlas.fallback_advance_x = 8.0;
        for ch in '0'..='9' {
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: 8.0,
                    x0: 0.0,
                    y0: 0.0,
                    x1: 7.0,
                    y1: 11.0,
                    u0: 0.0,
                    v0: 0.0,
                    u1: 0.5,
                    v1: 0.5,
                },
            );
        }
        atlas
    }

    // -- Diagnostics --------------------------------------------------------

    #[test]
    fn diagnostic_severity_ordering_and_metadata() {
        assert!(DiagnosticSeverity::Hint < DiagnosticSeverity::Info);
        assert!(DiagnosticSeverity::Info < DiagnosticSeverity::Warning);
        assert!(DiagnosticSeverity::Warning < DiagnosticSeverity::Error);
        assert!(DiagnosticSeverity::Error.is_error());
        assert!(!DiagnosticSeverity::Warning.is_error());
        assert!(DiagnosticSeverity::Warning.is_at_least(DiagnosticSeverity::Info));
        assert!(!DiagnosticSeverity::Hint.is_at_least(DiagnosticSeverity::Warning));

        for sev in DiagnosticSeverity::ALL {
            assert!(!sev.label().is_empty());
            assert_eq!(sev.short_tag().len(), 1);
            assert!(is_visible_col(sev.default_color()));
            assert!(is_visible_col(sev.default_light_color()));
            assert!(is_visible_col(sev.default_bg_tint()));
        }
    }

    #[test]
    fn diagnostic_marker_span_and_summary() {
        let point = DiagnosticMarker::error(5, 3, 3, "unexpected token")
            .with_code("E0001")
            .with_source("rustc");
        assert!(point.is_point());
        assert_eq!(point.effective_span(), (3, 4));
        assert!(point.contains_pos(5, 3));
        assert!(!point.contains_pos(5, 4));
        assert!(!point.contains_pos(4, 3));
        assert_eq!(
            point.format_summary(),
            "error[E0001] (rustc): unexpected token"
        );

        let range = DiagnosticMarker::warning(2, 4, 9, "unused");
        assert!(!range.is_point());
        assert!(range.contains_pos(2, 4));
        assert!(range.contains_pos(2, 8));
        assert!(!range.contains_pos(2, 9));
    }

    #[test]
    fn diagnostic_index_lookup_navigation_and_shift() {
        let mut idx = DiagnosticIndex::from_markers(vec![
            DiagnosticMarker::warning(10, 2, 6, "warn 10"),
            DiagnosticMarker::error(2, 5, 8, "err 2"),
            DiagnosticMarker::hint(2, 1, 3, "hint 2"),
            DiagnosticMarker::info(2, 5, 7, "info 2"),
            DiagnosticMarker::error(7, 0, 1, "err 7"),
        ]);

        assert_eq!(idx.len(), 5);
        assert_eq!(
            idx.counts(),
            DiagnosticCounts {
                errors: 2,
                warnings: 1,
                infos: 1,
                hints: 1,
            }
        );
        assert_eq!(
            idx.max_severity_on_line(2),
            Some(DiagnosticSeverity::Error)
        );
        assert_eq!(idx.max_severity_on_line(5), None);
        assert_eq!(idx.on_line(2).len(), 3);
        // Same (line, col_start) orders Error ahead of Info.
        assert_eq!(idx.on_line(2)[1].severity, DiagnosticSeverity::Error);
        assert_eq!(idx.on_line(2)[2].severity, DiagnosticSeverity::Info);

        assert_eq!(idx.in_line_range(2, 8).len(), 4);
        assert_eq!(idx.in_line_range(8, 2).len(), 0);
        assert_eq!(idx.at_position(2, 6).len(), 2);

        // Next / prev with severity filter and wrap-around.
        let next_err = idx.next_from(2, 5, DiagnosticSeverity::Error, true).unwrap();
        assert_eq!(next_err.line, 7);
        let wrapped_err = idx.next_from(9, 0, DiagnosticSeverity::Error, true).unwrap();
        assert_eq!(wrapped_err.line, 2);
        assert!(idx.next_from(9, 0, DiagnosticSeverity::Error, false).is_none());

        let prev_err = idx.prev_from(7, 0, DiagnosticSeverity::Error, true).unwrap();
        assert_eq!(prev_err.line, 2);
        let wrapped_prev = idx.prev_from(1, 0, DiagnosticSeverity::Error, true).unwrap();
        assert_eq!(wrapped_prev.line, 7);

        // Insert lines at line 5 -> shifts 7 and 10 down by 3.
        idx.shift_lines(5, 3);
        assert!(idx.on_line(7).is_empty());
        assert_eq!(idx.on_line(10).len(), 1);
        assert_eq!(idx.on_line(13).len(), 1);

        // Delete lines [8, 11) -> drops line 10, shifts line 13 back to 10.
        idx.shift_lines(8, -3);
        assert_eq!(idx.len(), 4);
        assert_eq!(idx.on_line(10).len(), 1);
        assert_eq!(idx.counts().errors, 1);

        // Remove all diagnostics on line 2.
        assert_eq!(idx.remove_line(2), 3);
        assert_eq!(idx.len(), 1);
        assert_eq!(idx.counts().max_severity(), Some(DiagnosticSeverity::Warning));
    }

    // -- Breakpoints --------------------------------------------------------

    #[test]
    fn breakpoint_states_and_list_operations() {
        let mut active = BreakpointEntry::new(4);
        assert_eq!(active.state(), BreakpointState::Active);
        assert!(!active.toggle_enabled());
        assert_eq!(active.state(), BreakpointState::Disabled);

        let cond = BreakpointEntry::conditional(1, "x > 10");
        assert_eq!(cond.state(), BreakpointState::Conditional);

        let log = BreakpointEntry::logpoint(2, "val = {x}");
        assert_eq!(log.state(), BreakpointState::Logpoint);

        let unv = BreakpointEntry::new(3).with_verified(false);
        assert_eq!(unv.state(), BreakpointState::Unverified);

        let mut list = BreakpointList::new();
        assert!(list.toggle(10));
        assert!(list.toggle(2));
        assert_eq!(list.as_slice()[0].line, 2);
        assert_eq!(list.as_slice()[1].line, 10);
        assert_eq!(list.enabled_count(), 2);

        assert_eq!(list.toggle_enabled(10), Some(false));
        assert_eq!(list.enabled_count(), 1);

        list.set(BreakpointEntry::conditional(5, "i == 0"));
        assert_eq!(list.len(), 3);
        list.shift_lines(4, 2);
        assert!(list.get(5).is_none());
        assert!(list.get(7).is_some());
        assert!(list.get(12).is_some());

        list.shift_lines(6, -3); // deletes [6, 9) -> drops 7, shifts 12 -> 9
        assert!(list.get(7).is_none());
        assert!(list.get(9).is_some());
        assert!(!list.toggle(2));
        assert_eq!(list.len(), 1);
    }

    // -- Diff markers -------------------------------------------------------

    #[test]
    fn diff_hunks_and_navigation() {
        let marks = [
            DiffLineKind::Unchanged,
            DiffLineKind::Added,
            DiffLineKind::Added,
            DiffLineKind::Modified,
            DiffLineKind::Unchanged,
            DiffLineKind::DeletedAbove,
            DiffLineKind::Unchanged,
            DiffLineKind::DeletedBelow,
        ];
        let hunks = diff_hunk_ranges(&marks);
        assert_eq!(hunks.len(), 4);
        assert_eq!(hunks[0], DiffHunk { start_line: 1, end_line: 3, kind: DiffLineKind::Added });
        assert_eq!(hunks[1], DiffHunk { start_line: 3, end_line: 4, kind: DiffLineKind::Modified });
        assert_eq!(hunks[2], DiffHunk { start_line: 5, end_line: 6, kind: DiffLineKind::DeletedAbove });
        assert_eq!(hunks[3], DiffHunk { start_line: 7, end_line: 8, kind: DiffLineKind::DeletedBelow });

        assert_eq!(next_diff_hunk_line(&marks, 0, false), Some(1));
        assert_eq!(next_diff_hunk_line(&marks, 1, false), Some(3));
        assert_eq!(next_diff_hunk_line(&marks, 7, true), Some(1));
        assert_eq!(next_diff_hunk_line(&marks, 7, false), None);

        assert_eq!(prev_diff_hunk_line(&marks, 6, false), Some(5));
        assert_eq!(prev_diff_hunk_line(&marks, 1, true), Some(7));
        assert_eq!(prev_diff_hunk_line(&marks, 1, false), None);
    }

    // -- Code folding & visible line map ------------------------------------

    #[test]
    fn compute_brace_folds_handles_nesting_comments_strings_and_lifetimes() {
        let src = [
            "fn demo<'a>(x: &'a str) {",       // 0: open brace
            "    let s = \"not a { brace\";",   // 1: string brace ignored
            "    let c = '}';",                 // 2: char brace ignored
            "    let raw = r#\"{ ignored }\"#;", // 3: raw string ignored
            "    // { comment brace",           // 4: line comment ignored
            "    /* multi",                     // 5: block comment open
            "       comment { ignored }",       // 6
            "    */",                           // 7: block comment close
            "    if x.is_empty() {",            // 8: nested open brace
            "        return;",                  // 9
            "    }",                            // 10: nested close brace
            "    let same = { 1 + 2 };",        // 11: single-line ignored
            "}",                                // 12: outer close brace
        ];

        let folds = compute_brace_folds(&src);
        assert_eq!(folds.len(), 3);

        // Outer function fold.
        assert_eq!(folds[0].start_line, 0);
        assert_eq!(folds[0].end_line, 12);
        assert_eq!(folds[0].depth, 0);
        assert_eq!(folds[0].kind, FoldKind::Brace);

        // Multi-line block comment fold.
        assert_eq!(folds[1].start_line, 5);
        assert_eq!(folds[1].end_line, 7);
        assert_eq!(folds[1].depth, 1);
        assert_eq!(folds[1].kind, FoldKind::Comment);

        // Nested `if` fold.
        assert_eq!(folds[2].start_line, 8);
        assert_eq!(folds[2].end_line, 10);
        assert_eq!(folds[2].depth, 1);
        assert_eq!(folds[2].kind, FoldKind::Brace);
    }

    #[test]
    fn compute_brace_folds_regions_and_brackets() {
        let src = [
            "// #region Helpers", // 0
            "let arr = [",        // 1
            "    1,",             // 2
            "    2,",             // 3
            "];",                 // 4
            "// #endregion",      // 5
        ];
        let opts = BraceFoldOptions {
            fold_brackets: true,
            ..BraceFoldOptions::default()
        };
        let folds = compute_brace_folds_ex(&src, &opts);
        assert_eq!(folds.len(), 2);
        assert_eq!(folds[0].kind, FoldKind::Region);
        assert_eq!(folds[0].start_line, 0);
        assert_eq!(folds[0].end_line, 5);
        assert_eq!(folds[0].placeholder_text(), "Helpers");

        assert_eq!(folds[1].kind, FoldKind::Bracket);
        assert_eq!(folds[1].start_line, 1);
        assert_eq!(folds[1].end_line, 4);
        assert_eq!(folds[1].depth, 1);
    }

    #[test]
    fn compute_brace_folds_nested_rust_block_comments_and_utf8_chars() {
        let src = [
            "/* outer",               // 0
            "   /* inner */",         // 1
            "   still in comment {",  // 2
            "*/",                     // 3
            "fn pl() {",              // 4
            "    let ch = 'ą';",      // 5
            "    let brace = 'ł';",   // 6
            "}",                      // 7
        ];
        let folds = compute_brace_folds(&src);
        assert_eq!(folds.len(), 2);
        assert_eq!((folds[0].start_line, folds[0].end_line), (0, 3));
        assert_eq!(folds[0].kind, FoldKind::Comment);
        assert_eq!((folds[1].start_line, folds[1].end_line), (4, 7));
        assert_eq!(folds[1].kind, FoldKind::Brace);
    }

    #[test]
    fn visible_line_map_nested_collapse_and_expand() {
        let mut folds = vec![
            FoldRegion::with_kind(1, 7, FoldKind::Brace, 0),
            FoldRegion::with_kind(3, 5, FoldKind::Brace, 1),
            FoldRegion::with_kind(9, 10, FoldKind::Brace, 0),
        ];

        // Initially everything visible.
        assert_eq!(visible_line_map(12, &folds), (0..12).collect::<Vec<_>>());

        // Collapse inner region (3..=5).
        assert_eq!(toggle_fold_at_line(&mut folds, 3), Some(true));
        assert_eq!(
            visible_line_map(12, &folds),
            vec![0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
        );
        assert!(is_line_folded(&folds, 4));
        assert!(!is_line_folded(&folds, 3));

        // Collapse outer region (1..=7) -> hides inner header 3 as well.
        assert_eq!(toggle_fold_at_line(&mut folds, 1), Some(true));
        let vis = visible_line_map(12, &folds);
        assert_eq!(vis, vec![0, 1, 8, 9, 10, 11]);
        assert_eq!(doc_line_to_visible(8, &vis), Some(2));
        assert_eq!(doc_line_to_visible(4, &vis), None);
        assert_eq!(visible_to_doc_line(2, &vis), Some(8));
        assert_eq!(nearest_visible_row(4, &vis), Some(1));

        // Expand revealing line 4 expands both enclosing collapsed folds.
        assert_eq!(expand_folds_revealing_line(&mut folds, 4), 2);
        assert_eq!(visible_line_map(12, &folds), (0..12).collect::<Vec<_>>());

        // Collapse to depth >= 1 collapses only the nested region.
        collapse_folds_to_depth(&mut folds, 1);
        assert!(!folds[0].collapsed);
        assert!(folds[1].collapsed);
        assert!(!folds[2].collapsed);

        // Preserve collapsed state across recomputation.
        let mut refreshed = vec![
            FoldRegion::with_kind(1, 7, FoldKind::Brace, 0),
            FoldRegion::with_kind(3, 5, FoldKind::Brace, 1),
            FoldRegion::with_kind(9, 10, FoldKind::Brace, 0),
        ];
        preserve_collapsed_states(&folds, &mut refreshed);
        assert!(refreshed[1].collapsed);
        assert!(!refreshed[0].collapsed);

        // Collapse all / expand all.
        collapse_all_folds(&mut refreshed);
        assert_eq!(visible_line_map(12, &refreshed), vec![0, 1, 8, 9, 11]);
        expand_all_folds(&mut refreshed);
        assert_eq!(visible_line_map(12, &refreshed).len(), 12);
    }

    #[test]
    fn visible_line_map_handles_edge_and_malformed_folds() {
        assert!(visible_line_map(0, &[]).is_empty());
        let bad = vec![
            FoldRegion::new(5, 5),   // zero-span
            FoldRegion::new(8, 3),   // inverted
            FoldRegion::new(2, 999), // extends past EOF
        ];
        assert_eq!(visible_line_map(6, &bad), (0..6).collect::<Vec<_>>());
        let mut clamped = vec![FoldRegion::new(2, 999).set_collapsed(true)];
        assert_eq!(visible_line_map(5, &clamped), vec![0, 1, 2]);
        clamped.push(FoldRegion::new(10, 20).set_collapsed(true));
        assert_eq!(visible_line_map(5, &clamped), vec![0, 1, 2]);

        // Overlapping collapsed ranges merge cleanly without exposing hidden lines.
        let overlapping = vec![
            FoldRegion::new(1, 4).set_collapsed(true),
            FoldRegion::new(3, 7).set_collapsed(true),
        ];
        assert_eq!(visible_line_map(10, &overlapping), vec![0, 1, 8, 9]);

        // Adjacent collapsed ranges keep the second fold's header visible.
        let adjacent = vec![
            FoldRegion::new(1, 3).set_collapsed(true),
            FoldRegion::new(4, 6).set_collapsed(true),
        ];
        assert_eq!(visible_line_map(9, &adjacent), vec![0, 1, 4, 7, 8]);
    }

    // -- Gutter layout & hit testing ----------------------------------------

    #[test]
    fn gutter_layout_digits_modes_and_hit_testing() {
        assert_eq!(compute_digit_count(0, 3), 3);
        assert_eq!(compute_digit_count(99, 3), 3);
        assert_eq!(compute_digit_count(1000, 3), 4);
        assert_eq!(compute_digit_count(123456, 2), 6);

        let mut buf = [0u8; 20];
        assert_eq!(format_line_number(0, &mut buf), "0");
        assert_eq!(format_line_number(42, &mut buf), "42");
        assert_eq!(format_line_number(987654, &mut buf), "987654");

        let mut layout = GutterLayout::compute(2500, 8.0, 16.0);
        // 4 digits * 8 + 6 + 6 = 44
        assert_eq!(layout.line_number_width, 44.0);
        assert_eq!(layout.diff_x, 0.0);
        assert_eq!(layout.sign_x, 4.0);
        assert_eq!(layout.line_number_x, 22.0);
        assert_eq!(layout.fold_x, 66.0);
        assert_eq!(layout.total_width, 82.0);
        assert_eq!(layout.text_origin_x(10.0), 98.0);

        layout.line_number_mode = LineNumberMode::Hybrid;
        assert_eq!(layout.display_line_number(5, Some(5)), 6);
        assert_eq!(layout.display_line_number(3, Some(5)), 2);
        assert_eq!(layout.display_line_number(9, Some(5)), 4);

        let vis = vec![0, 1, 5, 6, 7];
        let origin = Vec2::new(10.0, 20.0);
        let hit_sign = layout
            .hit_test(Vec2::new(20.0, 55.0), origin, 200.0, 0.0, &vis)
            .unwrap();
        assert_eq!(hit_sign.zone, GutterHitZone::Sign);
        assert_eq!(hit_sign.visual_row, 2);
        assert_eq!(hit_sign.doc_line, 5);

        let hit_fold = layout
            .hit_test(Vec2::new(82.0, 22.0), origin, 200.0, 16.0, &vis)
            .unwrap();
        assert_eq!(hit_fold.zone, GutterHitZone::Fold);
        assert_eq!(hit_fold.visual_row, 1);
        assert_eq!(hit_fold.doc_line, 1);

        // Outside gutter returns None.
        assert!(
            layout
                .hit_test(Vec2::new(120.0, 30.0), origin, 200.0, 0.0, &vis)
                .is_none()
        );
    }

    // -- Geometry emission --------------------------------------------------

    #[test]
    fn draw_gutter_emits_valid_geometry_for_all_lanes() {
        let mut dl = DrawList::new();
        let atlas = make_digit_atlas();
        let layout = GutterLayout::compute(20, 8.0, 16.0);
        let palette = GutterPalette::dark();
        let vis: Vec<usize> = (0..10).collect();

        let diags = [
            DiagnosticMarker::error(1, 2, 6, "err"),
            DiagnosticMarker::warning(3, 0, 4, "warn"),
            DiagnosticMarker::info(4, 1, 3, "info"),
            DiagnosticMarker::hint(5, 0, 2, "hint"),
        ];
        let idx = DiagnosticIndex::from_markers(diags.to_vec());
        let bps = [
            BreakpointEntry::new(0),
            BreakpointEntry::disabled(2),
            BreakpointEntry::conditional(6, "ok"),
            BreakpointEntry::logpoint(7, "hi"),
            BreakpointEntry::new(1).with_verified(false), // overrides error icon on line 1
        ];
        let diffs = [
            DiffLineKind::Added,
            DiffLineKind::Modified,
            DiffLineKind::DeletedAbove,
            DiffLineKind::DeletedBelow,
            DiffLineKind::Unchanged,
        ];
        let folds = [
            FoldRegion::with_kind(0, 6, FoldKind::Brace, 0),
            FoldRegion::with_kind(8, 9, FoldKind::Brace, 0).set_collapsed(true),
        ];

        let data = GutterData {
            diagnostics: &diags,
            diagnostic_index: Some(&idx),
            breakpoints: &bps,
            diff_lines: &diffs,
            folds: &folds,
            active_line: Some(1),
            hovered_line: Some(0),
        };

        let stats = draw_gutter(
            &mut dl,
            &atlas,
            &layout,
            &palette,
            Vec2::new(12.0, 24.0),
            120.0,
            0.0,
            &vis,
            &data,
        );

        assert!(stats.lines_drawn > 0);
        assert_eq!(stats.diff_marks_drawn, 4);
        assert_eq!(stats.breakpoints_drawn, 5);
        // Line 1 has a breakpoint so only lines 3, 4, 5 draw diagnostic icons.
        assert_eq!(stats.diagnostic_icons_drawn, 3);
        // Viewport height 120px with 16px rows covers vis_row 0..9 (headers 0 and 8).
        assert_eq!(stats.fold_markers_drawn, 2);
        assert_eq!(stats.line_numbers_drawn, stats.lines_drawn);
        assert!(!dl.vtx_buffer.is_empty());
        assert!(!dl.idx_buffer.is_empty());
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn draw_squiggly_underline_patterns_emit_valid_geometry() {
        let col = DiagnosticSeverity::Error.default_color();
        for pattern in [
            UnderlinePattern::Zigzag,
            UnderlinePattern::Wave,
            UnderlinePattern::Dashed,
            UnderlinePattern::Dotted,
            UnderlinePattern::Solid,
        ] {
            let mut dl = DrawList::new();
            let style = SquiggleStyle {
                pattern,
                amplitude: 1.5,
                wavelength: 4.0,
                thickness: 1.0,
                phase_offset: 0.5,
            };
            let emitted = draw_squiggly_underline_ex(&mut dl, 10.0, 62.0, 30.0, col, &style);
            assert!(emitted > 0, "pattern {pattern:?} should emit geometry");
            assert!(!dl.vtx_buffer.is_empty());
            assert_draw_list_valid(&dl);
        }

        // Degenerate or invisible inputs emit nothing.
        let mut dl = DrawList::new();
        assert_eq!(draw_squiggly_underline(&mut dl, 50.0, 10.0, 20.0, col), 0);
        assert_eq!(
            draw_squiggly_underline(&mut dl, 10.0, 50.0, 20.0, im_col32(255, 0, 0, 0)),
            0
        );
        assert_eq!(
            draw_squiggly_underline(&mut dl, f32::NAN, 50.0, 20.0, col),
            0
        );
        assert!(dl.vtx_buffer.is_empty());

        // Per-line diagnostic squiggles helper.
        let diags = [
            DiagnosticMarker::error(2, 4, 10, "e"),
            DiagnosticMarker::warning(2, 12, 12, "w"),
            DiagnosticMarker::hint(3, 0, 3, "other line"),
        ];
        let drawn = draw_diagnostic_squiggles_for_line(
            &mut dl,
            &diags,
            2,
            100.0,
            40.0,
            7.5,
            &GutterPalette::dark(),
        );
        assert_eq!(drawn, 2);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn indent_guides_compute_and_draw_active_scope() {
        let lines = [
            "fn main() {",          // 0 -> lvl 0
            "    if true {",        // 1 -> lvl 1
            "        work();",      // 2 -> lvl 2
            "",                     // 3 -> blank, bridges lvl 2
            "        more();",      // 4 -> lvl 2
            "    }",                // 5 -> lvl 1
            "}",                    // 6 -> lvl 0
        ];
        let eff = compute_effective_indents(&lines, 4, true);
        assert_eq!(eff, vec![0, 1, 2, 2, 2, 1, 0]);
        assert_eq!(find_active_indent_scope(&eff, 2), Some((2, 2, 5)));
        assert_eq!(find_active_indent_scope(&eff, 0), None);

        let vis: Vec<usize> = (0..lines.len()).collect();
        let opts = IndentGuideOptions::default();
        let segs = collect_indent_guide_segments(
            &lines,
            &vis,
            Vec2::new(80.0, 20.0),
            8.0,
            16.0,
            Some(2),
            &opts,
        );
        assert!(segs.iter().any(|s| s.level == 2 && s.is_active));
        assert!(segs.iter().any(|s| s.level == 1 && !s.is_active));

        let mut dl = DrawList::new();
        let emitted = draw_indent_guides(
            &mut dl,
            &lines,
            &vis,
            Vec2::new(80.0, 20.0),
            8.0,
            16.0,
            im_col32(90, 90, 100, 120),
            im_col32(180, 180, 210, 255),
            Some(2),
            &opts,
        );
        assert_eq!(emitted, segs.len());
        assert!(!dl.vtx_buffer.is_empty());
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn diagnostic_line_highlights_emit_tinted_bands() {
        let mut dl = DrawList::new();
        let diags = [
            DiagnosticMarker::warning(1, 0, 3, "w"),
            DiagnosticMarker::error(1, 2, 4, "e"),
            DiagnosticMarker::info(3, 0, 1, "i"),
        ];
        let vis: Vec<usize> = (0..6).collect();
        let count = draw_diagnostic_line_highlights(
            &mut dl,
            &diags,
            &vis,
            Vec2::new(60.0, 10.0),
            400.0,
            16.0,
            0.0,
            100.0,
            1.0,
        );
        assert_eq!(count, 2);
        assert_eq!(dl.vtx_buffer.len(), 8);
        assert_draw_list_valid(&dl);
    }
}
