// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui-equivalent `ImGuiDebugLogFlags_`, fixed-capacity zero-allocation
//! ring-buffered debug event log, and interactive debug log viewer window.

use core::fmt::{self, Write as _};
use core::iter::FusedIterator;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::types::{Cond, StackFmt, Vec2, WindowFlags, im_col32};
use crate::widgets::{
    button, checkbox, checkbox_flags, collapsing_header_ex, input_text_hint, separator,
    small_button, text, text_colored, text_disabled,
};

/// Default maximum number of live entries stored in [`DebugLog`].
pub const DEFAULT_DEBUG_LOG_MAX_ENTRIES: usize = 1024;

/// Default fixed byte-buffer capacity stored in [`DebugLog`] (64 KiB).
pub const DEFAULT_DEBUG_LOG_MAX_BYTES: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// DebugLogFlags (ImGuiDebugLogFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Flags controlling debug event logging categories and output sinks.
    /// Matches Dear ImGui's `ImGuiDebugLogFlags_`.
    pub struct DebugLogFlags(u32) {
        const NONE = 0;

        // Event categories
        const EVENT_ACTIVE_ID = 1 << 0;
        const EVENT_FOCUS = 1 << 1;
        const EVENT_POPUP = 1 << 2;
        const EVENT_NAV = 1 << 3;
        const EVENT_CLIPPER = 1 << 4;
        const EVENT_SELECTION = 1 << 5;
        const EVENT_IO = 1 << 6;
        const EVENT_FONT = 1 << 7;
        const EVENT_INPUT_ROUTING = 1 << 8;
        const EVENT_DOCKING = 1 << 9;
        const EVENT_VIEWPORT = 1 << 10;

        /// Union of all `EVENT_*` category bits (`ImGuiDebugLogFlags_EventMask_`).
        const EVENT_MASK = Self::EVENT_ACTIVE_ID.0
            | Self::EVENT_FOCUS.0
            | Self::EVENT_POPUP.0
            | Self::EVENT_NAV.0
            | Self::EVENT_CLIPPER.0
            | Self::EVENT_SELECTION.0
            | Self::EVENT_IO.0
            | Self::EVENT_FONT.0
            | Self::EVENT_INPUT_ROUTING.0
            | Self::EVENT_DOCKING.0
            | Self::EVENT_VIEWPORT.0;

        // Output routing flags (honored by host integrations / test engines)
        const OUTPUT_TO_TTY = 1 << 20;
        const OUTPUT_TO_TEST_ENGINE = 1 << 21;
    }
}

impl DebugLogFlags {
    /// Returns a concise human-readable category tag for this flag value.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self.0 {
            0 => "Log",
            x if x == Self::EVENT_ACTIVE_ID.0 => "ActiveId",
            x if x == Self::EVENT_FOCUS.0 => "Focus",
            x if x == Self::EVENT_POPUP.0 => "Popup",
            x if x == Self::EVENT_NAV.0 => "Nav",
            x if x == Self::EVENT_CLIPPER.0 => "Clipper",
            x if x == Self::EVENT_SELECTION.0 => "Selection",
            x if x == Self::EVENT_IO.0 => "IO",
            x if x == Self::EVENT_FONT.0 => "Font",
            x if x == Self::EVENT_INPUT_ROUTING.0 => "InputRouting",
            x if x == Self::EVENT_DOCKING.0 => "Docking",
            x if x == Self::EVENT_VIEWPORT.0 => "Viewport",
            x if x == Self::OUTPUT_TO_TTY.0 => "TTY",
            x if x == Self::OUTPUT_TO_TEST_ENGINE.0 => "TestEngine",
            _ => "Multi",
        }
    }
}

const EVENT_FLAG_ITEMS: &[(DebugLogFlags, &str)] = &[
    (DebugLogFlags::EVENT_ACTIVE_ID, "ActiveId"),
    (DebugLogFlags::EVENT_FOCUS, "Focus"),
    (DebugLogFlags::EVENT_POPUP, "Popup"),
    (DebugLogFlags::EVENT_NAV, "Nav"),
    (DebugLogFlags::EVENT_CLIPPER, "Clipper"),
    (DebugLogFlags::EVENT_SELECTION, "Selection"),
    (DebugLogFlags::EVENT_IO, "IO"),
    (DebugLogFlags::EVENT_FONT, "Font"),
    (DebugLogFlags::EVENT_INPUT_ROUTING, "InputRouting"),
    (DebugLogFlags::EVENT_DOCKING, "Docking"),
    (DebugLogFlags::EVENT_VIEWPORT, "Viewport"),
];

// ---------------------------------------------------------------------------
// Ring buffer storage & entry view
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default)]
struct RingEntry {
    offset: usize,
    len: usize,
    epoch: u64,
    seq: u64,
    frame: i32,
    flags: DebugLogFlags,
}

/// Borrowed view of a single live entry in [`DebugLog`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DebugLogEntryView<'a> {
    /// Monotonically increasing sequence number assigned when logged.
    pub seq: u64,
    /// Frame number associated with the event (typically `ctx.frame_count`).
    pub frame: i32,
    /// Event category flags recorded with this entry.
    pub flags: DebugLogFlags,
    /// Contiguous UTF-8 message slice backed by the ring buffer.
    pub message: &'a str,
}

/// Fixed-capacity ring-buffered debug event log with zero heap allocations
/// after construction.
///
/// Storage consists of a pre-allocated entry ring and a contiguous byte ring.
/// Entries are never split across the end of the byte buffer; when a new
/// message does not fit in the remaining tail, the write cursor wraps to `0`
/// and any oldest entries overlapping the abandoned tail or the new byte range
/// are evicted in strict FIFO order.
///
/// Because each entry is associated with a monotonically increasing wrap
/// `epoch`, eviction only ever needs to inspect the oldest entry at `head`.
#[derive(Clone)]
pub struct DebugLog {
    /// Active logging filter and output routing flags.
    pub flags: DebugLogFlags,
    buf: Vec<u8>,
    entries: Vec<RingEntry>,
    head: usize,
    count: usize,
    write_pos: usize,
    epoch: u64,
    bytes_used: usize,
    next_seq: u64,
    evicted_count: u64,
}

impl Default for DebugLog {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DebugLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DebugLog")
            .field("flags", &self.flags)
            .field("len", &self.count)
            .field("max_entries", &self.entries.len())
            .field("bytes_used", &self.bytes_used)
            .field("max_bytes", &self.buf.len())
            .field("evicted_count", &self.evicted_count)
            .field("latest_seq", &self.next_seq)
            .finish()
    }
}

impl DebugLog {
    /// Creates a new [`DebugLog`] with default capacities
    /// ([`DEFAULT_DEBUG_LOG_MAX_ENTRIES`], [`DEFAULT_DEBUG_LOG_MAX_BYTES`]).
    #[inline]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_DEBUG_LOG_MAX_ENTRIES, DEFAULT_DEBUG_LOG_MAX_BYTES)
    }

    /// Creates a new [`DebugLog`] with fixed `max_entries` and `max_bytes`.
    ///
    /// Both `max_entries == 0` and `max_bytes == 0` are supported cleanly:
    /// `max_entries == 0` acts as a no-op sink; `max_bytes == 0` records only
    /// entry metadata with empty message strings.
    pub fn with_capacity(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            flags: DebugLogFlags::NONE,
            buf: vec![0u8; max_bytes],
            entries: vec![RingEntry::default(); max_entries],
            head: 0,
            count: 0,
            write_pos: 0,
            epoch: 0,
            bytes_used: 0,
            next_seq: 0,
            evicted_count: 0,
        }
    }

    /// Returns the maximum number of entries that can be held simultaneously.
    #[inline]
    pub fn max_entries(&self) -> usize {
        self.entries.len()
    }

    /// Returns the fixed byte-buffer capacity.
    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Returns the number of live entries currently retained.
    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if no live entries are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns the total UTF-8 byte length across all live entries.
    #[inline]
    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    /// Returns the number of entries evicted since creation or last [`clear`](Self::clear).
    #[inline]
    pub fn evicted_count(&self) -> u64 {
        self.evicted_count
    }

    /// Returns the monotonic sequence high-water mark (advances on every logged entry).
    #[inline]
    pub fn latest_seq(&self) -> u64 {
        self.next_seq
    }

    /// Returns `true` if any bit of `event_flag` is enabled in [`Self::flags`].
    #[inline]
    pub fn is_enabled(&self, event_flag: DebugLogFlags) -> bool {
        self.flags.intersects(event_flag)
    }

    /// Enables or disables the given `flag` bits in [`Self::flags`].
    #[inline]
    pub fn set_flag(&mut self, flag: DebugLogFlags, enabled: bool) {
        self.flags.set(flag, enabled);
    }

    /// Enables all `EVENT_*` categories while preserving output routing flags.
    #[inline]
    pub fn enable_all_events(&mut self) {
        self.flags.insert(DebugLogFlags::EVENT_MASK);
    }

    /// Disables all `EVENT_*` categories while preserving output routing flags.
    #[inline]
    pub fn disable_all_events(&mut self) {
        self.flags.remove(DebugLogFlags::EVENT_MASK);
    }

    /// Removes all live entries without freeing or shrinking backing buffers.
    ///
    /// Preserves [`Self::flags`] and keeps [`Self::latest_seq`] monotonic so
    /// viewers tracking sequence changes stay coherent across clears.
    pub fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
        self.write_pos = 0;
        self.epoch = 0;
        self.bytes_used = 0;
        self.evicted_count = 0;
    }

    /// Unconditionally appends a log entry, evicting oldest entries as needed.
    ///
    /// Messages longer than [`Self::max_bytes`] are truncated on a valid UTF-8
    /// character boundary. Performs zero heap allocations.
    pub fn log(&mut self, flags: DebugLogFlags, frame: i32, msg: &str) {
        if self.entries.is_empty() {
            return;
        }

        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;

        if self.count == self.entries.len() {
            self.pop_oldest();
        }

        let msg = truncate_utf8(msg, self.buf.len());
        let msg_len = msg.len();

        if msg_len == 0 {
            if self.count == 0 {
                self.write_pos = 0;
            }
            self.push_slot(RingEntry {
                offset: self.write_pos,
                len: 0,
                epoch: self.epoch,
                seq,
                frame,
                flags,
            });
            return;
        }

        if self.count == 0 {
            self.write_pos = 0;
        }

        let new_start = if msg_len <= self.buf.len() - self.write_pos {
            let start = self.write_pos;
            let end = start + msg_len;
            let cur_epoch = self.epoch;
            while self.count > 0 {
                let oldest = self.entries[self.head];
                if oldest.epoch != cur_epoch && oldest.offset < end {
                    self.pop_oldest();
                } else {
                    break;
                }
            }
            start
        } else {
            let old_epoch = self.epoch;
            self.epoch = old_epoch.wrapping_add(1);
            let end = msg_len;
            while self.count > 0 {
                let oldest = self.entries[self.head];
                if oldest.epoch != old_epoch || oldest.offset < end {
                    self.pop_oldest();
                } else {
                    break;
                }
            }
            0
        };

        let new_end = new_start + msg_len;
        self.buf[new_start..new_end].copy_from_slice(msg.as_bytes());
        self.write_pos = new_end;
        self.bytes_used += msg_len;

        self.push_slot(RingEntry {
            offset: new_start,
            len: msg_len,
            epoch: self.epoch,
            seq,
            frame,
            flags,
        });
    }

    /// Unconditionally appends a formatted log entry using a fixed 512-byte
    /// stack buffer (zero heap allocations). Longer outputs truncate cleanly
    /// on a UTF-8 character boundary.
    pub fn log_fmt(&mut self, flags: DebugLogFlags, frame: i32, args: fmt::Arguments<'_>) {
        if self.entries.is_empty() {
            return;
        }
        let mut scratch = StackFmt::<512>::new();
        let _ = scratch.write_fmt(args);
        self.log(flags, frame, scratch.as_str());
    }

    /// Appends a log entry only if `event_flag` intersects [`Self::flags`].
    /// Returns `true` if the entry was recorded.
    #[inline]
    pub fn log_event(&mut self, event_flag: DebugLogFlags, frame: i32, msg: &str) -> bool {
        if !self.is_enabled(event_flag) {
            return false;
        }
        self.log(event_flag, frame, msg);
        true
    }

    /// Formats and appends a log entry only if `event_flag` intersects
    /// [`Self::flags`]. Skips formatting entirely when disabled.
    /// Returns `true` if the entry was recorded.
    #[inline]
    pub fn log_event_fmt(
        &mut self,
        event_flag: DebugLogFlags,
        frame: i32,
        args: fmt::Arguments<'_>,
    ) -> bool {
        if !self.is_enabled(event_flag) {
            return false;
        }
        self.log_fmt(event_flag, frame, args);
        true
    }

    /// Returns the live entry at logical `index` (`0` = oldest, `len() - 1` = newest).
    pub fn get(&self, index: usize) -> Option<DebugLogEntryView<'_>> {
        if index >= self.count {
            return None;
        }
        let slot = (self.head + index) % self.entries.len();
        let e = self.entries[slot];
        let message = if e.len == 0 {
            ""
        } else {
            core::str::from_utf8(&self.buf[e.offset..e.offset + e.len]).unwrap_or("")
        };
        Some(DebugLogEntryView {
            seq: e.seq,
            frame: e.frame,
            flags: e.flags,
            message,
        })
    }

    /// Returns the most recently logged live entry, if any.
    #[inline]
    pub fn latest(&self) -> Option<DebugLogEntryView<'_>> {
        if self.count == 0 {
            None
        } else {
            self.get(self.count - 1)
        }
    }

    /// Iterates over all live entries from oldest to newest.
    #[inline]
    pub fn iter(&self) -> DebugLogIter<'_> {
        DebugLogIter {
            log: self,
            front: 0,
            back: self.count,
        }
    }

    /// Iterates over live entries matching `filter_flags` (when non-empty) and
    /// ASCII case-insensitive substring `text_filter` (when non-empty).
    #[inline]
    pub fn iter_filtered<'a>(
        &'a self,
        filter_flags: DebugLogFlags,
        text_filter: &'a str,
    ) -> impl Iterator<Item = DebugLogEntryView<'a>> + 'a {
        self.iter().filter(move |entry| {
            let flag_ok = filter_flags.is_empty() || entry.flags.intersects(filter_flags);
            flag_ok && contains_ascii_case_insensitive(entry.message, text_filter)
        })
    }

    /// Formats a single entry into `out`, optionally prefixing `[{frame:05}] `.
    #[inline]
    pub fn format_entry<W: fmt::Write>(
        entry: &DebugLogEntryView<'_>,
        out: &mut W,
        include_frame_prefix: bool,
    ) -> fmt::Result {
        if include_frame_prefix {
            write!(out, "[{:05}] ", entry.frame)?;
        }
        out.write_str(entry.message)
    }

    /// Clears `out` and writes all matching entries separated by `\n`.
    /// Reuses `out`'s existing allocation (zero heap allocations after warmup).
    pub fn copy_to_string(
        &self,
        out: &mut String,
        include_frame_prefix: bool,
        filter_flags: DebugLogFlags,
        text_filter: &str,
    ) {
        out.clear();
        let mut first = true;
        for entry in self.iter_filtered(filter_flags, text_filter) {
            if !first {
                out.push('\n');
            }
            first = false;
            let _ = Self::format_entry(&entry, out, include_frame_prefix);
        }
    }

    #[inline]
    fn pop_oldest(&mut self) {
        debug_assert!(self.count > 0);
        let evicted = self.entries[self.head];
        self.head = (self.head + 1) % self.entries.len();
        self.count -= 1;
        self.bytes_used -= evicted.len;
        self.evicted_count = self.evicted_count.wrapping_add(1);
    }

    #[inline]
    fn push_slot(&mut self, entry: RingEntry) {
        let slot = (self.head + self.count) % self.entries.len();
        self.entries[slot] = entry;
        self.count += 1;
    }
}

/// Iterator over live [`DebugLog`] entries from oldest to newest.
pub struct DebugLogIter<'a> {
    log: &'a DebugLog,
    front: usize,
    back: usize,
}

impl<'a> Iterator for DebugLogIter<'a> {
    type Item = DebugLogEntryView<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let item = self.log.get(self.front);
        self.front += 1;
        item
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }
}

impl<'a> DoubleEndedIterator for DebugLogIter<'a> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        self.log.get(self.back)
    }
}

impl ExactSizeIterator for DebugLogIter<'_> {}
impl FusedIterator for DebugLogIter<'_> {}

// ---------------------------------------------------------------------------
// Viewer state & window (ImGui::ShowDebugLogWindow)
// ---------------------------------------------------------------------------

/// Interactive viewer state for [`show_debug_log_window`].
#[derive(Clone, Debug)]
pub struct DebugLogWindowState {
    /// Automatically scroll to the bottom when new entries arrive.
    pub auto_scroll: bool,
    /// Prefix each displayed line with `[{frame:05}] `.
    pub show_frame_prefix: bool,
    /// Prefix each displayed line with `[{category}] ` when flags are non-empty.
    pub show_category_tag: bool,
    /// Optional display filter mask (`NONE` displays all entries).
    pub display_flags: DebugLogFlags,
    /// Reusable ASCII case-insensitive substring filter buffer.
    pub filter: String,
    last_seen_seq: u64,
}

impl Default for DebugLogWindowState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DebugLogWindowState {
    /// Creates a new viewer state with auto-scroll and frame prefix enabled.
    #[inline]
    pub fn new() -> Self {
        Self {
            auto_scroll: true,
            show_frame_prefix: true,
            show_category_tag: false,
            display_flags: DebugLogFlags::NONE,
            filter: String::new(),
            last_seen_seq: 0,
        }
    }

    /// Returns `true` if `entry` passes the viewer's current flag and text filters.
    #[inline]
    pub fn matches_entry(&self, entry: &DebugLogEntryView<'_>) -> bool {
        let flag_ok = self.display_flags.is_empty() || entry.flags.intersects(self.display_flags);
        flag_ok && contains_ascii_case_insensitive(entry.message, self.filter.as_str())
    }
}

/// Dear ImGui-equivalent Debug Log window (`ImGui::ShowDebugLogWindow`) with
/// category toggles, substring filter, copy-to-clipboard, clear, and
/// auto-scrolling ring viewer. Zero heap allocations per frame after warmup.
#[inline]
pub fn show_debug_log_window(
    ctx: &mut Context,
    open: &mut bool,
    log: &mut DebugLog,
    state: &mut DebugLogWindowState,
) {
    show_debug_log_window_ex(ctx, open, log, state, "RimGui Debug Log");
}

/// Extended variant of [`show_debug_log_window`] accepting a custom window title.
pub fn show_debug_log_window_ex(
    ctx: &mut Context,
    open: &mut bool,
    log: &mut DebugLog,
    state: &mut DebugLogWindowState,
    title: &str,
) {
    if !*open {
        return;
    }

    ctx.set_next_window_pos(Vec2::new(60.0, 420.0), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(540.0, 320.0), Cond::FIRST_USE_EVER);

    let expanded = ctx.begin_ex(title, Some(open), WindowFlags::NONE);
    if !expanded {
        ctx.end();
        return;
    }

    let mut stats_buf = StackFmt::<128>::new();
    let _ = write!(
        &mut stats_buf,
        "Entries: {}/{} | Bytes: {}/{} | Evicted: {}",
        log.len(),
        log.max_entries(),
        log.bytes_used(),
        log.max_bytes(),
        log.evicted_count()
    );
    text_disabled(ctx, stats_buf.as_str());

    if collapsing_header_ex(ctx, "Log Flags", false) {
        if small_button(ctx, "All Events") {
            log.enable_all_events();
        }
        ctx.same_line();
        if small_button(ctx, "None") {
            log.disable_all_events();
        }
        ctx.same_line();
        checkbox_flags(
            ctx,
            "To TTY",
            &mut log.flags.0,
            DebugLogFlags::OUTPUT_TO_TTY.bits(),
        );
        ctx.same_line();
        checkbox_flags(
            ctx,
            "To Test Engine",
            &mut log.flags.0,
            DebugLogFlags::OUTPUT_TO_TEST_ENGINE.bits(),
        );

        for (idx, &(flag, label)) in EVENT_FLAG_ITEMS.iter().enumerate() {
            if idx % 3 != 0 {
                ctx.same_line();
            }
            checkbox_flags(ctx, label, &mut log.flags.0, flag.bits());
        }
    }

    if button(ctx, "Clear") {
        log.clear();
        state.last_seen_seq = log.latest_seq();
    }
    ctx.same_line();
    if button(ctx, "Copy") {
        log.copy_to_string(
            &mut ctx.clipboard_text,
            state.show_frame_prefix,
            state.display_flags,
            state.filter.as_str(),
        );
        ctx.clipboard_dirty = true;
    }
    ctx.same_line();
    checkbox(ctx, "Auto-scroll", &mut state.auto_scroll);
    ctx.same_line();
    checkbox(ctx, "Frame", &mut state.show_frame_prefix);
    ctx.same_line();
    checkbox(ctx, "Tag", &mut state.show_category_tag);

    input_text_hint(ctx, "##DebugLogFilter", "Filter...", &mut state.filter, 128);
    separator(ctx);

    let latest_seq = log.latest_seq();
    let should_scroll_bottom = state.auto_scroll && state.last_seen_seq != latest_seq;
    if should_scroll_bottom {
        state.last_seen_seq = latest_seq;
    }

    let expanded_child = ctx.begin_child_ex(
        "##DebugLogScroll",
        Vec2::ZERO,
        true,
        WindowFlags::HORIZONTAL_SCROLLBAR,
    );
    let child_idx = ctx.current_window_idx;

    if expanded_child {
        let mut line_buf = StackFmt::<256>::new();
        for entry in log.iter() {
            if !state.matches_entry(&entry) {
                continue;
            }
            line_buf.clear();
            if state.show_frame_prefix {
                let _ = write!(&mut line_buf, "[{:05}] ", entry.frame);
            }
            if state.show_category_tag && !entry.flags.is_empty() {
                let _ = write!(&mut line_buf, "[{}] ", entry.flags.label());
            }
            let _ = line_buf.write_str(entry.message);

            if let Some(col) = debug_log_event_color(entry.flags) {
                text_colored(ctx, col, line_buf.as_str());
            } else {
                text(ctx, line_buf.as_str());
            }
        }
    }

    ctx.end_child();
    if should_scroll_bottom {
        let win = &mut ctx.windows[child_idx.as_usize()];
        win.scroll.y = win.scroll_max.y;
    }

    ctx.end();
}

// ---------------------------------------------------------------------------
// Zero-allocation helpers
// ---------------------------------------------------------------------------

/// Truncates `s` to at most `max_bytes` bytes without splitting a UTF-8 code point.
#[inline]
pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Zero-allocation substring check with ASCII case-insensitive matching.
///
/// An empty `needle` matches every `haystack`. Non-ASCII bytes are compared
/// exactly, which is safe on UTF-8 because ASCII bytes never appear inside
/// multibyte UTF-8 sequences.
#[inline]
pub fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|win| win.eq_ignore_ascii_case(n))
}

/// Returns an optional packed ABGR tint color for displaying a debug event category.
#[inline]
pub fn debug_log_event_color(flags: DebugLogFlags) -> Option<u32> {
    if flags.intersects(DebugLogFlags::EVENT_ACTIVE_ID) {
        Some(im_col32(255, 210, 90, 255))
    } else if flags.intersects(DebugLogFlags::EVENT_FOCUS) {
        Some(im_col32(120, 220, 255, 255))
    } else if flags.intersects(DebugLogFlags::EVENT_POPUP) {
        Some(im_col32(220, 140, 255, 255))
    } else if flags.intersects(DebugLogFlags::EVENT_NAV) {
        Some(im_col32(120, 255, 160, 255))
    } else if flags.intersects(DebugLogFlags::EVENT_IO | DebugLogFlags::EVENT_INPUT_ROUTING) {
        Some(im_col32(255, 160, 110, 255))
    } else if flags.intersects(DebugLogFlags::EVENT_FONT | DebugLogFlags::EVENT_CLIPPER) {
        Some(im_col32(180, 200, 255, 255))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn flags_bits_and_event_mask_match_dear_imgui() {
        assert_eq!(DebugLogFlags::NONE.bits(), 0);
        assert_eq!(DebugLogFlags::EVENT_ACTIVE_ID.bits(), 1 << 0);
        assert_eq!(DebugLogFlags::EVENT_FOCUS.bits(), 1 << 1);
        assert_eq!(DebugLogFlags::EVENT_POPUP.bits(), 1 << 2);
        assert_eq!(DebugLogFlags::EVENT_NAV.bits(), 1 << 3);
        assert_eq!(DebugLogFlags::EVENT_CLIPPER.bits(), 1 << 4);
        assert_eq!(DebugLogFlags::EVENT_SELECTION.bits(), 1 << 5);
        assert_eq!(DebugLogFlags::EVENT_IO.bits(), 1 << 6);
        assert_eq!(DebugLogFlags::EVENT_FONT.bits(), 1 << 7);
        assert_eq!(DebugLogFlags::EVENT_INPUT_ROUTING.bits(), 1 << 8);
        assert_eq!(DebugLogFlags::EVENT_DOCKING.bits(), 1 << 9);
        assert_eq!(DebugLogFlags::EVENT_VIEWPORT.bits(), 1 << 10);
        assert_eq!(DebugLogFlags::OUTPUT_TO_TTY.bits(), 1 << 20);
        assert_eq!(DebugLogFlags::OUTPUT_TO_TEST_ENGINE.bits(), 1 << 21);

        let all_events = DebugLogFlags::EVENT_MASK;
        for &(flag, _) in EVENT_FLAG_ITEMS {
            assert!(all_events.contains(flag));
        }
        assert!(!all_events.intersects(DebugLogFlags::OUTPUT_TO_TTY));
        assert!(!all_events.intersects(DebugLogFlags::OUTPUT_TO_TEST_ENGINE));
        assert_eq!(DebugLogFlags::EVENT_FOCUS.label(), "Focus");
        assert_eq!(DebugLogFlags::NONE.label(), "Log");
    }

    #[test]
    fn ring_entry_capacity_evicts_oldest_in_fifo_order() {
        let mut log = DebugLog::with_capacity(3, 1024);
        log.log(DebugLogFlags::EVENT_FOCUS, 1, "one");
        log.log(DebugLogFlags::EVENT_FOCUS, 2, "two");
        log.log(DebugLogFlags::EVENT_FOCUS, 3, "three");
        assert_eq!(log.len(), 3);
        assert_eq!(log.evicted_count(), 0);
        assert_eq!(log.bytes_used(), 3 + 3 + 5);

        log.log(DebugLogFlags::EVENT_POPUP, 4, "four");
        assert_eq!(log.len(), 3);
        assert_eq!(log.evicted_count(), 1);
        assert_eq!(log.bytes_used(), 3 + 5 + 4);

        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["two", "three", "four"]);
        assert_eq!(log.get(0).unwrap().frame, 2);
        assert_eq!(log.latest().unwrap().frame, 4);
    }

    #[test]
    fn ring_byte_wrap_evicts_overwritten_and_abandoned_tail_entries() {
        let mut log = DebugLog::with_capacity(16, 10);
        // [0..4), [4..8)
        log.log(DebugLogFlags::NONE, 1, "aaaa");
        log.log(DebugLogFlags::NONE, 2, "bbbb");
        assert_eq!(log.len(), 2);

        // Doesn't fit at offset 8 -> wraps to [0..5), evicting "aaaa" [0..4) and "bbbb" [4..8)
        // Wait: "bbbb" starts at offset 4 < 5, so both are evicted.
        log.log(DebugLogFlags::NONE, 3, "ccccc");
        assert_eq!(log.len(), 1);
        assert_eq!(log.get(0).unwrap().message, "ccccc");
        assert_eq!(log.bytes_used(), 5);

        // Exact fit at [5..10)
        log.log(DebugLogFlags::NONE, 4, "ddddd");
        assert_eq!(log.len(), 2);
        assert_eq!(log.bytes_used(), 10);

        // Wrap to [0..2), evicting only "ccccc" [0..5); "ddddd" [5..10) survives intact.
        log.log(DebugLogFlags::NONE, 5, "ee");
        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["ddddd", "ee"]);
        assert_eq!(log.bytes_used(), 7);

        // Next write [2..5) fits cleanly without disturbing "ddddd" [5..10).
        log.log(DebugLogFlags::NONE, 6, "fff");
        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["ddddd", "ee", "fff"]);
        assert_eq!(log.bytes_used(), 10);

        // Next write [5..8) evicts "ddddd" [5..10).
        log.log(DebugLogFlags::NONE, 7, "ggg");
        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["ee", "fff", "ggg"]);
        assert_eq!(log.bytes_used(), 8);

        // Next write of len 4 cannot fit at 8 -> wraps to [0..4), evicting "ee" [0..2) and "fff" [2..5).
        // "ggg" [5..8) is from old_epoch and disjoint from [0..4), so it survives.
        log.log(DebugLogFlags::NONE, 8, "hhhh");
        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["ggg", "hhhh"]);
        assert_eq!(log.bytes_used(), 7);
    }

    #[test]
    fn ring_wrap_evicts_abandoned_tail_from_previous_epoch() {
        let mut log = DebugLog::with_capacity(16, 10);
        // Fill epoch 0 then wrap into epoch 1 covering the full buffer [0..10).
        log.log(DebugLogFlags::NONE, 1, "aaaaaaaa"); // [0..8) e0
        log.log(DebugLogFlags::NONE, 2, "bbbb"); // wrap e1 [0..4)
        log.log(DebugLogFlags::NONE, 3, "cccc"); // [4..8) e1
        log.log(DebugLogFlags::NONE, 4, "dd"); // [8..10) e1

        // Wrap into epoch 2 up to offset 7; "dd" [8..10) e1 survives at the tail.
        log.log(DebugLogFlags::NONE, 5, "ee"); // wrap e2 [0..2), evicts "bbbb"
        log.log(DebugLogFlags::NONE, 6, "ff"); // [2..4) e2
        log.log(DebugLogFlags::NONE, 7, "ggg"); // [4..7) e2, evicts "cccc"
        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["dd", "ee", "ff", "ggg"]);
        assert_eq!(log.bytes_used(), 9);

        // Wrap into epoch 3 [0..4): "dd" [8..10) e1 is abandoned-tail (evicted even
        // though disjoint from [0..4)), "ee" and "ff" are overwritten, and "ggg" survives.
        log.log(DebugLogFlags::NONE, 8, "hhhh");
        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["ggg", "hhhh"]);
        assert_eq!(log.bytes_used(), 7);
    }

    #[test]
    fn ring_zero_length_entries_and_wrap_interaction() {
        let mut log = DebugLog::with_capacity(8, 8);
        log.log(DebugLogFlags::NONE, 1, "aaaa"); // [0..4) e0
        log.log(DebugLogFlags::NONE, 2, ""); // offset 4, e0
        log.log(DebugLogFlags::NONE, 3, "bbb"); // [4..7) e0
        log.log(DebugLogFlags::NONE, 4, ""); // offset 7, e0
        // Wrap to [0..5) e1: evicts "aaaa", ""@4, "bbb"; ""@7 (len 0) stays intact.
        log.log(DebugLogFlags::NONE, 5, "ccccc");
        let msgs: Vec<&str> = log.iter().map(|e| e.message).collect();
        assert_eq!(msgs, vec!["", "ccccc"]);
        assert_eq!(log.bytes_used(), 5);

        log.log(DebugLogFlags::NONE, 6, "");
        assert_eq!(log.len(), 3);
        assert_eq!(log.get(2).unwrap().message, "");
    }

    #[test]
    fn ring_oversized_utf8_message_truncates_on_char_boundary() {
        let mut log = DebugLog::with_capacity(4, 5);
        // "a" (1 byte) + "é" (2 bytes) + "🦀" (4 bytes) = 7 bytes; max 5 bytes -> "aé" (3 bytes)
        log.log(DebugLogFlags::NONE, 1, "aé🦀");
        assert_eq!(log.get(0).unwrap().message, "aé");
        assert_eq!(log.bytes_used(), 3);

        // Buffer smaller than a single 4-byte scalar truncates to empty string.
        let mut tiny = DebugLog::with_capacity(4, 2);
        tiny.log(DebugLogFlags::NONE, 1, "🦀");
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny.get(0).unwrap().message, "");
        assert_eq!(tiny.bytes_used(), 0);
    }

    #[test]
    fn ring_zero_capacity_is_safe_noop() {
        let mut no_entries = DebugLog::with_capacity(0, 64);
        no_entries.log(DebugLogFlags::EVENT_IO, 1, "hello");
        assert!(no_entries.is_empty());
        assert_eq!(no_entries.latest(), None);

        let mut no_bytes = DebugLog::with_capacity(4, 0);
        no_bytes.log(DebugLogFlags::EVENT_IO, 7, "hello");
        assert_eq!(no_bytes.len(), 1);
        assert_eq!(no_bytes.get(0).unwrap().frame, 7);
        assert_eq!(no_bytes.get(0).unwrap().message, "");
    }

    #[test]
    fn log_event_respects_enabled_flags_and_skips_when_disabled() {
        let mut log = DebugLog::with_capacity(16, 256);
        assert!(!log.log_event(DebugLogFlags::EVENT_ACTIVE_ID, 1, "ignored"));
        assert!(log.is_empty());
        assert_eq!(log.latest_seq(), 0);

        log.set_flag(DebugLogFlags::EVENT_ACTIVE_ID, true);
        assert!(log.log_event(DebugLogFlags::EVENT_ACTIVE_ID, 2, "active=0x1234"));
        assert!(log.log_event_fmt(
            DebugLogFlags::EVENT_ACTIVE_ID,
            3,
            format_args!("id=0x{:04X}", 0xBEEF)
        ));
        assert!(!log.log_event_fmt(
            DebugLogFlags::EVENT_POPUP,
            4,
            format_args!("popup={}", 9)
        ));
        assert_eq!(log.len(), 2);
        assert_eq!(log.get(0).unwrap().message, "active=0x1234");
        assert_eq!(log.get(1).unwrap().message, "id=0xBEEF");

        log.enable_all_events();
        log.set_flag(DebugLogFlags::OUTPUT_TO_TTY, true);
        log.disable_all_events();
        assert!(!log.is_enabled(DebugLogFlags::EVENT_MASK));
        assert!(log.is_enabled(DebugLogFlags::OUTPUT_TO_TTY));
    }

    #[test]
    fn iter_double_ended_exact_size_and_get() {
        let mut log = DebugLog::with_capacity(8, 128);
        log.log(DebugLogFlags::NONE, 10, "alpha");
        log.log(DebugLogFlags::NONE, 11, "beta");
        log.log(DebugLogFlags::NONE, 12, "gamma");

        let it = log.iter();
        assert_eq!(it.len(), 3);
        let rev: Vec<&str> = it.rev().map(|e| e.message).collect();
        assert_eq!(rev, vec!["gamma", "beta", "alpha"]);
        assert_eq!(log.get(3), None);
    }

    #[test]
    fn filtering_and_copy_to_string_reuse_buffer() {
        let mut log = DebugLog::with_capacity(8, 256);
        log.log(DebugLogFlags::EVENT_FOCUS, 1, "Focus -> Main");
        log.log(DebugLogFlags::EVENT_POPUP, 2, "Open popup Menu");
        log.log(DebugLogFlags::EVENT_FOCUS, 3, "Focus -> Modal");

        let mut out = String::from("stale content");
        log.copy_to_string(&mut out, true, DebugLogFlags::EVENT_FOCUS, "modal");
        assert_eq!(out, "[00003] Focus -> Modal");

        log.copy_to_string(&mut out, false, DebugLogFlags::NONE, "FOCUS");
        assert_eq!(out, "Focus -> Main\nFocus -> Modal");

        assert!(contains_ascii_case_insensitive("Hello, 世界!", "hello"));
        assert!(contains_ascii_case_insensitive("abc", ""));
        assert!(!contains_ascii_case_insensitive("ab", "abc"));
        assert!(contains_ascii_case_insensitive("café", "CAFé"));
    }

    #[test]
    fn clear_resets_live_entries_and_preserves_flags_and_capacity() {
        let mut log = DebugLog::with_capacity(8, 64);
        log.set_flag(DebugLogFlags::EVENT_NAV, true);
        log.log(DebugLogFlags::EVENT_NAV, 1, "nav move");
        let seq_before = log.latest_seq();
        let cap_entries = log.max_entries();
        let cap_bytes = log.max_bytes();

        log.clear();
        assert!(log.is_empty());
        assert_eq!(log.bytes_used(), 0);
        assert_eq!(log.evicted_count(), 0);
        assert_eq!(log.max_entries(), cap_entries);
        assert_eq!(log.max_bytes(), cap_bytes);
        assert!(log.is_enabled(DebugLogFlags::EVENT_NAV));
        assert_eq!(log.latest_seq(), seq_before);

        log.log(DebugLogFlags::EVENT_NAV, 2, "after clear");
        assert!(log.latest_seq() > seq_before);
        assert_eq!(log.len(), 1);
        assert_eq!(log.get(0).unwrap().message, "after clear");
    }

    #[test]
    fn stress_ring_invariants_across_many_wraps() {
        let mut log = DebugLog::with_capacity(11, 37);
        let mut model: VecDeque<(i32, DebugLogFlags, String)> = VecDeque::new();
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;

        for step in 0..500 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let msg_len = ((rng >> 32) % 22) as usize;
            let mut s = String::with_capacity(msg_len);
            if msg_len > 0 {
                let ch = (b'a' + (step as u8 % 26)) as char;
                for _ in 0..msg_len {
                    s.push(ch);
                }
            }
            let flag = EVENT_FLAG_ITEMS[step % EVENT_FLAG_ITEMS.len()].0;
            let frame = step as i32;

            log.log(flag, frame, &s);
            model.push_back((frame, flag, s));

            // Keep model trimmed to match surviving prefix from log.
            let expected_len = log.len();
            assert!(expected_len <= log.max_entries());
            assert!(expected_len >= 1);
            assert!(log.bytes_used() <= log.max_bytes());
            while model.len() > expected_len {
                model.pop_front();
            }

            let mut byte_sum = 0usize;
            for (actual, (mf, mflag, mmsg)) in log.iter().zip(model.iter()) {
                assert_eq!(actual.frame, *mf);
                assert_eq!(actual.flags, *mflag);
                assert_eq!(actual.message, mmsg.as_str());
                byte_sum += actual.message.len();
            }
            assert_eq!(log.bytes_used(), byte_sum);
        }
    }

    #[test]
    fn debug_log_window_renders_and_auto_scrolls() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        let mut open = true;
        let mut log = DebugLog::with_capacity(128, 4096);
        let mut state = DebugLogWindowState::new();
        state.show_category_tag = true;

        for i in 0..40 {
            log.log_fmt(
                DebugLogFlags::EVENT_FOCUS,
                i,
                format_args!("focus event #{i}"),
            );
        }

        // Warm up two frames so child scroll_max.y stabilizes after layout.
        for _ in 0..2 {
            ctx.new_frame();
            show_debug_log_window(&mut ctx, &mut open, &mut log, &mut state);
            let dd = ctx.render();
            assert!(dd.valid);
        }

        // Push a new entry and confirm auto-scroll moves child scroll.y to bottom.
        log.log(DebugLogFlags::EVENT_ACTIVE_ID, 41, "new active id event");
        ctx.new_frame();
        show_debug_log_window(&mut ctx, &mut open, &mut log, &mut state);
        let dd = ctx.render();
        assert!(dd.valid);

        let child_win = ctx
            .windows
            .iter()
            .find(|w| w.name == "##DebugLogScroll")
            .expect("debug log child window must exist");
        assert!(child_win.scroll_max.y > 0.0);
        assert!((child_win.scroll.y - child_win.scroll_max.y).abs() < 0.01);
    }
}
