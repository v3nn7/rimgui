// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `ShowIDStackToolWindow` / `ImGuiIDStackTool` state model port.
//!
//! Provides:
//! - [`IdStackTool`] and [`IdStackLevelInfo`] mirroring `ImGuiIDStackTool` and
//!   `ImGuiStackLevelInfo` in pure safe Rust (zero raw pointers, zero global
//!   statics, zero heap allocations in hot loops after warmup).
//! - Live ID stack query paths:
//!   1. Dear ImGui multi-frame `DebugHookIdInfo` leaf-to-root resolution
//!      ([`IdStackTool::begin_query_frame`], [`IdStackTool::debug_hook_id_info`],
//!      [`IdStackTool::finish_query_frame`]).
//!   2. Zero-latency live window snapshot from [`Context::windows`]
//!      ([`IdStackTool::snapshot_window_id_stack`]).
//!   3. Deterministic chain evaluator ([`IdStackTool::resolve_query_from_chain`]).
//! - IEEE CRC32 seed tracer ([`Crc32SeedTrace`], [`trace_hash_str_into`],
//!   [`trace_hash_data_into`]) matching `crate::types::hash_str` /
//!   `crate::types::hash_data` bit-for-bit, including `###` seed resets.
//! - Zero-allocation hex & breadcrumb path formatting and clipboard helpers
//!   ([`format_id_hex`], [`format_id_hex_ex`], [`copy_id_hex_to_clipboard`],
//!   [`copy_id_hex_to_clipboard_ex`], [`copy_id_stack_path_to_clipboard`]).
//! - Interactive window entry point [`show_id_stack_tool_window`].

use core::fmt::Write as _;

use crate::context::Context;
use crate::tables::{
    TableColumnFlags, TableFlags, begin_table_ex, end_table, table_headers_row, table_next_column,
    table_next_row, table_setup_column_ex,
};
use crate::types::{
    Col, Cond, HoveredFlags, Id, Key, StackFmt, Vec2, WindowFlags, WindowIdx, hash_data, hash_str,
};
use crate::widgets::{
    button, checkbox, separator, set_tooltip, small_button, text, text_colored, text_disabled,
};

/// Fixed byte capacity for each stack level's formatted description
/// (Dear ImGui uses `char Desc[57]`; rounded to 64 bytes here).
pub const STACK_LEVEL_DESC_CAP: usize = 64;

/// Maximum stack depth accepted during multi-frame `DebugHookIdInfo` walking
/// to guard against cyclic `(seed, id)` inputs.
pub const MAX_ID_STACK_QUERY_DEPTH: usize = 64;

/// Duration (in seconds) that the `"Copied!"` confirmation indicator remains visible.
pub const COPY_FEEDBACK_DURATION_SECS: f64 = 0.8;

/// Standard IEEE CRC32 lookup table (polynomial `0xEDB88320`), matching
/// Dear ImGui and `crate::types::hash_data` / `crate::types::hash_str`.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Kind of value hashed onto an ID stack level (`ImGuiStackLevelInfo::DataType`).
///
/// Extended from Dear ImGui's `ImGuiDataType` to cover safe Rust key types
/// without raw pointers (`Pointer` stores a `usize` address value).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum IdStackDataType {
    #[default]
    Id = 0,
    Window,
    String,
    Bytes,
    S32,
    U32,
    Pointer,
}

impl IdStackDataType {
    /// Short human-readable label for UI display.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Id => "id",
            Self::Window => "win",
            Self::String => "str",
            Self::Bytes => "bytes",
            Self::S32 => "int",
            Self::U32 => "uint",
            Self::Pointer => "ptr",
        }
    }

    /// Dear ImGui-style prefix annotation shown next to a stack entry.
    #[inline]
    pub const fn format_prefix(self) -> &'static str {
        match self {
            Self::Id => "(id)",
            Self::Window => "(win)",
            Self::String => "(str)",
            Self::Bytes => "(bytes)",
            Self::S32 => "(int)",
            Self::U32 => "(uint)",
            Self::Pointer => "(ptr)",
        }
    }
}

/// Borrowed operation descriptor for deterministic ID stack chain evaluation
/// via [`IdStackTool::resolve_query_from_chain`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IdStackOp<'a> {
    Str(&'a str),
    Bytes(&'a [u8]),
    Int(i32),
    UInt(u32),
    Ptr(usize),
}

// ---------------------------------------------------------------------------
// CRC32 seed trace
// ---------------------------------------------------------------------------

/// Single byte transition recorded while tracing an IEEE CRC32 hash.
///
/// `crc_after` holds the internal running (inverted) CRC register matching
/// Dear ImGui's `crc` variable in `ImHashStr` / `ImHashData`. Call [`Self::id`]
/// to obtain the finalized `Id(!self.crc_after)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Crc32SeedStep {
    pub index: usize,
    pub byte: u8,
    pub reset_to_seed: bool,
    pub crc_after: u32,
}

impl Crc32SeedStep {
    /// Returns the finalized CRC32 [`Id`] if hashing stopped immediately after this byte.
    #[inline]
    pub const fn id(&self) -> Id {
        Id(!self.crc_after)
    }
}

/// Reusable buffer capturing the byte-by-byte CRC32 seed trace for a single hash call.
#[derive(Clone, Debug, Default)]
pub struct Crc32SeedTrace {
    pub seed: Id,
    pub result: Id,
    pub reset_count: u32,
    pub last_reset_offset: Option<usize>,
    pub steps: Vec<Crc32SeedStep>,
}

impl Crc32SeedTrace {
    #[inline]
    pub const fn new() -> Self {
        Self {
            seed: Id::INVALID,
            result: Id::INVALID,
            reset_count: 0,
            last_reset_offset: None,
            steps: Vec::new(),
        }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            seed: Id::INVALID,
            result: Id::INVALID,
            reset_count: 0,
            last_reset_offset: None,
            steps: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.seed = Id::INVALID;
        self.result = Id::INVALID;
        self.reset_count = 0;
        self.last_reset_offset = None;
        self.steps.clear();
    }

    #[inline]
    pub fn has_triple_hash_reset(&self) -> bool {
        self.reset_count > 0
    }
}

/// Advances an internal IEEE CRC32 register by one byte.
#[inline]
const fn crc32_step(crc: u32, byte: u8) -> u32 {
    (crc >> 8) ^ CRC32_TABLE[((crc ^ byte as u32) & 0xFF) as usize]
}

/// Returns the byte offset of the last `###` reset sequence in `bytes`, if present.
///
/// Mirrors the exact reset trigger in Dear ImGui's `ImHashStr` and
/// `crate::types::hash_str`.
#[inline]
pub fn find_last_triple_hash(bytes: &[u8]) -> Option<usize> {
    let len = bytes.len();
    if len < 3 {
        return None;
    }
    let mut i = len - 3;
    loop {
        if bytes[i] == b'#' && bytes[i + 1] == b'#' && bytes[i + 2] == b'#' {
            return Some(i);
        }
        if i == 0 {
            return None;
        }
        i -= 1;
    }
}

/// Traces `crate::types::hash_str(bytes, seed)` into `out`, reusing `out.steps`
/// capacity (zero heap allocations after warmup).
pub fn trace_hash_str_into(bytes: &[u8], seed: u32, out: &mut Crc32SeedTrace) -> Id {
    out.clear();
    out.seed = Id(seed);
    let mut crc = !seed;
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        let c = bytes[i];
        let reset_to_seed = c == b'#' && i + 2 < len && bytes[i + 1] == b'#' && bytes[i + 2] == b'#';
        if reset_to_seed {
            crc = !seed;
            out.reset_count = out.reset_count.saturating_add(1);
            out.last_reset_offset = Some(i);
        }
        crc = crc32_step(crc, c);
        out.steps.push(Crc32SeedStep {
            index: i,
            byte: c,
            reset_to_seed,
            crc_after: crc,
        });
        i += 1;
    }
    let result = Id(!crc);
    out.result = result;
    result
}

/// Traces `crate::types::hash_data(bytes, seed)` into `out`, reusing `out.steps`
/// capacity (zero heap allocations after warmup).
pub fn trace_hash_data_into(bytes: &[u8], seed: u32, out: &mut Crc32SeedTrace) -> Id {
    out.clear();
    out.seed = Id(seed);
    let mut crc = !seed;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        crc = crc32_step(crc, b);
        out.steps.push(Crc32SeedStep {
            index: i,
            byte: b,
            reset_to_seed: false,
            crc_after: crc,
        });
        i += 1;
    }
    let result = Id(!crc);
    out.result = result;
    result
}

/// Allocates and returns a [`Crc32SeedTrace`] for `hash_str(bytes, seed)`.
pub fn trace_hash_str(bytes: &[u8], seed: u32) -> Crc32SeedTrace {
    let mut trace = Crc32SeedTrace::with_capacity(bytes.len());
    let _ = trace_hash_str_into(bytes, seed, &mut trace);
    trace
}

/// Allocates and returns a [`Crc32SeedTrace`] for `hash_data(bytes, seed)`.
pub fn trace_hash_data(bytes: &[u8], seed: u32) -> Crc32SeedTrace {
    let mut trace = Crc32SeedTrace::with_capacity(bytes.len());
    let _ = trace_hash_data_into(bytes, seed, &mut trace);
    trace
}

// ---------------------------------------------------------------------------
// Formatting & copy-hex helpers
// ---------------------------------------------------------------------------

/// Truncates `s` to at most `max_bytes` on a valid UTF-8 character boundary.
#[inline]
fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Formats `id` as uppercase 8-digit hex with a `0x` prefix (`"0x{:08X}"`),
/// matching Dear ImGui's `ShowIDStackToolWindow` output.
#[inline]
pub fn format_id_hex(id: Id, buf: &mut StackFmt<16>) -> &str {
    format_id_hex_ex(id, true, true, buf)
}

/// Formats `id` as fixed-width 8-digit hexadecimal into `buf` with configurable
/// `0x` prefix and letter casing.
pub fn format_id_hex_ex(id: Id, with_prefix: bool, uppercase: bool, buf: &mut StackFmt<16>) -> &str {
    buf.clear();
    match (with_prefix, uppercase) {
        (true, true) => {
            let _ = write!(buf, "0x{:08X}", id.raw());
        }
        (true, false) => {
            let _ = write!(buf, "0x{:08x}", id.raw());
        }
        (false, true) => {
            let _ = write!(buf, "{:08X}", id.raw());
        }
        (false, false) => {
            let _ = write!(buf, "{:08x}", id.raw());
        }
    }
    buf.as_str()
}

/// Formats `id` as `"0x{:08X}"` and writes it to `ctx`'s reusable clipboard buffer.
#[inline]
pub fn copy_id_hex_to_clipboard(ctx: &mut Context, id: Id) -> &str {
    copy_id_hex_to_clipboard_ex(ctx, id, true, true)
}

/// Formats `id` as hex and writes it to `ctx`'s reusable clipboard buffer.
pub fn copy_id_hex_to_clipboard_ex(
    ctx: &mut Context,
    id: Id,
    with_prefix: bool,
    uppercase: bool,
) -> &str {
    let mut buf = StackFmt::<16>::new();
    let hex = format_id_hex_ex(id, with_prefix, uppercase, &mut buf);
    ctx.set_clipboard_text(hex);
    ctx.get_clipboard_text()
}

/// Formats a full Dear ImGui-style ID stack breadcrumb path (e.g.
/// `"Main"/0x1234ABCD/"Save"`) into the reusable `out` buffer.
pub fn format_result_path_into(results: &[IdStackLevelInfo], out: &mut String) {
    out.clear();
    for (idx, level) in results.iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        match level.data_type {
            IdStackDataType::Window | IdStackDataType::String => {
                out.push('"');
                out.push_str(level.desc.as_str());
                out.push('"');
            }
            IdStackDataType::S32 | IdStackDataType::U32 => {
                out.push_str(level.desc.as_str());
            }
            IdStackDataType::Bytes | IdStackDataType::Pointer | IdStackDataType::Id => {
                let mut hex_buf = StackFmt::<16>::new();
                out.push_str(format_id_hex(level.id, &mut hex_buf));
            }
        }
    }
}

/// Formats `tool.results` into `tool.result_path_buf` and copies it to `ctx`'s clipboard.
pub fn copy_id_stack_path_to_clipboard<'a>(ctx: &'a mut Context, tool: &mut IdStackTool) -> &'a str {
    format_result_path_into(&tool.results, &mut tool.result_path_buf);
    ctx.set_clipboard_text(tool.result_path_buf.as_str());
    ctx.get_clipboard_text()
}

// ---------------------------------------------------------------------------
// IdStackLevelInfo (ImGuiStackLevelInfo)
// ---------------------------------------------------------------------------

/// Description of one resolved level in an ID stack query (`ImGuiStackLevelInfo`).
#[derive(Clone, Debug, Default)]
pub struct IdStackLevelInfo {
    /// Resulting hashed ID at this level.
    pub id: Id,
    /// Input CRC32 seed (previous level's ID, or `Id::INVALID` for root window).
    pub seed: Id,
    /// Frame number when this level was resolved.
    pub query_frame_count: i32,
    /// Whether this level matched the active query target.
    pub query_success: bool,
    /// Type of key pushed to produce [`Self::id`].
    pub data_type: IdStackDataType,
    /// `true` when hashing a string label triggered a `###` seed reset.
    pub triple_hash_reset: bool,
    /// Byte offset of the last `###` sequence in the label, if any.
    pub triple_hash_offset: Option<usize>,
    /// Fixed-capacity description buffer (zero heap allocation).
    pub desc: StackFmt<STACK_LEVEL_DESC_CAP>,
}

impl IdStackLevelInfo {
    /// Creates an empty level entry.
    #[inline]
    pub const fn new() -> Self {
        Self {
            id: Id::INVALID,
            seed: Id::INVALID,
            query_frame_count: -1,
            query_success: false,
            data_type: IdStackDataType::Id,
            triple_hash_reset: false,
            triple_hash_offset: None,
            desc: StackFmt::new(),
        }
    }

    /// Formats [`Self::seed`] as `"0x{:08X}"`.
    #[inline]
    pub fn format_seed_hex<'a>(&self, buf: &'a mut StackFmt<16>) -> &'a str {
        format_id_hex(self.seed, buf)
    }

    /// Formats [`Self::id`] as `"0x{:08X}"`.
    #[inline]
    pub fn format_id_hex<'a>(&self, buf: &'a mut StackFmt<16>) -> &'a str {
        format_id_hex(self.id, buf)
    }

    fn set_desc_str(&mut self, s: &str) {
        self.desc.clear();
        let _ = write!(&mut self.desc, "{}", truncate_utf8(s, STACK_LEVEL_DESC_CAP));
    }

    fn set_desc_bytes(&mut self, bytes: &[u8]) {
        self.desc.clear();
        let preview = bytes.len().min(8);
        for (i, b) in bytes[..preview].iter().enumerate() {
            if i > 0 {
                let _ = self.desc.push_char(' ');
            }
            let _ = write!(&mut self.desc, "{b:02X}");
        }
        if bytes.len() > preview {
            let _ = write!(&mut self.desc, " ... ({}B)", bytes.len());
        } else if bytes.is_empty() {
            let _ = write!(&mut self.desc, "<empty>");
        }
    }
}

// ---------------------------------------------------------------------------
// IdStackTool (ImGuiIDStackTool)
// ---------------------------------------------------------------------------

/// State model for Dear ImGui's ID Stack Tool (`ImGuiIDStackTool`).
///
/// Reuses all internal buffers across frames to keep hot loops allocation-free
/// after warmup.
#[derive(Clone, Debug)]
pub struct IdStackTool {
    /// Last frame index when the tool window was active (`LastActiveFrame`).
    pub last_active_frame: i32,
    /// Current query depth during multi-frame `DebugHookIdInfo` walking (`-1` when idle).
    pub stack_level: i32,
    /// ID currently being queried on this frame (`QueryId`).
    pub query_id: Id,
    /// Resolved ID stack levels, ordered root-to-leaf once completed.
    pub results: Vec<IdStackLevelInfo>,
    /// When `true`, pressing `Ctrl+C` copies the hovered/queried ID hex (or path with Shift).
    pub copy_to_clipboard_on_ctrl_c: bool,
    /// Timestamp (`ctx.time`) of the last clipboard copy operation.
    pub copy_to_clipboard_last_time: f64,
    /// Reusable buffer storing the breadcrumb path string (`ResultPathBuf`).
    pub result_path_buf: String,
    /// Freezes query updates so the user can inspect the captured stack.
    pub query_paused: bool,
    /// Displays the detailed CRC32 byte-by-byte seed trace panel in the window.
    pub show_seed_trace: bool,
    /// Reusable buffer holding the most recent CRC32 seed trace.
    pub seed_trace_buf: Crc32SeedTrace,

    // Internal tracking for the multi-frame leaf-to-root query state machine.
    query_target_id: Id,
    level_matched_this_frame: bool,
    query_complete: bool,
    results_from_hook: bool,
    last_snapshot_win_id: Id,
    last_snapshot_leaf_id: Id,
}

impl Default for IdStackTool {
    fn default() -> Self {
        Self::new()
    }
}

impl IdStackTool {
    /// Constructs a new idle ID Stack Tool with pre-reserved reusable buffers.
    pub fn new() -> Self {
        Self {
            last_active_frame: -1,
            stack_level: -1,
            query_id: Id::INVALID,
            results: Vec::with_capacity(16),
            copy_to_clipboard_on_ctrl_c: false,
            copy_to_clipboard_last_time: -1.0,
            result_path_buf: String::with_capacity(256),
            query_paused: false,
            show_seed_trace: false,
            seed_trace_buf: Crc32SeedTrace::with_capacity(64),
            query_target_id: Id::INVALID,
            level_matched_this_frame: false,
            query_complete: false,
            results_from_hook: false,
            last_snapshot_win_id: Id::INVALID,
            last_snapshot_leaf_id: Id::INVALID,
        }
    }

    /// Clears captured results and resets the query state machine while preserving capacity.
    pub fn clear(&mut self) {
        self.stack_level = -1;
        self.query_id = Id::INVALID;
        self.results.clear();
        self.result_path_buf.clear();
        self.seed_trace_buf.clear();
        self.query_target_id = Id::INVALID;
        self.level_matched_this_frame = false;
        self.query_complete = false;
        self.results_from_hook = false;
        self.last_snapshot_win_id = Id::INVALID;
        self.last_snapshot_leaf_id = Id::INVALID;
    }

    /// Returns `true` when the tool was active during the current or previous frame
    /// (`tool.LastActiveFrame >= g.FrameCount - 1`).
    #[inline]
    pub const fn is_active(&self, current_frame: i32) -> bool {
        self.last_active_frame >= current_frame - 1 && self.last_active_frame >= 0
    }

    /// Returns `true` when a multi-frame `DebugHookIdInfo` query is currently in flight.
    #[inline]
    pub const fn is_querying(&self) -> bool {
        self.stack_level >= 0 && self.query_id.is_valid()
    }

    /// Returns `true` when the most recent multi-frame hook query has finished resolving.
    #[inline]
    pub const fn is_query_complete(&self) -> bool {
        self.query_complete
    }

    /// Begins a frame of the Dear ImGui leaf-to-root `DebugHookIdInfo` query state machine.
    ///
    /// Call once per frame before UI submission when using hook-based resolution.
    /// If `target_id` changed, a new query starts immediately from `target_id`.
    /// Otherwise, if the previous frame matched a level, the query advances to that
    /// level's parent `seed` until `Id::INVALID` is reached, at which point `results`
    /// is reversed in-place to root-to-leaf order.
    pub fn begin_query_frame(&mut self, frame_count: i32, target_id: Id) {
        self.last_active_frame = frame_count;
        if self.query_paused {
            return;
        }

        if !target_id.is_valid() {
            if self.stack_level >= 0 {
                self.stack_level = -1;
                self.query_id = Id::INVALID;
                self.level_matched_this_frame = false;
            }
            return;
        }

        if target_id != self.query_target_id {
            self.results.clear();
            self.result_path_buf.clear();
            self.query_target_id = target_id;
            self.query_id = target_id;
            self.stack_level = 0;
            self.level_matched_this_frame = false;
            self.query_complete = false;
            self.results_from_hook = false;
            return;
        }

        if self.query_complete || self.stack_level < 0 {
            return;
        }

        if self.level_matched_this_frame {
            self.level_matched_this_frame = false;
            let prev_idx = self.stack_level as usize;
            let next_seed = self
                .results
                .get(prev_idx)
                .map_or(Id::INVALID, |lvl| lvl.seed);
            if !next_seed.is_valid() || prev_idx + 1 >= MAX_ID_STACK_QUERY_DEPTH {
                self.results.reverse();
                self.stack_level = -1;
                self.query_id = Id::INVALID;
                self.query_complete = true;
                self.results_from_hook = true;
            } else {
                self.stack_level += 1;
                self.query_id = next_seed;
            }
        } else {
            // Previous frame did not match `query_id`: finalize partial trace cleanly.
            self.results.reverse();
            self.stack_level = -1;
            self.query_id = Id::INVALID;
            self.query_complete = true;
            self.results_from_hook = !self.results.is_empty();
        }
    }

    /// Finalizes the current frame of a multi-frame query if desired immediately after
    /// UI submission (optional helper for single-step unit tests or end-of-frame callers).
    pub fn finish_query_frame(&mut self) {
        if self.query_paused || self.query_complete || self.stack_level < 0 {
            return;
        }
        if !self.level_matched_this_frame {
            self.results.reverse();
            self.stack_level = -1;
            self.query_id = Id::INVALID;
            self.query_complete = true;
            self.results_from_hook = !self.results.is_empty();
        } else {
            let prev_idx = self.stack_level as usize;
            let next_seed = self
                .results
                .get(prev_idx)
                .map_or(Id::INVALID, |lvl| lvl.seed);
            if !next_seed.is_valid() || prev_idx + 1 >= MAX_ID_STACK_QUERY_DEPTH {
                self.results.reverse();
                self.stack_level = -1;
                self.query_id = Id::INVALID;
                self.query_complete = true;
                self.results_from_hook = true;
                self.level_matched_this_frame = false;
            }
        }
    }

    /// Unified safe Rust equivalent of `ImGui::DebugHookIdInfo`.
    ///
    /// Matches `id == self.query_id` while querying and stores the level description,
    /// `seed`, `data_type`, and `###` reset metadata without allocating after warmup.
    #[allow(clippy::too_many_arguments)]
    pub fn debug_hook_id_info(
        &mut self,
        frame_count: i32,
        seed: Id,
        id: Id,
        data_type: IdStackDataType,
        desc_str: &str,
        bytes: &[u8],
        int_or_ptr_val: usize,
    ) {
        if self.query_paused || self.stack_level < 0 || id != self.query_id {
            return;
        }
        let idx = self.stack_level as usize;
        if idx >= MAX_ID_STACK_QUERY_DEPTH {
            return;
        }
        if self.results.len() <= idx {
            self.results.resize_with(idx + 1, IdStackLevelInfo::new);
        }

        let info = &mut self.results[idx];
        info.id = id;
        info.seed = seed;
        info.query_frame_count = frame_count;
        info.query_success = true;
        info.data_type = data_type;
        info.triple_hash_reset = false;
        info.triple_hash_offset = None;

        match data_type {
            IdStackDataType::Window | IdStackDataType::String => {
                info.triple_hash_offset = find_last_triple_hash(desc_str.as_bytes());
                info.triple_hash_reset = info.triple_hash_offset.is_some();
                info.set_desc_str(desc_str);
            }
            IdStackDataType::Bytes => {
                info.set_desc_bytes(bytes);
            }
            IdStackDataType::S32 => {
                info.desc.clear();
                let _ = write!(&mut info.desc, "{}", int_or_ptr_val as i32);
            }
            IdStackDataType::U32 => {
                info.desc.clear();
                let _ = write!(&mut info.desc, "{}", int_or_ptr_val as u32);
            }
            IdStackDataType::Pointer => {
                info.desc.clear();
                let _ = write!(&mut info.desc, "0x{int_or_ptr_val:X}");
            }
            IdStackDataType::Id => {
                info.desc.clear();
                if desc_str.is_empty() {
                    let _ = write!(&mut info.desc, "0x{:08X}", id.raw());
                } else {
                    info.set_desc_str(desc_str);
                }
            }
        }

        self.level_matched_this_frame = true;
    }

    #[inline]
    pub fn debug_hook_id_info_window(&mut self, frame_count: i32, id: Id, name: &str) {
        self.debug_hook_id_info(
            frame_count,
            Id::INVALID,
            id,
            IdStackDataType::Window,
            name,
            &[],
            0,
        );
    }

    #[inline]
    pub fn debug_hook_id_info_str(&mut self, frame_count: i32, seed: Id, id: Id, label: &str) {
        self.debug_hook_id_info(
            frame_count,
            seed,
            id,
            IdStackDataType::String,
            label,
            &[],
            0,
        );
    }

    #[inline]
    pub fn debug_hook_id_info_bytes(&mut self, frame_count: i32, seed: Id, id: Id, bytes: &[u8]) {
        self.debug_hook_id_info(
            frame_count,
            seed,
            id,
            IdStackDataType::Bytes,
            "",
            bytes,
            0,
        );
    }

    #[inline]
    pub fn debug_hook_id_info_int(&mut self, frame_count: i32, seed: Id, id: Id, value: i32) {
        self.debug_hook_id_info(
            frame_count,
            seed,
            id,
            IdStackDataType::S32,
            "",
            &[],
            value as usize,
        );
    }

    #[inline]
    pub fn debug_hook_id_info_uint(&mut self, frame_count: i32, seed: Id, id: Id, value: u32) {
        self.debug_hook_id_info(
            frame_count,
            seed,
            id,
            IdStackDataType::U32,
            "",
            &[],
            value as usize,
        );
    }

    #[inline]
    pub fn debug_hook_id_info_ptr(&mut self, frame_count: i32, seed: Id, id: Id, addr: usize) {
        self.debug_hook_id_info(
            frame_count,
            seed,
            id,
            IdStackDataType::Pointer,
            "",
            &[],
            addr,
        );
    }

    /// Snapshots a live window's `id_stack` directly from [`Context`] with zero
    /// multi-frame latency. Reuses `self.results` capacity.
    ///
    /// If `leaf_id` is `Some(lid)` and differs from the top of `window.id_stack`,
    /// an extra leaf row is appended representing the hovered/active item ID.
    pub fn snapshot_window_id_stack(
        &mut self,
        ctx: &Context,
        window_idx: WindowIdx,
        leaf_id: Option<Id>,
    ) {
        self.snapshot_window_id_stack_ex(ctx, window_idx, leaf_id, "(hovered/active)");
    }

    /// Extended live snapshot allowing a custom description for the optional leaf ID row.
    pub fn snapshot_window_id_stack_ex(
        &mut self,
        ctx: &Context,
        window_idx: WindowIdx,
        leaf_id: Option<Id>,
        leaf_desc: &str,
    ) {
        if !window_idx.is_valid() || window_idx.as_usize() >= ctx.windows.len() {
            return;
        }
        let win = &ctx.windows[window_idx.as_usize()];
        let frame_count = ctx.frame_count;
        self.results.clear();
        self.results_from_hook = false;
        self.query_complete = true;
        self.stack_level = -1;
        self.last_snapshot_win_id = win.id;
        self.last_snapshot_leaf_id = leaf_id.unwrap_or(Id::INVALID);

        let mut prev_id = Id::INVALID;
        for (i, &stack_id) in win.id_stack.iter().enumerate() {
            let mut info = IdStackLevelInfo::new();
            info.id = stack_id;
            info.seed = prev_id;
            info.query_frame_count = frame_count;
            info.query_success = true;
            if i == 0 {
                info.data_type = IdStackDataType::Window;
                info.triple_hash_offset = find_last_triple_hash(win.name.as_bytes());
                info.triple_hash_reset = info.triple_hash_offset.is_some();
                info.set_desc_str(win.name.as_str());
            } else {
                info.data_type = IdStackDataType::Id;
                let _ = write!(&mut info.desc, "stack[{i}]");
            }
            self.results.push(info);
            prev_id = stack_id;
        }

        if let Some(lid) = leaf_id
            && lid.is_valid()
            && lid != prev_id
        {
            let mut info = IdStackLevelInfo::new();
            info.id = lid;
            info.seed = prev_id;
            info.query_frame_count = frame_count;
            info.query_success = true;
            info.data_type = IdStackDataType::Id;
            info.set_desc_str(leaf_desc);
            self.results.push(info);
        }

        if self.show_seed_trace && !win.name.is_empty() {
            let _ = trace_hash_str_into(win.name.as_bytes(), 0, &mut self.seed_trace_buf);
        }
    }

    /// Deterministically evaluates a sequence of [`IdStackOp`] entries starting
    /// from `(window_name, root_window_id)`, populating `self.results` (root-to-leaf)
    /// and updating `self.seed_trace_buf` for the last operation.
    ///
    /// Returns the final hashed [`Id`]. Zero heap allocations after warmup.
    pub fn resolve_query_from_chain(
        &mut self,
        frame_count: i32,
        window_name: &str,
        root_window_id: Id,
        ops: &[IdStackOp<'_>],
    ) -> Id {
        self.results.clear();
        self.results_from_hook = false;
        self.query_complete = true;
        self.stack_level = -1;

        let win_id = if root_window_id.is_valid() {
            root_window_id
        } else {
            trace_hash_str_into(window_name.as_bytes(), 0, &mut self.seed_trace_buf)
        };
        if root_window_id.is_valid() {
            let _ = trace_hash_str_into(window_name.as_bytes(), 0, &mut self.seed_trace_buf);
        }

        let mut win_info = IdStackLevelInfo::new();
        win_info.id = win_id;
        win_info.seed = Id::INVALID;
        win_info.query_frame_count = frame_count;
        win_info.query_success = true;
        win_info.data_type = IdStackDataType::Window;
        win_info.triple_hash_offset = find_last_triple_hash(window_name.as_bytes());
        win_info.triple_hash_reset = win_info.triple_hash_offset.is_some();
        win_info.set_desc_str(window_name);
        self.results.push(win_info);

        let mut seed = win_id;
        for &op in ops {
            let mut info = IdStackLevelInfo::new();
            info.seed = seed;
            info.query_frame_count = frame_count;
            info.query_success = true;

            let next_id = match op {
                IdStackOp::Str(s) => {
                    let id = trace_hash_str_into(s.as_bytes(), seed.raw(), &mut self.seed_trace_buf);
                    debug_assert_eq!(id, hash_str(s.as_bytes(), seed.raw()));
                    info.data_type = IdStackDataType::String;
                    info.triple_hash_reset = self.seed_trace_buf.has_triple_hash_reset();
                    info.triple_hash_offset = self.seed_trace_buf.last_reset_offset;
                    info.set_desc_str(s);
                    id
                }
                IdStackOp::Bytes(b) => {
                    let id = trace_hash_data_into(b, seed.raw(), &mut self.seed_trace_buf);
                    debug_assert_eq!(id, hash_data(b, seed.raw()));
                    info.data_type = IdStackDataType::Bytes;
                    info.set_desc_bytes(b);
                    id
                }
                IdStackOp::Int(v) => {
                    let bytes = v.to_le_bytes();
                    let id = trace_hash_data_into(&bytes, seed.raw(), &mut self.seed_trace_buf);
                    debug_assert_eq!(id, hash_data(&bytes, seed.raw()));
                    info.data_type = IdStackDataType::S32;
                    let _ = write!(&mut info.desc, "{v}");
                    id
                }
                IdStackOp::UInt(v) => {
                    let bytes = v.to_le_bytes();
                    let id = trace_hash_data_into(&bytes, seed.raw(), &mut self.seed_trace_buf);
                    debug_assert_eq!(id, hash_data(&bytes, seed.raw()));
                    info.data_type = IdStackDataType::U32;
                    let _ = write!(&mut info.desc, "{v}");
                    id
                }
                IdStackOp::Ptr(addr) => {
                    let bytes = addr.to_le_bytes();
                    let id = trace_hash_data_into(&bytes, seed.raw(), &mut self.seed_trace_buf);
                    debug_assert_eq!(id, hash_data(&bytes, seed.raw()));
                    info.data_type = IdStackDataType::Pointer;
                    let _ = write!(&mut info.desc, "0x{addr:X}");
                    id
                }
            };

            info.id = next_id;
            self.results.push(info);
            seed = next_id;
        }

        self.query_target_id = seed;
        seed
    }
}

// ---------------------------------------------------------------------------
// Interactive tool window (ImGui::ShowIDStackToolWindow)
// ---------------------------------------------------------------------------

/// Dear ImGui-equivalent ID Stack Tool window (`ImGui::ShowIDStackToolWindow`).
///
/// Inspects the live hovered/active item ID and enclosing window ID stack,
/// highlights `###` CRC32 seed resets, optionally traces byte-by-byte CRC32
/// evolution, and provides one-click / `Ctrl+C` hex and path clipboard copy.
pub fn show_id_stack_tool_window(ctx: &mut Context, open: &mut bool, state: &mut IdStackTool) {
    if !*open {
        return;
    }

    state.last_active_frame = ctx.frame_count;

    let hovered_id = if ctx.hovered_id.is_valid() {
        ctx.hovered_id
    } else {
        ctx.hovered_id_previous_frame
    };
    let active_id = ctx.active_id;
    let target_id = if hovered_id.is_valid() {
        hovered_id
    } else {
        active_id
    };

    // Snapshot the hovered/focused window's live ID stack when no hook result is active.
    if !state.query_paused && !state.results_from_hook {
        let win_idx = if ctx.hovered_window_idx.is_valid() {
            ctx.hovered_window_idx
        } else if ctx.nav_window_idx.is_valid() {
            ctx.nav_window_idx
        } else {
            ctx.current_window_idx
        };
        if win_idx.is_valid() {
            let leaf_opt = if target_id.is_valid() {
                Some(target_id)
            } else {
                None
            };
            state.snapshot_window_id_stack(ctx, win_idx, leaf_opt);
        }
    }

    // Handle Ctrl+C clipboard copy shortcut.
    if state.copy_to_clipboard_on_ctrl_c
        && ctx.io.key_ctrl
        && ctx.io.is_key_pressed(Key::C, false)
    {
        if ctx.io.key_shift && !state.results.is_empty() {
            let _ = copy_id_stack_path_to_clipboard(ctx, state);
            state.copy_to_clipboard_last_time = ctx.time;
        } else if target_id.is_valid() {
            let _ = copy_id_hex_to_clipboard(ctx, target_id);
            state.copy_to_clipboard_last_time = ctx.time;
        }
    }

    ctx.set_next_window_pos(Vec2::new(620.0, 40.0), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(420.0, 260.0), Cond::FIRST_USE_EVER);

    let expanded = ctx.begin_ex("ID Stack Tool", Some(open), WindowFlags::NONE);
    if !expanded {
        ctx.end();
        return;
    }

    let mut line_buf = StackFmt::<96>::new();
    let mut hex_buf = StackFmt::<16>::new();

    // Hovered / Active ID readout + Copy Hex button.
    let _ = write!(
        &mut line_buf,
        "Hovered: {}  |  Active: 0x{:08X}",
        format_id_hex(hovered_id, &mut hex_buf),
        active_id.raw()
    );
    text(ctx, line_buf.as_str());
    if target_id.is_valid() {
        ctx.same_line();
        if small_button(ctx, "Copy Hex") {
            let _ = copy_id_hex_to_clipboard(ctx, target_id);
            state.copy_to_clipboard_last_time = ctx.time;
        }
        if ctx.is_item_hovered(HoveredFlags::NONE) {
            set_tooltip(ctx, "Copy target ID as 0xXXXXXXXX hex");
        }
    }

    checkbox(
        ctx,
        "Copy to clipboard on Ctrl+C",
        &mut state.copy_to_clipboard_on_ctrl_c,
    );
    ctx.same_line();
    checkbox(ctx, "Pause", &mut state.query_paused);
    ctx.same_line();
    checkbox(ctx, "Seed Trace", &mut state.show_seed_trace);

    if state.copy_to_clipboard_last_time >= 0.0
        && (ctx.time - state.copy_to_clipboard_last_time) < COPY_FEEDBACK_DURATION_SECS
    {
        let col = ctx.get_color_u32(Col::CheckMark);
        text_colored(ctx, col, "Copied to clipboard!");
    }

    separator(ctx);

    // Resolved ID Stack table.
    let table_flags = TableFlags::BORDERS
        | TableFlags::ROW_BG
        | TableFlags::RESIZABLE
        | TableFlags::NO_SAVED_SETTINGS
        | TableFlags::SIZING_STRETCH_PROP;
    if begin_table_ex(ctx, "##id_stack_table", 4, table_flags, Vec2::ZERO, 0.0) {
        table_setup_column_ex(ctx, "Level", TableColumnFlags::WIDTH_FIXED, 42.0, Id(1));
        table_setup_column_ex(ctx, "Seed", TableColumnFlags::WIDTH_FIXED, 86.0, Id(2));
        table_setup_column_ex(ctx, "Value", TableColumnFlags::WIDTH_STRETCH, 1.0, Id(3));
        table_setup_column_ex(ctx, "Result ID", TableColumnFlags::WIDTH_FIXED, 86.0, Id(4));
        table_headers_row(ctx);

        let highlight_col = ctx.get_color_u32(Col::CheckMark);
        for (i, lvl) in state.results.iter().enumerate() {
            table_next_row(ctx);
            if table_next_column(ctx) {
                line_buf.clear();
                let _ = write!(&mut line_buf, "{i}");
                text(ctx, line_buf.as_str());
            }
            if table_next_column(ctx) {
                let s = lvl.format_seed_hex(&mut hex_buf);
                text_disabled(ctx, s);
            }
            if table_next_column(ctx) {
                line_buf.clear();
                let _ = write!(
                    &mut line_buf,
                    "{} {}",
                    lvl.data_type.format_prefix(),
                    lvl.desc.as_str()
                );
                if lvl.triple_hash_reset {
                    let _ = write!(&mut line_buf, " [###]");
                    text_colored(ctx, highlight_col, line_buf.as_str());
                } else {
                    text(ctx, line_buf.as_str());
                }
            }
            if table_next_column(ctx) {
                let s = lvl.format_id_hex(&mut hex_buf);
                text(ctx, s);
            }
        }
        end_table(ctx);
    }

    if !state.results.is_empty() {
        format_result_path_into(&state.results, &mut state.result_path_buf);
        text_disabled(ctx, state.result_path_buf.as_str());
        if button(ctx, "Copy Path") {
            ctx.set_clipboard_text(state.result_path_buf.as_str());
            state.copy_to_clipboard_last_time = ctx.time;
        }
    }

    // Optional CRC32 seed trace detail section.
    if state.show_seed_trace {
        separator(ctx);
        line_buf.clear();
        let _ = write!(
            &mut line_buf,
            "CRC32 Trace: seed={} result={} resets={} steps={}",
            format_id_hex(state.seed_trace_buf.seed, &mut hex_buf),
            format_id_hex_ex(state.seed_trace_buf.result, true, true, &mut StackFmt::<16>::new()),
            state.seed_trace_buf.reset_count,
            state.seed_trace_buf.steps.len()
        );
        text(ctx, line_buf.as_str());

        let total = state.seed_trace_buf.steps.len();
        let start = total.saturating_sub(12);
        let reset_col = ctx.get_color_u32(Col::CheckMark);
        for step in &state.seed_trace_buf.steps[start..total] {
            line_buf.clear();
            let ch = if step.byte.is_ascii_graphic() || step.byte == b' ' {
                step.byte as char
            } else {
                '.'
            };
            let _ = write!(
                &mut line_buf,
                "  [{:02}] 0x{:02X} '{}' -> crc=0x{:08X} id=0x{:08X}{}",
                step.index,
                step.byte,
                ch,
                step.crc_after,
                step.id().raw(),
                if step.reset_to_seed { "  <-- ### reset" } else { "" }
            );
            if step.reset_to_seed {
                text_colored(ctx, reset_col, line_buf.as_str());
            } else {
                text_disabled(ctx, line_buf.as_str());
            }
        }
    }

    ctx.end();
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_hash_data_matches_types_crc32() {
        let cases: &[(&[u8], u32)] = &[
            (b"", 0),
            (b"", 0x1234_5678),
            (b"123456789", 0),
            (b"rimgui", 42),
            (&[0, 1, 2, 254, 255], 0xDEAD_BEEF),
        ];
        let mut trace = Crc32SeedTrace::new();
        for &(bytes, seed) in cases {
            let traced = trace_hash_data_into(bytes, seed, &mut trace);
            let expected = hash_data(bytes, seed);
            assert_eq!(traced, expected);
            assert_eq!(trace.result, expected);
            assert_eq!(trace.seed, Id(seed));
            assert_eq!(trace.reset_count, 0);
            assert_eq!(trace.last_reset_offset, None);
            assert_eq!(trace.steps.len(), bytes.len());
            if let Some(last) = trace.steps.last() {
                assert_eq!(last.id(), expected);
            }
        }
    }

    #[test]
    fn trace_hash_str_tracks_triple_hash_resets() {
        let seed = 0xCAFE_BABE;
        let mut trace = Crc32SeedTrace::new();

        let id = trace_hash_str_into(b"Visible###ID", seed, &mut trace);
        assert_eq!(id, hash_str(b"Visible###ID", seed));
        assert_eq!(id, hash_str(b"###ID", seed));
        assert_eq!(trace.reset_count, 1);
        assert_eq!(trace.last_reset_offset, Some(7));
        assert!(trace.steps[7].reset_to_seed);
        assert!(!trace.steps[6].reset_to_seed);

        // Multiple overlapping `###` resets (`####` triggers at 0 and 1).
        let id2 = trace_hash_str_into(b"####", seed, &mut trace);
        assert_eq!(id2, hash_str(b"####", seed));
        assert_eq!(trace.reset_count, 2);
        assert_eq!(trace.last_reset_offset, Some(1));
        assert!(trace.steps[0].reset_to_seed);
        assert!(trace.steps[1].reset_to_seed);
        assert!(!trace.steps[2].reset_to_seed);

        // `##` alone does not reset.
        let id3 = trace_hash_str_into(b"Label##Hidden", seed, &mut trace);
        assert_eq!(id3, hash_str(b"Label##Hidden", seed));
        assert_eq!(trace.reset_count, 0);
        assert_eq!(trace.last_reset_offset, None);

        // UTF-8 label with `###`.
        let utf8 = "Zażółć###id".as_bytes();
        let id4 = trace_hash_str_into(utf8, seed, &mut trace);
        assert_eq!(id4, hash_str(utf8, seed));
        assert_eq!(trace.reset_count, 1);
        assert_eq!(trace.last_reset_offset, find_last_triple_hash(utf8));
    }

    #[test]
    fn find_last_triple_hash_edge_cases() {
        assert_eq!(find_last_triple_hash(b""), None);
        assert_eq!(find_last_triple_hash(b"#"), None);
        assert_eq!(find_last_triple_hash(b"##"), None);
        assert_eq!(find_last_triple_hash(b"###"), Some(0));
        assert_eq!(find_last_triple_hash(b"a###b###c"), Some(5));
        assert_eq!(find_last_triple_hash(b"a##b#"), None);
    }

    #[test]
    fn format_and_copy_hex_helpers() {
        let mut buf = StackFmt::<16>::new();
        assert_eq!(format_id_hex(Id(0), &mut buf), "0x00000000");
        assert_eq!(format_id_hex(Id(0x00AB_CDEF), &mut buf), "0x00ABCDEF");
        assert_eq!(format_id_hex_ex(Id(0x00AB_CDEF), true, false, &mut buf), "0x00abcdef");
        assert_eq!(format_id_hex_ex(Id(0x00AB_CDEF), false, true, &mut buf), "00ABCDEF");
        assert_eq!(format_id_hex_ex(Id(u32::MAX), false, false, &mut buf), "ffffffff");

        let mut ctx = Context::new();
        let copied = copy_id_hex_to_clipboard(&mut ctx, Id(0xDEAD_BEEF));
        assert_eq!(copied, "0xDEADBEEF");
        assert!(ctx.clipboard_dirty);

        ctx.clipboard_dirty = false;
        let copied2 = copy_id_hex_to_clipboard_ex(&mut ctx, Id(0x0012_34AB), false, false);
        assert_eq!(copied2, "001234ab");
        assert!(ctx.clipboard_dirty);
    }

    #[test]
    fn multi_frame_debug_hook_query_resolves_leaf_to_root() {
        let win_id = hash_str(b"App", 0);
        let group_id = hash_str(b"Panel###P", win_id.raw());
        let item_id = hash_str(b"Save", group_id.raw());

        let mut tool = IdStackTool::new();
        assert!(!tool.is_active(0));
        assert!(!tool.is_querying());

        // Frame 1: target leaf `item_id`.
        tool.begin_query_frame(1, item_id);
        assert!(tool.is_active(1));
        assert!(tool.is_querying());
        tool.debug_hook_id_info_window(1, win_id, "App");
        tool.debug_hook_id_info_str(1, win_id, group_id, "Panel###P");
        tool.debug_hook_id_info_str(1, group_id, item_id, "Save");
        assert_eq!(tool.results.len(), 1);
        assert_eq!(tool.results[0].id, item_id);
        assert_eq!(tool.results[0].seed, group_id);

        // Frame 2: automatically advances to `group_id`.
        tool.begin_query_frame(2, item_id);
        assert_eq!(tool.query_id, group_id);
        assert_eq!(tool.stack_level, 1);
        tool.debug_hook_id_info_window(2, win_id, "App");
        tool.debug_hook_id_info_str(2, win_id, group_id, "Panel###P");
        tool.debug_hook_id_info_str(2, group_id, item_id, "Save");
        assert_eq!(tool.results[1].id, group_id);
        assert!(tool.results[1].triple_hash_reset);
        assert_eq!(tool.results[1].triple_hash_offset, Some(5));

        // Frame 3: advances to root window `win_id`.
        tool.begin_query_frame(3, item_id);
        assert_eq!(tool.query_id, win_id);
        assert_eq!(tool.stack_level, 2);
        tool.debug_hook_id_info_window(3, win_id, "App");

        // Frame 4: completes and reverses to root-to-leaf order.
        tool.begin_query_frame(4, item_id);
        assert!(tool.is_query_complete());
        assert!(!tool.is_querying());
        assert_eq!(tool.results.len(), 3);
        assert_eq!(tool.results[0].id, win_id);
        assert_eq!(tool.results[0].data_type, IdStackDataType::Window);
        assert_eq!(tool.results[1].id, group_id);
        assert_eq!(tool.results[2].id, item_id);

        let mut ctx = Context::new();
        let path = copy_id_stack_path_to_clipboard(&mut ctx, &mut tool);
        assert_eq!(path, "\"App\"/\"Panel###P\"/\"Save\"");
    }

    #[test]
    fn resolve_query_from_chain_and_reuse_buffers() {
        let mut tool = IdStackTool::new();
        let ops = [
            IdStackOp::Str("Section###S"),
            IdStackOp::Int(7),
            IdStackOp::UInt(9),
            IdStackOp::Bytes(b"raw"),
            IdStackOp::Ptr(0x1040),
        ];

        let final_id = tool.resolve_query_from_chain(10, "Root", Id::INVALID, &ops);
        assert!(final_id.is_valid());
        assert_eq!(tool.results.len(), 6);
        assert!(tool.results[1].triple_hash_reset);
        assert_eq!(tool.results[2].desc.as_str(), "7");
        assert_eq!(tool.results[3].desc.as_str(), "9");
        assert_eq!(tool.results[4].desc.as_str(), "72 61 77");
        assert_eq!(tool.results[5].desc.as_str(), "0x1040");

        // Verify buffer capacities remain stable after warmup.
        let results_cap = tool.results.capacity();
        let trace_cap = tool.seed_trace_buf.steps.capacity();
        format_result_path_into(&tool.results, &mut tool.result_path_buf);
        let path_cap = tool.result_path_buf.capacity();

        for frame in 11..16 {
            let id2 = tool.resolve_query_from_chain(frame, "Root", Id::INVALID, &ops);
            assert_eq!(id2, final_id);
            format_result_path_into(&tool.results, &mut tool.result_path_buf);
        }
        assert_eq!(tool.results.capacity(), results_cap);
        assert_eq!(tool.seed_trace_buf.steps.capacity(), trace_cap);
        assert_eq!(tool.result_path_buf.capacity(), path_cap);
    }

    #[test]
    fn paused_and_unmatched_query_edge_cases() {
        let mut tool = IdStackTool::new();
        let id = Id(0x1111_2222);

        // Idle hook call is a no-op.
        tool.debug_hook_id_info_str(1, Id::INVALID, id, "Ignored");
        assert!(tool.results.is_empty());

        // Unmatched query finalizes cleanly with empty results.
        tool.begin_query_frame(2, id);
        tool.finish_query_frame();
        assert!(tool.is_query_complete());
        assert!(tool.results.is_empty());

        // Paused tool preserves captured results.
        let _ = tool.resolve_query_from_chain(3, "Win", Id::INVALID, &[IdStackOp::Str("Btn")]);
        tool.query_paused = true;
        tool.begin_query_frame(4, Id(0x9999_8888));
        assert_eq!(tool.results.len(), 2);
        assert_eq!(tool.results[0].desc.as_str(), "Win");
    }

    #[test]
    fn utf8_description_truncation_is_boundary_safe() {
        let mut info = IdStackLevelInfo::new();
        let long_utf8 = "é".repeat(50); // 100 bytes > STACK_LEVEL_DESC_CAP (64)
        info.set_desc_str(&long_utf8);
        assert!(info.desc.len() <= STACK_LEVEL_DESC_CAP);
        assert_eq!(info.desc.len() % 2, 0);
        assert!(info.desc.as_str().chars().all(|c| c == 'é'));
    }

    #[test]
    fn show_id_stack_tool_window_smoke_and_ctrl_c() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        let mut tool = IdStackTool::new();
        tool.copy_to_clipboard_on_ctrl_c = true;
        tool.show_seed_trace = true;

        // Closed early-out does not mark tool active.
        let mut open = false;
        ctx.new_frame();
        show_id_stack_tool_window(&mut ctx, &mut open, &mut tool);
        let _ = ctx.render();
        assert!(!tool.is_active(ctx.frame_count));

        // Open with a live hovered window, pushed ID stack, and Ctrl+C copy.
        open = true;
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::C, true);
        ctx.new_frame();
        let _ = ctx.begin("Target");
        ctx.push_id_str("Group");
        let leaf = ctx.get_id_str("Action");
        ctx.hovered_window_idx = ctx.current_window_idx;
        ctx.hovered_id = leaf;
        show_id_stack_tool_window(&mut ctx, &mut open, &mut tool);
        ctx.pop_id();
        ctx.end();
        let dd = ctx.render();

        assert!(dd.valid);
        assert!(tool.is_active(ctx.frame_count));
        assert_eq!(tool.results.len(), 3);
        let mut expected_hex = StackFmt::<16>::new();
        assert_eq!(
            ctx.get_clipboard_text(),
            format_id_hex(leaf, &mut expected_hex)
        );
    }
}
