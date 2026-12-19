// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `ImGuiSettingsHandler` registry, INI dispatcher, and built-in handlers.
//!
//! This module provides a pure safe Rust (Edition 2024, zero external dependencies,
//! zero `unsafe`, zero `static mut`, zero `Rc<RefCell<..>>`) 1:1 port of Dear ImGui's
//! pluggable settings handler subsystem:
//!
//! - [`IniSectionHeader`] — parses and formats `[Type][Name]` INI section headers.
//! - [`SettingsHandler`] — trait mirroring `ImGuiSettingsHandler` (`type_name`,
//!   `clear_all`, `read_open`, `read_line`, `apply_all`, `write_all`).
//! - [`SettingsRegistry`] — owns registered handlers, preserves unknown sections for
//!   lossless passthrough, tolerates malformed lines with non-fatal [`IniDiagnostic`]
//!   reports, and tracks `IniSavingRate` dirty timers.
//! - [`load_ini_from_memory`] & [`save_ini_to_string`] — top-level helpers mirroring
//!   `LoadIniSettingsFromMemory` and `SaveIniSettingsToMemory`.
//! - [`WindowSettingsHandler`] — built-in `[Window][Name]` sample handler.
//! - [`TableSettingsHandler`] — built-in `[Table][0xID,Cols]` sample handler.
//!
//! # INI Lifecycle
//!
//! ```text
//! load_ini_from_memory:
//!   1. (optional) clear_all() on all handlers when IniLoadOptions::clear_before_load is true
//!   2. read_init() on all registered handlers
//!   3. for each [Type][Name] section:
//!        - registered handler => read_open(name), then read_line(handle, line) for each body line
//!        - unregistered type  => stored verbatim in UnknownIniSection when preservation is enabled
//!        - malformed header   => diagnostic recorded, active section cleared
//!   4. (optional) apply_all() on all registered handlers
//!
//! save_ini_to_string:
//!   1. (optional) header comment
//!   2. write_all(&mut buf) on each registered handler
//!   3. (optional) verbatim replay of preserved unknown sections
//! ```
//!
//! # Passthrough Preservation
//!
//! Sections whose `[Type]` has no registered handler (for example, `[Docking][Data]`
//! or a plugin loaded later) are preserved verbatim in [`UnknownIniSection`] records.
//! When the owning handler is registered later, [`SettingsRegistry::replay_unknown_sections_for`]
//! dispatches those preserved lines to it and removes them from the unknown store.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::fmt;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default delay (in seconds) before dirty settings should be flushed to disk.
/// Mirrors Dear ImGui's `ImGuiIO::IniSavingRate`.
pub const DEFAULT_INI_SAVING_RATE: f32 = 5.0;

/// Default maximum line length (in bytes) accepted during INI parsing.
/// Longer lines produce an [`IniDiagnosticKind::MalformedLine`] diagnostic and are skipped.
pub const DEFAULT_MAX_INI_LINE_LENGTH: usize = 65_536;

/// Default maximum number of diagnostics retained in an [`IniLoadReport`].
pub const DEFAULT_MAX_INI_DIAGNOSTICS: usize = 256;

/// Built-in INI section type name for window persistence (`[Window][Name]`).
pub const WINDOW_SETTINGS_TYPE_NAME: &str = "Window";

/// Built-in INI section type name for table persistence (`[Table][0xID,Cols]`).
pub const TABLE_SETTINGS_TYPE_NAME: &str = "Table";

/// Maximum column count accepted in `[Table][0xID,Cols]` sections.
/// Mirrors Dear ImGui's `IMGUI_TABLE_MAX_COLUMNS`.
pub const TABLE_MAX_COLUMNS: usize = 512;

/// Default initial byte capacity used when serializing INI text.
const DEFAULT_SAVE_BUFFER_CAPACITY: usize = 1_024;

// ---------------------------------------------------------------------------
// Hashing (Dear ImGui ImHashStr semantics with `###` reset)
// ---------------------------------------------------------------------------

/// Standard IEEE 802.3 CRC-32 lookup table generated at compile time.
const CRC32_TABLE: [u32; 256] = build_crc32_table();

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

/// Computes Dear ImGui-compatible CRC-32 string hash with `###` ID reset.
///
/// Whenever the sequence `###` appears in `text`, the running hash resets to
/// `seed`, so `"Save###Action"` and `"Cancel###Action"` produce identical IDs.
pub fn hash_str_id_with_seed(text: &str, seed: u32) -> u32 {
    let bytes = text.as_bytes();
    let initial = !seed;
    let mut crc = initial;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' && i + 2 < bytes.len() && bytes[i + 1] == b'#' && bytes[i + 2] == b'#' {
            crc = initial;
        }
        let table_idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[table_idx];
        i += 1;
    }
    !crc
}

/// Computes Dear ImGui-compatible string ID hash using seed `0`.
#[inline]
pub fn hash_str_id(text: &str) -> u32 {
    hash_str_id_with_seed(text, 0)
}

// ---------------------------------------------------------------------------
// Parsing & Formatting Helpers
// ---------------------------------------------------------------------------

/// Validates whether `type_name` is acceptable as an INI `[Type]` identifier.
///
/// A valid type name is non-empty and contains no `[`, `]`, `\r`, `\n`, or `\0`.
#[inline]
pub fn is_valid_type_name(type_name: &str) -> bool {
    !type_name.is_empty()
        && !type_name
            .bytes()
            .any(|b| matches!(b, b'[' | b']' | b'\r' | b'\n' | b'\0'))
}

/// Zero-allocation line iterator supporting `\n`, `\r\n`, and lone `\r`.
struct IniLines<'a> {
    remaining: &'a str,
}

impl<'a> IniLines<'a> {
    #[inline]
    fn new(input: &'a str) -> Self {
        let stripped = input.strip_prefix('\u{FEFF}').unwrap_or(input);
        Self {
            remaining: stripped,
        }
    }
}

impl<'a> Iterator for IniLines<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining.is_empty() {
            return None;
        }
        let bytes = self.remaining.as_bytes();
        let mut pos = 0;
        while pos < bytes.len() {
            match bytes[pos] {
                b'\n' => {
                    let line = &self.remaining[..pos];
                    self.remaining = &self.remaining[pos + 1..];
                    return Some(line);
                }
                b'\r' => {
                    let line = &self.remaining[..pos];
                    if pos + 1 < bytes.len() && bytes[pos + 1] == b'\n' {
                        self.remaining = &self.remaining[pos + 2..];
                    } else {
                        self.remaining = &self.remaining[pos + 1..];
                    }
                    return Some(line);
                }
                _ => pos += 1,
            }
        }
        let line = self.remaining;
        self.remaining = "";
        Some(line)
    }
}

/// Parses an unsigned 32-bit hexadecimal integer with an optional `0x`/`0X` prefix.
pub fn parse_hex_u32(text: &str) -> Option<u32> {
    let trimmed = text.trim();
    let digits = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if digits.is_empty() {
        return None;
    }
    u32::from_str_radix(digits, 16).ok()
}

/// Parses a Dear ImGui boolean flag (`"0"` -> `false`, `"1"` -> `true`).
#[inline]
pub fn parse_bool_flag(text: &str) -> Option<bool> {
    match text.trim() {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Parses a finite `f32` value, rejecting `NaN` and infinities.
#[inline]
pub fn parse_finite_f32(text: &str) -> Option<f32> {
    let value: f32 = text.trim().parse().ok()?;
    if value.is_finite() { Some(value) } else { None }
}

/// Parses a comma-separated pair of finite floats (`"x,y"`).
pub fn parse_vec2_csv(text: &str) -> Option<[f32; 2]> {
    let (x_str, y_str) = text.split_once(',')?;
    let x = parse_finite_f32(x_str)?;
    let y = parse_finite_f32(y_str)?;
    Some([x, y])
}

/// Writes `value` in compact INI form: exact integers avoid `.0`, fractions
/// keep up to 4 decimal places without trailing zeroes, and `-0.0` normalizes to `0`.
pub fn format_compact_f32(out: &mut String, value: f32) {
    use fmt::Write as _;

    if !value.is_finite() {
        out.push('0');
        return;
    }
    let normalized = if value == 0.0 { 0.0 } else { value };
    if normalized.fract() == 0.0 && (-2_147_483_520.0..=2_147_483_520.0).contains(&normalized) {
        let _ = write!(out, "{}", normalized as i64);
        return;
    }
    let raw = format!("{normalized:.4}");
    let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        out.push('0');
    } else {
        out.push_str(trimmed);
    }
}

/// Appends text into `out`, converting `\r\n`, `\r`, and `\n` to `eol`.
fn append_normalized_lines(out: &mut String, text: &str, eol: &str) {
    let mut first = true;
    for line in IniLines::new(text) {
        if !first {
            out.push_str(eol);
        }
        out.push_str(line);
        first = false;
    }
    if text.ends_with('\n') || text.ends_with('\r') {
        out.push_str(eol);
    }
}

/// Strips trailing `\n` / `\r` sequences from `out` in place.
fn trim_trailing_line_endings(out: &mut String) {
    while out.ends_with('\n') || out.ends_with('\r') {
        out.pop();
    }
}

// ---------------------------------------------------------------------------
// IniSectionHeader & OwnedIniSectionHeader
// ---------------------------------------------------------------------------

/// Borrowed parsed representation of a Dear ImGui `[Type][Name]` INI section header.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct IniSectionHeader<'a> {
    /// Handler type identifier (e.g., `"Window"`, `"Table"`).
    pub type_name: &'a str,
    /// Section instance name (e.g., `"Debug##Default"`, `"0x4A98C47E,4"`).
    pub name: &'a str,
}

impl<'a> IniSectionHeader<'a> {
    /// Constructs a validated header from already-separated `type_name` and `name`.
    ///
    /// Returns `None` if `type_name` fails [`is_valid_type_name`] or `name` is empty
    /// or contains line breaks or NUL bytes.
    pub fn with_parts(type_name: &'a str, name: &'a str) -> Option<Self> {
        if !is_valid_type_name(type_name) {
            return None;
        }
        if name.is_empty() || name.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0')) {
            return None;
        }
        Some(Self { type_name, name })
    }

    /// Parses a `[Type][Name]` section header line.
    ///
    /// Leading and trailing whitespace is ignored. The type segment may not
    /// contain `[` or `]`; the name segment must be non-empty and may contain
    /// nested `]` characters as long as the header closes with `]`.
    pub fn parse(line: &'a str) -> Option<Self> {
        let trimmed = line.trim();
        let inner = trimmed.strip_prefix('[')?.strip_suffix(']')?;
        let sep = inner.find(']')?;
        let type_name = &inner[..sep];
        let rest = &inner[sep + 1..];
        let name = rest.strip_prefix('[')?;
        Self::with_parts(type_name, name)
    }

    /// Returns `true` if both `type_name` and `name` satisfy structural rules.
    #[inline]
    pub fn is_valid(self) -> bool {
        Self::with_parts(self.type_name, self.name).is_some()
    }

    /// Returns `true` when `self.type_name` matches `type_name`.
    #[inline]
    pub fn matches_type(self, type_name: &str) -> bool {
        self.type_name == type_name
    }

    /// Computes the Dear ImGui `###`-aware hash of `self.name`.
    #[inline]
    pub fn name_hash(self) -> u32 {
        hash_str_id(self.name)
    }

    /// Computes the hash of `self.type_name`.
    #[inline]
    pub fn type_hash(self) -> u32 {
        hash_str_id(self.type_name)
    }

    /// Converts this borrowed header into an [`OwnedIniSectionHeader`].
    #[inline]
    pub fn to_owned_header(self) -> OwnedIniSectionHeader {
        OwnedIniSectionHeader {
            type_name: self.type_name.to_owned(),
            name: self.name.to_owned(),
        }
    }

    /// Formats `[Type][Name]` into `out`.
    #[inline]
    pub fn write_to<W: fmt::Write>(self, out: &mut W) -> fmt::Result {
        write!(out, "[{}][{}]", self.type_name, self.name)
    }
}

impl fmt::Display for IniSectionHeader<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_to(f)
    }
}

/// Owned counterpart of [`IniSectionHeader`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct OwnedIniSectionHeader {
    pub type_name: String,
    pub name: String,
}

impl OwnedIniSectionHeader {
    /// Creates an owned header if both components are valid.
    pub fn new(type_name: &str, name: &str) -> Option<Self> {
        IniSectionHeader::with_parts(type_name, name).map(IniSectionHeader::to_owned_header)
    }

    /// Returns a borrowed [`IniSectionHeader`] view.
    #[inline]
    pub fn as_header(&self) -> IniSectionHeader<'_> {
        IniSectionHeader {
            type_name: &self.type_name,
            name: &self.name,
        }
    }
}

impl fmt::Display for OwnedIniSectionHeader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_header().write_to(f)
    }
}

// ---------------------------------------------------------------------------
// SettingsEntryHandle
// ---------------------------------------------------------------------------

/// Safe opaque handle returned by [`SettingsHandler::read_open`] and passed to
/// [`SettingsHandler::read_line`], replacing Dear ImGui's untyped `void*`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct SettingsEntryHandle(pub u64);

impl SettingsEntryHandle {
    /// Sentinel value representing an invalid or unassigned handle.
    pub const INVALID: Self = Self(u64::MAX);

    /// Creates a handle from a slice or `Vec` index.
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        Self(index as u64)
    }

    /// Converts this handle back into a `usize` index.
    #[inline]
    pub const fn as_index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` if this handle is not [`Self::INVALID`].
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != Self::INVALID.0
    }
}

// ---------------------------------------------------------------------------
// Diagnostics, Load Reports, Options & Errors
// ---------------------------------------------------------------------------

/// Classification of a non-fatal event observed while loading INI text.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum IniDiagnosticKind {
    /// A line started with `[` but did not form a valid `[Type][Name]` header.
    MalformedSectionHeader,
    /// A non-blank, non-comment line appeared before any valid section header.
    OrphanLine,
    /// A valid section header referenced a handler type that is not registered.
    UnknownSectionType,
    /// A registered handler rejected a section by returning `None` from `read_open`.
    EntryRejected,
    /// A line contained invalid control bytes, exceeded length limits, or was rejected by a handler.
    MalformedLine,
    /// Input bytes contained invalid UTF-8 sequences that were lossily replaced.
    InvalidUtf8Skipped,
}

/// Non-fatal diagnostic entry emitted during INI loading.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IniDiagnostic {
    /// 1-based line number (or `0` for stream-level notices such as invalid UTF-8).
    pub line_number: usize,
    /// Category of the diagnostic.
    pub kind: IniDiagnosticKind,
    /// Human-readable description.
    pub message: String,
}

impl fmt::Display for IniDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line_number == 0 {
            write!(f, "{:?}: {}", self.kind, self.message)
        } else {
            write!(f, "line {}: {:?}: {}", self.line_number, self.kind, self.message)
        }
    }
}

/// Summary statistics and diagnostics from loading INI settings into a [`SettingsRegistry`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct IniLoadReport {
    /// Total lines scanned.
    pub lines_total: usize,
    /// Blank lines or top-level `;` / `#` comment lines skipped.
    pub lines_blank_or_comment: usize,
    /// Total valid `[Type][Name]` headers parsed.
    pub sections_total: usize,
    /// Sections routed to a registered [`SettingsHandler`].
    pub sections_handled: usize,
    /// Sections stored verbatim in the unknown-section passthrough buffer.
    pub sections_passthrough: usize,
    /// Sections rejected by a handler returning `None` from `read_open`.
    pub sections_rejected: usize,
    /// Body lines dispatched to registered handlers.
    pub lines_dispatched: usize,
    /// Body lines appended to unknown passthrough sections.
    pub lines_passthrough: usize,
    /// Non-comment lines encountered outside any valid section.
    pub lines_orphan: usize,
    /// Malformed headers or malformed/oversized/control-byte lines.
    pub lines_malformed: usize,
    /// Captured non-fatal diagnostics (capped by [`IniLoadOptions::max_diagnostics`]).
    pub diagnostics: Vec<IniDiagnostic>,
}

impl IniLoadReport {
    /// Returns `true` if no malformed lines, orphan lines, or rejected sections occurred.
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.lines_orphan == 0 && self.lines_malformed == 0 && self.sections_rejected == 0
    }

    /// Returns `true` if at least one diagnostic was recorded.
    #[inline]
    pub fn has_warnings(&self) -> bool {
        !self.diagnostics.is_empty()
    }

    /// Accumulates counts and diagnostics from `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.lines_total += other.lines_total;
        self.lines_blank_or_comment += other.lines_blank_or_comment;
        self.sections_total += other.sections_total;
        self.sections_handled += other.sections_handled;
        self.sections_passthrough += other.sections_passthrough;
        self.sections_rejected += other.sections_rejected;
        self.lines_dispatched += other.lines_dispatched;
        self.lines_passthrough += other.lines_passthrough;
        self.lines_orphan += other.lines_orphan;
        self.lines_malformed += other.lines_malformed;
        self.diagnostics.extend(other.diagnostics.iter().cloned());
    }

    fn push_diagnostic(
        &mut self,
        max_diagnostics: usize,
        line_number: usize,
        kind: IniDiagnosticKind,
        message: String,
    ) {
        if self.diagnostics.len() < max_diagnostics {
            self.diagnostics.push(IniDiagnostic {
                line_number,
                kind,
                message,
            });
        }
    }
}

/// Errors returned by [`SettingsRegistry::try_register`] and [`SettingsRegistry::register_boxed`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SettingsRegistryError {
    /// The handler's `type_name()` was empty or contained forbidden characters.
    InvalidTypeName(String),
    /// A handler with the same `type_name()` is already registered.
    DuplicateTypeName(String),
}

impl fmt::Display for SettingsRegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTypeName(name) => write!(f, "invalid settings handler type name: {name:?}"),
            Self::DuplicateTypeName(name) => {
                write!(f, "settings handler already registered for type: {name:?}")
            }
        }
    }
}

impl std::error::Error for SettingsRegistryError {}

/// Line ending style emitted by [`SettingsRegistry::save_ini_to_string_with_options`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum IniLineEnding {
    /// Unix line feed (`\n`).
    #[default]
    Lf,
    /// Windows carriage return + line feed (`\r\n`).
    CrLf,
}

impl IniLineEnding {
    /// Returns the literal line-ending string slice.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lf => "\n",
            Self::CrLf => "\r\n",
        }
    }
}

/// Controls how [`SettingsRegistry::load_ini_from_memory_with_options`] parses INI input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IniLoadOptions {
    /// Store sections with unregistered `[Type]` names for lossless round-trips.
    pub preserve_unknown_sections: bool,
    /// Call `clear_all()` on every handler and clear unknown sections before loading.
    pub clear_before_load: bool,
    /// Call `apply_all()` on every handler after all sections have been read.
    pub apply_after_load: bool,
    /// Trim leading and trailing ASCII whitespace on lines dispatched to known handlers.
    pub trim_line_values: bool,
    /// Maximum accepted line length in bytes before skipping with a diagnostic.
    pub max_line_length: usize,
    /// Maximum number of diagnostics stored in the returned [`IniLoadReport`].
    pub max_diagnostics: usize,
    /// Record unknown sections even when they contain no body lines.
    pub record_empty_unknown_sections: bool,
}

impl Default for IniLoadOptions {
    fn default() -> Self {
        Self {
            preserve_unknown_sections: true,
            clear_before_load: false,
            apply_after_load: true,
            trim_line_values: true,
            max_line_length: DEFAULT_MAX_INI_LINE_LENGTH,
            max_diagnostics: DEFAULT_MAX_INI_DIAGNOSTICS,
            record_empty_unknown_sections: true,
        }
    }
}

impl IniLoadOptions {
    /// Options preset that clears all existing settings before loading new INI text.
    #[inline]
    pub fn replacing() -> Self {
        Self {
            clear_before_load: true,
            ..Self::default()
        }
    }
}

/// Controls how [`SettingsRegistry::save_ini_to_string_with_options`] formats output.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IniSaveOptions {
    /// Emit preserved [`UnknownIniSection`] blocks after registered handlers.
    pub include_unknown_sections: bool,
    /// Ensure output ends with a trailing line ending when non-empty.
    pub trailing_newline: bool,
    /// Optional comment emitted at the top of the file.
    pub header_comment: Option<String>,
    /// Sort unknown sections lexicographically by `(type_name, name)` before emitting.
    pub sort_unknown_sections: bool,
    /// Line ending sequence (`\n` or `\r\n`).
    pub line_ending: IniLineEnding,
}

impl Default for IniSaveOptions {
    fn default() -> Self {
        Self {
            include_unknown_sections: true,
            trailing_newline: true,
            header_comment: None,
            sort_unknown_sections: false,
            line_ending: IniLineEnding::Lf,
        }
    }
}

// ---------------------------------------------------------------------------
// UnknownIniSection (Passthrough storage)
// ---------------------------------------------------------------------------

/// Verbatim raw section stored when no [`SettingsHandler`] is registered for its type.
///
/// Mirrors Dear ImGui's `ImGuiSettingsIniData` passthrough behavior so plugins,
/// docking layouts, or future versions' sections survive save/load round-trips untouched.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnknownIniSection {
    /// Raw section type name from `[Type][Name]`.
    pub type_name: String,
    /// Raw section instance name from `[Type][Name]`.
    pub name: String,
    /// Raw non-empty body lines in original order (without trailing `\r`/`\n`).
    pub body_lines: Vec<String>,
}

impl UnknownIniSection {
    /// Creates an empty unknown section record.
    #[inline]
    pub fn new(type_name: &str, name: &str) -> Self {
        Self {
            type_name: type_name.to_owned(),
            name: name.to_owned(),
            body_lines: Vec::new(),
        }
    }

    /// Returns the borrowed [`IniSectionHeader`] for this section.
    #[inline]
    pub fn header(&self) -> IniSectionHeader<'_> {
        IniSectionHeader {
            type_name: &self.type_name,
            name: &self.name,
        }
    }

    /// Returns `true` if `type_name` and `name` both match.
    #[inline]
    pub fn matches(&self, type_name: &str, name: &str) -> bool {
        self.type_name == type_name && self.name == name
    }

    /// Appends a single raw body line.
    #[inline]
    pub fn push_line(&mut self, line: &str) {
        self.body_lines.push(line.to_owned());
    }

    /// Removes all stored body lines.
    #[inline]
    pub fn clear_lines(&mut self) {
        self.body_lines.clear();
    }

    /// Returns `true` if this section has no body lines.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.body_lines.is_empty()
    }

    /// Returns body lines joined with `"\n"`.
    pub fn body_text(&self) -> String {
        self.body_lines.join("\n")
    }

    /// Writes `[Type][Name]` followed by all body lines using `eol`.
    pub fn write_to(&self, out: &mut String, eol: &str) {
        use fmt::Write as _;

        let _ = write!(out, "[{}][{}]{eol}", self.type_name, self.name);
        for line in &self.body_lines {
            out.push_str(line);
            out.push_str(eol);
        }
    }
}

// ---------------------------------------------------------------------------
// SettingsHandler Trait (ImGuiSettingsHandler)
// ---------------------------------------------------------------------------

/// Trait mirroring Dear ImGui's `ImGuiSettingsHandler`.
///
/// Implementors handle persistence for a single INI section type (`[Type][Name]`).
/// Only the six core methods (`type_name`, `clear_all`, `read_open`, `read_line`,
/// `apply_all`, `write_all`) are required; optional hooks have sensible defaults.
pub trait SettingsHandler {
    /// Short ASCII identifier appearing in `[Type][Name]` headers (e.g., `"Window"`).
    fn type_name(&self) -> &str;

    /// Clears all in-memory settings owned by this handler (`ClearAllFn`).
    fn clear_all(&mut self);

    /// Opens or creates an entry for `name` when reading a `[Type][Name]` header (`ReadOpenFn`).
    ///
    /// Returning `None` rejects the section; subsequent lines until the next header are skipped.
    fn read_open(&mut self, name: &str) -> Option<SettingsEntryHandle>;

    /// Parses one body line belonging to the entry opened with `handle` (`ReadLineFn`).
    fn read_line(&mut self, handle: SettingsEntryHandle, line: &str);

    /// Applies newly loaded settings to live application state (`ApplyAllFn`).
    fn apply_all(&mut self);

    /// Serializes all persisted entries owned by this handler into `out` (`WriteAllFn`).
    fn write_all(&self, out: &mut String);

    /// Hash of [`Self::type_name`], matching Dear ImGui's `ImGuiSettingsHandler::TypeHash`.
    #[inline]
    fn type_hash(&self) -> u32 {
        hash_str_id(self.type_name())
    }

    /// Optional hook invoked once before reading sections (`ReadInitFn`).
    #[inline]
    fn read_init(&mut self) {}

    /// Optional diagnostic variant of [`Self::read_line`].
    ///
    /// Returns `false` if the line should be reported as [`IniDiagnosticKind::MalformedLine`].
    /// Defaults to invoking [`Self::read_line`] and returning `true`.
    #[inline]
    fn read_line_checked(&mut self, handle: SettingsEntryHandle, line: &str) -> bool {
        self.read_line(handle, line);
        true
    }
}

/// Internal helper trait enabling typed downcasting without forcing `Any` methods
/// onto external [`SettingsHandler`] implementations.
trait AnySettingsHandler: SettingsHandler + Any {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn as_handler(&self) -> &dyn SettingsHandler;
    fn as_handler_mut(&mut self) -> &mut dyn SettingsHandler;
}

impl<T: SettingsHandler + 'static> AnySettingsHandler for T {
    #[inline]
    fn as_any(&self) -> &dyn Any {
        self
    }

    #[inline]
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    #[inline]
    fn as_handler(&self) -> &dyn SettingsHandler {
        self
    }

    #[inline]
    fn as_handler_mut(&mut self) -> &mut dyn SettingsHandler {
        self
    }
}

enum HandlerBox {
    Typed(Box<dyn AnySettingsHandler>),
    Erased(Box<dyn SettingsHandler>),
}

impl HandlerBox {
    #[inline]
    fn as_handler(&self) -> &dyn SettingsHandler {
        match self {
            Self::Typed(h) => h.as_handler(),
            Self::Erased(h) => h.as_ref(),
        }
    }

    #[inline]
    fn as_handler_mut(&mut self) -> &mut dyn SettingsHandler {
        match self {
            Self::Typed(h) => h.as_handler_mut(),
            Self::Erased(h) => h.as_mut(),
        }
    }

    #[inline]
    fn downcast_ref<H: SettingsHandler + 'static>(&self) -> Option<&H> {
        match self {
            Self::Typed(h) => h.as_any().downcast_ref::<H>(),
            Self::Erased(_) => None,
        }
    }

    #[inline]
    fn downcast_mut<H: SettingsHandler + 'static>(&mut self) -> Option<&mut H> {
        match self {
            Self::Typed(h) => h.as_any_mut().downcast_mut::<H>(),
            Self::Erased(_) => None,
        }
    }
}

struct HandlerSlot {
    type_name: String,
    type_hash: u32,
    handler: HandlerBox,
}

// ---------------------------------------------------------------------------
// SettingsRegistry
// ---------------------------------------------------------------------------

/// Central registry of [`SettingsHandler`] instances, unknown INI passthrough
/// sections, and `IniSavingRate` dirty timer tracking.
pub struct SettingsRegistry {
    handlers: Vec<HandlerSlot>,
    unknown_sections: Vec<UnknownIniSection>,
    dirty: bool,
    dirty_timer: f32,
    saving_rate: f32,
}

impl Default for SettingsRegistry {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for SettingsRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let handler_names: Vec<&str> = self.handlers.iter().map(|s| s.type_name.as_str()).collect();
        f.debug_struct("SettingsRegistry")
            .field("handlers", &handler_names)
            .field("unknown_sections", &self.unknown_sections.len())
            .field("dirty", &self.dirty)
            .field("dirty_timer", &self.dirty_timer)
            .field("saving_rate", &self.saving_rate)
            .finish()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ActiveTarget {
    None,
    Handler {
        handler_idx: usize,
        handle: SettingsEntryHandle,
    },
    Unknown {
        unknown_idx: usize,
    },
}

impl SettingsRegistry {
    /// Creates an empty registry with no handlers and default saving rate.
    #[inline]
    pub fn new() -> Self {
        Self {
            handlers: Vec::new(),
            unknown_sections: Vec::new(),
            dirty: false,
            dirty_timer: 0.0,
            saving_rate: DEFAULT_INI_SAVING_RATE,
        }
    }

    /// Creates a registry pre-populated with [`WindowSettingsHandler`] and
    /// [`TableSettingsHandler`].
    pub fn with_builtin_handlers() -> Self {
        let mut registry = Self::new();
        let _ = registry.register(WindowSettingsHandler::new());
        let _ = registry.register(TableSettingsHandler::new());
        registry
    }

    // -- Registration --------------------------------------------------------

    /// Registers a handler, replacing any existing handler with the same `type_name`.
    ///
    /// Returns `true` if a new slot was added, or `false` if an existing handler
    /// was replaced or `type_name()` was invalid.
    pub fn register<H: SettingsHandler + 'static>(&mut self, handler: H) -> bool {
        let type_name = handler.type_name().to_owned();
        if !is_valid_type_name(&type_name) {
            return false;
        }
        let type_hash = handler.type_hash();
        let slot = HandlerSlot {
            type_name: type_name.clone(),
            type_hash,
            handler: HandlerBox::Typed(Box::new(handler)),
        };
        if let Some(idx) = self.find_handler_index(&type_name) {
            self.handlers[idx] = slot;
            false
        } else {
            self.handlers.push(slot);
            true
        }
    }

    /// Registers a handler strictly, rejecting invalid or duplicate `type_name` values.
    pub fn try_register<H: SettingsHandler + 'static>(
        &mut self,
        handler: H,
    ) -> Result<(), SettingsRegistryError> {
        let type_name = handler.type_name().to_owned();
        if !is_valid_type_name(&type_name) {
            return Err(SettingsRegistryError::InvalidTypeName(type_name));
        }
        if self.contains_handler(&type_name) {
            return Err(SettingsRegistryError::DuplicateTypeName(type_name));
        }
        let type_hash = handler.type_hash();
        self.handlers.push(HandlerSlot {
            type_name,
            type_hash,
            handler: HandlerBox::Typed(Box::new(handler)),
        });
        Ok(())
    }

    /// Registers a pre-boxed trait object strictly.
    ///
    /// Handlers registered through this method cannot be downcast via
    /// [`Self::handler`] / [`Self::handler_mut`], but participate fully in
    /// loading, applying, clearing, and saving.
    pub fn register_boxed(
        &mut self,
        handler: Box<dyn SettingsHandler>,
    ) -> Result<(), SettingsRegistryError> {
        let type_name = handler.type_name().to_owned();
        if !is_valid_type_name(&type_name) {
            return Err(SettingsRegistryError::InvalidTypeName(type_name));
        }
        if self.contains_handler(&type_name) {
            return Err(SettingsRegistryError::DuplicateTypeName(type_name));
        }
        let type_hash = handler.type_hash();
        self.handlers.push(HandlerSlot {
            type_name,
            type_hash,
            handler: HandlerBox::Erased(handler),
        });
        Ok(())
    }

    /// Removes the handler registered for `type_name`, returning `true` if present.
    pub fn unregister(&mut self, type_name: &str) -> bool {
        if let Some(idx) = self.find_handler_index(type_name) {
            self.handlers.remove(idx);
            true
        } else {
            false
        }
    }

    /// Returns `true` if a handler is registered for `type_name`.
    #[inline]
    pub fn contains_handler(&self, type_name: &str) -> bool {
        self.find_handler_index(type_name).is_some()
    }

    /// Returns the number of registered handlers.
    #[inline]
    pub fn handler_count(&self) -> usize {
        self.handlers.len()
    }

    /// Returns registered handler type names in registration order.
    pub fn handler_type_names(&self) -> Vec<&str> {
        self.handlers.iter().map(|s| s.type_name.as_str()).collect()
    }

    /// Finds the index of the handler matching `type_name`.
    #[inline]
    pub fn find_handler_index(&self, type_name: &str) -> Option<usize> {
        self.handlers.iter().position(|s| s.type_name == type_name)
    }

    /// Finds the index of the handler matching `type_hash`.
    #[inline]
    pub fn find_handler_index_by_hash(&self, type_hash: u32) -> Option<usize> {
        self.handlers.iter().position(|s| s.type_hash == type_hash)
    }

    /// Returns a typed immutable reference to the handler registered under `type_name`.
    pub fn handler<H: SettingsHandler + 'static>(&self, type_name: &str) -> Option<&H> {
        let idx = self.find_handler_index(type_name)?;
        self.handlers[idx].handler.downcast_ref::<H>()
    }

    /// Returns a typed mutable reference to the handler registered under `type_name`.
    pub fn handler_mut<H: SettingsHandler + 'static>(&mut self, type_name: &str) -> Option<&mut H> {
        let idx = self.find_handler_index(type_name)?;
        self.handlers[idx].handler.downcast_mut::<H>()
    }

    // -- Lifecycle -----------------------------------------------------------

    /// Calls `clear_all()` on every handler and clears preserved unknown sections.
    pub fn clear_all(&mut self) {
        for slot in &mut self.handlers {
            slot.handler.as_handler_mut().clear_all();
        }
        self.unknown_sections.clear();
        self.clear_dirty();
    }

    /// Calls `clear_all()` on every registered handler while retaining unknown sections.
    pub fn clear_handlers(&mut self) {
        for slot in &mut self.handlers {
            slot.handler.as_handler_mut().clear_all();
        }
    }

    /// Calls `apply_all()` on every registered handler in registration order.
    pub fn apply_all(&mut self) {
        for slot in &mut self.handlers {
            slot.handler.as_handler_mut().apply_all();
        }
    }

    /// Clears all existing state and loads `ini_data` with default options.
    pub fn reload_ini_from_memory(&mut self, ini_data: &str) -> IniLoadReport {
        self.load_ini_from_memory_with_options(ini_data, &IniLoadOptions::replacing())
    }

    /// Loads INI text using default [`IniLoadOptions`].
    pub fn load_ini_from_memory(&mut self, ini_data: &str) -> IniLoadReport {
        self.load_ini_from_memory_with_options(ini_data, &IniLoadOptions::default())
    }

    /// Loads raw INI bytes, lossily replacing invalid UTF-8 sequences with a diagnostic.
    pub fn load_ini_from_bytes(&mut self, ini_bytes: &[u8]) -> IniLoadReport {
        self.load_ini_from_bytes_with_options(ini_bytes, &IniLoadOptions::default())
    }

    /// Loads raw INI bytes using explicit [`IniLoadOptions`].
    pub fn load_ini_from_bytes_with_options(
        &mut self,
        ini_bytes: &[u8],
        options: &IniLoadOptions,
    ) -> IniLoadReport {
        match std::str::from_utf8(ini_bytes) {
            Ok(text) => self.load_ini_from_memory_with_options(text, options),
            Err(err) => {
                let lossy = String::from_utf8_lossy(ini_bytes);
                let mut report = self.load_ini_from_memory_with_options(&lossy, options);
                report.push_diagnostic(
                    options.max_diagnostics,
                    0,
                    IniDiagnosticKind::InvalidUtf8Skipped,
                    format!("invalid UTF-8 at byte {}: replaced lossily", err.valid_up_to()),
                );
                report
            }
        }
    }

    /// Loads INI text using explicit [`IniLoadOptions`].
    pub fn load_ini_from_memory_with_options(
        &mut self,
        ini_data: &str,
        options: &IniLoadOptions,
    ) -> IniLoadReport {
        let mut report = IniLoadReport::default();

        if options.clear_before_load {
            self.clear_all();
        }
        for slot in &mut self.handlers {
            slot.handler.as_handler_mut().read_init();
        }

        let mut active = ActiveTarget::None;
        let mut seen_unknown: HashSet<(String, String)> = HashSet::new();

        for (zero_idx, raw_line) in IniLines::new(ini_data).enumerate() {
            let line_number = zero_idx + 1;
            report.lines_total += 1;

            if raw_line.len() > options.max_line_length {
                report.lines_malformed += 1;
                report.push_diagnostic(
                    options.max_diagnostics,
                    line_number,
                    IniDiagnosticKind::MalformedLine,
                    format!(
                        "line length {} exceeds limit {}",
                        raw_line.len(),
                        options.max_line_length
                    ),
                );
                continue;
            }

            if raw_line.as_bytes().contains(&0) {
                report.lines_malformed += 1;
                report.push_diagnostic(
                    options.max_diagnostics,
                    line_number,
                    IniDiagnosticKind::MalformedLine,
                    "line contains embedded NUL byte".to_owned(),
                );
                continue;
            }

            let trimmed = raw_line.trim();

            if trimmed.is_empty() {
                if !matches!(active, ActiveTarget::Handler { .. } | ActiveTarget::Unknown { .. }) {
                    report.lines_blank_or_comment += 1;
                }
                continue;
            }

            // Detect section header candidates (anything starting with '[').
            if trimmed.starts_with('[') {
                if let Some(header) = IniSectionHeader::parse(trimmed) {
                    report.sections_total += 1;
                    if let Some(handler_idx) = self.find_handler_index(header.type_name) {
                        let opened = self.handlers[handler_idx]
                            .handler
                            .as_handler_mut()
                            .read_open(header.name);
                        if let Some(handle) = opened {
                            report.sections_handled += 1;
                            active = ActiveTarget::Handler {
                                handler_idx,
                                handle,
                            };
                        } else {
                            report.sections_rejected += 1;
                            report.push_diagnostic(
                                options.max_diagnostics,
                                line_number,
                                IniDiagnosticKind::EntryRejected,
                                format!("handler rejected section {header}"),
                            );
                            active = ActiveTarget::None;
                        }
                    } else if options.preserve_unknown_sections {
                        report.sections_passthrough += 1;
                        report.push_diagnostic(
                            options.max_diagnostics,
                            line_number,
                            IniDiagnosticKind::UnknownSectionType,
                            format!("preserving unregistered section {header}"),
                        );
                        let key = (header.type_name.to_owned(), header.name.to_owned());
                        let unknown_idx = self.open_unknown_section(
                            header.type_name,
                            header.name,
                            seen_unknown.insert(key),
                        );
                        active = ActiveTarget::Unknown { unknown_idx };
                    } else {
                        report.sections_rejected += 1;
                        report.push_diagnostic(
                            options.max_diagnostics,
                            line_number,
                            IniDiagnosticKind::UnknownSectionType,
                            format!("dropping unregistered section {header}"),
                        );
                        active = ActiveTarget::None;
                    }
                } else {
                    report.lines_malformed += 1;
                    report.push_diagnostic(
                        options.max_diagnostics,
                        line_number,
                        IniDiagnosticKind::MalformedSectionHeader,
                        format!("malformed section header: {trimmed}"),
                    );
                    // Reset target so body lines after a broken header cannot corrupt the prior section.
                    active = ActiveTarget::None;
                }
                continue;
            }

            // Route body line according to current active target.
            match active {
                ActiveTarget::None => {
                    if trimmed.starts_with(';') || trimmed.starts_with('#') {
                        report.lines_blank_or_comment += 1;
                    } else {
                        report.lines_orphan += 1;
                        report.push_diagnostic(
                            options.max_diagnostics,
                            line_number,
                            IniDiagnosticKind::OrphanLine,
                            format!("line outside any section: {trimmed}"),
                        );
                    }
                }
                ActiveTarget::Handler {
                    handler_idx,
                    handle,
                } => {
                    let payload = if options.trim_line_values {
                        trimmed
                    } else {
                        raw_line
                    };
                    let accepted = self.handlers[handler_idx]
                        .handler
                        .as_handler_mut()
                        .read_line_checked(handle, payload);
                    report.lines_dispatched += 1;
                    if !accepted {
                        report.lines_malformed += 1;
                        report.push_diagnostic(
                            options.max_diagnostics,
                            line_number,
                            IniDiagnosticKind::MalformedLine,
                            format!("handler rejected line: {payload}"),
                        );
                    }
                }
                ActiveTarget::Unknown { unknown_idx } => {
                    self.unknown_sections[unknown_idx].push_line(raw_line);
                    report.lines_passthrough += 1;
                }
            }
        }

        if !options.record_empty_unknown_sections {
            self.unknown_sections.retain(|s| !s.is_empty());
        }

        if options.apply_after_load {
            self.apply_all();
        }

        report
    }

    /// Serializes all registered handlers and preserved unknown sections into a new [`String`].
    pub fn save_ini_to_string(&self) -> String {
        self.save_ini_to_string_with_options(&IniSaveOptions::default())
    }

    /// Serializes all registered handlers and unknown sections using explicit [`IniSaveOptions`].
    pub fn save_ini_to_string_with_options(&self, options: &IniSaveOptions) -> String {
        let mut out = String::with_capacity(DEFAULT_SAVE_BUFFER_CAPACITY);
        self.save_ini_into(&mut out, options);
        out
    }

    /// Appends serialized INI output into caller-provided buffer `out`.
    pub fn save_ini_into(&self, out: &mut String, options: &IniSaveOptions) {
        let eol = options.line_ending.as_str();
        let mut wrote_block = false;

        if let Some(comment) = &options.header_comment {
            let mut wrote_comment = false;
            for line in IniLines::new(comment) {
                let trimmed = line.trim_start();
                if trimmed.is_empty() {
                    out.push(';');
                } else if trimmed.starts_with(';') || trimmed.starts_with('#') {
                    out.push_str(line);
                } else {
                    out.push_str("; ");
                    out.push_str(line);
                }
                out.push_str(eol);
                wrote_comment = true;
            }
            if wrote_comment {
                wrote_block = true;
            }
        }

        let mut chunk = String::new();
        for slot in &self.handlers {
            chunk.clear();
            slot.handler.as_handler().write_all(&mut chunk);
            let normalized_non_empty = !chunk.trim().is_empty();
            if !normalized_non_empty {
                continue;
            }
            if wrote_block {
                out.push_str(eol);
            }
            let start = out.len();
            append_normalized_lines(out, &chunk, eol);
            trim_trailing_line_endings(out);
            if out.len() > start {
                out.push_str(eol);
                wrote_block = true;
            }
        }

        if options.include_unknown_sections && !self.unknown_sections.is_empty() {
            let mut order: Vec<usize> = (0..self.unknown_sections.len()).collect();
            if options.sort_unknown_sections {
                order.sort_by(|&a, &b| {
                    let sa = &self.unknown_sections[a];
                    let sb = &self.unknown_sections[b];
                    sa.type_name
                        .cmp(&sb.type_name)
                        .then_with(|| sa.name.cmp(&sb.name))
                });
            }

            for idx in order {
                if wrote_block {
                    out.push_str(eol);
                }
                self.unknown_sections[idx].write_to(out, eol);
                wrote_block = true;
            }
        }

        if options.trailing_newline {
            if wrote_block {
                trim_trailing_line_endings(out);
                out.push_str(eol);
            }
        } else {
            trim_trailing_line_endings(out);
        }
    }

    // -- Unknown-section passthrough -----------------------------------------

    fn open_unknown_section(&mut self, type_name: &str, name: &str, first_in_load: bool) -> usize {
        if let Some(idx) = self
            .unknown_sections
            .iter()
            .position(|s| s.matches(type_name, name))
        {
            if first_in_load {
                self.unknown_sections[idx].clear_lines();
            }
            idx
        } else {
            let idx = self.unknown_sections.len();
            self.unknown_sections
                .push(UnknownIniSection::new(type_name, name));
            idx
        }
    }

    /// Returns all preserved unknown sections in stored order.
    #[inline]
    pub fn unknown_sections(&self) -> &[UnknownIniSection] {
        &self.unknown_sections
    }

    /// Returns the number of preserved unknown sections.
    #[inline]
    pub fn unknown_section_count(&self) -> usize {
        self.unknown_sections.len()
    }

    /// Looks up a preserved unknown section by `(type_name, name)`.
    pub fn get_unknown_section(&self, type_name: &str, name: &str) -> Option<&UnknownIniSection> {
        self.unknown_sections
            .iter()
            .find(|s| s.matches(type_name, name))
    }

    /// Inserts or replaces an unknown passthrough section.
    pub fn insert_unknown_section(&mut self, section: UnknownIniSection) {
        if let Some(idx) = self
            .unknown_sections
            .iter()
            .position(|s| s.matches(&section.type_name, &section.name))
        {
            self.unknown_sections[idx] = section;
        } else {
            self.unknown_sections.push(section);
        }
    }

    /// Removes and returns a preserved unknown section, if present.
    pub fn remove_unknown_section(
        &mut self,
        type_name: &str,
        name: &str,
    ) -> Option<UnknownIniSection> {
        let idx = self
            .unknown_sections
            .iter()
            .position(|s| s.matches(type_name, name))?;
        Some(self.unknown_sections.remove(idx))
    }

    /// Clears all preserved unknown sections.
    #[inline]
    pub fn clear_unknown_sections(&mut self) {
        self.unknown_sections.clear();
    }

    /// Replays preserved unknown sections matching `type_name` into the newly
    /// registered handler for that type, removing migrated sections from the store.
    pub fn replay_unknown_sections_for(&mut self, type_name: &str) -> IniLoadReport {
        let mut report = IniLoadReport::default();
        let Some(handler_idx) = self.find_handler_index(type_name) else {
            return report;
        };

        let mut remaining = Vec::with_capacity(self.unknown_sections.len());
        let mut to_replay = Vec::new();
        for section in self.unknown_sections.drain(..) {
            if section.type_name == type_name {
                to_replay.push(section);
            } else {
                remaining.push(section);
            }
        }
        self.unknown_sections = remaining;

        if to_replay.is_empty() {
            return report;
        }

        self.handlers[handler_idx].handler.as_handler_mut().read_init();
        for section in to_replay {
            report.sections_total += 1;
            let opened = self.handlers[handler_idx]
                .handler
                .as_handler_mut()
                .read_open(&section.name);
            let Some(handle) = opened else {
                report.sections_rejected += 1;
                report.push_diagnostic(
                    DEFAULT_MAX_INI_DIAGNOSTICS,
                    0,
                    IniDiagnosticKind::EntryRejected,
                    format!("handler rejected replayed section {}", section.header()),
                );
                continue;
            };
            report.sections_handled += 1;
            for line in &section.body_lines {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let ok = self.handlers[handler_idx]
                    .handler
                    .as_handler_mut()
                    .read_line_checked(handle, trimmed);
                report.lines_dispatched += 1;
                if !ok {
                    report.lines_malformed += 1;
                    report.push_diagnostic(
                        DEFAULT_MAX_INI_DIAGNOSTICS,
                        0,
                        IniDiagnosticKind::MalformedLine,
                        format!("handler rejected replayed line: {trimmed}"),
                    );
                }
            }
        }
        self.handlers[handler_idx].handler.as_handler_mut().apply_all();
        report
    }

    /// Replays preserved unknown sections for every currently registered handler type.
    pub fn replay_all_unknown_sections(&mut self) -> IniLoadReport {
        let mut total = IniLoadReport::default();
        let names: Vec<String> = self.handlers.iter().map(|s| s.type_name.clone()).collect();
        for name in names {
            let partial = self.replay_unknown_sections_for(&name);
            total.merge(&partial);
        }
        total
    }

    // -- Dirty timer / IniSavingRate -----------------------------------------

    /// Marks settings as dirty and arms the save timer if not already running.
    pub fn mark_dirty(&mut self) {
        if !self.dirty {
            self.dirty = true;
            self.dirty_timer = self.saving_rate.max(0.0);
        }
    }

    /// Clears the dirty flag and resets the countdown timer.
    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
        self.dirty_timer = 0.0;
    }

    /// Returns `true` when unsaved changes are pending.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Remaining seconds before [`Self::tick_save_timer`] triggers a save.
    #[inline]
    pub fn dirty_timer(&self) -> f32 {
        self.dirty_timer
    }

    /// Configured delay in seconds between marking dirty and flushing (`IniSavingRate`).
    #[inline]
    pub fn saving_rate(&self) -> f32 {
        self.saving_rate
    }

    /// Updates `IniSavingRate` (negative or non-finite values clamp to `0.0`).
    #[inline]
    pub fn set_saving_rate(&mut self, rate: f32) {
        self.saving_rate = if rate.is_finite() && rate > 0.0 {
            rate
        } else {
            0.0
        };
    }

    /// Advances the dirty countdown by `delta_seconds`.
    ///
    /// Returns `true` when the timer expires and resets the dirty flag, signaling
    /// the caller to flush via [`save_ini_to_string`].
    pub fn tick_save_timer(&mut self, delta_seconds: f32) -> bool {
        if !self.dirty || !delta_seconds.is_finite() || delta_seconds <= 0.0 {
            return false;
        }
        self.dirty_timer -= delta_seconds;
        if self.dirty_timer <= 0.0 {
            self.clear_dirty();
            true
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level Free Functions (LoadIniSettingsFromMemory / SaveIniSettingsToMemory)
// ---------------------------------------------------------------------------

/// Loads INI settings text into `registry` using default [`IniLoadOptions`].
///
/// Mirrors Dear ImGui's `ImGui::LoadIniSettingsFromMemory`.
#[inline]
pub fn load_ini_from_memory(registry: &mut SettingsRegistry, ini_data: &str) -> IniLoadReport {
    registry.load_ini_from_memory(ini_data)
}

/// Serializes all registered handlers and preserved unknown sections in `registry`.
///
/// Mirrors Dear ImGui's `ImGui::SaveIniSettingsToMemory`.
#[inline]
pub fn save_ini_to_string(registry: &SettingsRegistry) -> String {
    registry.save_ini_to_string()
}

// ---------------------------------------------------------------------------
// Built-in Sample Handler: WindowSettingsHandler ([Window][Name])
// ---------------------------------------------------------------------------

/// Persisted state for a single `[Window][Name]` section.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowSettingRecord {
    /// Full window identifier including optional `##`/`###` suffixes.
    pub name: String,
    /// `###`-aware CRC-32 ID matching Dear ImGui window hashing.
    pub id: u32,
    /// Saved window position (`Pos=x,y`).
    pub pos: Option<[f32; 2]>,
    /// Saved window size (`Size=w,h`).
    pub size: Option<[f32; 2]>,
    /// Saved collapsed flag (`Collapsed=0|1`).
    pub collapsed: Option<bool>,
    /// Whether this record belongs to a child window (`IsChild=1`).
    pub is_child: bool,
    /// Optional viewport ID (`ViewportId=0x...`).
    pub viewport_id: Option<u32>,
    /// Optional dock node ID (`DockId=0x...`).
    pub dock_id: Option<u32>,
    /// Optional dock tab order (`DockOrder=N`).
    pub dock_order: Option<i32>,
    /// Set when loaded from INI and awaiting application.
    pub want_apply: bool,
    /// Marked for exclusion from serialization and removal during compaction.
    pub want_delete: bool,
    /// Unrecognized lines preserved when `preserve_extra_lines` is enabled.
    pub extra_lines: Vec<String>,
}

impl WindowSettingRecord {
    /// Creates an empty window record with precomputed [`hash_str_id`].
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            id: hash_str_id(name),
            pos: None,
            size: None,
            collapsed: None,
            is_child: false,
            viewport_id: None,
            dock_id: None,
            dock_order: None,
            want_apply: false,
            want_delete: false,
            extra_lines: Vec::new(),
        }
    }

    /// Serializes this window section in Dear ImGui `.ini` format.
    pub fn write_to(&self, out: &mut String) {
        use fmt::Write as _;

        let _ = writeln!(out, "[{WINDOW_SETTINGS_TYPE_NAME}][{}]", self.name);
        if let Some([x, y]) = self.pos {
            out.push_str("Pos=");
            format_compact_f32(out, x);
            out.push(',');
            format_compact_f32(out, y);
            out.push('\n');
        }
        if let Some([w, h]) = self.size {
            out.push_str("Size=");
            format_compact_f32(out, w);
            out.push(',');
            format_compact_f32(out, h);
            out.push('\n');
        }
        if let Some(collapsed) = self.collapsed {
            out.push_str(if collapsed {
                "Collapsed=1\n"
            } else {
                "Collapsed=0\n"
            });
        }
        if self.is_child {
            out.push_str("IsChild=1\n");
        }
        if let Some(vp) = self.viewport_id {
            let _ = writeln!(out, "ViewportId=0x{vp:08X}");
        }
        if let Some(dock_id) = self.dock_id {
            let _ = writeln!(out, "DockId=0x{dock_id:08X}");
        }
        if let Some(dock_order) = self.dock_order {
            let _ = writeln!(out, "DockOrder={dock_order}");
        }
        for line in &self.extra_lines {
            out.push_str(line);
            out.push('\n');
        }
    }
}

/// Built-in sample [`SettingsHandler`] for Dear ImGui `[Window][Name]` sections.
#[derive(Clone, Debug)]
pub struct WindowSettingsHandler {
    entries: Vec<WindowSettingRecord>,
    index_by_name: HashMap<String, usize>,
    apply_count: usize,
    malformed_line_count: usize,
    /// When `true`, unrecognized key/value lines inside a `[Window]` block are
    /// retained in [`WindowSettingRecord::extra_lines`] instead of discarded.
    pub preserve_extra_lines: bool,
}

impl Default for WindowSettingsHandler {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WindowSettingsHandler {
    /// Creates an empty window settings handler.
    #[inline]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index_by_name: HashMap::new(),
            apply_count: 0,
            malformed_line_count: 0,
            preserve_extra_lines: false,
        }
    }

    /// Creates a window settings handler that retains unrecognized body lines.
    #[inline]
    pub fn preserving_extra_lines() -> Self {
        Self {
            preserve_extra_lines: true,
            ..Self::new()
        }
    }

    /// Returns all stored window records.
    #[inline]
    pub fn entries(&self) -> &[WindowSettingRecord] {
        &self.entries
    }

    /// Returns the number of stored window records (including those marked `want_delete`).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no window records are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of times `apply_all` has been invoked.
    #[inline]
    pub fn apply_count(&self) -> usize {
        self.apply_count
    }

    /// Number of malformed or unrecognized lines tolerated during parsing.
    #[inline]
    pub fn malformed_line_count(&self) -> usize {
        self.malformed_line_count
    }

    /// Looks up a window record by exact name.
    pub fn get(&self, name: &str) -> Option<&WindowSettingRecord> {
        let &idx = self.index_by_name.get(name)?;
        self.entries.get(idx)
    }

    /// Looks up a mutable window record by exact name.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut WindowSettingRecord> {
        let &idx = self.index_by_name.get(name)?;
        self.entries.get_mut(idx)
    }

    /// Looks up a window record by `###`-aware ID hash.
    pub fn get_by_id(&self, id: u32) -> Option<&WindowSettingRecord> {
        self.entries.iter().find(|r| r.id == id && !r.want_delete)
    }

    /// Returns an existing record for `name` or inserts a new one.
    pub fn get_or_create(&mut self, name: &str) -> &mut WindowSettingRecord {
        if let Some(&idx) = self.index_by_name.get(name) {
            return &mut self.entries[idx];
        }
        let idx = self.entries.len();
        self.entries.push(WindowSettingRecord::new(name));
        self.index_by_name.insert(name.to_owned(), idx);
        &mut self.entries[idx]
    }

    /// Removes a window record by exact name, returning `true` if found.
    pub fn remove(&mut self, name: &str) -> bool {
        let Some(idx) = self.index_by_name.remove(name) else {
            return false;
        };
        self.entries.remove(idx);
        self.rebuild_index();
        true
    }

    /// Permanently removes all entries with `want_delete == true`.
    pub fn compact_deleted(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|r| !r.want_delete);
        if self.entries.len() != before {
            self.rebuild_index();
        }
    }

    fn rebuild_index(&mut self) {
        self.index_by_name.clear();
        for (idx, record) in self.entries.iter().enumerate() {
            self.index_by_name.insert(record.name.clone(), idx);
        }
    }
}

impl SettingsHandler for WindowSettingsHandler {
    #[inline]
    fn type_name(&self) -> &str {
        WINDOW_SETTINGS_TYPE_NAME
    }

    fn clear_all(&mut self) {
        self.entries.clear();
        self.index_by_name.clear();
        self.malformed_line_count = 0;
    }

    fn read_open(&mut self, name: &str) -> Option<SettingsEntryHandle> {
        if name.is_empty() || name.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0')) {
            return None;
        }
        let idx = if let Some(&existing) = self.index_by_name.get(name) {
            let rec = &mut self.entries[existing];
            rec.want_delete = false;
            rec.want_apply = true;
            existing
        } else {
            let idx = self.entries.len();
            let mut rec = WindowSettingRecord::new(name);
            rec.want_apply = true;
            self.entries.push(rec);
            self.index_by_name.insert(name.to_owned(), idx);
            idx
        };
        Some(SettingsEntryHandle::from_index(idx))
    }

    fn read_line(&mut self, handle: SettingsEntryHandle, line: &str) {
        let _ = self.read_line_checked(handle, line);
    }

    fn read_line_checked(&mut self, handle: SettingsEntryHandle, line: &str) -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return true;
        }
        let Some(record) = self.entries.get_mut(handle.as_index()) else {
            self.malformed_line_count += 1;
            return false;
        };

        let Some((key, value)) = trimmed.split_once('=') else {
            self.malformed_line_count += 1;
            if self.preserve_extra_lines {
                record.extra_lines.push(trimmed.to_owned());
            }
            return false;
        };

        match key.trim() {
            "Pos" => match parse_vec2_csv(value) {
                Some(pos) => {
                    record.pos = Some(pos);
                    true
                }
                None => {
                    self.malformed_line_count += 1;
                    false
                }
            },
            "Size" => match parse_vec2_csv(value) {
                Some([w, h]) if w >= 0.0 && h >= 0.0 => {
                    record.size = Some([w, h]);
                    true
                }
                _ => {
                    self.malformed_line_count += 1;
                    false
                }
            },
            "Collapsed" => match parse_bool_flag(value) {
                Some(flag) => {
                    record.collapsed = Some(flag);
                    true
                }
                None => {
                    self.malformed_line_count += 1;
                    false
                }
            },
            "IsChild" => match parse_bool_flag(value) {
                Some(flag) => {
                    record.is_child = flag;
                    true
                }
                None => {
                    self.malformed_line_count += 1;
                    false
                }
            },
            "ViewportId" => match parse_hex_u32(value) {
                Some(id) => {
                    record.viewport_id = Some(id);
                    true
                }
                None => {
                    self.malformed_line_count += 1;
                    false
                }
            },
            "DockId" => match parse_hex_u32(value) {
                Some(id) => {
                    record.dock_id = Some(id);
                    true
                }
                None => {
                    self.malformed_line_count += 1;
                    false
                }
            },
            "DockOrder" => match value.trim().parse::<i32>() {
                Ok(order) => {
                    record.dock_order = Some(order);
                    true
                }
                Err(_) => {
                    self.malformed_line_count += 1;
                    false
                }
            },
            _ => {
                if self.preserve_extra_lines {
                    record.extra_lines.push(trimmed.to_owned());
                    true
                } else {
                    self.malformed_line_count += 1;
                    false
                }
            }
        }
    }

    fn apply_all(&mut self) {
        self.apply_count += 1;
        for record in &mut self.entries {
            record.want_apply = false;
        }
    }

    fn write_all(&self, out: &mut String) {
        let mut wrote_any = false;
        for record in &self.entries {
            if record.want_delete {
                continue;
            }
            if wrote_any {
                out.push('\n');
            }
            record.write_to(out);
            wrote_any = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in Sample Handler: TableSettingsHandler ([Table][0xID,Cols])
// ---------------------------------------------------------------------------

/// Sort direction stored in a `[Table]` column line (`v` ascending, `^` descending).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum TableSortDir {
    /// Column is not sorted.
    #[default]
    None,
    /// Ascending sort (`'v'`).
    Ascending,
    /// Descending sort (`'^'`).
    Descending,
}

impl TableSortDir {
    /// Returns the Dear ImGui INI suffix character, if sorted.
    #[inline]
    pub const fn as_ini_char(self) -> Option<char> {
        match self {
            Self::None => None,
            Self::Ascending => Some('v'),
            Self::Descending => Some('^'),
        }
    }
}

/// Persisted settings for a single column inside a `[Table][0xID,Cols]` section.
#[derive(Clone, Debug, PartialEq)]
pub struct TableColumnSettingRecord {
    /// Zero-based column index.
    pub index: u16,
    /// Optional column user identifier (`UserID=0x...`).
    pub user_id: Option<u32>,
    /// Fixed width in pixels (`Width=...`).
    pub width: Option<f32>,
    /// Stretch weight (`Weight=...`).
    pub weight: Option<f32>,
    /// Visual display order (`Order=...`).
    pub display_order: Option<u16>,
    /// Visibility override (`Visible=0|1`).
    pub visible: Option<bool>,
    /// Sort priority index (`Sort=0v`).
    pub sort_order: Option<u16>,
    /// Sort direction (`Ascending` / `Descending`).
    pub sort_direction: TableSortDir,
}

impl TableColumnSettingRecord {
    /// Creates an empty column record for `index`.
    #[inline]
    pub const fn new(index: u16) -> Self {
        Self {
            index,
            user_id: None,
            width: None,
            weight: None,
            display_order: None,
            visible: None,
            sort_order: None,
            sort_direction: TableSortDir::None,
        }
    }

    /// Returns `true` if no column attributes have been set.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.user_id.is_none()
            && self.width.is_none()
            && self.weight.is_none()
            && self.display_order.is_none()
            && self.visible.is_none()
            && self.sort_order.is_none()
    }

    /// Serializes this column line in Dear ImGui format if any attribute is set.
    pub fn write_to(&self, out: &mut String) {
        use fmt::Write as _;

        if self.is_empty() {
            return;
        }
        let _ = write!(out, "Column {} ", self.index);
        if let Some(uid) = self.user_id {
            let _ = write!(out, " UserID=0x{uid:08X}");
        }
        if let Some(order) = self.display_order {
            let _ = write!(out, " Order={order}");
        }
        if let Some(width) = self.width {
            out.push_str(" Width=");
            format_compact_f32(out, width);
        }
        if let Some(weight) = self.weight {
            let _ = write!(out, " Weight={weight:.4}");
        }
        if let Some(visible) = self.visible {
            out.push_str(if visible { " Visible=1" } else { " Visible=0" });
        }
        if let Some(sort_order) = self.sort_order {
            let dir_ch = self.sort_direction.as_ini_char().unwrap_or('v');
            let _ = write!(out, " Sort={sort_order}{dir_ch}");
        }
        out.push('\n');
    }
}

/// Persisted state for a single `[Table][0xID,Cols]` section.
#[derive(Clone, Debug, PartialEq)]
pub struct TableSettingRecord {
    /// Table hash ID.
    pub table_id: u32,
    /// Declared column count (`1..=TABLE_MAX_COLUMNS`).
    pub column_count: u16,
    /// Optional font reference scale (`RefScale=...`).
    pub ref_scale: Option<f32>,
    /// Per-column settings records.
    pub columns: Vec<TableColumnSettingRecord>,
    /// Set when loaded from INI and awaiting application.
    pub want_apply: bool,
    /// Marked for exclusion from serialization and removal during compaction.
    pub want_delete: bool,
}

impl TableSettingRecord {
    /// Creates a new table settings record.
    #[inline]
    pub fn new(table_id: u32, column_count: u16) -> Self {
        Self {
            table_id,
            column_count,
            ref_scale: None,
            columns: Vec::new(),
            want_apply: false,
            want_delete: false,
        }
    }

    /// Parses a `[Table]` section instance name of the form `0xID,Cols`.
    pub fn parse_section_name(name: &str) -> Option<(u32, u16)> {
        let (id_str, cols_str) = name.split_once(',')?;
        let table_id = parse_hex_u32(id_str)?;
        let cols: u16 = cols_str.trim().parse().ok()?;
        if cols == 0 || (cols as usize) > TABLE_MAX_COLUMNS {
            return None;
        }
        Some((table_id, cols))
    }

    /// Formats the `[Table]` section instance name (`0xXXXXXXXX,Cols`).
    #[inline]
    pub fn section_name(&self) -> String {
        format!("0x{:08X},{}", self.table_id, self.column_count)
    }

    /// Looks up a column record by index.
    pub fn column(&self, index: u16) -> Option<&TableColumnSettingRecord> {
        self.columns.iter().find(|c| c.index == index)
    }

    /// Returns an existing column record for `index` or inserts a new one kept sorted by index.
    pub fn column_mut(&mut self, index: u16) -> &mut TableColumnSettingRecord {
        if let Some(pos) = self.columns.iter().position(|c| c.index == index) {
            return &mut self.columns[pos];
        }
        let insert_at = self
            .columns
            .iter()
            .position(|c| c.index > index)
            .unwrap_or(self.columns.len());
        self.columns
            .insert(insert_at, TableColumnSettingRecord::new(index));
        &mut self.columns[insert_at]
    }

    /// Serializes this table section in Dear ImGui `.ini` format.
    pub fn write_to(&self, out: &mut String) {
        use fmt::Write as _;

        let _ = writeln!(
            out,
            "[{TABLE_SETTINGS_TYPE_NAME}][0x{:08X},{}]",
            self.table_id, self.column_count
        );
        if let Some(scale) = self.ref_scale {
            out.push_str("RefScale=");
            format_compact_f32(out, scale);
            out.push('\n');
        }
        for col in &self.columns {
            col.write_to(out);
        }
    }
}

/// Built-in sample [`SettingsHandler`] for Dear ImGui `[Table][0xID,Cols]` sections.
#[derive(Clone, Debug, Default)]
pub struct TableSettingsHandler {
    entries: Vec<TableSettingRecord>,
    index_by_key: HashMap<(u32, u16), usize>,
    apply_count: usize,
    malformed_line_count: usize,
}

impl TableSettingsHandler {
    /// Creates an empty table settings handler.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns all stored table records.
    #[inline]
    pub fn entries(&self) -> &[TableSettingRecord] {
        &self.entries
    }

    /// Returns the number of stored table records (including entries marked `want_delete`).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no table records are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of times `apply_all` has been invoked.
    #[inline]
    pub fn apply_count(&self) -> usize {
        self.apply_count
    }

    /// Number of malformed lines or tokens tolerated during parsing.
    #[inline]
    pub fn malformed_line_count(&self) -> usize {
        self.malformed_line_count
    }

    /// Looks up a table record by `(table_id, column_count)`.
    pub fn get(&self, table_id: u32, column_count: u16) -> Option<&TableSettingRecord> {
        let &idx = self.index_by_key.get(&(table_id, column_count))?;
        self.entries.get(idx)
    }

    /// Looks up the first active table record matching `table_id` regardless of column count.
    pub fn get_by_id(&self, table_id: u32) -> Option<&TableSettingRecord> {
        self.entries
            .iter()
            .find(|r| r.table_id == table_id && !r.want_delete)
    }

    /// Returns an existing table record or creates a new one.
    pub fn get_or_create(&mut self, table_id: u32, column_count: u16) -> &mut TableSettingRecord {
        if let Some(&idx) = self.index_by_key.get(&(table_id, column_count)) {
            return &mut self.entries[idx];
        }
        let idx = self.entries.len();
        self.entries
            .push(TableSettingRecord::new(table_id, column_count));
        self.index_by_key.insert((table_id, column_count), idx);
        &mut self.entries[idx]
    }

    /// Removes a table record by `(table_id, column_count)`, returning `true` if found.
    pub fn remove(&mut self, table_id: u32, column_count: u16) -> bool {
        let Some(idx) = self.index_by_key.remove(&(table_id, column_count)) else {
            return false;
        };
        self.entries.remove(idx);
        self.rebuild_index();
        true
    }

    /// Permanently removes all entries with `want_delete == true`.
    pub fn compact_deleted(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|r| !r.want_delete);
        if self.entries.len() != before {
            self.rebuild_index();
        }
    }

    fn rebuild_index(&mut self) {
        self.index_by_key.clear();
        for (idx, record) in self.entries.iter().enumerate() {
            self.index_by_key
                .insert((record.table_id, record.column_count), idx);
        }
    }
}

fn parse_sort_spec(value: &str) -> Option<(u16, TableSortDir)> {
    let trimmed = value.trim();
    if let Some(num_str) = trimmed.strip_suffix('v') {
        let order: u16 = num_str.parse().ok()?;
        Some((order, TableSortDir::Ascending))
    } else if let Some(num_str) = trimmed.strip_suffix('^') {
        let order: u16 = num_str.parse().ok()?;
        Some((order, TableSortDir::Descending))
    } else {
        None
    }
}

impl SettingsHandler for TableSettingsHandler {
    #[inline]
    fn type_name(&self) -> &str {
        TABLE_SETTINGS_TYPE_NAME
    }

    fn clear_all(&mut self) {
        self.entries.clear();
        self.index_by_key.clear();
        self.malformed_line_count = 0;
    }

    fn read_open(&mut self, name: &str) -> Option<SettingsEntryHandle> {
        let (table_id, column_count) = TableSettingRecord::parse_section_name(name)?;
        let key = (table_id, column_count);
        let idx = if let Some(&existing) = self.index_by_key.get(&key) {
            let rec = &mut self.entries[existing];
            rec.want_delete = false;
            rec.want_apply = true;
            existing
        } else {
            let idx = self.entries.len();
            let mut rec = TableSettingRecord::new(table_id, column_count);
            rec.want_apply = true;
            self.entries.push(rec);
            self.index_by_key.insert(key, idx);
            idx
        };
        Some(SettingsEntryHandle::from_index(idx))
    }

    fn read_line(&mut self, handle: SettingsEntryHandle, line: &str) {
        let _ = self.read_line_checked(handle, line);
    }

    fn read_line_checked(&mut self, handle: SettingsEntryHandle, line: &str) -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return true;
        }
        let Some(record) = self.entries.get_mut(handle.as_index()) else {
            self.malformed_line_count += 1;
            return false;
        };

        if let Some(scale_str) = trimmed.strip_prefix("RefScale=") {
            return match parse_finite_f32(scale_str) {
                Some(scale) if scale > 0.0 => {
                    record.ref_scale = Some(scale);
                    true
                }
                _ => {
                    self.malformed_line_count += 1;
                    false
                }
            };
        }

        let Some(rest) = trimmed.strip_prefix("Column ") else {
            self.malformed_line_count += 1;
            return false;
        };

        let mut tokens = rest.split_ascii_whitespace();
        let Some(index_str) = tokens.next() else {
            self.malformed_line_count += 1;
            return false;
        };
        let Ok(col_index) = index_str.parse::<u16>() else {
            self.malformed_line_count += 1;
            return false;
        };
        if col_index >= record.column_count {
            self.malformed_line_count += 1;
            return false;
        }

        let col = record.column_mut(col_index);
        let mut all_ok = true;
        for token in tokens {
            let Some((key, value)) = token.split_once('=') else {
                self.malformed_line_count += 1;
                all_ok = false;
                continue;
            };
            match key {
                "UserID" => match parse_hex_u32(value) {
                    Some(uid) => col.user_id = Some(uid),
                    None => {
                        self.malformed_line_count += 1;
                        all_ok = false;
                    }
                },
                "Width" => match parse_finite_f32(value) {
                    Some(w) if w >= 0.0 => col.width = Some(w),
                    _ => {
                        self.malformed_line_count += 1;
                        all_ok = false;
                    }
                },
                "Weight" => match parse_finite_f32(value) {
                    Some(w) if w >= 0.0 => col.weight = Some(w),
                    _ => {
                        self.malformed_line_count += 1;
                        all_ok = false;
                    }
                },
                "Order" => match value.parse::<u16>() {
                    Ok(order) => col.display_order = Some(order),
                    Err(_) => {
                        self.malformed_line_count += 1;
                        all_ok = false;
                    }
                },
                "Visible" => match parse_bool_flag(value) {
                    Some(vis) => col.visible = Some(vis),
                    None => {
                        self.malformed_line_count += 1;
                        all_ok = false;
                    }
                },
                "Sort" => match parse_sort_spec(value) {
                    Some((order, dir)) => {
                        col.sort_order = Some(order);
                        col.sort_direction = dir;
                    }
                    None => {
                        self.malformed_line_count += 1;
                        all_ok = false;
                    }
                },
                _ => {
                    self.malformed_line_count += 1;
                    all_ok = false;
                }
            }
        }
        all_ok
    }

    fn apply_all(&mut self) {
        self.apply_count += 1;
        for record in &mut self.entries {
            record.want_apply = false;
        }
    }

    fn write_all(&self, out: &mut String) {
        let mut wrote_any = false;
        for record in &self.entries {
            if record.want_delete {
                continue;
            }
            if wrote_any {
                out.push('\n');
            }
            record.write_to(out);
            wrote_any = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct TracingHandler {
        events: Vec<String>,
        entries: Vec<(String, Vec<String>)>,
        reject_prefix: Option<String>,
        fail_lines_containing: Option<String>,
    }

    impl TracingHandler {
        fn new() -> Self {
            Self::default()
        }
    }

    impl SettingsHandler for TracingHandler {
        fn type_name(&self) -> &str {
            "Trace"
        }

        fn clear_all(&mut self) {
            self.events.push("clear_all".to_owned());
            self.entries.clear();
        }

        fn read_init(&mut self) {
            self.events.push("read_init".to_owned());
        }

        fn read_open(&mut self, name: &str) -> Option<SettingsEntryHandle> {
            if let Some(prefix) = &self.reject_prefix {
                if name.starts_with(prefix) {
                    self.events.push(format!("reject:{name}"));
                    return None;
                }
            }
            self.events.push(format!("open:{name}"));
            let idx = self.entries.len();
            self.entries.push((name.to_owned(), Vec::new()));
            Some(SettingsEntryHandle::from_index(idx))
        }

        fn read_line(&mut self, handle: SettingsEntryHandle, line: &str) {
            self.events.push(format!("line:{}:{line}", handle.as_index()));
            if let Some((_, lines)) = self.entries.get_mut(handle.as_index()) {
                lines.push(line.to_owned());
            }
        }

        fn read_line_checked(&mut self, handle: SettingsEntryHandle, line: &str) -> bool {
            if let Some(bad) = &self.fail_lines_containing {
                if line.contains(bad) {
                    self.events.push(format!("bad_line:{line}"));
                    return false;
                }
            }
            self.read_line(handle, line);
            true
        }

        fn apply_all(&mut self) {
            self.events.push("apply_all".to_owned());
        }

        fn write_all(&self, out: &mut String) {
            for (name, lines) in &self.entries {
                out.push_str(&format!("[Trace][{name}]\n"));
                for line in lines {
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
    }

    struct ErasedOnlyHandler {
        values: Vec<(String, String)>,
    }

    impl SettingsHandler for ErasedOnlyHandler {
        fn type_name(&self) -> &str {
            "Erased"
        }

        fn clear_all(&mut self) {
            self.values.clear();
        }

        fn read_open(&mut self, name: &str) -> Option<SettingsEntryHandle> {
            let idx = self.values.len();
            self.values.push((name.to_owned(), String::new()));
            Some(SettingsEntryHandle::from_index(idx))
        }

        fn read_line(&mut self, handle: SettingsEntryHandle, line: &str) {
            if let Some((_, body)) = self.values.get_mut(handle.as_index()) {
                if !body.is_empty() {
                    body.push(';');
                }
                body.push_str(line);
            }
        }

        fn apply_all(&mut self) {}

        fn write_all(&self, out: &mut String) {
            for (name, body) in &self.values {
                out.push_str(&format!("[Erased][{name}]\n"));
                for part in body.split(';').filter(|p| !p.is_empty()) {
                    out.push_str(part);
                    out.push('\n');
                }
            }
        }
    }

    // -- Hashing tests -------------------------------------------------------

    #[test]
    fn hash_str_id_handles_triple_hash_override() {
        let a = hash_str_id("Save###Action");
        let b = hash_str_id("Cancel###Action");
        let c = hash_str_id("###Action");
        assert_eq!(a, b);
        assert_eq!(b, c);
        assert_ne!(hash_str_id("Save"), hash_str_id("Cancel"));
        assert_eq!(hash_str_id(""), 0);
    }

    // -- Helper parsing / formatting tests ----------------------------------

    #[test]
    fn ini_lines_handles_all_line_endings_and_bom() {
        let text = "\u{FEFF}a\nb\r\nc\rd";
        let lines: Vec<&str> = IniLines::new(text).collect();
        assert_eq!(lines, vec!["a", "b", "c", "d"]);
        assert!(IniLines::new("").next().is_none());
        let trailing: Vec<&str> = IniLines::new("x\n").collect();
        assert_eq!(trailing, vec!["x"]);
    }

    #[test]
    fn compact_float_and_parse_helpers() {
        let mut buf = String::new();
        format_compact_f32(&mut buf, 120.0);
        assert_eq!(buf, "120");
        buf.clear();
        format_compact_f32(&mut buf, -0.0);
        assert_eq!(buf, "0");
        buf.clear();
        format_compact_f32(&mut buf, 12.5);
        assert_eq!(buf, "12.5");
        buf.clear();
        format_compact_f32(&mut buf, f32::NAN);
        assert_eq!(buf, "0");

        assert_eq!(parse_hex_u32("0x4A98C47E"), Some(0x4A98_C47E));
        assert_eq!(parse_hex_u32("0Xff"), Some(255));
        assert_eq!(parse_hex_u32("10"), Some(16));
        assert_eq!(parse_hex_u32("0x"), None);
        assert_eq!(parse_hex_u32("xyz"), None);

        assert_eq!(parse_bool_flag("0"), Some(false));
        assert_eq!(parse_bool_flag("1"), Some(true));
        assert_eq!(parse_bool_flag("2"), None);

        assert_eq!(parse_vec2_csv("10,20.5"), Some([10.0, 20.5]));
        assert_eq!(parse_vec2_csv("NaN,5"), None);
        assert_eq!(parse_vec2_csv("10"), None);
    }

    // -- IniSectionHeader tests ---------------------------------------------

    #[test]
    fn section_header_parses_valid_cases() {
        let h = IniSectionHeader::parse("[Window][Debug##Default]").unwrap();
        assert_eq!(h.type_name, "Window");
        assert_eq!(h.name, "Debug##Default");
        assert!(h.is_valid());
        assert!(h.matches_type("Window"));
        assert!(!h.matches_type("Table"));
        assert_eq!(h.to_string(), "[Window][Debug##Default]");

        let padded = IniSectionHeader::parse("   [Table][0x4A98C47E,4]  \t").unwrap();
        assert_eq!(padded.type_name, "Table");
        assert_eq!(padded.name, "0x4A98C47E,4");

        let nested = IniSectionHeader::parse("[Window][Bracket]Inside]").unwrap();
        assert_eq!(nested.type_name, "Window");
        assert_eq!(nested.name, "Bracket]Inside");

        let unicode = IniSectionHeader::parse("[Window][日本語 Window]").unwrap();
        assert_eq!(unicode.name, "日本語 Window");

        let owned = h.to_owned_header();
        assert_eq!(owned.as_header(), h);
        assert_eq!(owned.to_string(), "[Window][Debug##Default]");
    }

    #[test]
    fn section_header_rejects_malformed_cases() {
        let cases = [
            "",
            "[]",
            "[][Name]",
            "[Window][]",
            "[Window][Unclosed",
            "Window][Name]",
            "[Window] [Name]",
            "[Window][Name] extra",
            "[Win[dow]][Name]",
            "[Window][Line\nBreak]",
            "[Window][Null\0Byte]",
            "; [Window][Commented]",
        ];
        for case in cases {
            assert!(
                IniSectionHeader::parse(case).is_none(),
                "expected rejection for {case:?}"
            );
        }
        assert!(OwnedIniSectionHeader::new("", "Name").is_none());
        assert!(OwnedIniSectionHeader::new("Bad]Type", "Name").is_none());
        assert!(OwnedIniSectionHeader::new("Type", "").is_none());
    }

    // -- Registry registration & downcasting tests --------------------------

    #[test]
    fn registry_registration_validation_and_lookup() {
        let mut reg = SettingsRegistry::new();
        assert_eq!(reg.handler_count(), 0);
        assert!(reg.handler_type_names().is_empty());

        assert!(reg.try_register(TracingHandler::new()).is_ok());
        assert_eq!(
            reg.try_register(TracingHandler::new()),
            Err(SettingsRegistryError::DuplicateTypeName("Trace".to_owned()))
        );
        assert!(reg.contains_handler("Trace"));
        assert!(reg.find_handler_index_by_hash(hash_str_id("Trace")).is_some());
        assert!(reg.handler::<TracingHandler>("Trace").is_some());
        assert!(reg.handler::<WindowSettingsHandler>("Trace").is_none());
        assert!(reg.handler::<TracingHandler>("Missing").is_none());

        // Replacing via `register` returns false.
        assert!(!reg.register(TracingHandler::new()));
        assert_eq!(reg.handler_count(), 1);

        // Boxed trait objects work but do not downcast.
        assert!(
            reg.register_boxed(Box::new(ErasedOnlyHandler { values: Vec::new() }))
                .is_ok()
        );
        assert_eq!(reg.handler_count(), 2);
        assert!(reg.handler::<ErasedOnlyHandler>("Erased").is_none());

        let report = load_ini_from_memory(&mut reg, "[Erased][Cfg]\nAlpha=1\nBeta=2\n");
        assert_eq!(report.sections_handled, 1);
        let saved = save_ini_to_string(&reg);
        assert!(saved.contains("[Erased][Cfg]\nAlpha=1\nBeta=2\n"));

        assert!(reg.unregister("Erased"));
        assert!(!reg.unregister("Erased"));
        assert_eq!(reg.handler_count(), 1);

        let dbg = format!("{reg:?}");
        assert!(dbg.contains("SettingsRegistry"));
        assert!(dbg.contains("Trace"));
    }

    // -- Lifecycle ordering & rejection tests -------------------------------

    #[test]
    fn handler_lifecycle_order_and_rejections() {
        let mut reg = SettingsRegistry::new();
        let mut handler = TracingHandler::new();
        handler.reject_prefix = Some("Skip".to_owned());
        handler.fail_lines_containing = Some("BAD".to_owned());
        reg.register(handler);

        let ini = "\
[Trace][One]
k1=v1
BAD=line
[Trace][SkipMe]
ignored=true
[Trace][Two]
k2=v2
";
        let report = load_ini_from_memory(&mut reg, ini);
        assert_eq!(report.sections_total, 3);
        assert_eq!(report.sections_handled, 2);
        assert_eq!(report.sections_rejected, 1);
        assert_eq!(report.lines_dispatched, 3);
        assert_eq!(report.lines_malformed, 1);
        assert!(!report.is_clean());
        assert!(report.has_warnings());

        let traced = reg.handler::<TracingHandler>("Trace").unwrap();
        assert_eq!(
            traced.events,
            vec![
                "read_init",
                "open:One",
                "line:0:k1=v1",
                "bad_line:BAD=line",
                "reject:SkipMe",
                "open:Two",
                "line:1:k2=v2",
                "apply_all",
            ]
        );

        let replacing = IniLoadOptions {
            clear_before_load: true,
            apply_after_load: false,
            ..IniLoadOptions::default()
        };
        let _ = reg.load_ini_from_memory_with_options("[Trace][Fresh]\nx=1\n", &replacing);
        let traced = reg.handler::<TracingHandler>("Trace").unwrap();
        assert_eq!(
            traced.events.last().map(String::as_str),
            Some("line:0:x=1")
        );
        assert!(traced.events.iter().any(|e| e == "clear_all"));
    }

    // -- Unknown-section passthrough & replay tests -------------------------

    #[test]
    fn unknown_sections_round_trip_verbatim_and_preserve_order() {
        let mut reg = SettingsRegistry::with_builtin_handlers();
        let ini = "\
[Window][Main]
Pos=10,20
Size=300,200

[Docking][Data]
; keep this comment verbatim
DockSpace   ID=0x11223344 Window=0xAABBCCDD Pos=0,0 Size=1280,720 Split=X
DockNode    ID=0x00000001 Parent=0x11223344 SizeRef=250,720

[CustomPlugin][Theme]
Accent=#FF8800
";
        let report = load_ini_from_memory(&mut reg, ini);
        assert_eq!(report.sections_total, 3);
        assert_eq!(report.sections_handled, 1);
        assert_eq!(report.sections_passthrough, 2);
        assert_eq!(reg.unknown_section_count(), 2);

        let dock = reg.get_unknown_section("Docking", "Data").unwrap();
        assert_eq!(dock.body_lines.len(), 3);
        assert_eq!(dock.body_lines[0], "; keep this comment verbatim");

        let saved = save_ini_to_string(&reg);
        assert!(saved.contains("[Window][Main]\nPos=10,20\nSize=300,200\n"));
        assert!(saved.contains("[Docking][Data]\n; keep this comment verbatim\n"));
        assert!(saved.contains("[CustomPlugin][Theme]\nAccent=#FF8800\n"));

        // Second load with updated [CustomPlugin][Theme] replaces in place without duplication.
        let _ = load_ini_from_memory(&mut reg, "[CustomPlugin][Theme]\nAccent=#00FF00\n");
        assert_eq!(reg.unknown_section_count(), 2);
        let theme = reg.get_unknown_section("CustomPlugin", "Theme").unwrap();
        assert_eq!(theme.body_lines, vec!["Accent=#00FF00"]);
    }

    #[test]
    fn duplicate_unknown_section_within_single_load_appends_lines() {
        let mut reg = SettingsRegistry::new();
        let ini = "\
[Plugin][State]
A=1
[Plugin][State]
B=2
";
        let report = load_ini_from_memory(&mut reg, ini);
        assert_eq!(report.sections_passthrough, 2);
        assert_eq!(reg.unknown_section_count(), 1);
        let sec = reg.get_unknown_section("Plugin", "State").unwrap();
        assert_eq!(sec.body_lines, vec!["A=1", "B=2"]);
    }

    #[test]
    fn unknown_section_drop_option_and_replay_on_late_registration() {
        let mut reg = SettingsRegistry::new();
        let drop_opts = IniLoadOptions {
            preserve_unknown_sections: false,
            ..IniLoadOptions::default()
        };
        let report = reg.load_ini_from_memory_with_options("[Trace][A]\nk=v\n", &drop_opts);
        assert_eq!(report.sections_rejected, 1);
        assert_eq!(reg.unknown_section_count(), 0);

        // Now preserve and replay when handler registers later.
        let _ = load_ini_from_memory(&mut reg, "[Trace][Late]\nfoo=bar\n[Other][X]\nz=9\n");
        assert_eq!(reg.unknown_section_count(), 2);
        reg.register(TracingHandler::new());
        let replay = reg.replay_unknown_sections_for("Trace");
        assert_eq!(replay.sections_handled, 1);
        assert_eq!(replay.lines_dispatched, 1);
        assert_eq!(reg.unknown_section_count(), 1);
        assert!(reg.get_unknown_section("Trace", "Late").is_none());
        assert!(reg.get_unknown_section("Other", "X").is_some());

        let traced = reg.handler::<TracingHandler>("Trace").unwrap();
        assert_eq!(traced.entries.len(), 1);
        assert_eq!(traced.entries[0].0, "Late");
        assert_eq!(traced.entries[0].1, vec!["foo=bar"]);

        // Manual insert/remove/clear.
        let mut manual = UnknownIniSection::new("Manual", "One");
        manual.push_line("flag=1");
        reg.insert_unknown_section(manual);
        assert_eq!(reg.unknown_section_count(), 2);
        assert!(reg.remove_unknown_section("Manual", "One").is_some());
        reg.clear_unknown_sections();
        assert_eq!(reg.unknown_section_count(), 0);
    }

    #[test]
    fn save_options_sorting_crlf_header_comment_and_trailing_newline() {
        let mut reg = SettingsRegistry::new();
        let mut z = UnknownIniSection::new("Zeta", "B");
        z.push_line("k=1");
        let mut a = UnknownIniSection::new("Alpha", "A");
        a.push_line("k=2");
        reg.insert_unknown_section(z);
        reg.insert_unknown_section(a);

        let opts = IniSaveOptions {
            include_unknown_sections: true,
            trailing_newline: false,
            header_comment: Some("generated header\n; already commented".to_owned()),
            sort_unknown_sections: true,
            line_ending: IniLineEnding::CrLf,
        };
        let saved = reg.save_ini_to_string_with_options(&opts);
        assert!(saved.starts_with("; generated header\r\n; already commented\r\n\r\n[Alpha][A]"));
        assert!(saved.find("[Alpha][A]").unwrap() < saved.find("[Zeta][B]").unwrap());
        assert!(!saved.ends_with("\r\n"));

        let no_unknown = IniSaveOptions {
            include_unknown_sections: false,
            ..IniSaveOptions::default()
        };
        assert_eq!(reg.save_ini_to_string_with_options(&no_unknown), "");
    }

    // -- Malformed-line tolerance tests -------------------------------------

    #[test]
    fn malformed_headers_orphans_nul_bytes_and_oversized_lines_are_tolerated() {
        let mut reg = SettingsRegistry::with_builtin_handlers();
        let ini = "\
; top comment
# hash comment
orphan=before_header

[Window][Good]
Pos=10,20
[Window][Broken
Pos=999,999
bad\0line=1
[Window][After]
Size=400,300
";
        let report = load_ini_from_memory(&mut reg, ini);
        assert_eq!(report.lines_blank_or_comment, 3);
        assert_eq!(report.lines_orphan, 2);
        assert_eq!(report.lines_malformed, 2);
        assert_eq!(report.sections_handled, 2);

        let win = reg.handler::<WindowSettingsHandler>("Window").unwrap();
        // Broken header reset active target so Pos=999,999 did NOT clobber Good!
        assert_eq!(win.get("Good").unwrap().pos, Some([10.0, 20.0]));
        assert_eq!(win.get("After").unwrap().size, Some([400.0, 300.0]));

        // Oversized line & max_diagnostics cap.
        let opts = IniLoadOptions {
            max_line_length: 16,
            max_diagnostics: 2,
            ..IniLoadOptions::default()
        };
        let huge = format!(
            "[Window][Big]\n{}\n{}\n{}\n",
            "a".repeat(20),
            "b".repeat(20),
            "c".repeat(20)
        );
        let r = reg.load_ini_from_memory_with_options(&huge, &opts);
        assert_eq!(r.lines_malformed, 3);
        assert_eq!(r.diagnostics.len(), 2);
    }

    #[test]
    fn load_ini_from_bytes_handles_bom_and_invalid_utf8() {
        let mut reg = SettingsRegistry::with_builtin_handlers();
        let mut bytes = Vec::new();
        bytes.extend_from_slice("\u{FEFF}[Window][Bytes]\nPos=5,6\n".as_bytes());
        bytes.push(0xFF);
        bytes.push(b'\n');

        let report = reg.load_ini_from_bytes(&bytes);
        assert!(report
            .diagnostics
            .iter()
            .any(|d| d.kind == IniDiagnosticKind::InvalidUtf8Skipped));
        let win = reg.handler::<WindowSettingsHandler>("Window").unwrap();
        assert_eq!(win.get("Bytes").unwrap().pos, Some([5.0, 6.0]));
    }

    // -- WindowSettingsHandler tests ----------------------------------------

    #[test]
    fn window_handler_parses_serializes_and_compacts_entries() {
        let mut reg = SettingsRegistry::new();
        reg.register(WindowSettingsHandler::preserving_extra_lines());

        let ini = "\
[Window][Inspector###Insp]
Pos=-12,48.5
Size=320,640
Collapsed=1
IsChild=1
ViewportId=0x11110001
DockId=0x00000042
DockOrder=2
FutureFlag=abc
Size=-10,20
Collapsed=maybe
";
        let report = load_ini_from_memory(&mut reg, ini);
        assert_eq!(report.sections_handled, 1);
        assert_eq!(report.lines_malformed, 2);

        let win = reg
            .handler_mut::<WindowSettingsHandler>("Window")
            .unwrap();
        assert_eq!(win.apply_count(), 1);
        assert_eq!(win.malformed_line_count(), 2);

        let rec = win.get("Inspector###Insp").unwrap();
        assert_eq!(rec.id, hash_str_id("###Insp"));
        assert_eq!(rec.pos, Some([-12.0, 48.5]));
        assert_eq!(rec.size, Some([320.0, 640.0]));
        assert_eq!(rec.collapsed, Some(true));
        assert!(rec.is_child);
        assert_eq!(rec.viewport_id, Some(0x1111_0001));
        assert_eq!(rec.dock_id, Some(0x42));
        assert_eq!(rec.dock_order, Some(2));
        assert_eq!(rec.extra_lines, vec!["FutureFlag=abc"]);
        assert!(!rec.want_apply);

        assert!(win.get_by_id(hash_str_id("Renamed###Insp")).is_some());

        let saved = save_ini_to_string(&reg);
        assert!(saved.contains("Pos=-12,48.5\n"));
        assert!(saved.contains("Size=320,640\n"));
        assert!(saved.contains("Collapsed=1\n"));
        assert!(saved.contains("IsChild=1\n"));
        assert!(saved.contains("ViewportId=0x11110001\n"));
        assert!(saved.contains("DockId=0x00000042\n"));
        assert!(saved.contains("DockOrder=2\n"));
        assert!(saved.contains("FutureFlag=abc\n"));

        // Mark deleted and confirm omission + compaction.
        let win = reg
            .handler_mut::<WindowSettingsHandler>("Window")
            .unwrap();
        win.get_mut("Inspector###Insp").unwrap().want_delete = true;
        assert_eq!(save_ini_to_string(&reg), "");
        let win = reg
            .handler_mut::<WindowSettingsHandler>("Window")
            .unwrap();
        win.compact_deleted();
        assert!(win.is_empty());
    }

    // -- TableSettingsHandler tests -----------------------------------------

    #[test]
    fn table_handler_parses_canonical_format_and_round_trips() {
        let mut reg = SettingsRegistry::with_builtin_handlers();
        let ini = "\
[Table][0x4A98C47E,4]
RefScale=13
Column 0  UserID=0x11111111 Width=120 Sort=0v
Column 1  Order=2 Weight=1.5000 Sort=1^
Column 2  Order=1 Visible=0
Column 3  Width=80
Column 99 Width=10
Column 0  BadToken Width=-5
";
        let report = load_ini_from_memory(&mut reg, ini);
        assert_eq!(report.sections_handled, 1);
        assert_eq!(report.lines_malformed, 2);

        let tbl = reg.handler::<TableSettingsHandler>("Table").unwrap();
        assert_eq!(tbl.len(), 1);
        let rec = tbl.get(0x4A98_C47E, 4).unwrap();
        assert_eq!(rec.section_name(), "0x4A98C47E,4");
        assert_eq!(rec.ref_scale, Some(13.0));
        assert_eq!(rec.columns.len(), 4);

        let c0 = rec.column(0).unwrap();
        assert_eq!(c0.user_id, Some(0x1111_1111));
        assert_eq!(c0.width, Some(120.0));
        assert_eq!(c0.sort_order, Some(0));
        assert_eq!(c0.sort_direction, TableSortDir::Ascending);

        let c1 = rec.column(1).unwrap();
        assert_eq!(c1.display_order, Some(2));
        assert_eq!(c1.weight, Some(1.5));
        assert_eq!(c1.sort_order, Some(1));
        assert_eq!(c1.sort_direction, TableSortDir::Descending);

        let c2 = rec.column(2).unwrap();
        assert_eq!(c2.display_order, Some(1));
        assert_eq!(c2.visible, Some(false));

        let saved = save_ini_to_string(&reg);
        let mut reg2 = SettingsRegistry::with_builtin_handlers();
        let report2 = reg2.reload_ini_from_memory(&saved);
        assert!(report2.is_clean());
        let saved2 = save_ini_to_string(&reg2);
        assert_eq!(saved, saved2);
    }

    #[test]
    fn table_handler_rejects_invalid_section_names() {
        assert!(TableSettingRecord::parse_section_name("0x1234").is_none());
        assert!(TableSettingRecord::parse_section_name("0x1234,0").is_none());
        assert!(TableSettingRecord::parse_section_name("0x1234,513").is_none());
        assert!(TableSettingRecord::parse_section_name("badhex,4").is_none());
        assert_eq!(
            TableSettingRecord::parse_section_name("0x10,512"),
            Some((0x10, 512))
        );
    }

    // -- Dirty timer tests --------------------------------------------------

    #[test]
    fn dirty_timer_respects_saving_rate() {
        let mut reg = SettingsRegistry::new();
        assert!(!reg.is_dirty());
        assert!(!reg.tick_save_timer(10.0));

        reg.set_saving_rate(2.5);
        assert_eq!(reg.saving_rate(), 2.5);
        reg.mark_dirty();
        assert!(reg.is_dirty());
        assert!(!reg.tick_save_timer(0.0));
        assert!(!reg.tick_save_timer(f32::NAN));
        assert!(!reg.tick_save_timer(1.0));
        assert!(reg.is_dirty());
        assert!(reg.tick_save_timer(1.5));
        assert!(!reg.is_dirty());
        assert_eq!(reg.dirty_timer(), 0.0);

        reg.set_saving_rate(-1.0);
        assert_eq!(reg.saving_rate(), 0.0);
    }

    // -- Full end-to-end mixed INI test -------------------------------------

    #[test]
    fn end_to_end_mixed_ini_round_trip() {
        let mut reg = SettingsRegistry::with_builtin_handlers();
        let ini = "\u{FEFF}\
[Window][Debug##Default]
Pos=60,60
Size=400,400
Collapsed=0

[Table][0xDEADBEEF,2]
RefScale=14
Column 0  Width=150
Column 1  Order=0 Visible=1

[Docking][Data]
DockSpace ID=0x08BD597D

[FutureHandler][Item]
Alpha=1
Beta=hello world
";
        let report = load_ini_from_memory(&mut reg, ini);
        assert!(report.is_clean());
        assert_eq!(report.sections_handled, 2);
        assert_eq!(report.sections_passthrough, 2);

        let saved = save_ini_to_string(&reg);
        let mut second = SettingsRegistry::with_builtin_handlers();
        let report2 = second.reload_ini_from_memory(&saved);
        assert!(report2.is_clean());
        assert_eq!(save_ini_to_string(&second), saved);

        let mut reused = String::from("old contents");
        reused.clear();
        second.save_ini_into(&mut reused, &IniSaveOptions::default());
        assert_eq!(reused, saved);
    }
}
