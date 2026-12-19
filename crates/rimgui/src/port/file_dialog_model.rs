// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure-core `ImGuiFileDialog` UI model and interactive widget for `rimgui`.
//!
//! Provides an OS-agnostic virtual filesystem browser model (zero `std::fs`
//! calls, zero external dependencies, zero `unsafe`, zero global mutable
//! state) paired with a full immediate-mode widget built directly on
//! [`rimgui`](crate) primitives.
//!
//! # Architecture
//!
//! The host application owns the actual filesystem (or virtual archive, asset
//! pack, or remote SFTP tree) and feeds directory listings into
//! [`FileDialogState::set_entries`]. Every frame it calls
//! [`draw_file_dialog`] (or [`draw_file_dialog_contents`] when embedding inside
//! an existing window) and reacts to the returned [`FileDialogAction`]:
//! - [`FileDialogAction::Navigate`] — load the requested directory and call
//!   [`FileDialogState::set_entries`].
//! - [`FileDialogAction::Refresh`] — reload the current directory.
//! - [`FileDialogAction::CreateDir`] — create the named folder inside
//!   [`FileDialogState::current_path`].
//! - [`FileDialogAction::Confirmed`] — open/save/select the returned virtual
//!   paths.
//! - [`FileDialogAction::Cancelled`] — user dismissed the dialog.
//!
//! # Features
//!
//! - Virtual POSIX-style path normalization (accepts `/` and `\`, collapses
//!   `.` / `..` / redundant slashes, preserves Windows drive roots like `C:/`).
//! - Clickable breadcrumb bar and toggleable direct path editor.
//! - Pinned bookmarks sidebar (add / remove / toggle / reorder).
//! - Back / forward navigation history with branch truncation and capacity cap.
//! - Natural alphanumeric sorting (`file2` before `file10`) across
//!   [`SortField::Name`], [`SortField::Size`], [`SortField::Modified`], and
//!   [`SortField::Extension`], with optional directories-first grouping.
//! - Extension filter parsing (`"Source{.rs,.toml},Images{.png,.jpg},All{.*}"`)
//!   combined with case-insensitive substring search and hidden-file toggle.
//! - Full selection semantics for [`FileDialogMode::Open`],
//!   [`FileDialogMode::OpenMultiple`], [`FileDialogMode::Save`], and
//!   [`FileDialogMode::SelectDir`], including Ctrl+click toggle, Shift+click
//!   range selection, Ctrl+A select all, and inline overwrite confirmation.

use core::cmp::Ordering;
use core::fmt;

use crate::context::Context;
use crate::tables::{
    SortDirection, TableBgTarget, TableColumnFlags, TableFlags, TableRowFlags, begin_table_ex,
    end_table, table_get_sort_specs, table_headers_row, table_next_column, table_next_row_ex,
    table_set_bg_color, table_setup_column_ex,
};
use crate::types::{
    Col, Cond, Direction, FocusedFlags, HoveredFlags, Id, InputTextFlags, Key, MouseButton,
    StyleVar, Vec2, WindowFlags, im_col32,
};
use crate::widgets::{
    arrow_button, begin_combo, button_ex, end_combo, input_text_hint_ex, selectable_ex, separator,
    small_button, text_colored, text_disabled, text_unformatted,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default maximum length for the editable path input buffer.
pub const MAX_PATH_INPUT_LEN: usize = 1024;
/// Default maximum length for the editable file name input buffer.
pub const MAX_FILENAME_INPUT_LEN: usize = 256;
/// Default maximum length for the live search query buffer.
pub const MAX_SEARCH_LEN: usize = 128;
/// Default maximum length for the inline new-folder name buffer.
pub const MAX_FOLDER_NAME_LEN: usize = 128;
/// Default maximum number of navigation history entries kept in memory.
pub const DEFAULT_MAX_HISTORY: usize = 64;
/// Default initial window size when [`draw_file_dialog`] opens a dialog.
pub const DEFAULT_DIALOG_SIZE: Vec2 = Vec2::new(760.0, 480.0);
/// Minimum allowed window size for [`draw_file_dialog`].
pub const MIN_DIALOG_SIZE: Vec2 = Vec2::new(420.0, 280.0);
/// Default width of the left bookmarks sidebar in pixels.
pub const DEFAULT_BOOKMARKS_WIDTH: f32 = 156.0;

/// Packed ABGR accent color for directory icons.
const COL_ICON_DIR: u32 = im_col32(238, 194, 92, 255);
/// Packed ABGR accent color for symlink icons.
const COL_ICON_SYMLINK: u32 = im_col32(110, 206, 232, 255);
/// Packed ABGR accent color for file icons.
const COL_ICON_FILE: u32 = im_col32(188, 198, 214, 255);
/// Packed ABGR text color for inline error messages.
const COL_ERROR_TEXT: u32 = im_col32(244, 112, 112, 255);
/// Packed ABGR text color for overwrite warning messages.
const COL_WARN_TEXT: u32 = im_col32(246, 198, 92, 255);
/// Packed ABGR background tint for overwrite warning banner.
const COL_WARN_BG: u32 = im_col32(84, 62, 24, 180);
/// Packed ABGR subtle tint for the keyboard-focused row.
const COL_FOCUSED_ROW_BG: u32 = im_col32(110, 148, 210, 56);
/// Packed ABGR tint for selected rows in the table.
const COL_SELECTED_ROW_BG: u32 = im_col32(66, 150, 250, 96);

// ---------------------------------------------------------------------------
// Virtual path helpers (pure, OS-agnostic)
// ---------------------------------------------------------------------------

/// Checks whether a byte slice starts with an ASCII Windows drive prefix such
/// as `C:` followed by end-of-slice or `/`.
#[inline]
fn drive_prefix_len(s: &str) -> usize {
    let b = s.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        if b.len() == 2 || b[2] == b'/' {
            return 2;
        }
    }
    0
}

/// Returns `true` if `path` is an absolute virtual path (starts with `/`, `\`,
/// or an ASCII drive prefix like `C:/`).
#[inline]
pub fn is_absolute_virtual_path(path: &str) -> bool {
    let s = path.trim();
    if s.starts_with('/') || s.starts_with('\\') {
        return true;
    }
    let b = s.as_bytes();
    b.len() >= 2
        && b[0].is_ascii_alphabetic()
        && b[1] == b':'
        && (b.len() == 2 || b[2] == b'/' || b[2] == b'\\')
}

/// Normalizes a virtual path to clean forward-slash form.
///
/// Rules:
/// - Replaces `\` with `/`.
/// - Collapses repeated `/` separators.
/// - Resolves `.` and `..` segments (never escaping above root `/` or `C:/`).
/// - Strips trailing `/` except for root `/` or drive root `C:/`.
/// - Empty or whitespace-only input normalizes to `"/"`.
/// - Relative input is anchored under `"/"`.
pub fn normalize_path(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return "/".to_owned();
    }

    let replaced = if trimmed.contains('\\') {
        trimmed.replace('\\', "/")
    } else {
        trimmed.to_owned()
    };

    let dlen = drive_prefix_len(&replaced);
    let (prefix, rest) = if dlen > 0 {
        let mut drv = String::with_capacity(3);
        drv.push(replaced.as_bytes()[0].to_ascii_uppercase() as char);
        drv.push(':');
        drv.push('/');
        (drv, &replaced[dlen..])
    } else {
        ("/".to_owned(), replaced.as_str())
    };

    let mut stack: Vec<&str> = Vec::new();
    for seg in rest.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            stack.pop();
        } else {
            stack.push(seg);
        }
    }

    if stack.is_empty() {
        return prefix;
    }

    let mut out = String::with_capacity(prefix.len() + rest.len());
    out.push_str(&prefix);
    for (i, seg) in stack.iter().enumerate() {
        if i > 0 {
            out.push('/');
        }
        out.push_str(seg);
    }
    out
}

/// Joins a base directory path and a child segment, returning a normalized
/// virtual path. If `child` is itself absolute, it replaces `base`.
pub fn join_path(base: &str, child: &str) -> String {
    let c = child.trim();
    if c.is_empty() {
        return normalize_path(base);
    }
    if is_absolute_virtual_path(c) {
        return normalize_path(c);
    }
    let norm_base = normalize_path(base);
    let mut combined = String::with_capacity(norm_base.len() + 1 + c.len());
    combined.push_str(&norm_base);
    if !combined.ends_with('/') {
        combined.push('/');
    }
    combined.push_str(c);
    normalize_path(&combined)
}

/// Returns the parent directory of `path`, or `None` if `path` is already a
/// root (`"/"` or `"C:/"`).
pub fn parent_path(path: &str) -> Option<String> {
    let norm = normalize_path(path);
    let dlen = drive_prefix_len(&norm);
    let root_len = if dlen > 0 { dlen + 1 } else { 1 };
    if norm.len() <= root_len {
        return None;
    }
    let tail = &norm[root_len..];
    match tail.rfind('/') {
        Some(pos) => Some(norm[..root_len + pos].to_owned()),
        None => Some(norm[..root_len].to_owned()),
    }
}

/// Returns the final component (file or directory name) of `path`, or `""` for
/// root paths (`"/"`, `"C:/"`).
pub fn file_name(path: &str) -> &str {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return "";
    }
    if trimmed.len() == 2 {
        let b = trimmed.as_bytes();
        if b[0].is_ascii_alphabetic() && b[1] == b':' {
            return "";
        }
    }
    match trimmed.rfind(['/', '\\']) {
        Some(idx) => &trimmed[idx + 1..],
        None => trimmed,
    }
}

/// Returns the file extension (without the leading `.`) for `name_or_path`.
///
/// Dotfiles without a second dot (such as `".gitignore"`) return `""`.
/// Multi-extension names (such as `"archive.tar.gz"`) return the final
/// extension (`"gz"`).
pub fn file_extension(name_or_path: &str) -> &str {
    let name = file_name(name_or_path);
    if name.is_empty() || name == "." || name == ".." {
        return "";
    }
    match name.rfind('.') {
        Some(dot) if dot > 0 && dot + 1 < name.len() => &name[dot + 1..],
        _ => "",
    }
}

/// Returns the file stem (the name without the final `.extension`).
///
/// Dotfiles without a second dot (such as `".bashrc"`) return the whole name.
pub fn file_stem(name_or_path: &str) -> &str {
    let name = file_name(name_or_path);
    if name.is_empty() || name == "." || name == ".." {
        return name;
    }
    match name.rfind('.') {
        Some(dot) if dot > 0 => &name[..dot],
        _ => name,
    }
}

/// Returns `true` if the entry name represents a Unix-style hidden file or
/// directory (starts with `.` and is not `.` or `..`).
#[inline]
pub fn is_hidden_name(name: &str) -> bool {
    name.starts_with('.') && name != "." && name != ".."
}

/// Splits a virtual path into clickable `(label, full_path)` breadcrumb pairs.
///
/// For example, `"/home/user/docs"` produces:
/// `[("/", "/"), ("home", "/home"), ("user", "/home/user"), ("docs", "/home/user/docs")]`.
/// `"C:/Projects/rimgui"` produces:
/// `[("C:/", "C:/"), ("Projects", "C:/Projects"), ("rimgui", "C:/Projects/rimgui")]`.
pub fn split_breadcrumbs(path: &str) -> Vec<(String, String)> {
    let norm = normalize_path(path);
    let dlen = drive_prefix_len(&norm);
    let root = if dlen > 0 {
        norm[..dlen + 1].to_owned()
    } else {
        "/".to_owned()
    };

    let mut crumbs = Vec::new();
    crumbs.push((root.clone(), root.clone()));

    let rest = &norm[root.len()..];
    if rest.is_empty() {
        return crumbs;
    }

    let mut accum = root;
    for seg in rest.split('/') {
        if seg.is_empty() {
            continue;
        }
        if !accum.ends_with('/') {
            accum.push('/');
        }
        accum.push_str(seg);
        crumbs.push((seg.to_owned(), accum.clone()));
    }
    crumbs
}

/// Validates a single file or directory name (not a full path).
///
/// Rejects empty strings, whitespace-only names, `.`, `..`, path separators
/// (`/` and `\`), and ASCII control characters including NUL.
pub fn validate_entry_name(name: &str) -> Result<(), &'static str> {
    if name.is_empty() {
        return Err("Name cannot be empty");
    }
    if name.trim().is_empty() {
        return Err("Name cannot be blank");
    }
    if name == "." || name == ".." {
        return Err("Name cannot be '.' or '..'");
    }
    if name.contains('/') || name.contains('\\') {
        return Err("Name cannot contain path separators");
    }
    if name.bytes().any(|b| b == 0 || b < 0x20) {
        return Err("Name contains invalid control characters");
    }
    Ok(())
}

/// Sanitizes an arbitrary string into a safe single virtual entry name by
/// replacing path separators and control characters with `'_'` and trimming
/// surrounding whitespace.
pub fn sanitize_filename(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().chars() {
        if ch == '/' || ch == '\\' || (ch as u32) < 0x20 || ch == '\x7f' {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    if out == "." || out == ".." {
        return "_".to_owned();
    }
    out
}

// ---------------------------------------------------------------------------
// Natural sorting & formatting helpers
// ---------------------------------------------------------------------------

/// Natural alphanumeric string comparison (case-sensitive).
///
/// Contiguous ASCII digit runs are compared by numeric value rather than
/// lexicographical code-point order, so `"file2.txt" < "file10.txt"`. Leading
/// zeros are handled without integer overflow on arbitrarily long digit runs;
/// if two digit runs have equal numeric value, the shorter run sorts first
/// (e.g. `"img1" < "img01"`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    natural_cmp_impl(a.as_bytes(), b.as_bytes(), true)
}

/// ASCII case-insensitive natural alphanumeric string comparison.
pub fn natural_cmp_ascii_case_insensitive(a: &str, b: &str) -> Ordering {
    let ord = natural_cmp_impl(a.as_bytes(), b.as_bytes(), false);
    if ord == Ordering::Equal {
        // Deterministic tie-breaker so ordering is a total order across case variants.
        a.cmp(b)
    } else {
        ord
    }
}

fn natural_cmp_impl(a: &[u8], b: &[u8], case_sensitive: bool) -> Ordering {
    let mut i = 0;
    let mut j = 0;

    while i < a.len() && j < b.len() {
        let ba = a[i];
        let bb = b[j];

        if ba.is_ascii_digit() && bb.is_ascii_digit() {
            let start_a = i;
            let start_b = j;
            while i < a.len() && a[i].is_ascii_digit() {
                i += 1;
            }
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let run_a = &a[start_a..i];
            let run_b = &b[start_b..j];

            // Skip leading zeros for numeric magnitude comparison (overflow-safe).
            let trim_a = run_a
                .iter()
                .position(|&c| c != b'0')
                .map_or(&[][..], |k| &run_a[k..]);
            let trim_b = run_b
                .iter()
                .position(|&c| c != b'0')
                .map_or(&[][..], |k| &run_b[k..]);

            match trim_a.len().cmp(&trim_b.len()) {
                Ordering::Equal => match trim_a.cmp(trim_b) {
                    Ordering::Equal => match run_a.len().cmp(&run_b.len()) {
                        Ordering::Equal => continue,
                        other => return other,
                    },
                    other => return other,
                },
                other => return other,
            }
        }

        let ca = if case_sensitive {
            ba
        } else {
            ba.to_ascii_lowercase()
        };
        let cb = if case_sensitive {
            bb
        } else {
            bb.to_ascii_lowercase()
        };
        if ca != cb {
            return ca.cmp(&cb);
        }
        i += 1;
        j += 1;
    }

    a.len().cmp(&b.len())
}

/// Compares two strings according to the chosen natural-sort and
/// case-sensitivity settings.
#[inline]
pub fn cmp_str_with_mode(a: &str, b: &str, natural: bool, case_sensitive: bool) -> Ordering {
    match (natural, case_sensitive) {
        (true, true) => natural_cmp(a, b),
        (true, false) => natural_cmp_ascii_case_insensitive(a, b),
        (false, true) => a.cmp(b),
        (false, false) => {
            let mut ia = a.bytes().map(|c| c.to_ascii_lowercase());
            let mut ib = b.bytes().map(|c| c.to_ascii_lowercase());
            loop {
                match (ia.next(), ib.next()) {
                    (Some(x), Some(y)) if x != y => return x.cmp(&y),
                    (Some(_), Some(_)) => continue,
                    (Some(_), None) => return Ordering::Greater,
                    (None, Some(_)) => return Ordering::Less,
                    (None, None) => return a.cmp(b),
                }
            }
        }
    }
}

/// Formats a byte count into a compact human-readable IEC unit string
/// (`B`, `KiB`, `MiB`, `GiB`, `TiB`).
pub fn format_file_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;

    if bytes < 1024 {
        format!("{bytes} B")
    } else if (bytes as f64) < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else if (bytes as f64) < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else if (bytes as f64) < TIB {
        format!("{:.1} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.2} TiB", bytes as f64 / TIB)
    }
}

/// Converts days since the Unix epoch (1970-01-01) into proleptic Gregorian
/// `(year, month, day)` using Howard Hinnant's exact integer algorithm.
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// Formats a Unix timestamp in seconds (UTC) as `"YYYY-MM-DD HH:MM"`.
///
/// Negative (pre-1970) timestamps are supported accurately using Euclidean
/// division. Years outside `0..=9999` clamp safely to `"0000-01-01 00:00"` or
/// `"9999-12-31 23:59"`.
pub fn format_timestamp_utc(unix_secs: i64) -> String {
    const SECS_PER_DAY: i64 = 86_400;
    let days = unix_secs.div_euclid(SECS_PER_DAY);
    let secs_of_day = unix_secs.rem_euclid(SECS_PER_DAY);
    let (year, month, day) = civil_from_days(days);
    if year < 0 {
        return "0000-01-01 00:00".to_owned();
    }
    if year > 9999 {
        return "9999-12-31 23:59".to_owned();
    }
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}")
}

// ---------------------------------------------------------------------------
// Core types: FsEntryKind, FsEntry, SortField, FileDialogMode, etc.
// ---------------------------------------------------------------------------

/// Classification of a virtual filesystem entry.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FsEntryKind {
    /// Regular file.
    #[default]
    File = 0,
    /// Directory / folder.
    Directory = 1,
    /// Symbolic link (may point to a file or directory; see
    /// [`FsEntry::link_is_dir`]).
    Symlink = 2,
}

impl FsEntryKind {
    /// Returns `true` if this entry kind is a directory.
    #[inline]
    pub const fn is_dir(self) -> bool {
        matches!(self, Self::Directory)
    }

    /// Returns `true` if this entry kind is a regular file.
    #[inline]
    pub const fn is_file(self) -> bool {
        matches!(self, Self::File)
    }

    /// Returns `true` if this entry kind is a symbolic link.
    #[inline]
    pub const fn is_symlink(self) -> bool {
        matches!(self, Self::Symlink)
    }

    /// Returns a compact human-readable label for the entry kind.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::File => "File",
            Self::Directory => "Folder",
            Self::Symlink => "Link",
        }
    }

    /// Returns a short bracketed badge string for text-only views.
    #[inline]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::File => "[F]",
            Self::Directory => "[D]",
            Self::Symlink => "[L]",
        }
    }
}

impl fmt::Display for FsEntryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Metadata record for a single item in the virtual directory listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsEntry {
    /// Entry base name (e.g. `"main.rs"` or `"assets"`).
    pub name: String,
    /// Full normalized virtual path (e.g. `"/proj/src/main.rs"`).
    pub path: String,
    /// Entry classification (`File`, `Directory`, or `Symlink`).
    pub kind: FsEntryKind,
    /// File size in bytes (`0` for directories unless supplied by host).
    pub size: u64,
    /// Last-modified timestamp in Unix seconds (UTC), or `None` if unknown.
    pub modified_unix_secs: Option<i64>,
    /// Whether the entry is hidden (automatically seeded from leading `.`).
    pub hidden: bool,
    /// Whether the entry is marked read-only.
    pub readonly: bool,
    /// For [`FsEntryKind::Symlink`], whether the target resolves to a directory.
    pub link_is_dir: bool,
    /// Optional symlink target string for display purposes.
    pub link_target: Option<String>,
}

impl FsEntry {
    /// Creates a new regular file entry at `join_path(parent_dir, name)`.
    pub fn file(parent_dir: &str, name: impl Into<String>, size: u64) -> Self {
        let name = name.into();
        let path = join_path(parent_dir, &name);
        let hidden = is_hidden_name(&name);
        Self {
            name,
            path,
            kind: FsEntryKind::File,
            size,
            modified_unix_secs: None,
            hidden,
            readonly: false,
            link_is_dir: false,
            link_target: None,
        }
    }

    /// Creates a new directory entry at `join_path(parent_dir, name)`.
    pub fn directory(parent_dir: &str, name: impl Into<String>) -> Self {
        let name = name.into();
        let path = join_path(parent_dir, &name);
        let hidden = is_hidden_name(&name);
        Self {
            name,
            path,
            kind: FsEntryKind::Directory,
            size: 0,
            modified_unix_secs: None,
            hidden,
            readonly: false,
            link_is_dir: false,
            link_target: None,
        }
    }

    /// Creates a new symbolic link entry at `join_path(parent_dir, name)`.
    pub fn symlink(
        parent_dir: &str,
        name: impl Into<String>,
        target: impl Into<String>,
        link_is_dir: bool,
    ) -> Self {
        let name = name.into();
        let path = join_path(parent_dir, &name);
        let hidden = is_hidden_name(&name);
        Self {
            name,
            path,
            kind: FsEntryKind::Symlink,
            size: 0,
            modified_unix_secs: None,
            hidden,
            readonly: false,
            link_is_dir,
            link_target: Some(target.into()),
        }
    }

    /// Sets the last-modified Unix timestamp (UTC seconds).
    #[inline]
    pub const fn with_modified(mut self, unix_secs: i64) -> Self {
        self.modified_unix_secs = Some(unix_secs);
        self
    }

    /// Sets the file size in bytes.
    #[inline]
    pub const fn with_size(mut self, size: u64) -> Self {
        self.size = size;
        self
    }

    /// Overrides the hidden flag explicitly.
    #[inline]
    pub const fn with_hidden(mut self, hidden: bool) -> Self {
        self.hidden = hidden;
        self
    }

    /// Marks the entry read-only or writable.
    #[inline]
    pub const fn with_readonly(mut self, readonly: bool) -> Self {
        self.readonly = readonly;
        self
    }

    /// Returns `true` if this entry can be entered as a directory
    /// (`Directory` or a `Symlink` whose `link_is_dir` is `true`).
    #[inline]
    pub const fn is_dir_like(&self) -> bool {
        matches!(self.kind, FsEntryKind::Directory)
            || (matches!(self.kind, FsEntryKind::Symlink) && self.link_is_dir)
    }

    /// Returns `true` if this entry is a regular file (or a symlink to a file).
    #[inline]
    pub const fn is_file_like(&self) -> bool {
        !self.is_dir_like()
    }

    /// Returns the file extension without the leading `.`, or `""` for
    /// directories, dotfiles, and extensionless files.
    #[inline]
    pub fn extension(&self) -> &str {
        if self.is_dir_like() {
            ""
        } else {
            file_extension(&self.name)
        }
    }

    /// Formats the entry's size column text (`"<DIR>"` / `"<LINK>"` / size).
    pub fn size_display(&self) -> String {
        match self.kind {
            FsEntryKind::Directory => "<DIR>".to_owned(),
            FsEntryKind::Symlink if self.link_is_dir => "<LDIR>".to_owned(),
            FsEntryKind::Symlink => {
                if self.size == 0 {
                    "<LINK>".to_owned()
                } else {
                    format_file_size(self.size)
                }
            }
            FsEntryKind::File => format_file_size(self.size),
        }
    }

    /// Formats the entry's type column text (`"Folder"`, `"Link"`, or uppercased extension).
    pub fn type_display(&self) -> String {
        match self.kind {
            FsEntryKind::Directory => "Folder".to_owned(),
            FsEntryKind::Symlink => "Link".to_owned(),
            FsEntryKind::File => {
                let ext = file_extension(&self.name);
                if ext.is_empty() {
                    "File".to_owned()
                } else {
                    ext.to_ascii_uppercase()
                }
            }
        }
    }

    /// Formats the entry's modified timestamp column text (`"—"` when unknown).
    pub fn modified_display(&self) -> String {
        match self.modified_unix_secs {
            Some(ts) => format_timestamp_utc(ts),
            None => "-".to_owned(),
        }
    }
}

/// Column used to sort entries in [`FileDialogState`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SortField {
    /// Sort by entry name (natural or lexicographical).
    #[default]
    Name = 0,
    /// Sort by byte size (ties broken by name).
    Size = 1,
    /// Sort by last-modified Unix timestamp (ties broken by name).
    Modified = 2,
    /// Sort by file extension (ties broken by name).
    Extension = 3,
}

impl SortField {
    /// All sort fields in table column display order.
    pub const ALL: [Self; 4] = [Self::Name, Self::Size, Self::Modified, Self::Extension];

    /// Returns the human-readable column label.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::Size => "Size",
            Self::Modified => "Modified",
            Self::Extension => "Type",
        }
    }

    /// Maps a table column index (`0..=3`) back to a [`SortField`].
    #[inline]
    pub const fn from_column_index(col: i16) -> Option<Self> {
        match col {
            0 => Some(Self::Name),
            1 => Some(Self::Size),
            2 => Some(Self::Extension),
            3 => Some(Self::Modified),
            _ => None,
        }
    }

    /// Maps this [`SortField`] to its column index in the List table view.
    #[inline]
    pub const fn column_index(self) -> i16 {
        match self {
            Self::Name => 0,
            Self::Size => 1,
            Self::Extension => 2,
            Self::Modified => 3,
        }
    }
}

/// Operating mode of the file dialog.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FileDialogMode {
    /// Pick a single existing file.
    #[default]
    Open = 0,
    /// Pick one or more existing files.
    OpenMultiple = 1,
    /// Pick a destination file path (may create a new file or confirm overwrite).
    Save = 2,
    /// Pick a directory path.
    SelectDir = 3,
}

impl FileDialogMode {
    /// Returns `true` if multiple entries may be selected simultaneously.
    #[inline]
    pub const fn allows_multi_select(self) -> bool {
        matches!(self, Self::OpenMultiple)
    }

    /// Returns `true` if the dialog selects directories rather than files.
    #[inline]
    pub const fn selects_directories(self) -> bool {
        matches!(self, Self::SelectDir)
    }

    /// Returns `true` if the user can type a custom file name for confirmation.
    #[inline]
    pub const fn allows_filename_edit(self) -> bool {
        !matches!(self, Self::SelectDir)
    }

    /// Returns `true` if confirming requires the target entry to already exist
    /// in [`FileDialogState::entries`].
    #[inline]
    pub const fn requires_existing(self) -> bool {
        matches!(self, Self::Open | Self::OpenMultiple)
    }

    /// Returns the default label for the primary confirmation button.
    #[inline]
    pub const fn default_confirm_label(self) -> &'static str {
        match self {
            Self::Open | Self::OpenMultiple => "Open",
            Self::Save => "Save",
            Self::SelectDir => "Select",
        }
    }
}

/// Layout density of the entry listing pane.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FileDialogViewMode {
    /// Multi-column table with Name, Size, Type, and Modified columns.
    #[default]
    List = 0,
    /// Single-column compact list showing only icons and entry names.
    Compact = 1,
}

impl FileDialogViewMode {
    /// Toggles between [`Self::List`] and [`Self::Compact`].
    #[inline]
    pub const fn toggled(self) -> Self {
        match self {
            Self::List => Self::Compact,
            Self::Compact => Self::List,
        }
    }

    /// Short button label describing the active view mode.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::List => "List",
            Self::Compact => "Compact",
        }
    }
}

/// Event emitted by [`FileDialogState`] and [`draw_file_dialog`] to the host.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum FileDialogAction {
    /// No user action occurred this frame.
    #[default]
    None,
    /// User confirmed the dialog with one or more normalized virtual paths.
    Confirmed(Vec<String>),
    /// User cancelled or closed the dialog.
    Cancelled,
    /// User navigated to a different directory; host should call
    /// [`FileDialogState::set_entries`] with the contents of this path.
    Navigate(String),
    /// User requested a refresh of [`FileDialogState::current_path`].
    Refresh,
    /// User requested creation of a new directory at this normalized virtual path.
    CreateDir(String),
}

impl FileDialogAction {
    /// Returns `true` if no action was emitted.
    #[inline]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Returns `true` if the dialog produced a final result (`Confirmed` or
    /// `Cancelled`).
    #[inline]
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::Confirmed(_) | Self::Cancelled)
    }
}

/// File extension filter entry (e.g. `"Images"` matching `["png", "jpg", "webp"]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtensionFilter {
    /// Human-readable label shown in the filter dropdown.
    pub label: String,
    /// Normalized lowercase extensions without leading dots. An empty slice or
    /// containing `"*"` matches all files.
    pub extensions: Vec<String>,
}

impl ExtensionFilter {
    /// Creates a new filter with normalized lowercase dot-less extensions.
    pub fn new(label: impl Into<String>, extensions: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let mut exts = Vec::new();
        for ext in extensions {
            let norm = Self::normalize_ext(ext.as_ref());
            if !norm.is_empty() && !exts.iter().any(|e: &String| e == &norm) {
                exts.push(norm);
            }
        }
        Self {
            label: label.into(),
            extensions: exts,
        }
    }

    /// Creates a wildcard filter that accepts every file.
    pub fn all_files() -> Self {
        Self {
            label: "All files".to_owned(),
            extensions: vec!["*".to_owned()],
        }
    }

    /// Strips whitespace, leading `*.`, and leading `.`, and lowercases ASCII.
    pub fn normalize_ext(raw: &str) -> String {
        let mut s = raw.trim();
        if s == "*" || s == "*.*" || s == ".*" {
            return "*".to_owned();
        }
        if let Some(stripped) = s.strip_prefix("*.") {
            s = stripped;
        }
        while let Some(stripped) = s.strip_prefix('.') {
            s = stripped;
        }
        s.trim().to_ascii_lowercase()
    }

    /// Returns `true` if this filter accepts every file extension.
    #[inline]
    pub fn is_wildcard(&self) -> bool {
        self.extensions.is_empty() || self.extensions.iter().any(|e| e == "*")
    }

    /// Returns the preferred default extension (first non-wildcard entry), if any.
    #[inline]
    pub fn primary_extension(&self) -> Option<&str> {
        self.extensions
            .iter()
            .map(String::as_str)
            .find(|e| *e != "*" && !e.is_empty())
    }

    /// Returns `true` if `ext` (with or without leading `.`) matches this filter.
    pub fn matches_extension(&self, ext: &str) -> bool {
        if self.is_wildcard() {
            return true;
        }
        let norm = Self::normalize_ext(ext);
        if norm.is_empty() {
            return false;
        }
        self.extensions.iter().any(|candidate| candidate == &norm)
    }

    /// Returns `true` if the given file name matches this filter.
    #[inline]
    pub fn matches_name(&self, name: &str) -> bool {
        if self.is_wildcard() {
            return true;
        }
        self.matches_extension(file_extension(name))
    }

    /// Formats a combo-box display string such as `"Images (*.png, *.jpg)"`.
    pub fn display_label(&self) -> String {
        if self.is_wildcard() {
            return format!("{} (*.*)", self.label);
        }
        let mut out = String::with_capacity(self.label.len() + self.extensions.len() * 8 + 4);
        out.push_str(&self.label);
        out.push_str(" (");
        for (i, ext) in self.extensions.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str("*.");
            out.push_str(ext);
        }
        out.push(')');
        out
    }

    /// Parses an `ImGuiFileDialog`-style filter list string such as:
    /// `"Source files{.rs,.toml},Images{.png,.jpg,.jpeg},All{.*}"`.
    ///
    /// Also accepts bare extension tokens separated by commas (e.g. `".rs,.toml"`).
    /// Malformed empty segments are skipped safely.
    pub fn parse_filter_list(spec: &str) -> Vec<Self> {
        let mut result = Vec::new();
        let bytes = spec.as_bytes();
        let mut i = 0;

        while i < bytes.len() {
            // Skip leading whitespace and commas.
            while i < bytes.len() && (bytes[i] == b',' || bytes[i].is_ascii_whitespace()) {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }

            let start = i;
            let mut brace_open: Option<usize> = None;
            let mut brace_close: Option<usize> = None;

            while i < bytes.len() {
                match bytes[i] {
                    b'{' if brace_open.is_none() => brace_open = Some(i),
                    b'}' if brace_open.is_some() => {
                        brace_close = Some(i);
                        i += 1;
                        break;
                    }
                    b',' if brace_open.is_none() => break,
                    _ => {}
                }
                i += 1;
            }

            if let (Some(open), Some(close)) = (brace_open, brace_close) {
                let label = spec[start..open].trim();
                let inner = &spec[open + 1..close];
                let exts: Vec<String> = inner
                    .split(',')
                    .map(Self::normalize_ext)
                    .filter(|s| !s.is_empty())
                    .collect();
                if !exts.is_empty() {
                    let final_label = if label.is_empty() {
                        exts.join("/")
                    } else {
                        label.to_owned()
                    };
                    result.push(Self::new(final_label, exts));
                }
            } else {
                let raw = spec[start..i].trim();
                let norm = Self::normalize_ext(raw);
                if !norm.is_empty() {
                    let label = if norm == "*" {
                        "All files".to_owned()
                    } else {
                        format!("{} files", norm.to_ascii_uppercase())
                    };
                    result.push(Self::new(label, [norm]));
                }
            }
        }

        result
    }
}

/// A pinned directory shortcut displayed in the bookmarks sidebar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bookmark {
    /// Display name shown in the sidebar (e.g. `"Home"` or `"Projects"`).
    pub name: String,
    /// Normalized virtual directory path.
    pub path: String,
}

impl Bookmark {
    /// Creates a new bookmark with a normalized virtual path.
    pub fn new(name: impl Into<String>, path: &str) -> Self {
        Self {
            name: name.into(),
            path: normalize_path(path),
        }
    }
}

/// Bounded browser-style back/forward directory navigation history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileDialogHistory {
    entries: Vec<String>,
    cursor: usize,
    max_entries: usize,
}

impl Default for FileDialogHistory {
    fn default() -> Self {
        Self::new("/", DEFAULT_MAX_HISTORY)
    }
}

impl FileDialogHistory {
    /// Creates a history initialized at `initial_path` with maximum capacity
    /// `max_entries` (clamped to at least `1`).
    pub fn new(initial_path: &str, max_entries: usize) -> Self {
        Self {
            entries: vec![normalize_path(initial_path)],
            cursor: 0,
            max_entries: max_entries.max(1),
        }
    }

    /// Returns the current directory path at the cursor.
    #[inline]
    pub fn current(&self) -> &str {
        &self.entries[self.cursor]
    }

    /// Returns the number of entries stored in history.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the history has no entries (never true after normal
    /// construction, provided for idiomatic Rust conventions).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the current cursor index within [`entries`](Self::entries).
    #[inline]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Returns an immutable slice of all recorded paths.
    #[inline]
    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    /// Returns `true` if [`go_back`](Self::go_back) can move to an earlier path.
    #[inline]
    pub const fn can_go_back(&self) -> bool {
        self.cursor > 0
    }

    /// Returns `true` if [`go_forward`](Self::go_forward) can move to a later path.
    #[inline]
    pub fn can_go_forward(&self) -> bool {
        self.cursor + 1 < self.entries.len()
    }

    /// Pushes a new path onto the history, dropping any forward entries and
    /// skipping consecutive duplicates.
    pub fn push(&mut self, path: &str) {
        let norm = normalize_path(path);
        if self.entries.get(self.cursor).is_some_and(|p| p == &norm) {
            return;
        }
        self.entries.truncate(self.cursor + 1);
        self.entries.push(norm);
        if self.entries.len() > self.max_entries {
            let overflow = self.entries.len() - self.max_entries;
            self.entries.drain(0..overflow);
        }
        self.cursor = self.entries.len() - 1;
    }

    /// Moves one step back in history and returns the destination path, or
    /// `None` if already at the oldest entry.
    pub fn go_back(&mut self) -> Option<&str> {
        if self.cursor == 0 {
            return None;
        }
        self.cursor -= 1;
        Some(self.entries[self.cursor].as_str())
    }

    /// Moves one step forward in history and returns the destination path, or
    /// `None` if already at the newest entry.
    pub fn go_forward(&mut self) -> Option<&str> {
        if self.cursor + 1 >= self.entries.len() {
            return None;
        }
        self.cursor += 1;
        Some(self.entries[self.cursor].as_str())
    }

    /// Clears history and resets it to `path`.
    pub fn clear(&mut self, path: &str) {
        self.entries.clear();
        self.entries.push(normalize_path(path));
        self.cursor = 0;
    }
}

/// Configuration knobs controlling dialog presentation and behavior.
#[derive(Clone, Debug, PartialEq)]
pub struct FileDialogConfig {
    /// Initial window size when rendered via [`draw_file_dialog`].
    pub default_size: Vec2,
    /// Minimum window size enforced by [`draw_file_dialog`].
    pub min_size: Vec2,
    /// Width of the bookmarks sidebar in pixels.
    pub bookmarks_width: f32,
    /// Prompt overwrite confirmation when saving over an existing file.
    pub confirm_overwrite: bool,
    /// Automatically append the active filter's primary extension in Save mode
    /// when the user omits an extension.
    pub auto_append_extension: bool,
    /// Use ASCII case-sensitive comparisons when sorting names/extensions.
    pub case_sensitive_sort: bool,
    /// Maximum history stack length.
    pub max_history: usize,
    /// Optional custom label for the primary confirmation button.
    pub confirm_label_override: Option<String>,
    /// Show the new-folder creation toggle in the toolbar.
    pub allow_create_dir: bool,
}

impl Default for FileDialogConfig {
    fn default() -> Self {
        Self {
            default_size: DEFAULT_DIALOG_SIZE,
            min_size: MIN_DIALOG_SIZE,
            bookmarks_width: DEFAULT_BOOKMARKS_WIDTH,
            confirm_overwrite: true,
            auto_append_extension: false,
            case_sensitive_sort: false,
            max_history: DEFAULT_MAX_HISTORY,
            confirm_label_override: None,
            allow_create_dir: true,
        }
    }
}

// ---------------------------------------------------------------------------
// FileDialogState
// ---------------------------------------------------------------------------

/// Complete pure-core state for an interactive file dialog instance.
#[derive(Clone, Debug)]
pub struct FileDialogState {
    /// Window title displayed by [`draw_file_dialog`].
    pub title: String,
    /// Active operating mode (`Open`, `OpenMultiple`, `Save`, `SelectDir`).
    pub mode: FileDialogMode,
    /// Whether the dialog window is currently visible/open.
    pub is_open: bool,

    /// Current normalized virtual directory path.
    pub current_path: String,
    /// Editable text buffer backing the direct path input field.
    pub path_input: String,
    /// Whether the toolbar is displaying the editable path box instead of breadcrumbs.
    pub editing_path: bool,

    /// Raw directory entries supplied by the host for `current_path`.
    entries: Vec<FsEntry>,
    /// Filtered and sorted indices into [`entries`](Self::entries).
    visible_indices: Vec<usize>,
    /// Whether `visible_indices` must be recomputed before reading.
    cache_dirty: bool,

    /// Active sort column.
    pub sort_field: SortField,
    /// Active sort direction (`Ascending` or `Descending`).
    pub sort_direction: SortDirection,
    /// Group directories before files regardless of sort direction.
    pub directories_first: bool,
    /// Use natural alphanumeric ordering for names and extensions.
    pub natural_sort: bool,

    /// Available extension filters for the dropdown selector.
    pub filters: Vec<ExtensionFilter>,
    /// Index of the active filter inside [`filters`](Self::filters).
    pub active_filter_idx: usize,
    /// Live case-insensitive substring filter applied to entry names.
    pub search_query: String,
    /// Whether hidden entries (e.g. dotfiles) are included in the visible list.
    pub show_hidden: bool,

    /// Pinned directory shortcuts shown in the sidebar.
    pub bookmarks: Vec<Bookmark>,
    /// Back/forward navigation history.
    pub history: FileDialogHistory,

    /// Normalized virtual paths of currently selected entries.
    selected_paths: Vec<String>,
    /// Visible-list anchor index for Shift+click range selection.
    anchor_visible_idx: Option<usize>,
    /// Visible-list index of the keyboard-focused row.
    focused_visible_idx: Option<usize>,

    /// Editable file name text buffer (used in `Open` / `Save`).
    pub file_name_input: String,
    /// Pending overwrite confirmation state for `Save` mode.
    pub overwrite_confirm_pending: bool,

    /// Whether the inline new-folder bar is expanded.
    pub creating_folder: bool,
    /// Editable buffer for the inline new-folder name.
    pub new_folder_name: String,

    /// Active display density (`List` or `Compact`).
    pub view_mode: FileDialogViewMode,
    /// Whether the left bookmarks pane is visible.
    pub show_bookmarks_pane: bool,

    /// Optional error message displayed in the footer.
    pub error_message: Option<String>,
    /// Optional informational status text override; if empty, auto-generated.
    pub status_override: String,
    /// Queued action emitted by state-mutation helpers.
    pending_action: FileDialogAction,
    /// Behavior and layout configuration.
    pub config: FileDialogConfig,
}

impl Default for FileDialogState {
    fn default() -> Self {
        Self::new("File Dialog", FileDialogMode::Open, "/")
    }
}

impl FileDialogState {
    /// Creates a new closed file dialog positioned at `initial_path`.
    pub fn new(title: impl Into<String>, mode: FileDialogMode, initial_path: &str) -> Self {
        let config = FileDialogConfig::default();
        let norm_path = normalize_path(initial_path);
        let history = FileDialogHistory::new(&norm_path, config.max_history);
        Self {
            title: title.into(),
            mode,
            is_open: false,
            path_input: norm_path.clone(),
            current_path: norm_path,
            editing_path: false,
            entries: Vec::new(),
            visible_indices: Vec::new(),
            cache_dirty: true,
            sort_field: SortField::Name,
            sort_direction: SortDirection::Ascending,
            directories_first: true,
            natural_sort: true,
            filters: vec![ExtensionFilter::all_files()],
            active_filter_idx: 0,
            search_query: String::new(),
            show_hidden: false,
            bookmarks: vec![Bookmark::new("Root", "/")],
            history,
            selected_paths: Vec::new(),
            anchor_visible_idx: None,
            focused_visible_idx: None,
            file_name_input: String::new(),
            overwrite_confirm_pending: false,
            creating_folder: false,
            new_folder_name: String::new(),
            view_mode: FileDialogViewMode::List,
            show_bookmarks_pane: true,
            error_message: None,
            status_override: String::new(),
            pending_action: FileDialogAction::None,
            config,
        }
    }

    /// Opens the dialog with an optional default filename (useful in `Save` mode).
    pub fn open(&mut self, default_filename: impl Into<String>) {
        self.is_open = true;
        self.overwrite_confirm_pending = false;
        self.creating_folder = false;
        self.new_folder_name.clear();
        self.error_message = None;
        self.pending_action = FileDialogAction::None;
        let name = default_filename.into();
        if !name.is_empty() {
            self.file_name_input = name;
        }
    }

    /// Opens the dialog at a specific directory and queues a
    /// [`FileDialogAction::Navigate`] for the host.
    pub fn open_at(&mut self, path: &str, default_filename: impl Into<String>) {
        self.open(default_filename);
        self.navigate_to(path);
    }

    /// Closes the dialog and clears transient prompts.
    pub fn close(&mut self) {
        self.is_open = false;
        self.editing_path = false;
        self.creating_folder = false;
        self.overwrite_confirm_pending = false;
    }

    /// Returns the confirm button label taking [`FileDialogConfig::confirm_label_override`]
    /// into account.
    #[inline]
    pub fn confirm_label(&self) -> &str {
        self.config
            .confirm_label_override
            .as_deref()
            .unwrap_or_else(|| self.mode.default_confirm_label())
    }

    /// Replaces the directory entries for the current folder and marks the
    /// visible index cache dirty.
    pub fn set_entries(&mut self, entries: Vec<FsEntry>) {
        self.entries = entries;
        self.cache_dirty = true;
        self.overwrite_confirm_pending = false;
        // Prune selected paths that no longer exist in the new listing.
        self.selected_paths
            .retain(|p| self.entries.iter().any(|e| &e.path == p));
        self.rebuild_visible();
        if let Some(focused) = self.focused_visible_idx {
            if self.visible_indices.is_empty() {
                self.focused_visible_idx = None;
            } else if focused >= self.visible_indices.len() {
                self.focused_visible_idx = Some(self.visible_indices.len() - 1);
            }
        }
        if let Some(anchor) = self.anchor_visible_idx {
            if anchor >= self.visible_indices.len() {
                self.anchor_visible_idx = None;
            }
        }
    }

    /// Returns the raw directory entries last provided by the host.
    #[inline]
    pub fn entries(&self) -> &[FsEntry] {
        &self.entries
    }

    /// Sets the current path without pushing a history entry or emitting an action.
    pub fn set_path(&mut self, path: &str) {
        let norm = normalize_path(path);
        self.current_path = norm.clone();
        self.path_input = norm;
        self.editing_path = false;
        self.overwrite_confirm_pending = false;
        self.error_message = None;
        self.selected_paths.clear();
        self.anchor_visible_idx = None;
        self.focused_visible_idx = None;
    }

    /// Navigates to `path`, records it in history, clears per-directory
    /// selection, and queues [`FileDialogAction::Navigate`].
    pub fn navigate_to(&mut self, path: &str) {
        let norm = normalize_path(path);
        if norm == self.current_path && !self.pending_action.is_none() {
            return;
        }
        self.set_path(&norm);
        self.history.push(&norm);
        self.creating_folder = false;
        self.new_folder_name.clear();
        self.pending_action = FileDialogAction::Navigate(norm);
    }

    /// Navigates to the parent directory if not already at root. Returns `true`
    /// if navigation occurred.
    pub fn navigate_up(&mut self) -> bool {
        if let Some(parent) = parent_path(&self.current_path) {
            self.navigate_to(&parent);
            true
        } else {
            false
        }
    }

    /// Steps back in navigation history and queues [`FileDialogAction::Navigate`].
    pub fn go_back(&mut self) -> bool {
        if let Some(dest) = self.history.go_back().map(str::to_owned) {
            self.set_path(&dest);
            self.pending_action = FileDialogAction::Navigate(dest);
            true
        } else {
            false
        }
    }

    /// Steps forward in navigation history and queues [`FileDialogAction::Navigate`].
    pub fn go_forward(&mut self) -> bool {
        if let Some(dest) = self.history.go_forward().map(str::to_owned) {
            self.set_path(&dest);
            self.pending_action = FileDialogAction::Navigate(dest);
            true
        } else {
            false
        }
    }

    /// Queues a [`FileDialogAction::Refresh`] for the current directory.
    #[inline]
    pub fn refresh(&mut self) {
        self.error_message = None;
        self.overwrite_confirm_pending = false;
        self.pending_action = FileDialogAction::Refresh;
    }

    /// Commits [`path_input`](Self::path_input) as the new target directory.
    pub fn commit_path_input(&mut self) {
        let target = if is_absolute_virtual_path(&self.path_input) {
            normalize_path(&self.path_input)
        } else {
            join_path(&self.current_path, &self.path_input)
        };
        self.editing_path = false;
        self.navigate_to(&target);
    }

    /// Returns clickable `(label, full_path)` breadcrumb pairs for the current path.
    #[inline]
    pub fn breadcrumbs(&self) -> Vec<(String, String)> {
        split_breadcrumbs(&self.current_path)
    }

    /// Drains and returns the pending [`FileDialogAction`], resetting it to
    /// [`FileDialogAction::None`].
    #[inline]
    pub fn take_action(&mut self) -> FileDialogAction {
        core::mem::take(&mut self.pending_action)
    }

    /// Peeks at the pending action without draining it.
    #[inline]
    pub fn pending_action(&self) -> &FileDialogAction {
        &self.pending_action
    }

    // -- Sorting ------------------------------------------------------------

    /// Sets the active sort field and direction and rebuilds the visible list.
    pub fn set_sort(&mut self, field: SortField, direction: SortDirection) {
        let dir = if direction == SortDirection::None {
            SortDirection::Ascending
        } else {
            direction
        };
        if self.sort_field != field || self.sort_direction != dir {
            self.sort_field = field;
            self.sort_direction = dir;
            self.cache_dirty = true;
            self.rebuild_visible();
        }
    }

    /// Clicking a column header: toggles direction if already sorted by `field`,
    /// otherwise switches to `field` ascending.
    pub fn toggle_sort(&mut self, field: SortField) {
        if self.sort_field == field {
            let next = if self.sort_direction == SortDirection::Ascending {
                SortDirection::Descending
            } else {
                SortDirection::Ascending
            };
            self.set_sort(field, next);
        } else {
            self.set_sort(field, SortDirection::Ascending);
        }
    }

    /// Enables or disables grouping directories before files.
    pub fn set_directories_first(&mut self, enabled: bool) {
        if self.directories_first != enabled {
            self.directories_first = enabled;
            self.cache_dirty = true;
            self.rebuild_visible();
        }
    }

    /// Enables or disables natural alphanumeric sorting.
    pub fn set_natural_sort(&mut self, enabled: bool) {
        if self.natural_sort != enabled {
            self.natural_sort = enabled;
            self.cache_dirty = true;
            self.rebuild_visible();
        }
    }

    // -- Filtering & Search -------------------------------------------------

    /// Sets the live search query and rebuilds the visible list.
    pub fn set_search_query(&mut self, query: impl Into<String>) {
        let q = query.into();
        if self.search_query != q {
            self.search_query = q;
            self.cache_dirty = true;
            self.rebuild_visible();
        }
    }

    /// Shows or hides dotfiles / hidden entries and rebuilds the visible list.
    pub fn set_show_hidden(&mut self, show: bool) {
        if self.show_hidden != show {
            self.show_hidden = show;
            self.cache_dirty = true;
            self.rebuild_visible();
        }
    }

    /// Appends an extension filter.
    pub fn add_filter(&mut self, filter: ExtensionFilter) {
        self.filters.push(filter);
    }

    /// Replaces the filter list by parsing an `ImGuiFileDialog` filter string.
    /// Falls back to [`ExtensionFilter::all_files`] if the parsed list is empty.
    pub fn set_filters_from_spec(&mut self, spec: &str) {
        let parsed = ExtensionFilter::parse_filter_list(spec);
        self.filters = if parsed.is_empty() {
            vec![ExtensionFilter::all_files()]
        } else {
            parsed
        };
        self.active_filter_idx = 0;
        self.cache_dirty = true;
        self.rebuild_visible();
    }

    /// Clears all custom filters and restores only the wildcard filter.
    pub fn clear_filters(&mut self) {
        self.filters.clear();
        self.filters.push(ExtensionFilter::all_files());
        self.active_filter_idx = 0;
        self.cache_dirty = true;
        self.rebuild_visible();
    }

    /// Selects the active filter by index (clamped safely if out of bounds).
    pub fn set_active_filter(&mut self, index: usize) {
        if self.filters.is_empty() {
            return;
        }
        let clamped = index.min(self.filters.len() - 1);
        if self.active_filter_idx != clamped {
            self.active_filter_idx = clamped;
            self.cache_dirty = true;
            self.rebuild_visible();
        }
    }

    /// Returns the active [`ExtensionFilter`], if any.
    #[inline]
    pub fn active_filter(&self) -> Option<&ExtensionFilter> {
        self.filters.get(self.active_filter_idx)
    }

    /// Forces recomputation of `visible_indices` if the cache is dirty.
    pub fn ensure_visible(&mut self) {
        if self.cache_dirty {
            self.rebuild_visible();
        }
    }

    /// Filters and sorts [`entries`](Self::entries) into `visible_indices`.
    pub fn rebuild_visible(&mut self) {
        self.visible_indices.clear();
        let query_lower = self.search_query.trim().to_ascii_lowercase();
        let active_filter = self.filters.get(self.active_filter_idx);

        for (idx, entry) in self.entries.iter().enumerate() {
            if !self.show_hidden && entry.hidden {
                continue;
            }
            if self.mode.selects_directories() && !entry.is_dir_like() {
                continue;
            }
            if !entry.is_dir_like() {
                if let Some(filter) = active_filter {
                    if !filter.matches_name(&entry.name) {
                        continue;
                    }
                }
            }
            if !query_lower.is_empty() && !entry.name.to_ascii_lowercase().contains(&query_lower) {
                continue;
            }
            self.visible_indices.push(idx);
        }

        let entries = &self.entries;
        let sort_field = self.sort_field;
        let sort_dir = self.sort_direction;
        let dirs_first = self.directories_first;
        let natural = self.natural_sort;
        let case_sensitive = self.config.case_sensitive_sort;

        self.visible_indices.sort_by(|&ia, &ib| {
            let a = &entries[ia];
            let b = &entries[ib];

            if dirs_first {
                match (a.is_dir_like(), b.is_dir_like()) {
                    (true, false) => return Ordering::Less,
                    (false, true) => return Ordering::Greater,
                    _ => {}
                }
            }

            let primary = match sort_field {
                SortField::Name => cmp_str_with_mode(&a.name, &b.name, natural, case_sensitive),
                SortField::Size => a.size.cmp(&b.size),
                SortField::Modified => {
                    let ta = a.modified_unix_secs.unwrap_or(i64::MIN);
                    let tb = b.modified_unix_secs.unwrap_or(i64::MIN);
                    ta.cmp(&tb)
                }
                SortField::Extension => {
                    cmp_str_with_mode(a.extension(), b.extension(), natural, case_sensitive)
                }
            };

            let directed = if sort_dir == SortDirection::Descending {
                primary.reverse()
            } else {
                primary
            };

            if directed == Ordering::Equal {
                cmp_str_with_mode(&a.name, &b.name, natural, case_sensitive)
            } else {
                directed
            }
        });

        self.cache_dirty = false;
    }

    /// Returns the number of currently visible entries (after filtering).
    #[inline]
    pub fn visible_count(&self) -> usize {
        self.visible_indices.len()
    }

    /// Returns the raw entry index corresponding to `visible_idx`.
    #[inline]
    pub fn visible_entry(&self, visible_idx: usize) -> Option<&FsEntry> {
        let &raw = self.visible_indices.get(visible_idx)?;
        self.entries.get(raw)
    }

    /// Returns an iterator over all visible [`FsEntry`] items in sorted order.
    pub fn visible_entries(&self) -> impl Iterator<Item = &FsEntry> {
        self.visible_indices.iter().filter_map(|&i| self.entries.get(i))
    }

    /// Returns the visible index of an entry matching `path`, if visible.
    pub fn find_visible_index_by_path(&self, path: &str) -> Option<usize> {
        let norm = normalize_path(path);
        self.visible_indices
            .iter()
            .position(|&raw| self.entries.get(raw).is_some_and(|e| e.path == norm))
    }

    /// Returns the keyboard-focused visible index, if any.
    #[inline]
    pub const fn focused_visible_index(&self) -> Option<usize> {
        self.focused_visible_idx
    }

    // -- Bookmarks ----------------------------------------------------------

    /// Adds a bookmark if no bookmark already points to the normalized `path`.
    /// Returns `true` if inserted.
    pub fn add_bookmark(&mut self, name: impl Into<String>, path: &str) -> bool {
        let norm = normalize_path(path);
        if self.bookmarks.iter().any(|b| b.path == norm) {
            return false;
        }
        let label = name.into();
        let display = if label.trim().is_empty() {
            let base = file_name(&norm);
            if base.is_empty() {
                norm.clone()
            } else {
                base.to_owned()
            }
        } else {
            label
        };
        self.bookmarks.push(Bookmark::new(display, &norm));
        true
    }

    /// Removes the bookmark matching normalized `path`. Returns `true` if removed.
    pub fn remove_bookmark(&mut self, path: &str) -> bool {
        let norm = normalize_path(path);
        if let Some(pos) = self.bookmarks.iter().position(|b| b.path == norm) {
            self.bookmarks.remove(pos);
            true
        } else {
            false
        }
    }

    /// Returns `true` if `path` is currently bookmarked.
    #[inline]
    pub fn is_bookmarked(&self, path: &str) -> bool {
        let norm = normalize_path(path);
        self.bookmarks.iter().any(|b| b.path == norm)
    }

    /// Toggles the current directory in the bookmarks list. Returns `true` if
    /// it was added, `false` if it was removed.
    pub fn toggle_current_bookmark(&mut self) -> bool {
        let current = self.current_path.clone();
        if self.is_bookmarked(&current) {
            self.remove_bookmark(&current);
            false
        } else {
            let name = file_name(&current).to_owned();
            self.add_bookmark(name, &current)
        }
    }

    /// Moves a bookmark from index `from` to index `to` (both clamped in bounds).
    pub fn move_bookmark(&mut self, from: usize, to: usize) {
        if from >= self.bookmarks.len() || to >= self.bookmarks.len() || from == to {
            return;
        }
        let item = self.bookmarks.remove(from);
        self.bookmarks.insert(to, item);
    }

    // -- Selection & Focus --------------------------------------------------

    /// Returns `true` if `path` is currently selected.
    #[inline]
    pub fn is_path_selected(&self, path: &str) -> bool {
        self.selected_paths.iter().any(|p| p == path)
    }

    /// Returns all currently selected normalized virtual paths.
    #[inline]
    pub fn selected_paths(&self) -> &[String] {
        &self.selected_paths
    }

    /// Returns the number of selected items.
    #[inline]
    pub fn selection_count(&self) -> usize {
        self.selected_paths.len()
    }

    /// Returns matching [`FsEntry`] references for currently selected paths.
    pub fn selected_entries(&self) -> Vec<&FsEntry> {
        self.selected_paths
            .iter()
            .filter_map(|p| self.entries.iter().find(|e| &e.path == p))
            .collect()
    }

    /// Clears the selection and overwrite prompt.
    pub fn clear_selection(&mut self) {
        self.selected_paths.clear();
        self.anchor_visible_idx = None;
        self.overwrite_confirm_pending = false;
    }

    /// Selects a single visible entry, replacing any prior selection.
    pub fn select_visible_index(&mut self, visible_idx: usize) {
        let Some(entry) = self.visible_entry(visible_idx).cloned() else {
            return;
        };
        let is_dir_like = entry.is_dir_like();
        self.selected_paths.clear();
        self.selected_paths.push(entry.path);
        self.anchor_visible_idx = Some(visible_idx);
        self.focused_visible_idx = Some(visible_idx);
        self.overwrite_confirm_pending = false;
        self.error_message = None;
        if self.mode.allows_filename_edit() && !is_dir_like {
            self.file_name_input = entry.name;
        }
    }

    /// Toggles selection of `visible_idx` (used for Ctrl+click in
    /// [`FileDialogMode::OpenMultiple`]; degrades to single-select otherwise).
    pub fn toggle_visible_index(&mut self, visible_idx: usize) {
        if !self.mode.allows_multi_select() {
            self.select_visible_index(visible_idx);
            return;
        }
        let Some(entry) = self.visible_entry(visible_idx).cloned() else {
            return;
        };
        if let Some(pos) = self.selected_paths.iter().position(|p| p == &entry.path) {
            self.selected_paths.remove(pos);
        } else {
            self.selected_paths.push(entry.path);
        }
        self.anchor_visible_idx = Some(visible_idx);
        self.focused_visible_idx = Some(visible_idx);
        self.error_message = None;
    }

    /// Selects the inclusive visible range from `anchor_visible_idx` to
    /// `target_visible_idx` (used for Shift+click in multi-select mode).
    pub fn select_range_visible(&mut self, target_visible_idx: usize) {
        if !self.mode.allows_multi_select() {
            self.select_visible_index(target_visible_idx);
            return;
        }
        if target_visible_idx >= self.visible_indices.len() {
            return;
        }
        let anchor = self.anchor_visible_idx.unwrap_or(target_visible_idx);
        let lo = anchor.min(target_visible_idx);
        let hi = anchor.max(target_visible_idx).min(self.visible_indices.len() - 1);
        self.selected_paths.clear();
        for vi in lo..=hi {
            if let Some(entry) = self.visible_entry(vi) {
                self.selected_paths.push(entry.path.clone());
            }
        }
        self.focused_visible_idx = Some(target_visible_idx);
        self.error_message = None;
    }

    /// Selects all currently visible selectable entries (files in
    /// `OpenMultiple`, directories in `SelectDir`).
    pub fn select_all_visible(&mut self) {
        if !self.mode.allows_multi_select() {
            return;
        }
        self.selected_paths.clear();
        for &raw in &self.visible_indices {
            if let Some(entry) = self.entries.get(raw) {
                if !entry.is_dir_like() {
                    self.selected_paths.push(entry.path.clone());
                }
            }
        }
        self.error_message = None;
    }

    /// Moves the keyboard focus row by `delta` and selects it.
    pub fn move_focus(&mut self, delta: isize) {
        let len = self.visible_indices.len();
        if len == 0 {
            self.focused_visible_idx = None;
            return;
        }
        let cur = match self.focused_visible_idx {
            Some(i) => i as isize,
            None if delta >= 0 => -1,
            None => len as isize,
        };
        let next = (cur + delta).clamp(0, (len - 1) as isize) as usize;
        self.select_visible_index(next);
    }

    /// Activates (double-click / Enter) the visible entry at `visible_idx`.
    ///
    /// Directories are entered; files are selected and confirmed (triggering
    /// overwrite confirmation in `Save` mode when enabled).
    pub fn activate_visible_index(&mut self, visible_idx: usize) -> FileDialogAction {
        let Some(entry) = self.visible_entry(visible_idx).cloned() else {
            return FileDialogAction::None;
        };
        if entry.is_dir_like() {
            self.navigate_to(&entry.path);
            return self.take_action();
        }
        self.select_visible_index(visible_idx);
        self.confirm()
    }

    // -- New folder workflow ------------------------------------------------

    /// Opens the inline new-folder bar.
    pub fn request_new_folder(&mut self) {
        if !self.config.allow_create_dir {
            return;
        }
        self.creating_folder = true;
        self.new_folder_name.clear();
        self.error_message = None;
    }

    /// Cancels and hides the inline new-folder bar.
    pub fn cancel_new_folder(&mut self) {
        self.creating_folder = false;
        self.new_folder_name.clear();
    }

    /// Validates [`new_folder_name`](Self::new_folder_name) and emits
    /// [`FileDialogAction::CreateDir`] if valid.
    pub fn submit_new_folder(&mut self) -> FileDialogAction {
        let name = self.new_folder_name.trim().to_owned();
        if let Err(msg) = validate_entry_name(&name) {
            self.error_message = Some(msg.to_owned());
            return FileDialogAction::None;
        }
        if self.entries.iter().any(|e| e.name == name) {
            self.error_message = Some(format!("'{name}' already exists"));
            return FileDialogAction::None;
        }
        let target = join_path(&self.current_path, &name);
        self.creating_folder = false;
        self.new_folder_name.clear();
        self.error_message = None;
        self.pending_action = FileDialogAction::CreateDir(target.clone());
        FileDialogAction::CreateDir(target)
    }

    // -- Confirm / Overwrite / Cancel ---------------------------------------

    /// Resolves the output path(s) that would be emitted by confirming the
    /// dialog in its current state, without mutating `is_open` or prompts.
    pub fn resolve_output_paths(&self) -> Result<Vec<String>, String> {
        match self.mode {
            FileDialogMode::SelectDir => {
                if let Some(sel) = self
                    .selected_paths
                    .iter()
                    .find(|p| self.entries.iter().any(|e| &e.path == *p && e.is_dir_like()))
                {
                    return Ok(vec![sel.clone()]);
                }
                Ok(vec![self.current_path.clone()])
            }
            FileDialogMode::OpenMultiple => {
                let mut files: Vec<String> = self
                    .selected_paths
                    .iter()
                    .filter(|p| self.entries.iter().any(|e| &e.path == *p && e.is_file_like()))
                    .cloned()
                    .collect();
                if files.is_empty() {
                    let typed = self.file_name_input.trim();
                    if !typed.is_empty() {
                        let candidate = if is_absolute_virtual_path(typed) {
                            normalize_path(typed)
                        } else {
                            join_path(&self.current_path, typed)
                        };
                        if self.entries.iter().any(|e| e.path == candidate && e.is_file_like()) {
                            files.push(candidate);
                        } else {
                            return Err(format!("File not found: '{typed}'"));
                        }
                    } else {
                        return Err("Select at least one file".to_owned());
                    }
                }
                Ok(files)
            }
            FileDialogMode::Open => {
                let typed = self.file_name_input.trim();
                let candidate = if !typed.is_empty() {
                    if is_absolute_virtual_path(typed) {
                        normalize_path(typed)
                    } else {
                        join_path(&self.current_path, typed)
                    }
                } else if let Some(sel) = self
                    .selected_paths
                    .iter()
                    .find(|p| self.entries.iter().any(|e| &e.path == *p && e.is_file_like()))
                {
                    sel.clone()
                } else {
                    return Err("Select a file to open".to_owned());
                };
                if let Some(entry) = self.entries.iter().find(|e| e.path == candidate) {
                    if entry.is_dir_like() {
                        return Err("Selected path is a folder".to_owned());
                    }
                    Ok(vec![candidate])
                } else {
                    Err(format!("File not found: '{}'", file_name(&candidate)))
                }
            }
            FileDialogMode::Save => {
                let typed = self.file_name_input.trim();
                if typed.is_empty() {
                    return Err("Enter a file name to save".to_owned());
                }
                let mut target_name = typed.to_owned();
                if !is_absolute_virtual_path(&target_name) {
                    if let Err(msg) = validate_entry_name(&target_name) {
                        return Err(msg.to_owned());
                    }
                    let raw_full = join_path(&self.current_path, &target_name);
                    if self.entries.iter().any(|e| e.path == raw_full && e.is_dir_like()) {
                        return Err("Cannot overwrite a folder".to_owned());
                    }
                    if self.config.auto_append_extension && file_extension(&target_name).is_empty() {
                        if let Some(ext) = self
                            .active_filter()
                            .and_then(ExtensionFilter::primary_extension)
                        {
                            target_name.push('.');
                            target_name.push_str(ext);
                        }
                    }
                }
                let full = if is_absolute_virtual_path(&target_name) {
                    normalize_path(&target_name)
                } else {
                    join_path(&self.current_path, &target_name)
                };
                if self.entries.iter().any(|e| e.path == full && e.is_dir_like()) {
                    return Err("Cannot overwrite a folder".to_owned());
                }
                Ok(vec![full])
            }
        }
    }

    /// Returns `true` if `path` matches an existing file entry in the current
    /// directory listing.
    #[inline]
    pub fn file_exists_in_current_dir(&self, path: &str) -> bool {
        let norm = normalize_path(path);
        self.entries.iter().any(|e| e.path == norm && e.is_file_like())
    }

    /// Attempts to confirm the dialog.
    ///
    /// In [`FileDialogMode::Save`] mode, if `confirm_overwrite` is enabled and
    /// the resolved file already exists in [`entries`](Self::entries), sets
    /// [`overwrite_confirm_pending`](Self::overwrite_confirm_pending) to `true`
    /// and returns [`FileDialogAction::None`].
    pub fn confirm(&mut self) -> FileDialogAction {
        match self.resolve_output_paths() {
            Ok(paths) => {
                if self.mode == FileDialogMode::Save
                    && self.config.confirm_overwrite
                    && !self.overwrite_confirm_pending
                    && paths.len() == 1
                    && self.file_exists_in_current_dir(&paths[0])
                {
                    self.overwrite_confirm_pending = true;
                    self.error_message = None;
                    return FileDialogAction::None;
                }
                self.error_message = None;
                self.overwrite_confirm_pending = false;
                self.close();
                let action = FileDialogAction::Confirmed(paths);
                self.pending_action = action.clone();
                action
            }
            Err(msg) => {
                self.error_message = Some(msg);
                FileDialogAction::None
            }
        }
    }

    /// Confirms a pending overwrite prompt and emits
    /// [`FileDialogAction::Confirmed`].
    pub fn confirm_overwrite(&mut self) -> FileDialogAction {
        if !self.overwrite_confirm_pending {
            return FileDialogAction::None;
        }
        self.confirm()
    }

    /// Dismisses the pending overwrite confirmation without closing the dialog.
    #[inline]
    pub fn dismiss_overwrite(&mut self) {
        self.overwrite_confirm_pending = false;
    }

    /// Cancels and closes the dialog, emitting [`FileDialogAction::Cancelled`].
    pub fn cancel(&mut self) -> FileDialogAction {
        self.close();
        self.error_message = None;
        let action = FileDialogAction::Cancelled;
        self.pending_action = action.clone();
        action
    }

    /// Builds a concise footer status string summarizing item and selection counts.
    pub fn format_status(&self) -> String {
        if !self.status_override.is_empty() {
            return self.status_override.clone();
        }
        let total = self.visible_indices.len();
        let selected = self.selected_paths.len();
        if selected == 0 {
            if total == 1 {
                "1 item".to_owned()
            } else {
                format!("{total} items")
            }
        } else {
            format!("{selected} selected / {total} items")
        }
    }
}

// ---------------------------------------------------------------------------
// rimgui widget rendering
// ---------------------------------------------------------------------------

/// Checks whether `key` was newly pressed on the current frame.
#[inline]
fn key_pressed(ctx: &Context, key: Key) -> bool {
    let idx = key.index();
    ctx.io.keys_down[idx] && !ctx.io.keys_down_prev[idx]
}

/// Draws the file dialog as a standalone resizable `rimgui` window when
/// [`FileDialogState::is_open`] is `true`.
///
/// Returns the [`FileDialogAction`] produced this frame (also drained from any
/// queued programmatic action on `state`).
pub fn draw_file_dialog(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    if !state.is_open {
        return state.take_action();
    }

    ctx.set_next_window_size(state.config.default_size, Cond::FIRST_USE_EVER);
    ctx.set_next_window_size_constraints(state.config.min_size, Vec2::new(f32::MAX, f32::MAX));

    let mut open_flag = state.is_open;
    let title = state.title.clone();
    let visible = ctx.begin_ex(&title, Some(&mut open_flag), WindowFlags::NO_COLLAPSE);
    let mut action = FileDialogAction::None;

    if visible {
        action = draw_file_dialog_contents(ctx, state);
    }

    ctx.end();

    if !open_flag && state.is_open {
        action = state.cancel();
    }

    if action.is_none() {
        state.take_action()
    } else {
        // Consume any duplicate queued action emitted during this frame.
        let _ = state.take_action();
        action
    }
}

/// Draws the full file dialog UI inside the currently open `rimgui` window or
/// child region. Useful when embedding the browser inside a custom modal or
/// docked panel.
pub fn draw_file_dialog_contents(
    ctx: &mut Context,
    state: &mut FileDialogState,
) -> FileDialogAction {
    state.ensure_visible();
    let mut action = FileDialogAction::None;

    let merge = |dst: &mut FileDialogAction, next: FileDialogAction| {
        if dst.is_none() && !next.is_none() {
            *dst = next;
        }
    };

    merge(&mut action, draw_toolbar(ctx, state));
    separator(ctx);
    merge(&mut action, draw_search_bar(ctx, state));

    if state.creating_folder {
        merge(&mut action, draw_new_folder_bar(ctx, state));
    }

    if state.overwrite_confirm_pending {
        merge(&mut action, draw_overwrite_banner(ctx, state));
    }

    let frame_h = ctx.get_frame_height_with_spacing();
    let footer_rows = if state.error_message.is_some() { 3.6 } else { 2.6 };
    let footer_reserve = frame_h * footer_rows + 8.0;
    let avail = ctx.get_content_region_avail();
    let pane_h = (avail.y - footer_reserve).max(80.0);

    if state.show_bookmarks_pane {
        let bm_w = state.config.bookmarks_width.min((avail.x * 0.4).max(96.0));
        merge(&mut action, draw_bookmarks_pane(ctx, state, Vec2::new(bm_w, pane_h)));
        ctx.same_line();
    }

    let table_avail_w = ctx.get_content_region_avail().x.max(120.0);
    merge(
        &mut action,
        draw_entry_table(ctx, state, Vec2::new(table_avail_w, pane_h)),
    );

    separator(ctx);
    merge(&mut action, draw_bottom_bar(ctx, state));

    if action.is_none() {
        merge(&mut action, handle_keyboard_shortcuts(ctx, state));
    }

    if action.is_none() {
        state.take_action()
    } else {
        let _ = state.take_action();
        action
    }
}

/// Toolbar: Back, Forward, Up, Refresh, Bookmark star, Path toggle, Breadcrumbs / Path input.
fn draw_toolbar(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    let mut action = FileDialogAction::None;

    ctx.begin_disabled(!state.history.can_go_back());
    if arrow_button(ctx, "##fd_back", Direction::Left) && state.go_back() {
        action = state.take_action();
    }
    ctx.end_disabled();

    ctx.same_line();
    ctx.begin_disabled(!state.history.can_go_forward());
    if arrow_button(ctx, "##fd_fwd", Direction::Right) && state.go_forward() {
        action = state.take_action();
    }
    ctx.end_disabled();

    ctx.same_line();
    let can_up = parent_path(&state.current_path).is_some();
    ctx.begin_disabled(!can_up);
    if arrow_button(ctx, "##fd_up", Direction::Up) && state.navigate_up() {
        action = state.take_action();
    }
    ctx.end_disabled();

    ctx.same_line();
    if small_button(ctx, "Refresh##fd_refresh") {
        state.refresh();
        action = state.take_action();
    }

    ctx.same_line();
    let bm_label = if state.is_bookmarked(&state.current_path) {
        "*##fd_bm"
    } else {
        "+##fd_bm"
    };
    if small_button(ctx, bm_label) {
        state.toggle_current_bookmark();
    }

    ctx.same_line();
    let edit_label = if state.editing_path {
        "Crumbs##fd_path_mode"
    } else {
        "Path##fd_path_mode"
    };
    if small_button(ctx, edit_label) {
        state.editing_path = !state.editing_path;
        if state.editing_path {
            state.path_input = state.current_path.clone();
        }
    }

    ctx.same_line();
    if state.editing_path {
        let avail_w = (ctx.get_content_region_avail().x - 52.0).max(80.0);
        ctx.set_next_item_width(avail_w);
        let submitted = input_text_hint_ex(
            ctx,
            "##fd_path_input",
            "/path/to/folder",
            &mut state.path_input,
            MAX_PATH_INPUT_LEN,
            InputTextFlags::ENTER_RETURNS_TRUE,
        );
        ctx.same_line();
        if submitted || small_button(ctx, "Go##fd_path_go") {
            state.commit_path_input();
            action = state.take_action();
        }
    } else {
        let crumb_action = draw_breadcrumbs(ctx, state);
        if action.is_none() {
            action = crumb_action;
        }
    }

    action
}

/// Renders clickable breadcrumb buttons for [`FileDialogState::current_path`].
fn draw_breadcrumbs(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    let mut action = FileDialogAction::None;
    let crumbs = state.breadcrumbs();
    let count = crumbs.len();
    let current = state.current_path.clone();

    ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(2.0, ctx.style.item_spacing.y));
    for (i, (label, full_path)) in crumbs.into_iter().enumerate() {
        ctx.push_id_int(i as i32);
        let is_last = i + 1 == count;
        if is_last {
            ctx.push_style_color(Col::Button, ctx.style.colors[Col::ButtonActive.index()]);
        }
        if small_button(ctx, &label) && full_path != current {
            state.navigate_to(&full_path);
            action = state.take_action();
        }
        if is_last {
            ctx.pop_style_color(1);
        }
        ctx.pop_id();
        if i + 1 < count {
            ctx.same_line();
            text_disabled(ctx, "/");
            ctx.same_line();
        }
    }
    ctx.pop_style_var(1);

    action
}

/// Search box + toggles for bookmarks sidebar, hidden files, new folder, and view mode.
fn draw_search_bar(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    let action = FileDialogAction::None;
    let search_w = (ctx.get_content_region_avail().x - 270.0).max(90.0);
    ctx.set_next_item_width(search_w);
    let mut query = state.search_query.clone();
    if input_text_hint_ex(
        ctx,
        "##fd_search",
        "Search...",
        &mut query,
        MAX_SEARCH_LEN,
        InputTextFlags::NONE,
    ) {
        state.set_search_query(query);
    }

    ctx.same_line();
    let hidden_label = if state.show_hidden {
        "Hidden: On##fd_hid"
    } else {
        "Hidden: Off##fd_hid"
    };
    if small_button(ctx, hidden_label) {
        state.set_show_hidden(!state.show_hidden);
    }

    ctx.same_line();
    if small_button(ctx, state.view_mode.label()) {
        state.view_mode = state.view_mode.toggled();
    }

    ctx.same_line();
    let bm_vis_label = if state.show_bookmarks_pane {
        "Places##fd_places"
    } else {
        "+Places##fd_places"
    };
    if small_button(ctx, bm_vis_label) {
        state.show_bookmarks_pane = !state.show_bookmarks_pane;
    }

    if state.config.allow_create_dir {
        ctx.same_line();
        if small_button(ctx, "New Dir##fd_mkdir") {
            if state.creating_folder {
                state.cancel_new_folder();
            } else {
                state.request_new_folder();
            }
        }
    }

    action
}

/// Inline new-folder creation prompt.
fn draw_new_folder_bar(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    let mut action = FileDialogAction::None;
    text_unformatted(ctx, "New folder:");
    ctx.same_line();
    let w = (ctx.get_content_region_avail().x - 130.0).max(100.0);
    ctx.set_next_item_width(w);
    let enter = input_text_hint_ex(
        ctx,
        "##fd_new_folder_name",
        "folder_name",
        &mut state.new_folder_name,
        MAX_FOLDER_NAME_LEN,
        InputTextFlags::ENTER_RETURNS_TRUE,
    );
    ctx.same_line();
    if enter || small_button(ctx, "Create##fd_mkdir_ok") {
        action = state.submit_new_folder();
    }
    ctx.same_line();
    if small_button(ctx, "Cancel##fd_mkdir_cancel") {
        state.cancel_new_folder();
    }
    action
}

/// Inline overwrite confirmation banner for `Save` mode.
fn draw_overwrite_banner(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    let mut action = FileDialogAction::None;
    let start = ctx.get_cursor_screen_pos();
    let avail_w = ctx.get_content_region_avail().x.max(120.0);
    let banner_h = ctx.get_frame_height_with_spacing() + 6.0;
    let dl = ctx.current_draw_list_mut();
    dl.add_rect_filled(start, Vec2::new(start.x + avail_w, start.y + banner_h), COL_WARN_BG);
    dl.add_rect(start, Vec2::new(start.x + avail_w, start.y + banner_h), COL_WARN_TEXT);

    ctx.set_cursor_screen_pos(Vec2::new(start.x + 6.0, start.y + 3.0));
    text_colored(ctx, COL_WARN_TEXT, "File already exists. Overwrite?");
    ctx.same_line();
    if small_button(ctx, "Overwrite##fd_overwrite_yes") {
        action = state.confirm_overwrite();
    }
    ctx.same_line();
    if small_button(ctx, "Keep##fd_overwrite_no") {
        state.dismiss_overwrite();
    }
    ctx.set_cursor_screen_pos(Vec2::new(start.x, start.y + banner_h + 2.0));
    action
}

/// Left sidebar listing pinned bookmarks.
fn draw_bookmarks_pane(
    ctx: &mut Context,
    state: &mut FileDialogState,
    size: Vec2,
) -> FileDialogAction {
    let mut action = FileDialogAction::None;
    if ctx.begin_child_ex("##fd_bookmarks", size, true, WindowFlags::NONE) {
        text_disabled(ctx, "Bookmarks");
        separator(ctx);
        let bookmarks = state.bookmarks.clone();
        let current = state.current_path.clone();
        let mut to_remove: Option<String> = None;

        for (i, bm) in bookmarks.iter().enumerate() {
            ctx.push_id_int(i as i32);
            let is_current = bm.path == current;
            let row_w = (ctx.get_content_region_avail().x - 22.0).max(40.0);
            if selectable_ex(ctx, &bm.name, is_current, Vec2::new(row_w, 0.0)) && !is_current {
                state.navigate_to(&bm.path);
                action = state.take_action();
            }
            ctx.same_line();
            if small_button(ctx, "x##rm_bm") {
                to_remove = Some(bm.path.clone());
            }
            ctx.pop_id();
        }

        if let Some(rm_path) = to_remove {
            state.remove_bookmark(&rm_path);
        }
    }
    ctx.end_child();
    action
}

/// Draws a tiny vector icon representing `kind` at `origin` sized to row `height`.
fn draw_entry_icon(ctx: &mut Context, origin: Vec2, height: f32, kind: FsEntryKind) {
    let pad = 2.0;
    let sz = (height - pad * 2.0).clamp(8.0, 14.0);
    let y0 = origin.y + (height - sz) * 0.5;
    let x0 = origin.x + 2.0;
    let dl = ctx.current_draw_list_mut();

    match kind {
        FsEntryKind::Directory => {
            // Folder tab + body
            dl.add_rect_filled(
                Vec2::new(x0, y0 + 1.0),
                Vec2::new(x0 + sz * 0.55, y0 + sz * 0.36),
                COL_ICON_DIR,
            );
            dl.add_rect_filled(
                Vec2::new(x0, y0 + sz * 0.28),
                Vec2::new(x0 + sz, y0 + sz - 1.0),
                COL_ICON_DIR,
            );
        }
        FsEntryKind::Symlink => {
            // Hollow cyan diamond / badge
            dl.add_rect(
                Vec2::new(x0 + 1.0, y0 + 1.0),
                Vec2::new(x0 + sz - 1.0, y0 + sz - 1.0),
                COL_ICON_SYMLINK,
            );
            dl.add_line(
                Vec2::new(x0 + 3.0, y0 + sz - 3.0),
                Vec2::new(x0 + sz - 3.0, y0 + 3.0),
                COL_ICON_SYMLINK,
                1.5,
            );
        }
        FsEntryKind::File => {
            // Page outline with corner fold line
            dl.add_rect_filled(
                Vec2::new(x0 + 1.5, y0 + 1.0),
                Vec2::new(x0 + sz - 1.5, y0 + sz - 1.0),
                COL_ICON_FILE,
            );
            dl.add_rect(
                Vec2::new(x0 + 1.5, y0 + 1.0),
                Vec2::new(x0 + sz - 1.5, y0 + sz - 1.0),
                im_col32(90, 100, 118, 255),
            );
        }
    }
}

/// Main directory entry listing pane (`List` sortable table or `Compact` single column).
fn draw_entry_table(
    ctx: &mut Context,
    state: &mut FileDialogState,
    size: Vec2,
) -> FileDialogAction {
    let mut action = FileDialogAction::None;

    if state.visible_count() == 0 {
        if ctx.begin_child_ex("##fd_empty", size, true, WindowFlags::NONE) {
            ctx.dummy(Vec2::new(0.0, 12.0));
            let msg = if state.search_query.trim().is_empty() {
                "  (empty folder)"
            } else {
                "  (no matching entries)"
            };
            text_disabled(ctx, msg);
        }
        ctx.end_child();
        return action;
    }

    let is_compact = state.view_mode == FileDialogViewMode::Compact;
    let col_count = if is_compact { 1 } else { 4 };
    let flags = TableFlags::RESIZABLE
        | TableFlags::ROW_BG
        | TableFlags::BORDERS_INNER_H
        | TableFlags::BORDERS_OUTER
        | TableFlags::SORTABLE
        | TableFlags::SCROLL_Y;

    if !begin_table_ex(ctx, "##fd_entries", col_count, flags, size, 0.0) {
        return action;
    }

    if is_compact {
        table_setup_column_ex(
            ctx,
            "Name",
            TableColumnFlags::WIDTH_STRETCH | TableColumnFlags::DEFAULT_SORT,
            1.0,
            Id::INVALID,
        );
    } else {
        table_setup_column_ex(
            ctx,
            "Name",
            TableColumnFlags::WIDTH_STRETCH | TableColumnFlags::DEFAULT_SORT,
            3.0,
            Id::INVALID,
        );
        table_setup_column_ex(
            ctx,
            "Size",
            TableColumnFlags::WIDTH_FIXED,
            82.0,
            Id::INVALID,
        );
        table_setup_column_ex(
            ctx,
            "Type",
            TableColumnFlags::WIDTH_FIXED,
            64.0,
            Id::INVALID,
        );
        table_setup_column_ex(
            ctx,
            "Modified",
            TableColumnFlags::WIDTH_FIXED,
            124.0,
            Id::INVALID,
        );
    }

    table_headers_row(ctx);

    if let Some(specs) = table_get_sort_specs(ctx) {
        if specs.specs_dirty {
            let first = specs.specs.first().copied();
            specs.specs_dirty = false;
            if let Some(spec) = first {
                if let Some(field) = SortField::from_column_index(spec.column_index) {
                    state.set_sort(field, spec.sort_direction);
                }
            }
        }
    }

    let row_h = ctx.fonts.font_size + ctx.style.cell_padding.y * 2.0 + 2.0;
    let vis_count = state.visible_count();
    let mut clicked_row: Option<(usize, bool, bool, bool)> = None;

    for vi in 0..vis_count {
        let Some(entry) = state.visible_entry(vi) else {
            continue;
        };
        let is_selected = state.is_path_selected(&entry.path);
        let is_focused = state.focused_visible_index() == Some(vi);
        let kind = entry.kind;
        let name = entry.name.clone();
        let size_text = if is_compact {
            String::new()
        } else {
            entry.size_display()
        };
        let type_text = if is_compact {
            String::new()
        } else {
            entry.type_display()
        };
        let mod_text = if is_compact {
            String::new()
        } else {
            entry.modified_display()
        };

        table_next_row_ex(ctx, TableRowFlags::NONE, row_h);
        if is_selected {
            table_set_bg_color(ctx, TableBgTarget::RowBg1, COL_SELECTED_ROW_BG, -1);
        } else if is_focused {
            table_set_bg_color(ctx, TableBgTarget::RowBg1, COL_FOCUSED_ROW_BG, -1);
        }

        table_next_column(ctx);
        ctx.push_id_int(vi as i32);
        let label = format!("    {name}##row_{vi}");
        let pressed = selectable_ex(ctx, &label, is_selected, Vec2::new(0.0, row_h));
        let row_min = ctx.get_item_rect_min();
        draw_entry_icon(ctx, row_min, row_h, kind);

        let hovered = ctx.is_item_hovered(HoveredFlags::NONE);
        let double_clicked = hovered && ctx.io.mouse_double_clicked[MouseButton::Left.index()];
        if pressed || double_clicked {
            clicked_row = Some((vi, double_clicked, ctx.io.key_ctrl, ctx.io.key_shift));
        }
        ctx.pop_id();

        if !is_compact {
            table_next_column(ctx);
            text_disabled(ctx, &size_text);
            table_next_column(ctx);
            text_disabled(ctx, &type_text);
            table_next_column(ctx);
            text_disabled(ctx, &mod_text);
        }
    }

    end_table(ctx);

    if let Some((vi, double_clicked, ctrl, shift)) = clicked_row {
        if double_clicked {
            action = state.activate_visible_index(vi);
        } else if shift {
            state.select_range_visible(vi);
        } else if ctrl {
            state.toggle_visible_index(vi);
        } else {
            state.select_visible_index(vi);
        }
    }

    action
}

/// Bottom footer: Filename input, Extension filter dropdown, error/status line,
/// and Confirm / Cancel buttons.
fn draw_bottom_bar(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    let mut action = FileDialogAction::None;

    let filter_w = 190.0_f32.min((ctx.get_content_region_avail().x * 0.34).max(110.0));
    let name_w = (ctx.get_content_region_avail().x - filter_w - 88.0).max(100.0);

    text_unformatted(ctx, if state.mode.selects_directories() { "Folder:" } else { "File:" });
    ctx.same_line();
    ctx.set_next_item_width(name_w);

    if state.mode.selects_directories() {
        let mut display = state
            .selected_paths()
            .first()
            .cloned()
            .unwrap_or_else(|| state.current_path.clone());
        input_text_hint_ex(
            ctx,
            "##fd_dir_display",
            "/",
            &mut display,
            MAX_PATH_INPUT_LEN,
            InputTextFlags::READ_ONLY,
        );
    } else {
        let enter = input_text_hint_ex(
            ctx,
            "##fd_filename",
            if state.mode == FileDialogMode::Save {
                "filename.ext"
            } else {
                "Select a file..."
            },
            &mut state.file_name_input,
            MAX_FILENAME_INPUT_LEN,
            InputTextFlags::ENTER_RETURNS_TRUE,
        );
        if enter {
            action = state.confirm();
        }
    }

    ctx.same_line();
    ctx.set_next_item_width(filter_w);
    let preview = state
        .active_filter()
        .map(ExtensionFilter::display_label)
        .unwrap_or_else(|| "All files (*.*)".to_owned());

    if begin_combo(ctx, "##fd_filter", &preview) {
        let labels: Vec<String> = state.filters.iter().map(ExtensionFilter::display_label).collect();
        let active_idx = state.active_filter_idx;
        let mut chosen: Option<usize> = None;
        for (i, label) in labels.iter().enumerate() {
            ctx.push_id_int(i as i32);
            if selectable_ex(ctx, label, i == active_idx, Vec2::ZERO) {
                chosen = Some(i);
            }
            ctx.pop_id();
        }
        end_combo(ctx);
        if let Some(idx) = chosen {
            state.set_active_filter(idx);
        }
    }

    // Status / error + action buttons row
    if let Some(err) = state.error_message.clone() {
        text_colored(ctx, COL_ERROR_TEXT, &err);
    }

    let status = state.format_status();
    text_disabled(ctx, &status);

    let btn_w = 78.0;
    let btn_h = ctx.get_frame_height();
    let spacing = ctx.style.item_spacing.x;
    let avail_x = ctx.get_content_region_avail().x;
    let right_x = (avail_x - (btn_w * 2.0 + spacing)).max(0.0);
    ctx.same_line_ex(ctx.get_cursor_pos().x + right_x, 0.0);

    let confirm_text = state.confirm_label().to_owned();
    if button_ex(ctx, &confirm_text, Vec2::new(btn_w, btn_h)) && action.is_none() {
        action = state.confirm();
    }
    ctx.same_line();
    if button_ex(ctx, "Cancel##fd_cancel", Vec2::new(btn_w, btn_h)) && action.is_none() {
        action = state.cancel();
    }

    action
}

/// Handles dialog-level keyboard navigation when focused and not editing text.
fn handle_keyboard_shortcuts(ctx: &mut Context, state: &mut FileDialogState) -> FileDialogAction {
    if !ctx.is_window_focused(FocusedFlags::CHILD_WINDOWS) || ctx.io.want_text_input {
        return FileDialogAction::None;
    }

    if key_pressed(ctx, Key::Escape) {
        if state.overwrite_confirm_pending {
            state.dismiss_overwrite();
            return FileDialogAction::None;
        }
        if state.creating_folder {
            state.cancel_new_folder();
            return FileDialogAction::None;
        }
        if state.editing_path {
            state.editing_path = false;
            return FileDialogAction::None;
        }
        return state.cancel();
    }

    if key_pressed(ctx, Key::F5) {
        state.refresh();
        return state.take_action();
    }

    if key_pressed(ctx, Key::Backspace) {
        if state.navigate_up() {
            return state.take_action();
        }
        return FileDialogAction::None;
    }

    if ctx.io.key_ctrl && key_pressed(ctx, Key::A) {
        state.select_all_visible();
        return FileDialogAction::None;
    }

    if ctx.io.key_ctrl && key_pressed(ctx, Key::H) {
        state.set_show_hidden(!state.show_hidden);
        return FileDialogAction::None;
    }

    if key_pressed(ctx, Key::DownArrow) {
        state.move_focus(1);
        return FileDialogAction::None;
    }

    if key_pressed(ctx, Key::UpArrow) {
        state.move_focus(-1);
        return FileDialogAction::None;
    }

    if key_pressed(ctx, Key::Home) && state.visible_count() > 0 {
        state.select_visible_index(0);
        return FileDialogAction::None;
    }

    if key_pressed(ctx, Key::End) && state.visible_count() > 0 {
        state.select_visible_index(state.visible_count() - 1);
        return FileDialogAction::None;
    }

    if key_pressed(ctx, Key::Enter) || key_pressed(ctx, Key::KeyPadEnter) {
        if let Some(focused) = state.focused_visible_index() {
            return state.activate_visible_index(focused);
        }
        return state.confirm();
    }

    FileDialogAction::None
}

// ---------------------------------------------------------------------------
// Exhaustive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entries(dir: &str) -> Vec<FsEntry> {
        vec![
            FsEntry::directory(dir, "docs").with_modified(1_700_000_200),
            FsEntry::directory(dir, ".git").with_modified(1_700_000_100),
            FsEntry::file(dir, "file10.txt", 100).with_modified(1_700_000_300),
            FsEntry::file(dir, "file2.txt", 2048).with_modified(1_700_000_050),
            FsEntry::file(dir, "README.md", 512).with_modified(1_700_000_400),
            FsEntry::file(dir, "main.rs", 4096).with_modified(1_700_000_500),
            FsEntry::file(dir, "logo.PNG", 8192).with_modified(1_700_000_150),
            FsEntry::file(dir, ".env", 64).with_modified(1_700_000_010),
            FsEntry::symlink(dir, "latest", "/docs/v2", true).with_modified(1_700_000_250),
            FsEntry::symlink(dir, "notes.txt", "/docs/notes.txt", false)
                .with_size(256)
                .with_modified(1_700_000_260),
        ]
    }

    fn run_frames(ctx: &mut Context, state: &mut FileDialogState, frames: usize) -> FileDialogAction {
        let mut last = FileDialogAction::None;
        for _ in 0..frames {
            ctx.new_frame();
            last = draw_file_dialog(ctx, state);
            ctx.end_frame();
            let _ = ctx.render();
        }
        last
    }

    // -- Path helpers -------------------------------------------------------

    #[test]
    fn normalize_path_handles_slashes_dots_and_root() {
        assert_eq!(normalize_path(""), "/");
        assert_eq!(normalize_path("   "), "/");
        assert_eq!(normalize_path("/"), "/");
        assert_eq!(normalize_path("///"), "/");
        assert_eq!(normalize_path("/a/b/c/"), "/a/b/c");
        assert_eq!(normalize_path("/a//b/./c/../d"), "/a/b/d");
        assert_eq!(normalize_path("/../../a"), "/a");
        assert_eq!(normalize_path("a\\b\\c\\"), "/a/b/c");
        assert_eq!(normalize_path("c:\\Users\\dev\\..\\bin\\"), "C:/Users/bin");
        assert_eq!(normalize_path("c:"), "C:/");
        assert_eq!(normalize_path("C:\\..\\.."), "C:/");
    }

    #[test]
    fn join_parent_and_name_helpers() {
        assert_eq!(join_path("/", "docs"), "/docs");
        assert_eq!(join_path("/home/u", "file.rs"), "/home/u/file.rs");
        assert_eq!(join_path("/home/u", "../other/x.txt"), "/home/other/x.txt");
        assert_eq!(join_path("/home/u", "/abs/path"), "/abs/path");
        assert_eq!(join_path("/home/u", ""), "/home/u");
        assert_eq!(join_path("C:/", "work"), "C:/work");

        assert_eq!(parent_path("/"), None);
        assert_eq!(parent_path("C:/"), None);
        assert_eq!(parent_path("/a"), Some("/".to_owned()));
        assert_eq!(parent_path("/a/b/c"), Some("/a/b".to_owned()));
        assert_eq!(parent_path("C:/work/proj"), Some("C:/work".to_owned()));
        assert_eq!(parent_path("C:/work"), Some("C:/".to_owned()));

        assert_eq!(file_name("/"), "");
        assert_eq!(file_name("C:/"), "");
        assert_eq!(file_name("/a/b/c.rs"), "c.rs");
        assert_eq!(file_name("/a/b/dir/"), "dir");
        assert_eq!(file_name("plain.txt"), "plain.txt");
    }

    #[test]
    fn extension_stem_and_hidden_helpers() {
        assert_eq!(file_extension("main.rs"), "rs");
        assert_eq!(file_extension("archive.tar.gz"), "gz");
        assert_eq!(file_extension("/dir/photo.PNG"), "PNG");
        assert_eq!(file_extension(".gitignore"), "");
        assert_eq!(file_extension(".config.json"), "json");
        assert_eq!(file_extension("Makefile"), "");
        assert_eq!(file_extension("trailing."), "");
        assert_eq!(file_extension(".."), "");
        assert_eq!(file_extension("."), "");

        assert_eq!(file_stem("main.rs"), "main");
        assert_eq!(file_stem("archive.tar.gz"), "archive.tar");
        assert_eq!(file_stem(".bashrc"), ".bashrc");
        assert_eq!(file_stem("Makefile"), "Makefile");

        assert!(is_hidden_name(".git"));
        assert!(is_hidden_name(".env"));
        assert!(!is_hidden_name("."));
        assert!(!is_hidden_name(".."));
        assert!(!is_hidden_name("visible.txt"));
    }

    #[test]
    fn split_breadcrumbs_posix_and_drive() {
        assert_eq!(split_breadcrumbs("/"), vec![("/".to_owned(), "/".to_owned())]);
        assert_eq!(
            split_breadcrumbs("/home/user/docs/"),
            vec![
                ("/".to_owned(), "/".to_owned()),
                ("home".to_owned(), "/home".to_owned()),
                ("user".to_owned(), "/home/user".to_owned()),
                ("docs".to_owned(), "/home/user/docs".to_owned()),
            ]
        );
        assert_eq!(
            split_breadcrumbs("C:\\Projects\\rimgui"),
            vec![
                ("C:/".to_owned(), "C:/".to_owned()),
                ("Projects".to_owned(), "C:/Projects".to_owned()),
                ("rimgui".to_owned(), "C:/Projects/rimgui".to_owned()),
            ]
        );
    }

    #[test]
    fn validate_and_sanitize_entry_names() {
        assert!(validate_entry_name("report.pdf").is_ok());
        assert!(validate_entry_name(".hidden").is_ok());
        assert!(validate_entry_name("").is_err());
        assert!(validate_entry_name("   ").is_err());
        assert!(validate_entry_name(".").is_err());
        assert!(validate_entry_name("..").is_err());
        assert!(validate_entry_name("a/b").is_err());
        assert!(validate_entry_name("a\\b").is_err());
        assert!(validate_entry_name("bad\0name").is_err());
        assert!(validate_entry_name("bad\nname").is_err());

        assert_eq!(sanitize_filename("  a/b\\c\0d  "), "a_b_c_d");
        assert_eq!(sanitize_filename(".."), "_");
        assert_eq!(sanitize_filename("."), "_");
    }

    // -- Natural sort & formatting ------------------------------------------

    #[test]
    fn natural_sort_orders_numeric_runs_and_handles_huge_numbers() {
        let mut names = vec!["file10.txt", "file2.txt", "file1.txt", "file20.txt", "file01.txt"];
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(
            names,
            vec!["file1.txt", "file01.txt", "file2.txt", "file10.txt", "file20.txt"]
        );

        // Overflow-safe comparison for integers far exceeding u128::MAX.
        let a = "v9999999999999999999999999999999999999999999";
        let b = "v10000000000000000000000000000000000000000000";
        assert_eq!(natural_cmp(a, b), Ordering::Less);
        assert_eq!(natural_cmp_ascii_case_insensitive("Alpha2", "alpha10"), Ordering::Less);
        assert_eq!(natural_cmp_ascii_case_insensitive("abc", "abc"), Ordering::Equal);
        assert_ne!(natural_cmp_ascii_case_insensitive("abc", "ABC"), Ordering::Equal);
    }

    #[test]
    fn format_file_size_units() {
        assert_eq!(format_file_size(0), "0 B");
        assert_eq!(format_file_size(1023), "1023 B");
        assert_eq!(format_file_size(1024), "1.0 KiB");
        assert_eq!(format_file_size(1536), "1.5 KiB");
        assert_eq!(format_file_size(1024 * 1024), "1.0 MiB");
        assert_eq!(format_file_size(5 * 1024 * 1024 * 1024), "5.0 GiB");
        assert_eq!(format_file_size(2 * 1024 * 1024 * 1024 * 1024), "2.00 TiB");
    }

    #[test]
    fn format_timestamp_utc_epoch_leap_and_bounds() {
        assert_eq!(format_timestamp_utc(0), "1970-01-01 00:00");
        assert_eq!(format_timestamp_utc(951_782_400), "2000-02-29 00:00"); // leap day
        assert_eq!(format_timestamp_utc(1_700_000_000), "2023-11-14 22:13");
        assert_eq!(format_timestamp_utc(-86_400), "1969-12-31 00:00");
        assert_eq!(format_timestamp_utc(i64::MIN), "0000-01-01 00:00");
        assert_eq!(format_timestamp_utc(i64::MAX), "9999-12-31 23:59");
    }

    // -- ExtensionFilter ----------------------------------------------------

    #[test]
    fn extension_filter_matching_and_parsing() {
        let f = ExtensionFilter::new("Images", [".PNG", "*.jpg", "webp", "png"]);
        assert_eq!(f.extensions, vec!["png", "jpg", "webp"]);
        assert!(!f.is_wildcard());
        assert_eq!(f.primary_extension(), Some("png"));
        assert!(f.matches_extension("PNG"));
        assert!(f.matches_extension(".jpg"));
        assert!(f.matches_name("sprite.webp"));
        assert!(!f.matches_name("notes.txt"));
        assert!(!f.matches_name("Makefile"));
        assert_eq!(f.display_label(), "Images (*.png, *.jpg, *.webp)");

        let all = ExtensionFilter::all_files();
        assert!(all.is_wildcard());
        assert!(all.matches_name("anything.xyz"));
        assert!(all.matches_name("noext"));

        let parsed = ExtensionFilter::parse_filter_list(
            "Source{.rs, .toml}, Images{.png,.jpg}, All{.*}",
        );
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].label, "Source");
        assert_eq!(parsed[0].extensions, vec!["rs", "toml"]);
        assert_eq!(parsed[1].label, "Images");
        assert!(parsed[2].is_wildcard());

        let bare = ExtensionFilter::parse_filter_list(".txt, .md");
        assert_eq!(bare.len(), 2);
        assert_eq!(bare[0].extensions, vec!["txt"]);
        assert_eq!(bare[1].extensions, vec!["md"]);

        assert!(ExtensionFilter::parse_filter_list("  , , ").is_empty());
    }

    // -- FileDialogHistory --------------------------------------------------

    #[test]
    fn history_navigation_dedup_branch_truncation_and_capacity() {
        let mut h = FileDialogHistory::new("/", 4);
        assert_eq!(h.current(), "/");
        assert!(!h.can_go_back());
        assert!(!h.can_go_forward());

        h.push("/"); // consecutive duplicate ignored
        assert_eq!(h.len(), 1);

        h.push("/a");
        h.push("/a/b");
        h.push("/a/b/c");
        assert_eq!(h.len(), 4);
        assert_eq!(h.current(), "/a/b/c");

        assert_eq!(h.go_back(), Some("/a/b"));
        assert_eq!(h.go_back(), Some("/a"));
        assert!(h.can_go_forward());

        // Pushing from middle truncates forward branch.
        h.push("/x");
        assert!(!h.can_go_forward());
        assert_eq!(h.entries(), &["/", "/a", "/x"]);

        // Capacity eviction drops oldest entry.
        h.push("/y");
        h.push("/z");
        assert_eq!(h.len(), 4);
        assert_eq!(h.entries(), &["/a", "/x", "/y", "/z"]);

        h.clear("/reset");
        assert_eq!(h.entries(), &["/reset"]);
        assert_eq!(h.cursor(), 0);
    }

    // -- FileDialogMode -----------------------------------------------------

    #[test]
    fn dialog_mode_capabilities() {
        assert!(!FileDialogMode::Open.allows_multi_select());
        assert!(FileDialogMode::OpenMultiple.allows_multi_select());
        assert!(FileDialogMode::Open.requires_existing());
        assert!(!FileDialogMode::Save.requires_existing());
        assert!(FileDialogMode::SelectDir.selects_directories());
        assert!(!FileDialogMode::SelectDir.allows_filename_edit());
        assert_eq!(FileDialogMode::Save.default_confirm_label(), "Save");
        assert_eq!(FileDialogMode::SelectDir.default_confirm_label(), "Select");
    }

    // -- Bookmarks ----------------------------------------------------------

    #[test]
    fn bookmark_add_dedup_toggle_move_remove() {
        let mut st = FileDialogState::new("Open", FileDialogMode::Open, "/proj");
        assert!(st.is_bookmarked("/"));
        assert!(!st.is_bookmarked("/proj"));

        assert!(st.toggle_current_bookmark());
        assert!(st.is_bookmarked("/proj"));
        assert!(!st.add_bookmark("Dup", "/proj/")); // normalized duplicate rejected

        assert!(st.add_bookmark("", "/assets/tex")); // derives name from basename
        assert_eq!(st.bookmarks.last().unwrap().name, "tex");

        st.move_bookmark(2, 1);
        assert_eq!(st.bookmarks[1].path, "/assets/tex");

        assert!(!st.toggle_current_bookmark());
        assert!(!st.is_bookmarked("/proj"));
        assert!(st.remove_bookmark("/assets/tex"));
        assert!(!st.remove_bookmark("/missing"));
    }

    // -- Sorting, Filtering, Hidden -----------------------------------------

    #[test]
    fn sorting_all_fields_and_directories_first() {
        let mut st = FileDialogState::new("Test", FileDialogMode::Open, "/");
        st.set_entries(sample_entries("/"));

        // Hidden entries excluded by default (8 visible: 2 dir-like + 6 files).
        assert_eq!(st.visible_count(), 8);
        let names: Vec<&str> = st.visible_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(&names[..2], &["docs", "latest"]); // dirs first
        assert_eq!(
            &names[2..],
            &["file2.txt", "file10.txt", "logo.PNG", "main.rs", "notes.txt", "README.md"]
        );

        // Toggle Name descending (dirs still first by default).
        st.toggle_sort(SortField::Name);
        let names_desc: Vec<&str> = st.visible_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(&names_desc[..2], &["latest", "docs"]);
        assert_eq!(names_desc[2], "README.md");

        // Sort by Size ascending.
        st.set_sort(SortField::Size, SortDirection::Ascending);
        let file_names_by_size: Vec<&str> = st
            .visible_entries()
            .filter(|e| e.is_file_like())
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(
            file_names_by_size,
            vec!["file10.txt", "notes.txt", "README.md", "file2.txt", "main.rs", "logo.PNG"]
        );

        // Sort by Modified descending.
        st.set_sort(SortField::Modified, SortDirection::Descending);
        let top_file = st.visible_entries().find(|e| e.is_file_like()).unwrap();
        assert_eq!(top_file.name, "main.rs");

        // Sort by Extension ascending with directories_first disabled.
        st.set_directories_first(false);
        st.set_sort(SortField::Extension, SortDirection::Ascending);
        let first = st.visible_entry(0).unwrap();
        assert_eq!(first.extension(), "");

        // Hidden entries become visible when toggled.
        st.set_show_hidden(true);
        assert_eq!(st.visible_count(), 10);
    }

    #[test]
    fn extension_and_search_filtering_preserve_directories() {
        let mut st = FileDialogState::new("Open", FileDialogMode::Open, "/");
        st.set_filters_from_spec("Code{.rs,.md},Images{.png},All{.*}");
        st.set_entries(sample_entries("/"));

        // Active filter index 0 = Code (.rs, .md); dirs remain navigable.
        let names: Vec<&str> = st.visible_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["docs", "latest", "main.rs", "README.md"]);

        // Switch to Images.
        st.set_active_filter(1);
        let img_names: Vec<&str> = st.visible_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(img_names, vec!["docs", "latest", "logo.PNG"]);

        // Search narrows both directories and files case-insensitively.
        st.set_active_filter(2);
        st.set_search_query("FILE");
        let matched: Vec<&str> = st.visible_entries().map(|e| e.name.as_str()).collect();
        assert_eq!(matched, vec!["file2.txt", "file10.txt"]);

        // SelectDir mode hides all regular files.
        st.mode = FileDialogMode::SelectDir;
        st.set_search_query("");
        assert_eq!(st.visible_count(), 2);
        assert!(st.visible_entries().all(|e| e.is_dir_like()));
    }

    // -- Selection & Activation ---------------------------------------------

    #[test]
    fn multi_select_toggle_range_and_persistence_across_resort() {
        let mut st = FileDialogState::new("Open Many", FileDialogMode::OpenMultiple, "/");
        st.set_entries(sample_entries("/"));

        // Visible: [docs(0), latest(1), file2.txt(2), file10.txt(3), logo.PNG(4), main.rs(5), notes.txt(6), README.md(7)]
        st.select_visible_index(2);
        assert_eq!(st.selected_paths(), &["/file2.txt"]);

        // Shift range forward 2..=4.
        st.select_range_visible(4);
        assert_eq!(st.selected_paths(), &["/file2.txt", "/file10.txt", "/logo.PNG"]);

        // Ctrl toggle removes /file10.txt and adds /main.rs.
        st.toggle_visible_index(3);
        st.toggle_visible_index(5);
        assert_eq!(st.selected_paths(), &["/file2.txt", "/logo.PNG", "/main.rs"]);

        // Re-sorting keeps selection intact by path.
        st.set_sort(SortField::Size, SortDirection::Descending);
        assert!(st.is_path_selected("/file2.txt"));
        assert!(st.is_path_selected("/logo.PNG"));
        assert!(st.is_path_selected("/main.rs"));

        // Select all picks only file-like entries.
        st.select_all_visible();
        assert_eq!(st.selection_count(), 6);
        assert!(st.selected_entries().iter().all(|e| e.is_file_like()));

        // Confirm returns all selected files and closes dialog.
        st.open("");
        let action = st.confirm();
        match action {
            FileDialogAction::Confirmed(paths) => assert_eq!(paths.len(), 6),
            other => panic!("expected Confirmed, got {other:?}"),
        }
        assert!(!st.is_open);
    }

    #[test]
    fn backward_range_select_and_focus_clamping() {
        let mut st = FileDialogState::new("Open Many", FileDialogMode::OpenMultiple, "/");
        st.set_entries(sample_entries("/"));
        st.select_visible_index(5);
        st.select_range_visible(3); // backward
        assert_eq!(st.selection_count(), 3);
        assert_eq!(st.focused_visible_index(), Some(3));

        st.move_focus(-100);
        assert_eq!(st.focused_visible_index(), Some(0));
        st.move_focus(100);
        assert_eq!(st.focused_visible_index(), Some(st.visible_count() - 1));

        st.set_entries(Vec::new());
        st.move_focus(1);
        assert_eq!(st.focused_visible_index(), None);
    }

    // -- Save / Overwrite / SelectDir / CreateDir ---------------------------

    #[test]
    fn save_mode_overwrite_prompt_and_auto_append_extension() {
        let mut st = FileDialogState::new("Save As", FileDialogMode::Save, "/work");
        st.config.auto_append_extension = true;
        st.set_filters_from_spec("Markdown{.md},All{.*}");
        st.set_entries(vec![
            FsEntry::file("/work", "report.md", 120),
            FsEntry::directory("/work", "sub"),
        ]);

        // New file gets .md auto-appended.
        st.open("notes");
        assert_eq!(st.confirm(), FileDialogAction::Confirmed(vec!["/work/notes.md".to_owned()]));
        assert!(!st.is_open);

        // Existing file triggers overwrite banner first.
        st.open("report");
        assert_eq!(st.confirm(), FileDialogAction::None);
        assert!(st.overwrite_confirm_pending);
        assert!(st.is_open);

        // Dismiss cancels prompt while staying open.
        st.dismiss_overwrite();
        assert!(!st.overwrite_confirm_pending);

        // Re-confirming overwrite succeeds.
        assert_eq!(st.confirm(), FileDialogAction::None);
        assert_eq!(
            st.confirm_overwrite(),
            FileDialogAction::Confirmed(vec!["/work/report.md".to_owned()])
        );
        assert!(!st.is_open);

        // Trying to overwrite a folder fails cleanly with an error.
        st.open("sub");
        assert_eq!(st.confirm(), FileDialogAction::None);
        assert!(st.error_message.is_some());
    }

    #[test]
    fn activate_entry_and_new_folder_validation() {
        let mut st = FileDialogState::new("Open", FileDialogMode::Open, "/");
        st.open("");
        st.set_entries(sample_entries("/"));

        // Activating a directory navigates into it.
        assert_eq!(
            st.activate_visible_index(0),
            FileDialogAction::Navigate("/docs".to_owned())
        );
        assert_eq!(st.current_path, "/docs");
        assert!(st.go_back());
        assert_eq!(st.take_action(), FileDialogAction::Navigate("/".to_owned()));
        assert!(st.go_forward());
        assert_eq!(st.take_action(), FileDialogAction::Navigate("/docs".to_owned()));

        // New folder workflow validates duplicates and illegal names.
        st.set_entries(vec![FsEntry::directory("/docs", "existing")]);
        st.request_new_folder();
        st.new_folder_name = "bad/name".to_owned();
        assert_eq!(st.submit_new_folder(), FileDialogAction::None);
        assert!(st.error_message.is_some());

        st.new_folder_name = "existing".to_owned();
        assert_eq!(st.submit_new_folder(), FileDialogAction::None);
        assert!(st.error_message.is_some());

        st.new_folder_name = "archive".to_owned();
        assert_eq!(
            st.submit_new_folder(),
            FileDialogAction::CreateDir("/docs/archive".to_owned())
        );
        assert!(!st.creating_folder);
    }

    #[test]
    fn select_dir_returns_selected_or_current_path() {
        let mut st = FileDialogState::new("Pick Folder", FileDialogMode::SelectDir, "/root");
        st.set_entries(vec![FsEntry::directory("/root", "assets")]);
        st.open("");
        assert_eq!(st.resolve_output_paths().unwrap(), vec!["/root".to_owned()]);

        st.select_visible_index(0);
        assert_eq!(st.resolve_output_paths().unwrap(), vec!["/root/assets".to_owned()]);
        assert_eq!(st.confirm(), FileDialogAction::Confirmed(vec!["/root/assets".to_owned()]));
    }

    // -- Headless rimgui widget rendering tests -----------------------------

    #[test]
    fn closed_dialog_renders_no_window() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        let mut st = FileDialogState::new("Hidden Dialog", FileDialogMode::Open, "/");
        ctx.new_frame();
        let action = draw_file_dialog(&mut ctx, &mut st);
        ctx.end_frame();
        let data = ctx.render();
        assert_eq!(action, FileDialogAction::None);
        assert!(data.vertices.is_empty());
    }

    #[test]
    fn open_dialog_renders_all_modes_and_ui_states() {
        for mode in [
            FileDialogMode::Open,
            FileDialogMode::OpenMultiple,
            FileDialogMode::Save,
            FileDialogMode::SelectDir,
        ] {
            let mut ctx = Context::new();
            ctx.io.display_size = Vec2::new(1280.0, 720.0);
            let mut st = FileDialogState::new("Browser", mode, "/proj");
            st.set_filters_from_spec("Rust{.rs},Markdown{.md},All{.*}");
            st.set_entries(sample_entries("/proj"));
            st.open("draft.rs");
            st.select_visible_index(0);

            // Render across two frames (List view -> Compact view + banners)
            assert_eq!(run_frames(&mut ctx, &mut st, 2), FileDialogAction::None);
            st.view_mode = FileDialogViewMode::Compact;
            st.editing_path = true;
            st.request_new_folder();
            st.error_message = Some("Sample error".to_owned());
            st.overwrite_confirm_pending = mode == FileDialogMode::Save;
            assert_eq!(run_frames(&mut ctx, &mut st, 1), FileDialogAction::None);

            // Verify real geometry was emitted.
            ctx.new_frame();
            let _ = draw_file_dialog(&mut ctx, &mut st);
            ctx.end_frame();
            let data = ctx.render();
            assert!(!data.vertices.is_empty());
            assert!(!data.indices.is_empty());
        }
    }

    #[test]
    fn empty_folder_and_hidden_bookmarks_render_cleanly() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 640.0);
        let mut st = FileDialogState::new("Empty", FileDialogMode::Open, "/empty");
        st.show_bookmarks_pane = false;
        st.set_entries(Vec::new());
        st.open("");
        assert_eq!(run_frames(&mut ctx, &mut st, 2), FileDialogAction::None);
        st.set_search_query("missing");
        assert_eq!(run_frames(&mut ctx, &mut st, 1), FileDialogAction::None);
    }

    #[test]
    fn keyboard_shortcuts_navigate_focus_and_dismiss() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        let mut st = FileDialogState::new("Keys", FileDialogMode::OpenMultiple, "/proj");
        st.set_entries(sample_entries("/proj"));
        st.open("");

        // Initial warm-up frames focus the dialog window.
        run_frames(&mut ctx, &mut st, 2);

        // DownArrow moves focus to index 0.
        ctx.add_key_event(Key::DownArrow, true);
        let _ = run_frames(&mut ctx, &mut st, 1);
        ctx.add_key_event(Key::DownArrow, false);
        assert_eq!(st.focused_visible_index(), Some(0));

        // Ctrl+A selects all files.
        ctx.io.key_ctrl = true;
        ctx.add_key_event(Key::A, true);
        let _ = run_frames(&mut ctx, &mut st, 1);
        ctx.add_key_event(Key::A, false);
        assert_eq!(st.selection_count(), 6);

        // Ctrl+H toggles hidden files.
        ctx.add_key_event(Key::H, true);
        let _ = run_frames(&mut ctx, &mut st, 1);
        ctx.add_key_event(Key::H, false);
        ctx.io.key_ctrl = false;
        assert!(st.show_hidden);

        // Backspace navigates up to "/".
        ctx.add_key_event(Key::Backspace, true);
        let back_action = run_frames(&mut ctx, &mut st, 1);
        ctx.add_key_event(Key::Backspace, false);
        assert_eq!(back_action, FileDialogAction::Navigate("/".to_owned()));

        // Escape cancels and closes dialog.
        ctx.add_key_event(Key::Escape, true);
        let esc_action = run_frames(&mut ctx, &mut st, 1);
        ctx.add_key_event(Key::Escape, false);
        assert_eq!(esc_action, FileDialogAction::Cancelled);
        assert!(!st.is_open);
    }

    #[test]
    fn status_formatting_handles_singular_plural_and_selection() {
        let mut st = FileDialogState::new("Open", FileDialogMode::OpenMultiple, "/");
        assert_eq!(st.format_status(), "0 items");
        st.set_entries(vec![FsEntry::file("/", "only.txt", 1)]);
        assert_eq!(st.format_status(), "1 item");
        st.select_visible_index(0);
        assert_eq!(st.format_status(), "1 selected / 1 items");
        st.status_override = "Custom status".to_owned();
        assert_eq!(st.format_status(), "Custom status");
    }
}
