// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `[Window][Name]` INI settings parser, serializer, and store.
//!
//! Mirrors `ImGuiWindowSettings`, `WindowSettingsHandler_*`,
//! `LoadIniSettingsFromMemory`, and `SaveIniSettingsToMemory` in pure safe Rust
//! with zero external dependencies. Parsing operates purely on string slices and
//! serialization writes through [`core::fmt::Write`] (supporting both
//! [`crate::types::StackFmt`] and reusable [`String`] buffers) so hot loops
//! perform zero heap allocations after warmup.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use crate::context::Context;
use crate::internal::Window;
use crate::types::{Cond, Id, Vec2, WindowFlags, hash_str};

/// Dear ImGui INI section type name for persisted window entries.
pub const WINDOW_SECTION_TYPE: &str = "Window";

/// Default delay (in seconds) before dirty INI settings should be flushed.
/// Matches Dear ImGui's `ImGuiIO::IniSavingRate`.
pub const DEFAULT_INI_SAVING_RATE: f32 = 5.0;

/// Window flags that exclude a window from INI persistence, matching Dear ImGui.
const NO_SAVE_WINDOW_FLAGS: WindowFlags = WindowFlags::from_bits_retain(
    WindowFlags::NO_SAVED_SETTINGS.bits()
        | WindowFlags::CHILD_WINDOW.bits()
        | WindowFlags::POPUP.bits()
        | WindowFlags::TOOLTIP.bits()
        | WindowFlags::CHILD_MENU.bits(),
);

// ---------------------------------------------------------------------------
// WindowSettings (ImGuiWindowSettings)
// ---------------------------------------------------------------------------

/// Persisted layout settings for a single `[Window][Name]` INI section.
///
/// Tracks `has_pos`, `has_size`, and `has_collapsed` explicitly so partial INI
/// sections only overwrite the fields they specify while remaining 100%
/// compatible with Dear ImGui's `Pos=x,y`, `Size=w,h`, `Collapsed=0|1` format.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WindowSettings {
    pub name: String,
    pub id: Id,
    pub pos: Vec2,
    pub size: Vec2,
    pub collapsed: bool,
    pub has_pos: bool,
    pub has_size: bool,
    pub has_collapsed: bool,
    /// Set when loaded from INI and pending application to a live [`Window`].
    pub want_apply: bool,
    /// Marked for removal during the next [`WindowSettingsStore::compact_deleted`].
    pub want_delete: bool,
}

impl WindowSettings {
    /// Creates an empty settings record for `name`, hashing its [`Id`] with
    /// [`hash_str`] (seed `0`) so `###` overrides match live window IDs.
    #[inline]
    pub fn new(name: &str) -> Self {
        Self::with_id(hash_str(name.as_bytes(), 0), name)
    }

    /// Creates an empty settings record with an explicit precomputed [`Id`].
    #[inline]
    pub fn with_id(id: Id, name: &str) -> Self {
        Self {
            name: name.to_owned(),
            id,
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            collapsed: false,
            has_pos: false,
            has_size: false,
            has_collapsed: false,
            want_apply: false,
            want_delete: false,
        }
    }

    /// Constructs a fully populated settings record ready to apply or serialize.
    pub fn from_pos_size_collapsed(name: &str, pos: Vec2, size: Vec2, collapsed: bool) -> Self {
        let mut s = Self::new(name);
        s.pos = pos;
        s.size = size;
        s.collapsed = collapsed;
        s.has_pos = true;
        s.has_size = size.x > 0.0 && size.y > 0.0;
        s.has_collapsed = true;
        s.want_apply = true;
        s
    }

    /// Clears persisted field values while preserving `name` and `id` capacity.
    #[inline]
    pub fn reset_values(&mut self) {
        self.pos = Vec2::ZERO;
        self.size = Vec2::ZERO;
        self.collapsed = false;
        self.has_pos = false;
        self.has_size = false;
        self.has_collapsed = false;
        self.want_apply = false;
        self.want_delete = false;
    }

    /// Returns `true` if no `Pos`, `Size`, or `Collapsed` field is present.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        !self.has_pos && !self.has_size && !self.has_collapsed
    }

    #[inline]
    fn set_name_reuse(&mut self, name: &str) {
        if self.name != name {
            self.name.clear();
            self.name.push_str(name);
        }
    }
}

// ---------------------------------------------------------------------------
// WindowSettingsStore (ImGuiContext::SettingsWindows)
// ---------------------------------------------------------------------------

/// Flat arena of [`WindowSettings`] indexed by [`Id`] via a side lookup map.
///
/// Matches Dear ImGui's `SettingsWindows` list and dirty-save debounce timer.
#[derive(Clone, Debug)]
pub struct WindowSettingsStore {
    pub settings: Vec<WindowSettings>,
    by_id: HashMap<Id, usize>,
    pub dirty: bool,
    pub dirty_timer: f32,
    pub ini_saving_rate: f32,
}

impl Default for WindowSettingsStore {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WindowSettingsStore {
    #[inline]
    pub fn new() -> Self {
        Self {
            settings: Vec::new(),
            by_id: HashMap::new(),
            dirty: false,
            dirty_timer: 0.0,
            ini_saving_rate: DEFAULT_INI_SAVING_RATE,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.settings.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.settings.is_empty()
    }

    /// Clears all entries while retaining backing `Vec` and `HashMap` capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.settings.clear();
        self.by_id.clear();
        self.dirty = false;
        self.dirty_timer = 0.0;
    }

    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, WindowSettings> {
        self.settings.iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, WindowSettings> {
        self.settings.iter_mut()
    }

    #[inline]
    pub fn find_index_by_id(&self, id: Id) -> Option<usize> {
        self.by_id.get(&id).copied()
    }

    #[inline]
    pub fn find_by_id(&self, id: Id) -> Option<&WindowSettings> {
        let idx = self.find_index_by_id(id)?;
        self.settings.get(idx)
    }

    #[inline]
    pub fn find_by_id_mut(&mut self, id: Id) -> Option<&mut WindowSettings> {
        let idx = self.find_index_by_id(id)?;
        self.settings.get_mut(idx)
    }

    #[inline]
    pub fn find_by_name(&self, name: &str) -> Option<&WindowSettings> {
        self.find_by_id(hash_str(name.as_bytes(), 0))
    }

    #[inline]
    pub fn find_by_name_mut(&mut self, name: &str) -> Option<&mut WindowSettings> {
        self.find_by_id_mut(hash_str(name.as_bytes(), 0))
    }

    /// Looks up or inserts a settings entry by window name (using [`hash_str`]).
    pub fn find_or_create(&mut self, name: &str) -> &mut WindowSettings {
        let id = hash_str(name.as_bytes(), 0);
        self.find_or_create_by_id(id, name)
    }

    /// Looks up or inserts a settings entry by explicit [`Id`].
    pub fn find_or_create_by_id(&mut self, id: Id, name: &str) -> &mut WindowSettings {
        let idx = match self.by_id.get(&id).copied() {
            Some(i) => i,
            None => {
                let i = self.settings.len();
                self.settings.push(WindowSettings::with_id(id, name));
                self.by_id.insert(id, i);
                i
            }
        };
        let entry = &mut self.settings[idx];
        entry.set_name_reuse(name);
        entry
    }

    /// Removes the entry for `id` in O(1) using `swap_remove`.
    pub fn remove_by_id(&mut self, id: Id) -> Option<WindowSettings> {
        let idx = self.by_id.remove(&id)?;
        let removed = self.settings.swap_remove(idx);
        if idx < self.settings.len() {
            let moved_id = self.settings[idx].id;
            self.by_id.insert(moved_id, idx);
        }
        Some(removed)
    }

    /// Drops all entries flagged with `want_delete` and rebuilds the lookup map.
    pub fn compact_deleted(&mut self) -> usize {
        let before = self.settings.len();
        self.settings.retain(|s| !s.want_delete);
        let removed = before - self.settings.len();
        if removed > 0 {
            self.by_id.clear();
            for (i, s) in self.settings.iter().enumerate() {
                self.by_id.insert(s.id, i);
            }
        }
        removed
    }

    /// Marks settings dirty and arms the debounce timer if not already running.
    /// Matches Dear ImGui's `MarkIniSettingsDirty()`.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
        if self.dirty_timer <= 0.0 {
            self.dirty_timer = self.ini_saving_rate.max(0.0);
        }
    }

    /// Advances the debounce timer by `delta_time`. Returns `true` when dirty
    /// settings are due to be flushed, clearing `dirty` and `dirty_timer`.
    pub fn tick(&mut self, delta_time: f32) -> bool {
        if !self.dirty {
            return false;
        }
        if self.dirty_timer > 0.0 {
            self.dirty_timer -= delta_time;
        }
        if self.dirty_timer <= 0.0 {
            self.dirty = false;
            self.dirty_timer = 0.0;
            return true;
        }
        false
    }

    /// Parses all `[Window][Name]` sections from `ini` into `self`.
    /// Unknown section types (such as `[Table][...]`) are skipped safely.
    /// Duplicate `[Window][Name]` sections reset the previous entry, matching
    /// Dear ImGui 1.80+. Returns the number of `[Window]` sections parsed.
    #[inline]
    pub fn load_from_str(&mut self, ini: &str) -> usize {
        parse_window_ini_settings_into(ini, self)
    }

    /// Serializes all non-deleted entries with non-empty names to `out`.
    #[inline]
    pub fn save_to_writer<W: core::fmt::Write>(&self, out: &mut W) -> core::fmt::Result {
        serialize_window_ini_settings_into(&self.settings, out)
    }

    /// Clears `out` and serializes all entries into it, reusing `out`'s capacity.
    #[inline]
    pub fn save_to_string(&self, out: &mut String) {
        out.clear();
        let _ = serialize_window_ini_settings_into(&self.settings, out);
    }

    /// Captures a single live [`Window`] into `self` if it allows saving.
    /// Returns `true` if captured, `false` if skipped.
    pub fn capture_window(&mut self, window: &Window) -> bool {
        if !should_save_window(window) || window.name.is_empty() {
            return false;
        }
        let entry = self.find_or_create_by_id(window.id, &window.name);
        capture_window_settings(window, entry);
        true
    }

    /// Captures every save-eligible window in `ctx` into `self`.
    /// Returns the number of windows captured.
    #[inline]
    pub fn capture_context(&mut self, ctx: &Context) -> usize {
        capture_all_window_settings(ctx, self)
    }

    /// Applies stored settings (if present and `want_apply`) to a live [`Window`].
    /// Clears `want_apply` upon application and returns `true` if applied.
    pub fn apply_to_window(&mut self, window: &mut Window) -> bool {
        if !should_save_window(window) {
            return false;
        }
        let Some(entry) = self.find_by_id_mut(window.id) else {
            return false;
        };
        if !entry.want_apply || entry.want_delete {
            return false;
        }
        apply_window_settings(window, entry);
        entry.want_apply = false;
        true
    }

    /// Applies stored settings to all matching live windows in `ctx`.
    /// Returns the number of windows updated.
    #[inline]
    pub fn apply_to_context(&mut self, ctx: &mut Context) -> usize {
        apply_all_window_settings(ctx, self)
    }
}

// ---------------------------------------------------------------------------
// Zero-alloc INI header & field parsers
// ---------------------------------------------------------------------------

/// Strips trailing `\r` and leading/trailing horizontal whitespace where safe.
#[inline]
fn strip_cr(line: &str) -> &str {
    line.strip_suffix('\r').unwrap_or(line)
}

/// Parses a Dear ImGui INI section header of the form `[Type][Name]`.
///
/// Returns `Some((type_name, entry_name))` referencing slices of `line` with zero
/// allocations. Handles nested brackets inside `entry_name` (for example
/// `[Window][My [Tool] Panel]`), trailing `\r` from CRLF line endings, and
/// trailing spaces/tabs after the closing `]`. Rejects empty type or entry names.
pub fn parse_ini_header(line: &str) -> Option<(&str, &str)> {
    let trimmed = strip_cr(line).trim_end_matches([' ', '\t']);
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') || trimmed.len() < 4 {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let sep = inner.find("][")?;
    let type_name = &inner[..sep];
    let entry_name = &inner[sep + 2..];
    if type_name.is_empty() || entry_name.is_empty() {
        return None;
    }
    Some((type_name, entry_name))
}

#[inline]
fn parse_i32_pair(s: &str) -> Option<(i32, i32)> {
    let (a, b) = s.split_once(',')?;
    let x = a.trim().parse::<i32>().ok()?;
    let y = b.trim().parse::<i32>().ok()?;
    Some((x, y))
}

#[inline]
fn parse_bool_int(s: &str) -> Option<bool> {
    s.trim().parse::<i32>().ok().map(|v| v != 0)
}

/// Parses a single key-value line belonging to a `[Window][Name]` section.
///
/// Recognizes `Pos=x,y`, `Size=w,h`, and `Collapsed=0|1` (non-zero integer is
/// treated as `true`, matching Dear ImGui's `sscanf("%d") != 0`). Blank lines,
/// comments (`;` / `#`), and unknown keys (such as `ViewportId=` or `DockId=`)
/// are ignored and return `false`.
pub fn parse_window_settings_line(settings: &mut WindowSettings, line: &str) -> bool {
    let line = strip_cr(line).trim_start_matches([' ', '\t']);
    if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
        return false;
    }
    if let Some(rest) = line.strip_prefix("Pos=") {
        if let Some((x, y)) = parse_i32_pair(rest) {
            settings.pos = Vec2::new(x as f32, y as f32);
            settings.has_pos = true;
            return true;
        }
        return false;
    }
    if let Some(rest) = line.strip_prefix("Size=") {
        if let Some((w, h)) = parse_i32_pair(rest)
            && w >= 0
            && h >= 0
        {
            settings.size = Vec2::new(w as f32, h as f32);
            settings.has_size = true;
            return true;
        }
        return false;
    }
    if let Some(rest) = line.strip_prefix("Collapsed=") {
        if let Some(collapsed) = parse_bool_int(rest) {
            settings.collapsed = collapsed;
            settings.has_collapsed = true;
            return true;
        }
        return false;
    }
    false
}

/// Parses all `[Window][Name]` sections in `ini` into `out`, reusing existing
/// entries and capacity. Returns the number of `[Window]` sections parsed.
pub fn parse_window_ini_settings_into(ini: &str, out: &mut WindowSettingsStore) -> usize {
    let mut current_idx: Option<usize> = None;
    let mut sections_parsed = 0usize;

    for raw_line in ini.split('\n') {
        let line = strip_cr(raw_line);
        if line.starts_with('[') {
            match parse_ini_header(line) {
                Some((WINDOW_SECTION_TYPE, name)) => {
                    let id = hash_str(name.as_bytes(), 0);
                    let idx = match out.by_id.get(&id).copied() {
                        Some(i) => i,
                        None => {
                            let i = out.settings.len();
                            out.settings.push(WindowSettings::with_id(id, name));
                            out.by_id.insert(id, i);
                            i
                        }
                    };
                    let entry = &mut out.settings[idx];
                    entry.reset_values();
                    entry.set_name_reuse(name);
                    entry.want_apply = true;
                    current_idx = Some(idx);
                    sections_parsed += 1;
                }
                _ => {
                    // Skip non-Window sections (e.g. [Table][...]) or malformed headers.
                    current_idx = None;
                }
            }
            continue;
        }
        if let Some(idx) = current_idx {
            parse_window_settings_line(&mut out.settings[idx], line);
        }
    }

    sections_parsed
}

/// Convenience helper that parses all `[Window][Name]` sections into a new `Vec`.
pub fn parse_window_ini_settings(ini: &str) -> Vec<WindowSettings> {
    let mut store = WindowSettingsStore::new();
    parse_window_ini_settings_into(ini, &mut store);
    store.settings
}

// ---------------------------------------------------------------------------
// Zero-alloc INI serializers (core::fmt::Write)
// ---------------------------------------------------------------------------

/// Writes a single `[Window][Name]` section into `out`, emitting only fields
/// whose `has_*` flag is set.
#[inline]
pub fn write_window_settings_entry<W: core::fmt::Write>(
    out: &mut W,
    settings: &WindowSettings,
) -> core::fmt::Result {
    write_window_settings_entry_ex(out, settings, false)
}

/// Extended serializer matching Dear ImGui's `[Window][Name]` format.
/// When `write_all_fields` is `true`, `Pos`, `Size`, and `Collapsed` are always
/// written even if their corresponding `has_*` flag is `false`.
pub fn write_window_settings_entry_ex<W: core::fmt::Write>(
    out: &mut W,
    settings: &WindowSettings,
    write_all_fields: bool,
) -> core::fmt::Result {
    writeln!(out, "[{}][{}]", WINDOW_SECTION_TYPE, settings.name)?;
    if settings.has_pos || write_all_fields {
        let x = settings.pos.x.round() as i32;
        let y = settings.pos.y.round() as i32;
        writeln!(out, "Pos={x},{y}")?;
    }
    if settings.has_size || write_all_fields {
        let w = settings.size.x.round().max(0.0) as i32;
        let h = settings.size.y.round().max(0.0) as i32;
        writeln!(out, "Size={w},{h}")?;
    }
    if settings.has_collapsed || write_all_fields {
        writeln!(out, "Collapsed={}", i32::from(settings.collapsed))?;
    }
    Ok(())
}

/// Serializes a slice of [`WindowSettings`] entries into `out`, separated by a
/// blank line matching Dear ImGui's `.ini` layout. Entries flagged `want_delete`
/// or with empty names are skipped.
#[inline]
pub fn serialize_window_ini_settings_into<W: core::fmt::Write>(
    settings: &[WindowSettings],
    out: &mut W,
) -> core::fmt::Result {
    serialize_window_ini_settings_into_ex(settings, out, false)
}

/// Extended batch serializer with optional emission of unset fields.
pub fn serialize_window_ini_settings_into_ex<W: core::fmt::Write>(
    settings: &[WindowSettings],
    out: &mut W,
    write_all_fields: bool,
) -> core::fmt::Result {
    let mut first = true;
    for entry in settings {
        if entry.want_delete || entry.name.is_empty() {
            continue;
        }
        if !first {
            out.write_char('\n')?;
        }
        write_window_settings_entry_ex(out, entry, write_all_fields)?;
        first = false;
    }
    Ok(())
}

/// Serializes a slice of [`WindowSettings`] entries into a newly allocated [`String`].
pub fn serialize_window_ini_settings(settings: &[WindowSettings]) -> String {
    let mut out = String::new();
    let _ = serialize_window_ini_settings_into(settings, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Context & Window integration (mirrors ApplyWindowSettings / WriteAll)
// ---------------------------------------------------------------------------

/// Returns `true` if `window` participates in INI settings persistence.
#[inline]
pub fn should_save_window(window: &Window) -> bool {
    !window.flags.intersects(NO_SAVE_WINDOW_FLAGS)
}

/// Copies a live [`Window`]'s persisted fields into `out`, reusing `out.name`.
///
/// Uses `window.size_full` when positive so collapsed windows still save their
/// expanded dimensions, matching Dear ImGui's `WindowSettingsHandler_WriteAll`.
pub fn capture_window_settings(window: &Window, out: &mut WindowSettings) {
    out.set_name_reuse(&window.name);
    out.id = window.id;
    out.pos = window.pos.floor();
    out.has_pos = true;
    let save_size = if window.size_full.x > 0.0 && window.size_full.y > 0.0 {
        window.size_full
    } else {
        window.size
    };
    out.size = save_size.floor();
    out.has_size = true;
    out.collapsed = window.collapsed;
    out.has_collapsed = true;
    out.want_delete = false;
}

/// Applies present fields from `settings` onto `window` and clears
/// [`Cond::FIRST_USE_EVER`] allow flags for each applied property so subsequent
/// `set_next_window_*` calls with `FIRST_USE_EVER` do not override the INI.
pub fn apply_window_settings(window: &mut Window, settings: &WindowSettings) {
    if settings.has_pos {
        window.pos = settings.pos.floor();
        window.set_window_pos_allow_flags.remove(Cond::FIRST_USE_EVER);
    }
    if settings.has_size && settings.size.x > 0.0 && settings.size.y > 0.0 {
        let sz = settings.size.floor();
        window.size = sz;
        window.size_full = sz;
        window.auto_fit_frames_x = 0;
        window.auto_fit_frames_y = 0;
        window.set_window_size_allow_flags.remove(Cond::FIRST_USE_EVER);
    }
    if settings.has_collapsed {
        window.collapsed = settings.collapsed;
        window
            .set_window_collapsed_allow_flags
            .remove(Cond::FIRST_USE_EVER);
    }
}

/// Captures every save-eligible window from `ctx` into `store`.
pub fn capture_all_window_settings(ctx: &Context, store: &mut WindowSettingsStore) -> usize {
    let mut captured = 0usize;
    for window in &ctx.windows {
        if store.capture_window(window) {
            captured += 1;
        }
    }
    captured
}

/// Applies pending entries from `store` to matching live windows in `ctx`.
pub fn apply_all_window_settings(ctx: &mut Context, store: &mut WindowSettingsStore) -> usize {
    let mut applied = 0usize;
    for window in &mut ctx.windows {
        if store.apply_to_window(window) {
            applied += 1;
        }
    }
    applied
}

/// Loads INI settings from memory and immediately applies them to matching live
/// windows in `ctx` (mirrors `ImGui::LoadIniSettingsFromMemory`).
pub fn load_ini_settings_from_memory(
    ctx: &mut Context,
    store: &mut WindowSettingsStore,
    ini: &str,
) -> usize {
    let count = parse_window_ini_settings_into(ini, store);
    apply_all_window_settings(ctx, store);
    count
}

/// Captures live window state from `ctx` into `store` and serializes it into
/// `out` (mirrors `ImGui::SaveIniSettingsToMemory`). `out` is cleared in place.
pub fn save_ini_settings_to_memory(
    ctx: &Context,
    store: &mut WindowSettingsStore,
    out: &mut String,
) {
    capture_all_window_settings(ctx, store);
    store.save_to_string(out);
}

/// Loads INI settings from a file on disk and applies them to `ctx`
/// (mirrors `ImGui::LoadIniSettingsFromDisk`).
pub fn load_ini_settings_from_disk(
    ctx: &mut Context,
    store: &mut WindowSettingsStore,
    path: &Path,
) -> io::Result<usize> {
    let content = std::fs::read_to_string(path)?;
    Ok(load_ini_settings_from_memory(ctx, store, &content))
}

/// Captures live window state from `ctx` and writes the serialized INI to `path`
/// (mirrors `ImGui::SaveIniSettingsToDisk`).
pub fn save_ini_settings_to_disk(
    ctx: &Context,
    store: &mut WindowSettingsStore,
    path: &Path,
) -> io::Result<()> {
    let mut buf = String::new();
    save_ini_settings_to_memory(ctx, store, &mut buf);
    store.dirty = false;
    store.dirty_timer = 0.0;
    std::fs::write(path, buf.as_bytes())
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{StackFmt, WindowIdx};

    #[test]
    fn parse_ini_header_handles_standard_and_edge_cases() {
        assert_eq!(parse_ini_header("[Window][Debug]"), Some(("Window", "Debug")));
        assert_eq!(
            parse_ini_header("[Window][My [Nested] Window]\r"),
            Some(("Window", "My [Nested] Window"))
        );
        assert_eq!(
            parse_ini_header("[Window][Title###StableID]  \t"),
            Some(("Window", "Title###StableID"))
        );
        assert_eq!(
            parse_ini_header("[Window][Foo][Bar]"),
            Some(("Window", "Foo][Bar"))
        );
        assert_eq!(
            parse_ini_header("[Table][0x12345678,3]"),
            Some(("Table", "0x12345678,3"))
        );
        // Invalid headers
        assert_eq!(parse_ini_header(""), None);
        assert_eq!(parse_ini_header("[Window]"), None);
        assert_eq!(parse_ini_header("[Window][]"), None);
        assert_eq!(parse_ini_header("[][Name]"), None);
        assert_eq!(parse_ini_header("; [Window][Comment]"), None);
        assert_eq!(parse_ini_header("[Window][Name] trailing"), None);
    }

    #[test]
    fn roundtrip_single_and_multiple_windows() {
        let input = "\
[Window][Debug##Default]
Pos=60,60
Size=400,400
Collapsed=0

[Window][Inspector]
Pos=-120,45
Size=320,640
Collapsed=1

[Window][Visible###StableId]
Pos=0,0
Size=250,180
Collapsed=0
";
        let parsed = parse_window_ini_settings(input);
        assert_eq!(parsed.len(), 3);

        assert_eq!(parsed[0].name, "Debug##Default");
        assert_eq!(parsed[0].pos, Vec2::new(60.0, 60.0));
        assert_eq!(parsed[0].size, Vec2::new(400.0, 400.0));
        assert!(!parsed[0].collapsed);
        assert!(parsed[0].has_pos && parsed[0].has_size && parsed[0].has_collapsed);
        assert!(parsed[0].want_apply);

        assert_eq!(parsed[1].name, "Inspector");
        assert_eq!(parsed[1].pos, Vec2::new(-120.0, 45.0));
        assert_eq!(parsed[1].size, Vec2::new(320.0, 640.0));
        assert!(parsed[1].collapsed);

        assert_eq!(parsed[2].name, "Visible###StableId");
        assert_eq!(parsed[2].id, hash_str(b"###StableId", 0));
        assert_eq!(parsed[2].pos, Vec2::ZERO);
        assert!(parsed[2].has_pos);

        let serialized = serialize_window_ini_settings(&parsed);
        assert_eq!(serialized, input);
    }

    #[test]
    fn parses_crlf_comments_unknown_sections_and_partial_entries() {
        let input = concat!(
            "; leading comment\r\n",
            "Pos=999,999\r\n",
            "[Table][0xDEADBEEF,4]\r\n",
            "Column 0  Width=120\r\n",
            "\r\n",
            "[Window][Partial]\r\n",
            "  Pos=12, 34\r\n",
            "ViewportId=0x11111111\r\n",
            "Collapsed=2\r\n",
            "\r\n",
            "[Window][BadValues]\r\n",
            "Pos=abc,def\r\n",
            "Size=-10,20\r\n",
            "Collapsed=nope\r\n",
        );

        let mut store = WindowSettingsStore::new();
        let count = store.load_from_str(input);
        assert_eq!(count, 2);

        let partial = store.find_by_name("Partial").unwrap();
        assert_eq!(partial.pos, Vec2::new(12.0, 34.0));
        assert!(partial.has_pos);
        assert!(!partial.has_size);
        assert!(partial.has_collapsed);
        assert!(partial.collapsed); // non-zero treated as true

        let bad = store.find_by_name("BadValues").unwrap();
        assert!(bad.is_empty());

        // Partial roundtrip omits unset fields by default.
        let mut out = String::new();
        write_window_settings_entry(&mut out, partial).unwrap();
        assert_eq!(out, "[Window][Partial]\nPos=12,34\nCollapsed=1\n");

        // _ex emits all three fields when requested.
        out.clear();
        write_window_settings_entry_ex(&mut out, partial, true).unwrap();
        assert_eq!(out, "[Window][Partial]\nPos=12,34\nSize=0,0\nCollapsed=1\n");
    }

    #[test]
    fn duplicate_section_resets_previous_entry_and_matches_triple_hash_id() {
        let input = "\
[Window][OldTitle###Main]
Pos=10,20
Size=500,400
Collapsed=1

[Window][NewTitle###Main]
Pos=80,90
";
        let mut store = WindowSettingsStore::new();
        let count = store.load_from_str(input);
        assert_eq!(count, 2);
        assert_eq!(store.len(), 1);

        let entry = store.find_by_name("NewTitle###Main").unwrap();
        assert_eq!(entry.name, "NewTitle###Main");
        assert_eq!(entry.pos, Vec2::new(80.0, 90.0));
        assert!(entry.has_pos);
        assert!(!entry.has_size);
        assert!(!entry.has_collapsed);
        assert!(entry.want_apply);
    }

    #[test]
    fn write_entry_into_stack_fmt_zero_alloc() {
        let s = WindowSettings::from_pos_size_collapsed(
            "HUD",
            Vec2::new(15.4, 29.6),
            Vec2::new(200.2, 100.8),
            true,
        );
        let mut fmt = StackFmt::<128>::new();
        write_window_settings_entry(&mut fmt, &s).unwrap();
        assert_eq!(fmt.as_str(), "[Window][HUD]\nPos=15,30\nSize=200,101\nCollapsed=1\n");
    }

    #[test]
    fn capture_and_apply_window_and_context_roundtrip() {
        let mut win = Window::new(
            WindowIdx(0),
            hash_str(b"Tools", 0),
            "Tools",
            0,
        );
        win.pos = Vec2::new(100.7, 50.2);
        win.size = Vec2::new(300.0, 24.0); // collapsed height
        win.size_full = Vec2::new(300.0, 420.0);
        win.collapsed = true;

        let mut store = WindowSettingsStore::new();
        assert!(store.capture_window(&win));

        let mut ini = String::new();
        store.save_to_string(&mut ini);
        assert_eq!(ini, "[Window][Tools]\nPos=100,50\nSize=300,420\nCollapsed=1\n");

        // Fresh window receives loaded settings and clears FIRST_USE_EVER flags.
        let mut fresh = Window::new(WindowIdx(0), hash_str(b"Tools", 0), "Tools", 0);
        assert!(fresh.set_window_pos_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(fresh.set_window_size_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(
            fresh
                .set_window_collapsed_allow_flags
                .contains(Cond::FIRST_USE_EVER)
        );

        let mut loaded = WindowSettingsStore::new();
        loaded.load_from_str(&ini);
        assert!(loaded.apply_to_window(&mut fresh));
        assert_eq!(fresh.pos, Vec2::new(100.0, 50.0));
        assert_eq!(fresh.size, Vec2::new(300.0, 420.0));
        assert_eq!(fresh.size_full, Vec2::new(300.0, 420.0));
        assert!(fresh.collapsed);
        assert_eq!(fresh.auto_fit_frames_x, 0);
        assert_eq!(fresh.auto_fit_frames_y, 0);
        assert!(!fresh.set_window_pos_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(!fresh.set_window_size_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(
            !fresh
                .set_window_collapsed_allow_flags
                .contains(Cond::FIRST_USE_EVER)
        );
        // Second apply is a no-op because want_apply was cleared.
        assert!(!loaded.apply_to_window(&mut fresh));

        // Context-level roundtrip skips NO_SAVED_SETTINGS and POPUP windows.
        let mut ctx = Context::new();
        let mut w_saved = Window::new(WindowIdx(0), hash_str(b"Saved", 0), "Saved", 0);
        w_saved.pos = Vec2::new(25.0, 75.0);
        w_saved.size_full = Vec2::new(240.0, 180.0);
        let mut w_skip = Window::new(WindowIdx(1), hash_str(b"Popup", 0), "Popup", 1);
        w_skip.flags = WindowFlags::POPUP;
        ctx.windows.push(w_saved);
        ctx.windows.push(w_skip);

        let mut ctx_store = WindowSettingsStore::new();
        let mut buf = String::new();
        save_ini_settings_to_memory(&ctx, &mut ctx_store, &mut buf);
        assert_eq!(buf, "[Window][Saved]\nPos=25,75\nSize=240,180\nCollapsed=0\n");

        ctx.windows[0].pos = Vec2::ZERO;
        ctx.windows[0].size_full = Vec2::ZERO;
        let mut reload_store = WindowSettingsStore::new();
        assert_eq!(load_ini_settings_from_memory(&mut ctx, &mut reload_store, &buf), 1);
        assert_eq!(ctx.windows[0].pos, Vec2::new(25.0, 75.0));
        assert_eq!(ctx.windows[0].size_full, Vec2::new(240.0, 180.0));
    }

    #[test]
    fn store_remove_compact_and_dirty_timer() {
        let mut store = WindowSettingsStore::new();
        store.find_or_create("A").has_pos = true;
        store.find_or_create("B").want_delete = true;
        store.find_or_create("C").has_pos = true;

        assert_eq!(store.compact_deleted(), 1);
        assert_eq!(store.len(), 2);
        assert!(store.find_by_name("A").is_some());
        assert!(store.find_by_name("B").is_none());
        assert!(store.find_by_name("C").is_some());

        let removed = store.remove_by_id(hash_str(b"A", 0)).unwrap();
        assert_eq!(removed.name, "A");
        assert_eq!(store.len(), 1);
        assert!(store.find_by_name("C").is_some());

        // Dirty timer debounce
        store.ini_saving_rate = 5.0;
        assert!(!store.tick(1.0));
        store.mark_dirty();
        assert!(store.dirty);
        assert!(!store.tick(2.0));
        assert!(store.dirty);
        // Re-marking does not reset active countdown.
        store.mark_dirty();
        assert!(store.tick(3.0));
        assert!(!store.dirty);
        assert_eq!(store.dirty_timer, 0.0);
    }
}
