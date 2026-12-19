// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! High-level [`Context`] INI layout persistence built on
//! `crate::port::ini_settings`.
//!
//! Manages a [`WindowSettingsStore`] that captures live save-eligible windows,
//! serializes them in Dear ImGui's `[Window][Name]` format, applies loaded
//! settings immediately to existing windows, and keeps entries for not-yet-created
//! windows pending until [`IniPersistence::apply_pending_to_context`] is called.

use std::io;
use std::path::Path;

use crate::context::Context;
use crate::port::ini_settings::{
    WindowSettingsStore, apply_all_window_settings, load_ini_settings_from_disk,
    load_ini_settings_from_memory, save_ini_settings_to_disk, save_ini_settings_to_memory,
};

/// Stateful manager for saving, loading, and deferring per-window INI layout
/// settings across frames and sessions.
///
/// Wraps [`WindowSettingsStore`] so windows created after INI load still
/// receive their persisted `Pos`, `Size`, and `Collapsed` state once
/// [`IniPersistence::apply_pending_to_context`] runs.
#[derive(Clone, Debug, Default)]
pub struct IniPersistence {
    pub store: WindowSettingsStore,
}

impl IniPersistence {
    /// Creates a new empty persistence manager using the default saving rate.
    #[inline]
    pub fn new() -> Self {
        Self {
            store: WindowSettingsStore::new(),
        }
    }

    /// Creates a new persistence manager with a custom debounce interval (seconds).
    #[inline]
    pub fn with_saving_rate(ini_saving_rate: f32) -> Self {
        let mut store = WindowSettingsStore::new();
        store.ini_saving_rate = ini_saving_rate;
        Self { store }
    }

    /// Clears all stored entries and resets the dirty state and debounce timer.
    #[inline]
    pub fn clear(&mut self) {
        self.store.clear();
    }

    /// Returns the total number of tracked window settings entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.store.len()
    }

    /// Returns `true` if no window settings entries are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    /// Returns the number of non-deleted entries still waiting to be applied to
    /// windows created after load.
    #[inline]
    pub fn pending_count(&self) -> usize {
        self.store
            .iter()
            .filter(|entry| entry.want_apply && !entry.want_delete)
            .count()
    }

    /// Returns `true` if at least one loaded entry has not yet been applied.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.store
            .iter()
            .any(|entry| entry.want_apply && !entry.want_delete)
    }

    /// Marks stored settings dirty and starts the debounce timer if idle.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.store.mark_dirty();
    }

    /// Returns `true` if unsaved changes are currently flagged.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.store.dirty
    }

    /// Advances the debounce timer by `delta_time` seconds.
    ///
    /// Returns `true` when dirty settings are ready to be flushed, clearing the
    /// dirty flag and resetting the timer.
    #[inline]
    pub fn tick(&mut self, delta_time: f32) -> bool {
        self.store.tick(delta_time)
    }

    /// Captures all save-eligible windows from `ctx` into `self.store` and
    /// serializes the entire store into `out`, reusing `out`'s capacity.
    ///
    /// Pending entries for windows not yet created in `ctx` are preserved.
    #[inline]
    pub fn save_to_buffer(&mut self, ctx: &Context, out: &mut String) {
        save_ini_settings_to_memory(ctx, &mut self.store, out);
    }

    /// Captures all save-eligible windows from `ctx` into `self.store` and
    /// returns the serialized INI text.
    ///
    /// Pending entries for windows not yet created in `ctx` are preserved.
    pub fn save_to_string(&mut self, ctx: &Context) -> String {
        let mut out = String::new();
        self.save_to_buffer(ctx, &mut out);
        out
    }

    /// Parses `[Window][Name]` sections from `ini` into `self.store` and
    /// immediately applies matching entries to existing windows in `ctx`.
    ///
    /// Entries whose windows do not exist yet remain marked pending and will be
    /// applied on a subsequent call to [`Self::apply_pending_to_context`].
    /// Returns the number of `[Window]` sections parsed.
    #[inline]
    pub fn load_context_ini_from_str(&mut self, ctx: &mut Context, ini: &str) -> usize {
        load_ini_settings_from_memory(ctx, &mut self.store, ini)
    }

    /// Applies any still-pending entries in `self.store` to matching live
    /// save-eligible windows in `ctx` (for windows created after INI load).
    ///
    /// Clears `want_apply` on each applied entry and removes
    /// `Cond::FIRST_USE_EVER` allow flags on applied properties.
    /// Returns the number of windows updated.
    #[inline]
    pub fn apply_pending_to_context(&mut self, ctx: &mut Context) -> usize {
        apply_all_window_settings(ctx, &mut self.store)
    }

    /// Loads INI settings from `path` into `self.store` and immediately applies
    /// matching entries to existing windows in `ctx`.
    ///
    /// Returns the number of `[Window]` sections parsed.
    #[inline]
    pub fn load_from_disk(&mut self, ctx: &mut Context, path: &Path) -> io::Result<usize> {
        load_ini_settings_from_disk(ctx, &mut self.store, path)
    }

    /// Captures all save-eligible windows from `ctx`, writes the serialized INI
    /// to `path`, and clears the dirty flag and debounce timer.
    #[inline]
    pub fn save_to_disk(&mut self, ctx: &Context, path: &Path) -> io::Result<()> {
        save_ini_settings_to_disk(ctx, &mut self.store, path)
    }
}

/// Exports every save-eligible window in `ctx` (non-child windows without
/// `NO_SAVED_SETTINGS`, `POPUP`, `TOOLTIP`, or `CHILD_MENU` flags, and with a
/// non-empty name) as a Dear ImGui-compatible INI string containing `Pos`,
/// `Size`, and `Collapsed`.
pub fn save_context_ini_to_string(ctx: &Context) -> String {
    let mut store = WindowSettingsStore::new();
    let mut out = String::new();
    save_ini_settings_to_memory(ctx, &mut store, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::Window;
    use crate::types::{Cond, Vec2, WindowFlags, WindowIdx, hash_str};

    fn make_window(
        idx: usize,
        name: &str,
        pos: Vec2,
        size: Vec2,
        size_full: Vec2,
        collapsed: bool,
        flags: WindowFlags,
    ) -> Window {
        let mut win = Window::new(WindowIdx(idx), hash_str(name.as_bytes(), 0), name, idx);
        win.pos = pos;
        win.size = size;
        win.size_full = size_full;
        win.collapsed = collapsed;
        win.flags = flags;
        win
    }

    #[test]
    fn save_and_load_context_roundtrip_multiple_windows() {
        let mut ctx = Context::new();
        ctx.windows.push(make_window(
            0,
            "Inspector",
            Vec2::new(120.8, 45.3),
            Vec2::new(320.0, 24.0),
            Vec2::new(320.0, 640.0),
            true,
            WindowFlags::NONE,
        ));
        ctx.windows.push(make_window(
            1,
            "Viewport",
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::new(1280.0, 720.0),
            false,
            WindowFlags::NONE,
        ));
        ctx.windows.push(make_window(
            2,
            "Title###StableId",
            Vec2::new(-40.0, 18.0),
            Vec2::new(260.0, 180.0),
            Vec2::new(260.0, 180.0),
            false,
            WindowFlags::NONE,
        ));

        let ini = save_context_ini_to_string(&ctx);
        assert_eq!(
            ini,
            "\
[Window][Inspector]
Pos=120,45
Size=320,640
Collapsed=1

[Window][Viewport]
Pos=0,0
Size=1280,720
Collapsed=0

[Window][Title###StableId]
Pos=-40,18
Size=260,180
Collapsed=0
"
        );

        // Mutate live windows so we verify load restores every persisted field.
        for win in &mut ctx.windows {
            win.pos = Vec2::new(999.0, 999.0);
            win.size = Vec2::new(10.0, 10.0);
            win.size_full = Vec2::new(10.0, 10.0);
            win.collapsed = !win.collapsed;
            win.auto_fit_frames_x = 2;
            win.auto_fit_frames_y = 2;
            win.set_window_pos_allow_flags |= Cond::FIRST_USE_EVER;
            win.set_window_size_allow_flags |= Cond::FIRST_USE_EVER;
            win.set_window_collapsed_allow_flags |= Cond::FIRST_USE_EVER;
        }

        let mut persistence = IniPersistence::new();
        let parsed = persistence.load_context_ini_from_str(&mut ctx, &ini);
        assert_eq!(parsed, 3);
        assert_eq!(persistence.len(), 3);
        assert!(!persistence.has_pending());
        assert_eq!(persistence.pending_count(), 0);

        let insp = &ctx.windows[0];
        assert_eq!(insp.pos, Vec2::new(120.0, 45.0));
        assert_eq!(insp.size, Vec2::new(320.0, 640.0));
        assert_eq!(insp.size_full, Vec2::new(320.0, 640.0));
        assert!(insp.collapsed);
        assert_eq!(insp.auto_fit_frames_x, 0);
        assert_eq!(insp.auto_fit_frames_y, 0);
        assert!(!insp.set_window_pos_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(!insp.set_window_size_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(
            !insp
                .set_window_collapsed_allow_flags
                .contains(Cond::FIRST_USE_EVER)
        );

        let vp = &ctx.windows[1];
        assert_eq!(vp.pos, Vec2::ZERO);
        assert_eq!(vp.size, Vec2::new(1280.0, 720.0));
        assert_eq!(vp.size_full, Vec2::new(1280.0, 720.0));
        assert!(!vp.collapsed);

        let stable = &ctx.windows[2];
        assert_eq!(stable.pos, Vec2::new(-40.0, 18.0));
        assert_eq!(stable.size, Vec2::new(260.0, 180.0));
        assert_eq!(stable.size_full, Vec2::new(260.0, 180.0));
        assert!(!stable.collapsed);

        // Subsequent pending pass is a no-op once every entry has been applied.
        assert_eq!(persistence.apply_pending_to_context(&mut ctx), 0);
    }

    #[test]
    fn save_context_skips_child_no_saved_settings_and_ephemeral_windows() {
        let mut ctx = Context::new();
        ctx.windows.push(make_window(
            0,
            "Saved",
            Vec2::new(10.0, 20.0),
            Vec2::new(200.0, 150.0),
            Vec2::new(200.0, 150.0),
            false,
            WindowFlags::NONE,
        ));
        ctx.windows.push(make_window(
            1,
            "Child",
            Vec2::new(1.0, 2.0),
            Vec2::new(50.0, 50.0),
            Vec2::new(50.0, 50.0),
            false,
            WindowFlags::CHILD_WINDOW,
        ));
        ctx.windows.push(make_window(
            2,
            "NoSave",
            Vec2::new(3.0, 4.0),
            Vec2::new(60.0, 60.0),
            Vec2::new(60.0, 60.0),
            false,
            WindowFlags::NO_SAVED_SETTINGS,
        ));
        ctx.windows.push(make_window(
            3,
            "Popup",
            Vec2::new(5.0, 6.0),
            Vec2::new(70.0, 70.0),
            Vec2::new(70.0, 70.0),
            false,
            WindowFlags::POPUP,
        ));
        ctx.windows.push(make_window(
            4,
            "Tooltip",
            Vec2::new(7.0, 8.0),
            Vec2::new(80.0, 80.0),
            Vec2::new(80.0, 80.0),
            false,
            WindowFlags::TOOLTIP,
        ));
        ctx.windows.push(make_window(
            5,
            "Menu",
            Vec2::new(9.0, 10.0),
            Vec2::new(90.0, 90.0),
            Vec2::new(90.0, 90.0),
            false,
            WindowFlags::CHILD_MENU,
        ));
        ctx.windows.push(make_window(
            6,
            "",
            Vec2::new(11.0, 12.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(100.0, 100.0),
            false,
            WindowFlags::NONE,
        ));

        let ini = save_context_ini_to_string(&ctx);
        assert_eq!(ini, "[Window][Saved]\nPos=10,20\nSize=200,150\nCollapsed=0\n");
    }

    #[test]
    fn apply_pending_to_windows_created_later() {
        let ini = "\
[Window][Existing]
Pos=15,25
Size=300,200
Collapsed=0

[Window][LateCreated]
Pos=400,120
Size=512,384
Collapsed=1

[Window][OldName###Panel]
Pos=64,96
Size=220,330
Collapsed=0
";

        let mut ctx = Context::new();
        ctx.windows.push(make_window(
            0,
            "Existing",
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::ZERO,
            true,
            WindowFlags::NONE,
        ));

        let mut persistence = IniPersistence::new();
        let parsed = persistence.load_context_ini_from_str(&mut ctx, ini);
        assert_eq!(parsed, 3);
        assert_eq!(ctx.windows[0].pos, Vec2::new(15.0, 25.0));
        assert_eq!(ctx.windows[0].size_full, Vec2::new(300.0, 200.0));
        assert!(!ctx.windows[0].collapsed);
        assert_eq!(persistence.pending_count(), 2);
        assert!(persistence.has_pending());

        // Later frames create the remaining windows (one renamed with same ### ID).
        ctx.windows.push(make_window(
            1,
            "LateCreated",
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::ZERO,
            false,
            WindowFlags::NONE,
        ));
        ctx.windows.push(make_window(
            2,
            "NewName###Panel",
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::ZERO,
            true,
            WindowFlags::NONE,
        ));

        let applied = persistence.apply_pending_to_context(&mut ctx);
        assert_eq!(applied, 2);
        assert_eq!(persistence.pending_count(), 0);
        assert!(!persistence.has_pending());

        let late = &ctx.windows[1];
        assert_eq!(late.pos, Vec2::new(400.0, 120.0));
        assert_eq!(late.size, Vec2::new(512.0, 384.0));
        assert_eq!(late.size_full, Vec2::new(512.0, 384.0));
        assert!(late.collapsed);
        assert!(!late.set_window_pos_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(!late.set_window_size_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(
            !late
                .set_window_collapsed_allow_flags
                .contains(Cond::FIRST_USE_EVER)
        );

        let renamed = &ctx.windows[2];
        assert_eq!(renamed.pos, Vec2::new(64.0, 96.0));
        assert_eq!(renamed.size, Vec2::new(220.0, 330.0));
        assert_eq!(renamed.size_full, Vec2::new(220.0, 330.0));
        assert!(!renamed.collapsed);

        assert_eq!(persistence.apply_pending_to_context(&mut ctx), 0);
    }

    #[test]
    fn partial_ini_and_unknown_sections_preserve_unset_fields() {
        let ini = "\
; header comment
[Table][0x1234,2]
Column 0 Width=100

[Window][Partial]
Pos=77,88
Collapsed=1
";

        let mut ctx = Context::new();
        ctx.windows.push(make_window(
            0,
            "Partial",
            Vec2::new(5.0, 6.0),
            Vec2::new(300.0, 200.0),
            Vec2::new(300.0, 200.0),
            false,
            WindowFlags::NONE,
        ));

        let mut persistence = IniPersistence::new();
        assert_eq!(persistence.load_context_ini_from_str(&mut ctx, ini), 1);

        let win = &ctx.windows[0];
        assert_eq!(win.pos, Vec2::new(77.0, 88.0));
        assert_eq!(win.size, Vec2::new(300.0, 200.0));
        assert_eq!(win.size_full, Vec2::new(300.0, 200.0));
        assert!(win.collapsed);
        assert!(!win.set_window_pos_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(win.set_window_size_allow_flags.contains(Cond::FIRST_USE_EVER));
        assert!(
            !win.set_window_collapsed_allow_flags
                .contains(Cond::FIRST_USE_EVER)
        );
    }

    #[test]
    fn persistence_preserves_pending_entries_across_save_and_handles_dirty_timer() {
        let mut ctx = Context::new();
        let mut persistence = IniPersistence::with_saving_rate(3.0);

        let loaded = persistence.load_context_ini_from_str(
            &mut ctx,
            "[Window][Unborn]\nPos=11,22\nSize=333,444\nCollapsed=1\n",
        );
        assert_eq!(loaded, 1);
        assert_eq!(persistence.pending_count(), 1);

        ctx.windows.push(make_window(
            0,
            "Live",
            Vec2::new(50.0, 60.0),
            Vec2::new(200.0, 100.0),
            Vec2::new(200.0, 100.0),
            false,
            WindowFlags::NONE,
        ));

        let saved = persistence.save_to_string(&ctx);
        assert_eq!(
            saved,
            "\
[Window][Unborn]
Pos=11,22
Size=333,444
Collapsed=1

[Window][Live]
Pos=50,60
Size=200,100
Collapsed=0
"
        );
        assert_eq!(persistence.pending_count(), 1);

        assert!(!persistence.is_dirty());
        assert!(!persistence.tick(1.0));
        persistence.mark_dirty();
        assert!(persistence.is_dirty());
        assert!(!persistence.tick(1.5));
        assert!(persistence.is_dirty());
        assert!(persistence.tick(2.0));
        assert!(!persistence.is_dirty());

        persistence.clear();
        assert!(persistence.is_empty());
        assert!(!persistence.has_pending());
    }

    #[test]
    fn empty_context_and_empty_ini_are_noops() {
        let mut ctx = Context::new();
        assert_eq!(save_context_ini_to_string(&ctx), "");

        let mut persistence = IniPersistence::new();
        assert!(persistence.is_empty());
        assert_eq!(persistence.load_context_ini_from_str(&mut ctx, ""), 0);
        assert_eq!(persistence.apply_pending_to_context(&mut ctx), 0);
        assert!(persistence.is_empty());
    }
}
