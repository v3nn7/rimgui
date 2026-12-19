// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Helpers for resolving, loading, atomically saving, and auto-saving RimGui
//! layout `.ini` files using only the Rust standard library.

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Default filename used to persist RimGui window/dock layout state.
pub const DEFAULT_INI_FILENAME: &str = "rimgui.ini";

/// Default delay (in seconds) between marking state dirty and flushing to disk.
pub const DEFAULT_AUTOSAVE_INTERVAL_SECS: f32 = 5.0;

/// Resolves a per-application path for [`DEFAULT_INI_FILENAME`].
///
/// Uses platform conventions when the corresponding environment variables are
/// present:
/// - Windows: `%APPDATA%\<app>\rimgui.ini` (fallback: `%LOCALAPPDATA%`)
/// - macOS: `$HOME/Library/Application Support/<app>/rimgui.ini`
/// - Other platforms: `$XDG_CONFIG_HOME/<app>/rimgui.ini` (fallback: `$HOME/.config`)
///
/// Falls back to `./rimgui.ini` if no platform config directory is available.
/// `app_name` is sanitized so invalid filename characters and path separators
/// cannot escape the configuration directory.
pub fn resolve_ini_path(app_name: &str) -> PathBuf {
    let app_dir = sanitize_app_name(app_name);
    let base = platform_config_dir();
    match base {
        Some(dir) => dir.join(app_dir).join(DEFAULT_INI_FILENAME),
        None => PathBuf::from(DEFAULT_INI_FILENAME),
    }
}

/// Reads an `.ini` file from `path` as UTF-8, returning `None` if it does not
/// exist, cannot be read, or contains invalid UTF-8.
pub fn load_ini_file(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

/// Writes `contents` to `path` via a sibling `.tmp` file and rename.
///
/// Parent directories are created automatically when `path` has a non-empty
/// parent. On platforms (notably Windows) where renaming onto an existing file
/// can fail, falls back to copying the temp file over `path` before removing
/// the temporary file.
pub fn save_ini_file_atomic(path: &Path, contents: &str) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "ini path must not be empty",
        ));
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let tmp_path = temp_path_for(path);

    let write_result = (|| -> io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(contents.as_bytes())?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(rename_err) = fs::rename(&tmp_path, path) {
        // On Windows, `rename` may fail when replacing an existing file or if
        // another handle briefly inspects it. Fall back to overwriting via copy.
        if let Err(copy_err) = fs::copy(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(io::Error::new(
                copy_err.kind(),
                format!(
                    "atomic rename failed ({rename_err}); fallback copy failed ({copy_err})"
                ),
            ));
        }
        let _ = fs::remove_file(&tmp_path);
    }

    Ok(())
}

/// Periodic flush timer for debouncing `.ini` writes.
///
/// Calling [`IniAutoSaver::mark_dirty`] starts the countdown only when moving
/// from clean to dirty, so continuous edits (e.g. dragging a window border)
/// still flush once every `interval_secs` instead of starving forever.
#[derive(Copy, Clone, Debug)]
pub struct IniAutoSaver {
    interval_secs: f32,
    elapsed: f32,
    dirty: bool,
}

impl Default for IniAutoSaver {
    fn default() -> Self {
        Self::new(DEFAULT_AUTOSAVE_INTERVAL_SECS)
    }
}

impl IniAutoSaver {
    /// Creates a new auto-saver with the given flush interval in seconds.
    /// Non-finite values fall back to [`DEFAULT_AUTOSAVE_INTERVAL_SECS`], and
    /// negative values are clamped to `0.0`.
    pub fn new(interval_secs: f32) -> Self {
        Self {
            interval_secs: normalize_interval(interval_secs),
            elapsed: 0.0,
            dirty: false,
        }
    }

    /// Marks the persisted `.ini` data as modified and needing a flush.
    pub fn mark_dirty(&mut self) {
        if !self.dirty {
            self.dirty = true;
            self.elapsed = 0.0;
        }
    }

    /// Advances the timer by `dt` seconds and returns `true` when it is time
    /// to write the `.ini` file to disk.
    ///
    /// When `true` is returned, the dirty flag and elapsed timer are reset.
    pub fn tick(&mut self, dt: f32) -> bool {
        if !self.dirty {
            return false;
        }
        if dt.is_finite() && dt > 0.0 {
            self.elapsed += dt;
        }
        if self.elapsed >= self.interval_secs {
            self.dirty = false;
            self.elapsed = 0.0;
            true
        } else {
            false
        }
    }

    /// Clears the pending dirty state and resets the elapsed timer (e.g. after
    /// an explicit save on exit).
    pub fn clear(&mut self) {
        self.dirty = false;
        self.elapsed = 0.0;
    }

    /// Returns `true` if changes are waiting to be flushed.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns the configured flush interval in seconds.
    #[inline]
    pub fn interval_secs(&self) -> f32 {
        self.interval_secs
    }

    /// Updates the flush interval in seconds.
    pub fn set_interval_secs(&mut self, interval_secs: f32) {
        self.interval_secs = normalize_interval(interval_secs);
    }

    /// Returns seconds elapsed since the auto-saver became dirty.
    #[inline]
    pub fn elapsed_secs(&self) -> f32 {
        self.elapsed
    }
}

fn normalize_interval(interval_secs: f32) -> f32 {
    if interval_secs.is_finite() {
        interval_secs.max(0.0)
    } else {
        DEFAULT_AUTOSAVE_INTERVAL_SECS
    }
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    PathBuf::from(tmp)
}

fn sanitize_app_name(app_name: &str) -> String {
    let mut out = String::with_capacity(app_name.len());
    let mut prev_underscore = false;

    for ch in app_name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            out.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }

    while out.ends_with('_') {
        out.pop();
    }

    if out.is_empty() {
        String::from("rimgui")
    } else {
        out
    }
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
}

fn platform_config_dir() -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        non_empty_env_path("APPDATA").or_else(|| non_empty_env_path("LOCALAPPDATA"))
    } else if cfg!(target_os = "macos") {
        non_empty_env_path("HOME").map(|home| home.join("Library").join("Application Support"))
    } else {
        non_empty_env_path("XDG_CONFIG_HOME")
            .or_else(|| non_empty_env_path("HOME").map(|home| home.join(".config")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = env::temp_dir().join(format!(
                "rimgui_ini_test_{label}_{}_{}_{}",
                std::process::id(),
                nanos,
                seq
            ));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn default_filename_is_rimgui_ini() {
        assert_eq!(DEFAULT_INI_FILENAME, "rimgui.ini");
    }

    #[test]
    fn resolve_ini_path_ends_with_default_filename_and_sanitizes() {
        let normal = resolve_ini_path("MyGameEditor");
        assert_eq!(
            normal.file_name().and_then(|s| s.to_str()),
            Some(DEFAULT_INI_FILENAME)
        );

        let sanitized = resolve_ini_path("../My App: Test?");
        assert_eq!(
            sanitized.file_name().and_then(|s| s.to_str()),
            Some(DEFAULT_INI_FILENAME)
        );
        assert_eq!(sanitize_app_name("../My App: Test?"), "My_App_Test");
        assert_eq!(sanitize_app_name("   ///   "), "rimgui");
        assert_eq!(sanitize_app_name("rimgui-editor_v2"), "rimgui-editor_v2");
    }

    #[test]
    fn load_missing_file_returns_none() {
        let temp = TempDirGuard::new("missing");
        let path = temp.path().join("does_not_exist.ini");
        assert_eq!(load_ini_file(&path), None);
    }

    #[test]
    fn save_load_and_overwrite_atomic() {
        let temp = TempDirGuard::new("atomic");
        let path = temp.path().join("nested").join("cfg").join(DEFAULT_INI_FILENAME);
        let tmp_path = temp_path_for(&path);

        let first = "[Window][Inspector]\nPos=120,80\nSize=320,640\n";
        save_ini_file_atomic(&path, first).expect("initial save");
        assert!(!tmp_path.exists(), "temp file should be cleaned up");
        assert_eq!(load_ini_file(&path).as_deref(), Some(first));

        // Overwrite with shorter content to verify no trailing stale bytes.
        let second = "[Window][Log]\nPos=0,0\n";
        save_ini_file_atomic(&path, second).expect("overwrite shorter");
        assert!(!tmp_path.exists(), "temp file should be cleaned up");
        assert_eq!(load_ini_file(&path).as_deref(), Some(second));

        // Overwrite with longer UTF-8 content.
        let third = "[Window][Scène]\nPos=42,99\nSize=800,600\nCollapsed=0\n";
        save_ini_file_atomic(&path, third).expect("overwrite utf8");
        assert!(!tmp_path.exists(), "temp file should be cleaned up");
        assert_eq!(load_ini_file(&path).as_deref(), Some(third));
    }

    #[test]
    fn save_rejects_empty_path() {
        let err = save_ini_file_atomic(Path::new(""), "data").expect_err("empty path fails");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn autosaver_debounces_and_resets_after_flush() {
        let mut saver = IniAutoSaver::new(5.0);
        assert!(!saver.is_dirty());
        assert!(!saver.tick(10.0));

        saver.mark_dirty();
        assert!(saver.is_dirty());
        assert!(!saver.tick(2.0));
        // Repeated mark_dirty while dirty must not reset elapsed timer.
        saver.mark_dirty();
        assert!((saver.elapsed_secs() - 2.0).abs() < 1e-6);
        assert!(!saver.tick(2.5));
        assert!(saver.tick(0.5));
        assert!(!saver.is_dirty());
        assert_eq!(saver.elapsed_secs(), 0.0);
        assert!(!saver.tick(10.0));
    }

    #[test]
    fn autosaver_handles_zero_clear_and_non_finite_values() {
        let mut immediate = IniAutoSaver::new(-3.0);
        assert_eq!(immediate.interval_secs(), 0.0);
        immediate.mark_dirty();
        assert!(immediate.tick(0.0));

        let mut safe = IniAutoSaver::new(f32::NAN);
        assert_eq!(safe.interval_secs(), DEFAULT_AUTOSAVE_INTERVAL_SECS);
        safe.mark_dirty();
        assert!(!safe.tick(-1.0));
        assert!(!safe.tick(f32::NAN));
        assert!(!safe.tick(f32::INFINITY));
        assert_eq!(safe.elapsed_secs(), 0.0);
        safe.clear();
        assert!(!safe.is_dirty());
    }
}
