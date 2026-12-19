// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure input-translation helpers bridging `winit` IME composition, clipboard
//! shortcuts, and keyboard navigation keys to [`rimgui::Context`].
//!
//! All types and functions in this module are pure and do not require an OS
//! window or event loop, so they can be exercised directly in unit tests.

use rimgui::{Context, Key};
use winit::event::{ElementState, Ime};
use winit::keyboard::KeyCode;

/// Result of applying a [`winit::event::Ime`] event to [`ImeState`] and [`Context`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ImeAction {
    /// IME input was enabled by the platform.
    Enabled,
    /// Preedit composition text or cursor selection changed.
    ///
    /// No characters are committed to [`Context::io`] yet.
    PreeditChanged {
        /// Whether the preedit buffer is currently non-empty.
        has_text: bool,
    },
    /// Final composed text was committed and forwarded to [`Context::add_input_character`].
    Committed {
        /// Number of non-control Unicode scalar values queued on [`Context`].
        char_count: usize,
    },
    /// IME input was disabled and any active preedit buffer was cleared.
    Disabled,
}

/// Tracks active IME composition state between `winit` events so platforms can
/// suppress duplicate text events while composing and render preedit overlays.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImeState {
    enabled: bool,
    preedit_text: String,
    preedit_cursor: Option<(usize, usize)>,
}

impl ImeState {
    /// Creates a new idle [`ImeState`] with composition disabled.
    #[inline]
    pub const fn new() -> Self {
        Self {
            enabled: false,
            preedit_text: String::new(),
            preedit_cursor: None,
        }
    }

    /// Returns whether the platform currently reports IME as enabled.
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns whether there is active, non-empty preedit composition text.
    #[inline]
    pub fn has_preedit(&self) -> bool {
        !self.preedit_text.is_empty()
    }

    /// Returns `true` when IME is enabled and currently composing preedit text.
    ///
    /// Callers can use this to suppress fallback `KeyboardInput::text` delivery
    /// while a composition session is active.
    #[inline]
    pub fn should_suppress_keyboard_text(&self) -> bool {
        self.enabled && !self.preedit_text.is_empty()
    }

    /// Returns the current uncommitted preedit string.
    #[inline]
    pub fn preedit_text(&self) -> &str {
        self.preedit_text.as_str()
    }

    /// Returns the current preedit cursor byte range `(start, end)`, if provided
    /// by the IME backend.
    #[inline]
    pub const fn preedit_cursor(&self) -> Option<(usize, usize)> {
        self.preedit_cursor
    }

    /// Clears the active preedit buffer and cursor without disabling IME.
    #[inline]
    pub fn clear_preedit(&mut self) {
        self.preedit_text.clear();
        self.preedit_cursor = None;
    }

    /// Resets IME state completely (disabled, empty preedit, no cursor).
    #[inline]
    pub fn reset(&mut self) {
        self.enabled = false;
        self.clear_preedit();
    }

    /// Translates a [`winit::event::Ime`] event, updates this composition state,
    /// and forwards any committed non-control characters to `ctx`.
    pub fn handle_ime(&mut self, ctx: &mut Context, ime: &Ime) -> ImeAction {
        match ime {
            Ime::Enabled => {
                self.enabled = true;
                ImeAction::Enabled
            }
            Ime::Preedit(text, cursor) => {
                self.enabled = true;
                self.preedit_text.clear();
                self.preedit_text.push_str(text);
                self.preedit_cursor = *cursor;
                ImeAction::PreeditChanged {
                    has_text: !self.preedit_text.is_empty(),
                }
            }
            Ime::Commit(text) => {
                self.clear_preedit();
                let mut char_count = 0usize;
                for ch in text.chars() {
                    if !ch.is_control() {
                        ctx.add_input_character(ch);
                        char_count += 1;
                    }
                }
                ImeAction::Committed { char_count }
            }
            Ime::Disabled => {
                self.reset();
                ImeAction::Disabled
            }
        }
    }
}

/// Convenience free function delegating to [`ImeState::handle_ime`].
#[inline]
pub fn translate_ime_event(state: &mut ImeState, ctx: &mut Context, ime: &Ime) -> ImeAction {
    state.handle_ime(ctx, ime)
}

/// Standard clipboard / selection editing shortcuts (`Ctrl+C/V/X/A`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ClipboardShortcut {
    /// Copy selection to clipboard (`Ctrl+C`).
    Copy,
    /// Paste clipboard text (`Ctrl+V`).
    Paste,
    /// Cut selection to clipboard (`Ctrl+X`).
    Cut,
    /// Select all text (`Ctrl+A`).
    SelectAll,
}

impl ClipboardShortcut {
    /// Returns the corresponding [`rimgui::Key`] for this shortcut.
    #[inline]
    pub const fn key(self) -> Key {
        match self {
            Self::Copy => Key::C,
            Self::Paste => Key::V,
            Self::Cut => Key::X,
            Self::SelectAll => Key::A,
        }
    }
}

/// Maps a physical [`KeyCode`] and modifier flags to a [`ClipboardShortcut`].
///
/// Requires `ctrl && !shift && !alt` so unrelated chords (such as
/// `Ctrl+Shift+C` or `AltGr` sequences) are not treated as clipboard actions.
#[inline]
pub fn map_clipboard_shortcut(
    code: KeyCode,
    ctrl: bool,
    shift: bool,
    alt: bool,
) -> Option<ClipboardShortcut> {
    if !ctrl || shift || alt {
        return None;
    }
    match code {
        KeyCode::KeyC => Some(ClipboardShortcut::Copy),
        KeyCode::KeyV => Some(ClipboardShortcut::Paste),
        KeyCode::KeyX => Some(ClipboardShortcut::Cut),
        KeyCode::KeyA => Some(ClipboardShortcut::SelectAll),
        _ => None,
    }
}

/// Detects a [`ClipboardShortcut`] using the modifier state currently stored in
/// `ctx.io`.
#[inline]
pub fn detect_clipboard_shortcut(ctx: &Context, code: KeyCode) -> Option<ClipboardShortcut> {
    map_clipboard_shortcut(code, ctx.io.key_ctrl, ctx.io.key_shift, ctx.io.key_alt)
}

/// Forwards a clipboard shortcut key event to `ctx` when `code` matches
/// `Ctrl+C/V/X/A`.
///
/// Returns `Some(shortcut)` only on key press (`ElementState::Pressed`).
pub fn dispatch_clipboard_shortcut(
    ctx: &mut Context,
    code: KeyCode,
    state: ElementState,
) -> Option<ClipboardShortcut> {
    let shortcut = detect_clipboard_shortcut(ctx, code)?;
    let down = state == ElementState::Pressed;
    ctx.add_key_event(shortcut.key(), down);
    down.then_some(shortcut)
}

/// High-level keyboard navigation actions corresponding to Dear ImGui's
/// keyboard navigation keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NavAction {
    MoveLeft,
    MoveRight,
    MoveUp,
    MoveDown,
    /// Move focus forward (`Tab`).
    FocusNext,
    /// Move focus backward (`Shift+Tab`).
    FocusPrev,
    /// Activate the focused item (`Enter`, `NumpadEnter`, or `Space`).
    Activate,
    /// Cancel/close the active popup or clear focus (`Escape`).
    Cancel,
    PageUp,
    PageDown,
    Home,
    End,
}

impl NavAction {
    /// Returns the primary [`rimgui::Key`] associated with this navigation action.
    #[inline]
    pub const fn key(self) -> Key {
        match self {
            Self::MoveLeft => Key::LeftArrow,
            Self::MoveRight => Key::RightArrow,
            Self::MoveUp => Key::UpArrow,
            Self::MoveDown => Key::DownArrow,
            Self::FocusNext | Self::FocusPrev => Key::Tab,
            Self::Activate => Key::Enter,
            Self::Cancel => Key::Escape,
            Self::PageUp => Key::PageUp,
            Self::PageDown => Key::PageDown,
            Self::Home => Key::Home,
            Self::End => Key::End,
        }
    }
}

/// Maps a `winit` navigation [`KeyCode`] to its corresponding [`rimgui::Key`].
///
/// Covers Arrows, Tab, Enter, NumpadEnter, Space, Escape, PageUp, PageDown,
/// Home, and End.
#[inline]
pub fn map_nav_key_to_rimgui_key(code: KeyCode) -> Option<Key> {
    Some(match code {
        KeyCode::ArrowLeft => Key::LeftArrow,
        KeyCode::ArrowRight => Key::RightArrow,
        KeyCode::ArrowUp => Key::UpArrow,
        KeyCode::ArrowDown => Key::DownArrow,
        KeyCode::Tab => Key::Tab,
        KeyCode::Enter => Key::Enter,
        KeyCode::NumpadEnter => Key::KeyPadEnter,
        KeyCode::Space => Key::Space,
        KeyCode::Escape => Key::Escape,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        _ => return None,
    })
}

/// Maps a `winit` physical [`KeyCode`] and modifier flags to a [`NavAction`].
///
/// Returns `None` when `ctrl` or `alt` is held so chords like `Ctrl+Tab` and
/// `Alt+Tab` are not interpreted as intra-window focus navigation (matching
/// `rimgui::Context`'s own `Tab` check).
#[inline]
pub fn map_nav_key_code(
    code: KeyCode,
    shift: bool,
    ctrl: bool,
    alt: bool,
) -> Option<NavAction> {
    if ctrl || alt {
        return None;
    }
    Some(match code {
        KeyCode::ArrowLeft => NavAction::MoveLeft,
        KeyCode::ArrowRight => NavAction::MoveRight,
        KeyCode::ArrowUp => NavAction::MoveUp,
        KeyCode::ArrowDown => NavAction::MoveDown,
        KeyCode::Tab => {
            if shift {
                NavAction::FocusPrev
            } else {
                NavAction::FocusNext
            }
        }
        KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Space => NavAction::Activate,
        KeyCode::Escape => NavAction::Cancel,
        KeyCode::PageUp => NavAction::PageUp,
        KeyCode::PageDown => NavAction::PageDown,
        KeyCode::Home => NavAction::Home,
        KeyCode::End => NavAction::End,
        _ => return None,
    })
}

/// Forwards a navigation key event to `ctx` and returns the resolved
/// [`NavAction`] on key press (`ElementState::Pressed`).
pub fn apply_nav_key_event(
    ctx: &mut Context,
    code: KeyCode,
    state: ElementState,
) -> Option<NavAction> {
    let key = map_nav_key_to_rimgui_key(code)?;
    let down = state == ElementState::Pressed;
    ctx.add_key_event(key, down);
    if !down {
        return None;
    }
    map_nav_key_code(code, ctx.io.key_shift, ctx.io.key_ctrl, ctx.io.key_alt)
}

/// Combined classification returned by [`NavImeBridge::handle_key_event`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KeyBridgeOutcome {
    /// Matched a clipboard/selection shortcut (`Ctrl+C/V/X/A`).
    Clipboard(ClipboardShortcut),
    /// Matched a keyboard navigation key.
    Nav(NavAction),
    /// Key was released or did not match a clipboard/navigation action.
    None,
}

/// Stateful bridge combining [`ImeState`] with clipboard shortcut and
/// navigation key translation helpers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NavImeBridge {
    pub ime: ImeState,
}

impl NavImeBridge {
    /// Creates a new [`NavImeBridge`] with idle IME state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ime: ImeState::new(),
        }
    }

    /// Processes a [`winit::event::Ime`] event and updates `ctx` and `self.ime`.
    #[inline]
    pub fn handle_ime(&mut self, ctx: &mut Context, ime: &Ime) -> ImeAction {
        self.ime.handle_ime(ctx, ime)
    }

    /// Translates a clipboard shortcut or navigation key press into `ctx` events.
    pub fn handle_key_event(
        &mut self,
        ctx: &mut Context,
        code: KeyCode,
        state: ElementState,
    ) -> KeyBridgeOutcome {
        if let Some(shortcut) = dispatch_clipboard_shortcut(ctx, code, state) {
            return KeyBridgeOutcome::Clipboard(shortcut);
        }
        if let Some(action) = apply_nav_key_event(ctx, code, state) {
            return KeyBridgeOutcome::Nav(action);
        }
        KeyBridgeOutcome::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ime_lifecycle_enabled_preedit_commit_disabled() {
        let mut ctx = Context::new();
        let mut ime = ImeState::new();
        assert!(!ime.is_enabled());
        assert!(!ime.has_preedit());
        assert!(!ime.should_suppress_keyboard_text());

        assert_eq!(ime.handle_ime(&mut ctx, &Ime::Enabled), ImeAction::Enabled);
        assert!(ime.is_enabled());
        assert!(!ime.has_preedit());
        assert!(!ime.should_suppress_keyboard_text());

        let preedit = Ime::Preedit(String::from("nihao"), Some((0, 5)));
        assert_eq!(
            ime.handle_ime(&mut ctx, &preedit),
            ImeAction::PreeditChanged { has_text: true }
        );
        assert_eq!(ime.preedit_text(), "nihao");
        assert_eq!(ime.preedit_cursor(), Some((0, 5)));
        assert!(ime.should_suppress_keyboard_text());

        // Preedit must not queue characters into Context.
        ctx.new_frame();
        assert!(ctx.io.input_queue_characters.is_empty());
        ctx.end_frame();

        let commit = Ime::Commit(String::from("你好\n\t!"));
        assert_eq!(
            translate_ime_event(&mut ime, &mut ctx, &commit),
            ImeAction::Committed { char_count: 3 }
        );
        assert!(!ime.has_preedit());
        assert_eq!(ime.preedit_cursor(), None);
        assert!(!ime.should_suppress_keyboard_text());
        assert!(ime.is_enabled());

        ctx.new_frame();
        assert_eq!(ctx.io.input_queue_characters, vec!['你', '好', '!']);
        ctx.end_frame();

        assert_eq!(ime.handle_ime(&mut ctx, &Ime::Disabled), ImeAction::Disabled);
        assert!(!ime.is_enabled());
        assert!(!ime.has_preedit());
    }

    #[test]
    fn ime_empty_preedit_and_disabled_clears_state() {
        let mut ctx = Context::new();
        let mut ime = ImeState::new();

        // Preedit without prior Enabled still enables state defensively.
        assert_eq!(
            ime.handle_ime(&mut ctx, &Ime::Preedit(String::from("a"), Some((1, 1)))),
            ImeAction::PreeditChanged { has_text: true }
        );
        assert!(ime.is_enabled());
        assert!(ime.has_preedit());

        // Empty preedit clears active text and stops suppressing keyboard text.
        assert_eq!(
            ime.handle_ime(&mut ctx, &Ime::Preedit(String::new(), None)),
            ImeAction::PreeditChanged { has_text: false }
        );
        assert!(!ime.has_preedit());
        assert!(!ime.should_suppress_keyboard_text());
        assert_eq!(ime.preedit_cursor(), None);

        // Disabled clears any lingering preedit.
        ime.handle_ime(&mut ctx, &Ime::Preedit(String::from("x"), Some((0, 1))));
        assert_eq!(ime.handle_ime(&mut ctx, &Ime::Disabled), ImeAction::Disabled);
        assert!(!ime.is_enabled());
        assert_eq!(ime.preedit_text(), "");
        assert_eq!(ime.preedit_cursor(), None);
    }

    #[test]
    fn clipboard_shortcuts_require_ctrl_only() {
        assert_eq!(
            map_clipboard_shortcut(KeyCode::KeyC, true, false, false),
            Some(ClipboardShortcut::Copy)
        );
        assert_eq!(
            map_clipboard_shortcut(KeyCode::KeyV, true, false, false),
            Some(ClipboardShortcut::Paste)
        );
        assert_eq!(
            map_clipboard_shortcut(KeyCode::KeyX, true, false, false),
            Some(ClipboardShortcut::Cut)
        );
        assert_eq!(
            map_clipboard_shortcut(KeyCode::KeyA, true, false, false),
            Some(ClipboardShortcut::SelectAll)
        );

        assert_eq!(ClipboardShortcut::Copy.key(), Key::C);
        assert_eq!(ClipboardShortcut::Paste.key(), Key::V);
        assert_eq!(ClipboardShortcut::Cut.key(), Key::X);
        assert_eq!(ClipboardShortcut::SelectAll.key(), Key::A);

        // Missing Ctrl or extra modifiers should not match.
        assert_eq!(map_clipboard_shortcut(KeyCode::KeyC, false, false, false), None);
        assert_eq!(map_clipboard_shortcut(KeyCode::KeyC, true, true, false), None);
        assert_eq!(map_clipboard_shortcut(KeyCode::KeyV, true, false, true), None);
        assert_eq!(map_clipboard_shortcut(KeyCode::KeyZ, true, false, false), None);
    }

    #[test]
    fn dispatch_clipboard_shortcut_queues_key_events_on_press_and_release() {
        let mut ctx = Context::new();
        ctx.io.key_ctrl = true;

        assert_eq!(
            dispatch_clipboard_shortcut(&mut ctx, KeyCode::KeyV, ElementState::Pressed),
            Some(ClipboardShortcut::Paste)
        );
        ctx.new_frame();
        assert!(ctx.io.is_key_down(Key::V));
        ctx.end_frame();

        assert_eq!(
            dispatch_clipboard_shortcut(&mut ctx, KeyCode::KeyV, ElementState::Released),
            None
        );
        ctx.new_frame();
        assert!(!ctx.io.is_key_down(Key::V));
        ctx.end_frame();
    }

    #[test]
    fn maps_all_navigation_keys_and_shift_tab() {
        let cases = [
            (KeyCode::ArrowLeft, false, NavAction::MoveLeft, Key::LeftArrow),
            (KeyCode::ArrowRight, false, NavAction::MoveRight, Key::RightArrow),
            (KeyCode::ArrowUp, false, NavAction::MoveUp, Key::UpArrow),
            (KeyCode::ArrowDown, false, NavAction::MoveDown, Key::DownArrow),
            (KeyCode::Tab, false, NavAction::FocusNext, Key::Tab),
            (KeyCode::Tab, true, NavAction::FocusPrev, Key::Tab),
            (KeyCode::Enter, false, NavAction::Activate, Key::Enter),
            (KeyCode::NumpadEnter, false, NavAction::Activate, Key::KeyPadEnter),
            (KeyCode::Space, false, NavAction::Activate, Key::Space),
            (KeyCode::Escape, false, NavAction::Cancel, Key::Escape),
            (KeyCode::PageUp, false, NavAction::PageUp, Key::PageUp),
            (KeyCode::PageDown, false, NavAction::PageDown, Key::PageDown),
            (KeyCode::Home, false, NavAction::Home, Key::Home),
            (KeyCode::End, false, NavAction::End, Key::End),
        ];

        for (code, shift, expected_action, expected_key) in cases {
            assert_eq!(map_nav_key_code(code, shift, false, false), Some(expected_action));
            assert_eq!(map_nav_key_to_rimgui_key(code), Some(expected_key));
        }

        // Ctrl/Alt chords should not map to navigation actions.
        assert_eq!(map_nav_key_code(KeyCode::Tab, false, true, false), None);
        assert_eq!(map_nav_key_code(KeyCode::Tab, true, false, true), None);
        assert_eq!(map_nav_key_code(KeyCode::ArrowLeft, false, true, false), None);
        assert_eq!(map_nav_key_code(KeyCode::KeyA, false, false, false), None);
        assert_eq!(map_nav_key_to_rimgui_key(KeyCode::KeyA), None);
    }

    #[test]
    fn nav_ime_bridge_routes_clipboard_and_nav_events() {
        let mut ctx = Context::new();
        let mut bridge = NavImeBridge::new();

        // Tab with Shift -> FocusPrev.
        ctx.io.key_shift = true;
        assert_eq!(
            bridge.handle_key_event(&mut ctx, KeyCode::Tab, ElementState::Pressed),
            KeyBridgeOutcome::Nav(NavAction::FocusPrev)
        );
        ctx.new_frame();
        assert!(ctx.io.is_key_down(Key::Tab));
        ctx.end_frame();
        ctx.io.key_shift = false;

        // Release returns None and clears key state.
        assert_eq!(
            bridge.handle_key_event(&mut ctx, KeyCode::Tab, ElementState::Released),
            KeyBridgeOutcome::None
        );
        ctx.new_frame();
        assert!(!ctx.io.is_key_down(Key::Tab));
        ctx.end_frame();

        // Ctrl+A -> Clipboard(SelectAll).
        ctx.io.key_ctrl = true;
        assert_eq!(
            bridge.handle_key_event(&mut ctx, KeyCode::KeyA, ElementState::Pressed),
            KeyBridgeOutcome::Clipboard(ClipboardShortcut::SelectAll)
        );
        ctx.new_frame();
        assert!(ctx.io.is_key_down(Key::A));
        ctx.end_frame();
    }
}
