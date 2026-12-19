// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended Dear ImGui 1.89+ input ownership, key-chord matching, and
//! score-based shortcut routing (`ImGuiKeyOwnerData`, `ImGuiKeyRoutingData`,
//! `ImGuiKeyRoutingTable`, `ImGuiInputFlags_`, `ImGuiKeyChord`).
//!
//! Pure safe Rust (Edition 2024), zero external crates, zero global mutable
//! state, and zero per-frame heap allocations after warmup.

use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::{Id, Key};

// ---------------------------------------------------------------------------
// Key owner & routing sentinel constants (ImGuiKeyOwner_*, ImGuiKeyRouting*)
// ---------------------------------------------------------------------------

/// Indicates that no owner currently holds a key (`ImGuiKeyOwner_NoOwner`).
pub const KEY_OWNER_NO_OWNER: Id = Id::INVALID;

/// Wildcard owner accepted by [`test_key_owner`] regardless of current owner
/// or active locks (`ImGuiKeyOwner_Any`).
pub const KEY_OWNER_ANY: Id = Id(u32::MAX);

/// Legacy alias matching Dear ImGui 1.89's `ImGuiKeyOwner_None`.
pub const KEY_OWNER_NONE: Id = KEY_OWNER_NO_OWNER;

/// Bitmask covering the base [`Key`] discriminant bits inside a [`KeyChord`].
pub const KEY_MASK: u32 = 0x0FFF;

/// Bitmask covering all modifier bits inside a [`KeyChord`].
pub const MOD_MASK_ALL: u32 = KeyMods::MASK.0;

/// Empty linked-list index sentinel for [`KeyRoutingData::next_entry_index`]
/// and [`KeyRoutingTable::index`] (`ImGuiKeyRoutingIndex = -1`).
pub const ROUTING_INDEX_NONE: i16 = -1;

/// Routing score for `InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_ACTIVE`.
/// Lower scores win contention.
pub const ROUTING_SCORE_OVER_ACTIVE: u8 = 0;

/// Routing score for `InputFlags::ROUTE_ACTIVE`.
pub const ROUTING_SCORE_ACTIVE: u8 = 1;

/// Routing score for `InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_FOCUSED`.
pub const ROUTING_SCORE_OVER_FOCUSED: u8 = 2;

/// Base routing score for `InputFlags::ROUTE_FOCUSED` at focus depth `0`.
/// Ancestor depths add `+depth`, clamped at [`ROUTING_SCORE_FOCUSED_MAX`].
pub const ROUTING_SCORE_FOCUSED_BASE: u8 = 3;

/// Upper bound for focused route scores so focused windows always beat plain
/// `InputFlags::ROUTE_GLOBAL` routes.
pub const ROUTING_SCORE_FOCUSED_MAX: u8 = 253;

/// Routing score for plain `InputFlags::ROUTE_GLOBAL`.
pub const ROUTING_SCORE_GLOBAL: u8 = 254;

/// Sentinel score indicating an ineligible or invalid shortcut route.
pub const ROUTING_SCORE_NONE: u8 = u8::MAX;

// ---------------------------------------------------------------------------
// KeyMods (ImGuiMod_*)
// ---------------------------------------------------------------------------

define_flags! {
    /// Keyboard modifier bitflags packed into the upper bits of a [`KeyChord`],
    /// matching Dear ImGui's `ImGuiMod_`.
    pub struct KeyMods(u32) {
        const NONE = 0;
        const CTRL = 1 << 12;
        const SHIFT = 1 << 13;
        const ALT = 1 << 14;
        const SUPER = 1 << 15;
        const MASK = Self::CTRL.0 | Self::SHIFT.0 | Self::ALT.0 | Self::SUPER.0;
    }
}

impl KeyMods {
    /// Returns the number of active modifier flags in this mask.
    #[inline]
    pub const fn count(self) -> u32 {
        (self.0 & Self::MASK.0).count_ones()
    }

    /// Returns only the valid modifier bits (`CTRL | SHIFT | ALT | SUPER`).
    #[inline]
    pub const fn masked(self) -> Self {
        Self(self.0 & Self::MASK.0)
    }

    /// Returns `true` if `self` contains every modifier bit set in `required`.
    #[inline]
    pub const fn covers(self, required: Self) -> bool {
        let req = required.0 & Self::MASK.0;
        (self.0 & req) == req
    }
}

/// Maps a left/right modifier [`Key`] to its corresponding [`KeyMods`] bit, or
/// [`KeyMods::NONE`] for non-modifier keys.
#[inline]
pub const fn key_to_mod(key: Key) -> KeyMods {
    match key {
        Key::LeftCtrl | Key::RightCtrl => KeyMods::CTRL,
        Key::LeftShift | Key::RightShift => KeyMods::SHIFT,
        Key::LeftAlt | Key::RightAlt => KeyMods::ALT,
        Key::LeftSuper | Key::RightSuper => KeyMods::SUPER,
        _ => KeyMods::NONE,
    }
}

/// Returns `true` when `key` is a standalone left/right modifier key.
#[inline]
pub const fn is_modifier_key(key: Key) -> bool {
    !key_to_mod(key).is_empty()
}

/// Returns the pair of physical left/right keys corresponding to a single
/// modifier flag (`CTRL`, `SHIFT`, `ALT`, or `SUPER`).
#[inline]
pub const fn mod_to_keys(single_mod: KeyMods) -> Option<(Key, Key)> {
    match single_mod.0 {
        x if x == KeyMods::CTRL.0 => Some((Key::LeftCtrl, Key::RightCtrl)),
        x if x == KeyMods::SHIFT.0 => Some((Key::LeftShift, Key::RightShift)),
        x if x == KeyMods::ALT.0 => Some((Key::LeftAlt, Key::RightAlt)),
        x if x == KeyMods::SUPER.0 => Some((Key::LeftSuper, Key::RightSuper)),
        _ => None,
    }
}

/// Returns the canonical display label for a [`Key`].
#[inline]
pub const fn key_label(key: Key) -> &'static str {
    match key {
        Key::None => "None",
        Key::Tab => "Tab",
        Key::LeftArrow => "Left",
        Key::RightArrow => "Right",
        Key::UpArrow => "Up",
        Key::DownArrow => "Down",
        Key::PageUp => "PageUp",
        Key::PageDown => "PageDown",
        Key::Home => "Home",
        Key::End => "End",
        Key::Insert => "Insert",
        Key::Delete => "Delete",
        Key::Backspace => "Backspace",
        Key::Space => "Space",
        Key::Enter => "Enter",
        Key::Escape => "Escape",
        Key::KeyPadEnter => "KeyPadEnter",
        Key::A => "A",
        Key::B => "B",
        Key::C => "C",
        Key::D => "D",
        Key::E => "E",
        Key::F => "F",
        Key::G => "G",
        Key::H => "H",
        Key::I => "I",
        Key::J => "J",
        Key::K => "K",
        Key::L => "L",
        Key::M => "M",
        Key::N => "N",
        Key::O => "O",
        Key::P => "P",
        Key::Q => "Q",
        Key::R => "R",
        Key::S => "S",
        Key::T => "T",
        Key::U => "U",
        Key::V => "V",
        Key::W => "W",
        Key::X => "X",
        Key::Y => "Y",
        Key::Z => "Z",
        Key::Num0 => "0",
        Key::Num1 => "1",
        Key::Num2 => "2",
        Key::Num3 => "3",
        Key::Num4 => "4",
        Key::Num5 => "5",
        Key::Num6 => "6",
        Key::Num7 => "7",
        Key::Num8 => "8",
        Key::Num9 => "9",
        Key::F1 => "F1",
        Key::F2 => "F2",
        Key::F3 => "F3",
        Key::F4 => "F4",
        Key::F5 => "F5",
        Key::F6 => "F6",
        Key::F7 => "F7",
        Key::F8 => "F8",
        Key::F9 => "F9",
        Key::F10 => "F10",
        Key::F11 => "F11",
        Key::F12 => "F12",
        Key::LeftCtrl => "LeftCtrl",
        Key::LeftShift => "LeftShift",
        Key::LeftAlt => "LeftAlt",
        Key::LeftSuper => "LeftSuper",
        Key::RightCtrl => "RightCtrl",
        Key::RightShift => "RightShift",
        Key::RightAlt => "RightAlt",
        Key::RightSuper => "RightSuper",
    }
}

// ---------------------------------------------------------------------------
// InputFlags (ImGuiInputFlags_*)
// ---------------------------------------------------------------------------

define_flags! {
    /// Input ownership, repeat, and shortcut routing flags matching Dear ImGui
    /// 1.89+ (`ImGuiInputFlags_`).
    pub struct InputFlags(u32) {
        /// No flags set.
        const NONE = 0;

        /// Enable typematic key repeat for `is_key_pressed` / `shortcut`.
        const REPEAT = 1 << 0;

        // -- Route types (mutually exclusive) --

        /// Route only to the window containing the currently active item.
        const ROUTE_ACTIVE = 1 << 10;
        /// Route to the focused window (default), preferring shallower depth.
        const ROUTE_FOCUSED = 1 << 11;
        /// Global route across all windows, beating nothing except lower score.
        const ROUTE_GLOBAL = 1 << 12;
        /// Always bypass routing table contention and win unconditionally.
        const ROUTE_ALWAYS = 1 << 13;

        // -- Route options --

        /// Allow a `ROUTE_GLOBAL` shortcut to override `ROUTE_FOCUSED`.
        const ROUTE_OVER_FOCUSED = 1 << 14;
        /// Allow a `ROUTE_GLOBAL` shortcut to override `ROUTE_ACTIVE`.
        const ROUTE_OVER_ACTIVE = 1 << 15;
        /// Suppress route when background (no window) holds focus.
        const ROUTE_UNLESS_BG_FOCUSED = 1 << 16;
        /// Attribute focus routing to the root window instead of child window.
        const ROUTE_FROM_ROOT_WINDOW = 1 << 17;

        /// Mask covering the mutually exclusive routing policy flags.
        const ROUTE_TYPE_MASK =
            Self::ROUTE_ACTIVE.0 | Self::ROUTE_FOCUSED.0 | Self::ROUTE_GLOBAL.0 | Self::ROUTE_ALWAYS.0;

        /// Mask covering routing modifier options.
        const ROUTE_OPTIONS_MASK =
            Self::ROUTE_OVER_FOCUSED.0
            | Self::ROUTE_OVER_ACTIVE.0
            | Self::ROUTE_UNLESS_BG_FOCUSED.0
            | Self::ROUTE_FROM_ROOT_WINDOW.0;

        /// Request a tooltip hint displaying the shortcut chord when hovered.
        const TOOLTIP = 1 << 18;

        // -- Ownership lock flags (for set_key_owner) --

        /// Immediately lock key ownership for the remainder of the current frame.
        const LOCK_THIS_FRAME = 1 << 20;
        /// Lock key ownership until the key is released.
        const LOCK_UNTIL_RELEASE = 1 << 21;

        // -- Activation conditions --

        /// Condition: item is hovered.
        const COND_HOVERED = 1 << 22;
        /// Condition: item is active.
        const COND_ACTIVE = 1 << 23;
        /// Default activation condition (`COND_HOVERED | COND_ACTIVE`).
        const COND_DEFAULT = Self::COND_HOVERED.0 | Self::COND_ACTIVE.0;
        /// Mask of all condition bits.
        const COND_MASK = Self::COND_HOVERED.0 | Self::COND_ACTIVE.0;

        // -- Typematic repeat rate presets --

        /// Standard keyboard repeat rate preset.
        const REPEAT_RATE_DEFAULT = 1 << 24;
        /// Navigation movement repeat rate preset.
        const REPEAT_RATE_NAV_MOVE = 1 << 25;
        /// Navigation tweak repeat rate preset.
        const REPEAT_RATE_NAV_TWEAK = 1 << 26;
        /// Mask covering repeat rate preset bits.
        const REPEAT_RATE_MASK =
            Self::REPEAT_RATE_DEFAULT.0 | Self::REPEAT_RATE_NAV_MOVE.0 | Self::REPEAT_RATE_NAV_TWEAK.0;

        // -- Repeat stop conditions --

        /// Keep repeating until the key is released.
        const REPEAT_UNTIL_RELEASE = 1 << 27;
        /// Stop repeating when modifier flags change.
        const REPEAT_UNTIL_KEY_MODS_CHANGE = 1 << 28;
        /// Stop repeating when modifier flags change away from none.
        const REPEAT_UNTIL_KEY_MODS_CHANGE_FROM_NONE = 1 << 29;
        /// Stop repeating when another key is pressed.
        const REPEAT_UNTIL_OTHER_KEY_PRESS = 1 << 30;

        // -- API support masks --

        /// Flags accepted by [`set_key_owner`].
        const SUPPORTED_BY_SET_KEY_OWNER =
            Self::LOCK_THIS_FRAME.0 | Self::LOCK_UNTIL_RELEASE.0;
        /// Flags accepted by `is_key_pressed`.
        const SUPPORTED_BY_IS_KEY_PRESSED =
            Self::REPEAT.0
            | Self::REPEAT_RATE_MASK.0
            | Self::REPEAT_UNTIL_RELEASE.0
            | Self::REPEAT_UNTIL_KEY_MODS_CHANGE.0
            | Self::REPEAT_UNTIL_KEY_MODS_CHANGE_FROM_NONE.0
            | Self::REPEAT_UNTIL_OTHER_KEY_PRESS.0;
        /// Flags accepted by [`is_key_chord_pressed`].
        const SUPPORTED_BY_IS_KEY_CHORD_PRESSED =
            Self::REPEAT.0 | Self::REPEAT_RATE_MASK.0;
        /// Flags accepted by [`shortcut`] and [`shortcut_routing`].
        const SUPPORTED_BY_SHORTCUT =
            Self::REPEAT.0
            | Self::REPEAT_RATE_MASK.0
            | Self::ROUTE_TYPE_MASK.0
            | Self::ROUTE_OPTIONS_MASK.0
            | Self::TOOLTIP.0;
    }
}

impl InputFlags {
    /// Extracts the raw route-type bits without applying defaults.
    #[inline]
    pub const fn route_type(self) -> Self {
        Self(self.0 & Self::ROUTE_TYPE_MASK.0)
    }

    /// Returns the effective normalized route type, defaulting to
    /// [`InputFlags::ROUTE_FOCUSED`] when none is set and choosing the highest
    /// precedence flag if multiple bits are set (matching Dear ImGui).
    #[inline]
    pub const fn normalize_route_type(self) -> Self {
        normalize_route_type(self)
    }

    #[inline]
    pub const fn has_lock_this_frame(self) -> bool {
        self.contains(Self::LOCK_THIS_FRAME)
    }

    #[inline]
    pub const fn has_lock_until_release(self) -> bool {
        self.contains(Self::LOCK_UNTIL_RELEASE)
    }

    #[inline]
    pub const fn is_repeat(self) -> bool {
        self.contains(Self::REPEAT)
    }

    #[inline]
    pub const fn is_route_always(self) -> bool {
        self.normalize_route_type().0 == Self::ROUTE_ALWAYS.0
    }

    #[inline]
    pub const fn is_route_global(self) -> bool {
        self.normalize_route_type().0 == Self::ROUTE_GLOBAL.0
    }

    #[inline]
    pub const fn is_route_focused(self) -> bool {
        self.normalize_route_type().0 == Self::ROUTE_FOCUSED.0
    }

    #[inline]
    pub const fn is_route_active(self) -> bool {
        self.normalize_route_type().0 == Self::ROUTE_ACTIVE.0
    }
}

/// Resolves the single effective route type flag from `flags`, matching Dear
/// ImGui's `SetShortcutRouting` normalization:
///
/// - Defaults to [`InputFlags::ROUTE_FOCUSED`] when no route type bit is set.
/// - If multiple route bits are set simultaneously, precedence is:
///   `ROUTE_ALWAYS` > `ROUTE_GLOBAL` > `ROUTE_ACTIVE` > `ROUTE_FOCUSED`.
#[inline]
pub const fn normalize_route_type(flags: InputFlags) -> InputFlags {
    let route = flags.0 & InputFlags::ROUTE_TYPE_MASK.0;
    if (route & InputFlags::ROUTE_ALWAYS.0) != 0 {
        InputFlags::ROUTE_ALWAYS
    } else if (route & InputFlags::ROUTE_GLOBAL.0) != 0 {
        InputFlags::ROUTE_GLOBAL
    } else if (route & InputFlags::ROUTE_ACTIVE.0) != 0 {
        InputFlags::ROUTE_ACTIVE
    } else {
        InputFlags::ROUTE_FOCUSED
    }
}

// ---------------------------------------------------------------------------
// KeyChord (ImGuiKeyChord)
// ---------------------------------------------------------------------------

/// Packed combination of a base [`Key`] (bits `0..12`) and [`KeyMods`]
/// (bits `12..16`), matching Dear ImGui's `ImGuiKeyChord`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KeyChord(pub u32);

impl KeyChord {
    /// Empty / unassigned chord (`ImGuiKey_None`).
    pub const NONE: Self = Self(0);

    /// Constructs a chord from a modifier mask and a base [`Key`].
    #[inline]
    pub const fn new(mods: KeyMods, key: Key) -> Self {
        Self((mods.0 & MOD_MASK_ALL) | ((key as u32) & KEY_MASK))
    }

    /// Constructs a chord from an unmodified [`Key`].
    #[inline]
    pub const fn from_key(key: Key) -> Self {
        Self((key as u32) & KEY_MASK)
    }

    /// Constructs a chord directly from raw packed bits, masking unknown bits.
    #[inline]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw & (KEY_MASK | MOD_MASK_ALL))
    }

    /// Convenience constructor accepting individual modifier booleans.
    #[inline]
    pub const fn from_key_and_flags(
        key: Key,
        ctrl: bool,
        shift: bool,
        alt: bool,
        super_key: bool,
    ) -> Self {
        let mut mods = 0u32;
        if ctrl {
            mods |= KeyMods::CTRL.0;
        }
        if shift {
            mods |= KeyMods::SHIFT.0;
        }
        if alt {
            mods |= KeyMods::ALT.0;
        }
        if super_key {
            mods |= KeyMods::SUPER.0;
        }
        Self(mods | ((key as u32) & KEY_MASK))
    }

    /// Returns the raw packed representation.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Extracts the base [`Key`], returning [`Key::None`] if the raw key code
    /// is out of range.
    #[inline]
    pub const fn key(self) -> Key {
        match Key::from_index((self.0 & KEY_MASK) as u16) {
            Some(k) => k,
            None => Key::None,
        }
    }

    /// Extracts the [`KeyMods`] bits.
    #[inline]
    pub const fn mods(self) -> KeyMods {
        KeyMods(self.0 & MOD_MASK_ALL)
    }

    /// Returns `true` if neither a key nor any modifier is set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.0 & (KEY_MASK | MOD_MASK_ALL)) == 0
    }

    /// Returns `true` if this chord specifies a non-`None` valid key.
    #[inline]
    pub const fn is_valid(self) -> bool {
        !matches!(self.key(), Key::None)
    }

    /// Returns `true` if the base key is a standalone modifier key.
    #[inline]
    pub const fn is_pure_modifier(self) -> bool {
        is_modifier_key(self.key())
    }

    /// Returns a copy of this chord with its modifiers replaced by `mods`.
    #[inline]
    pub const fn with_mods(self, mods: KeyMods) -> Self {
        Self((self.0 & KEY_MASK) | (mods.0 & MOD_MASK_ALL))
    }

    /// Returns a copy of this chord with all modifier bits cleared.
    #[inline]
    pub const fn without_mods(self) -> Self {
        Self(self.0 & KEY_MASK)
    }

    /// Normalizes a chord by stripping a redundant self-modifier bit when the
    /// base key is itself a modifier key (e.g., `CTRL | LeftCtrl` -> `LeftCtrl`).
    #[inline]
    pub const fn normalized(self) -> Self {
        let key = self.key();
        let self_mod = key_to_mod(key);
        let mods = self.mods().0 & !self_mod.0;
        Self(mods | ((key as u32) & KEY_MASK))
    }

    /// Returns `true` if `active_mods` contains all modifier bits required by
    /// this chord (extra active modifiers are allowed).
    #[inline]
    pub const fn is_subset_of(self, active_mods: KeyMods) -> bool {
        active_mods.covers(self.normalized().mods())
    }

    /// Exact chord match: requires `key_state == true`, a valid key, and
    /// `active_mods` matching the chord's normalized modifiers exactly.
    ///
    /// For a standalone modifier key (e.g. `LeftCtrl`), its own modifier bit is
    /// excluded from the comparison so holding `LeftCtrl` alone matches
    /// `KeyChord::from_key(Key::LeftCtrl)`.
    #[inline]
    pub const fn matches_exact(self, active_mods: KeyMods, key_state: bool) -> bool {
        self.matches_with_policy(active_mods, key_state, false)
    }

    /// Chord match helper for press/repeat events.
    #[inline]
    pub const fn matches_pressed(self, active_mods: KeyMods, key_pressed: bool) -> bool {
        self.matches_exact(active_mods, key_pressed)
    }

    /// Matches this chord against `active_mods` and `key_state`.
    /// When `allow_extra_mods` is `false`, extra unrequested modifiers reject
    /// the match (matching Dear ImGui's `IsKeyChordPressed`).
    #[inline]
    pub const fn matches_with_policy(
        self,
        active_mods: KeyMods,
        key_state: bool,
        allow_extra_mods: bool,
    ) -> bool {
        if !key_state || !self.is_valid() {
            return false;
        }
        let self_mod = key_to_mod(self.key());
        let expected = self.mods().0 & !self_mod.0;
        let actual = active_mods.0 & KeyMods::MASK.0 & !self_mod.0;
        if allow_extra_mods {
            (actual & expected) == expected
        } else {
            actual == expected
        }
    }

    /// Appends a compact human-readable label (e.g. `"Ctrl+Shift+S"`) to `out`.
    pub fn format_short(self, out: &mut String) {
        if self.is_empty() {
            out.push_str("None");
            return;
        }
        let mods = self.mods();
        let mut first = true;
        let mut push_part = |part: &str| {
            if !first {
                out.push('+');
            }
            out.push_str(part);
            first = false;
        };
        if mods.contains(KeyMods::CTRL) {
            push_part("Ctrl");
        }
        if mods.contains(KeyMods::SHIFT) {
            push_part("Shift");
        }
        if mods.contains(KeyMods::ALT) {
            push_part("Alt");
        }
        if mods.contains(KeyMods::SUPER) {
            push_part("Super");
        }
        let key = self.key();
        if key != Key::None {
            push_part(key_label(key));
        }
    }
}

impl From<Key> for KeyChord {
    #[inline]
    fn from(key: Key) -> Self {
        Self::from_key(key)
    }
}

impl BitOr<KeyMods> for KeyChord {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: KeyMods) -> Self {
        Self(self.0 | (rhs.0 & MOD_MASK_ALL))
    }
}

impl BitOr<KeyChord> for KeyMods {
    type Output = KeyChord;
    #[inline]
    fn bitor(self, rhs: KeyChord) -> KeyChord {
        KeyChord((self.0 & MOD_MASK_ALL) | rhs.0)
    }
}

impl BitOr<Key> for KeyMods {
    type Output = KeyChord;
    #[inline]
    fn bitor(self, rhs: Key) -> KeyChord {
        KeyChord::new(self, rhs)
    }
}

impl BitOr<KeyMods> for Key {
    type Output = KeyChord;
    #[inline]
    fn bitor(self, rhs: KeyMods) -> KeyChord {
        KeyChord::new(rhs, self)
    }
}

impl fmt::Display for KeyChord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = String::with_capacity(24);
        self.format_short(&mut buf);
        f.write_str(&buf)
    }
}

// ---------------------------------------------------------------------------
// KeyOwnerData (ImGuiKeyOwnerData)
// ---------------------------------------------------------------------------

/// Per-key double-buffered ownership and lock state matching Dear ImGui's
/// `ImGuiKeyOwnerData`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KeyOwnerData {
    /// Owner active during the current frame.
    pub owner_curr: Id,
    /// Owner queued to become active on the next frame.
    pub owner_next: Id,
    /// When `true`, ownership is strictly locked for the current frame.
    pub lock_this_frame: bool,
    /// When `true`, ownership remains locked across frames until the key is
    /// released.
    pub lock_until_release: bool,
}

impl Default for KeyOwnerData {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl KeyOwnerData {
    /// Creates an unowned, unlocked entry.
    #[inline]
    pub const fn new() -> Self {
        Self {
            owner_curr: KEY_OWNER_NO_OWNER,
            owner_next: KEY_OWNER_NO_OWNER,
            lock_this_frame: false,
            lock_until_release: false,
        }
    }

    /// Resets ownership and lock state completely.
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` if either lock flag is currently active.
    #[inline]
    pub const fn is_locked(&self) -> bool {
        self.lock_this_frame || self.lock_until_release
    }

    /// Tests whether `owner_id` is allowed to read/consume this key under the
    /// current ownership and lock state.
    #[inline]
    pub const fn allows_owner(&self, owner_id: Id) -> bool {
        if owner_id.0 == KEY_OWNER_ANY.0 {
            return true;
        }
        if self.lock_this_frame || self.lock_until_release {
            return self.owner_curr.0 == owner_id.0;
        }
        self.owner_curr.0 == KEY_OWNER_NO_OWNER.0 || self.owner_curr.0 == owner_id.0
    }

    /// Advances double-buffered ownership state to the next frame.
    ///
    /// - `LOCK_THIS_FRAME` always clears at frame start after rolling
    ///   `owner_next -> owner_curr`.
    /// - `LOCK_UNTIL_RELEASE` stays active (preserving `owner_curr` and
    ///   `owner_next`) while `key_down` is `true`, and clears once released.
    #[inline]
    pub fn advance_frame(&mut self, key_down: bool) {
        if self.lock_until_release && key_down {
            self.owner_curr = self.owner_next;
            self.lock_this_frame = false;
            return;
        }
        self.owner_curr = self.owner_next;
        self.owner_next = KEY_OWNER_NO_OWNER;
        self.lock_this_frame = false;
        self.lock_until_release = false;
    }
}

// ---------------------------------------------------------------------------
// KeyRoutingData & KeyRoutingTable (ImGuiKeyRoutingData / ImGuiKeyRoutingTable)
// ---------------------------------------------------------------------------

/// Single chord routing entry stored in [`KeyRoutingTable`], matching Dear
/// ImGui's `ImGuiKeyRoutingData`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KeyRoutingData {
    /// Index of the next entry in this key's intrusive linked list, or
    /// [`ROUTING_INDEX_NONE`] (`-1`) at the tail.
    pub next_entry_index: i16,
    /// Modifier mask distinguishing chords that share the same base [`Key`].
    pub mods: KeyMods,
    /// Winning score from the previous frame (lower wins).
    pub routing_curr_score: u8,
    /// Best competing score recorded so far this frame.
    pub routing_next_score: u8,
    /// Winning owner ID for the current frame.
    pub routing_curr: Id,
    /// Leading owner ID for the next frame.
    pub routing_next: Id,
}

impl Default for KeyRoutingData {
    #[inline]
    fn default() -> Self {
        Self::new(KeyMods::NONE)
    }
}

impl KeyRoutingData {
    /// Creates a blank routing entry for the given modifier mask.
    #[inline]
    pub const fn new(mods: KeyMods) -> Self {
        Self {
            next_entry_index: ROUTING_INDEX_NONE,
            mods: mods.masked(),
            routing_curr_score: ROUTING_SCORE_NONE,
            routing_next_score: ROUTING_SCORE_NONE,
            routing_curr: KEY_OWNER_NO_OWNER,
            routing_next: KEY_OWNER_NO_OWNER,
        }
    }

    /// Resets both current and next winners and scores.
    #[inline]
    pub fn clear(&mut self) {
        self.routing_curr_score = ROUTING_SCORE_NONE;
        self.routing_next_score = ROUTING_SCORE_NONE;
        self.routing_curr = KEY_OWNER_NO_OWNER;
        self.routing_next = KEY_OWNER_NO_OWNER;
    }

    /// Promotes `next` winner/score into `curr` and resets `next` for the new
    /// frame.
    #[inline]
    pub fn promote_to_curr(&mut self) {
        self.routing_curr = self.routing_next;
        self.routing_curr_score = self.routing_next_score;
        self.routing_next = KEY_OWNER_NO_OWNER;
        self.routing_next_score = ROUTING_SCORE_NONE;
    }
}

/// Double-buffered per-key routing table matching Dear ImGui's
/// `ImGuiKeyRoutingTable`.
///
/// Entries sharing a base [`Key`] are linked through
/// [`KeyRoutingData::next_entry_index`] starting from `index[key.index()]`.
/// On each frame boundary, [`KeyRoutingTable::update_for_new_frame`] promotes
/// winners and compacts unused entries into `entries_next` before swapping
/// buffers, avoiding heap allocations after warmup.
#[derive(Clone, Debug)]
pub struct KeyRoutingTable {
    /// Head entry index for each [`Key`], or [`ROUTING_INDEX_NONE`].
    pub index: [i16; Key::COUNT],
    /// Active routing entries for the current frame.
    pub entries: Vec<KeyRoutingData>,
    /// Scratch buffer used for zero-allocation compaction during frame rollover.
    pub entries_next: Vec<KeyRoutingData>,
}

impl Default for KeyRoutingTable {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyRoutingTable {
    /// Creates an empty routing table.
    pub fn new() -> Self {
        Self {
            index: [ROUTING_INDEX_NONE; Key::COUNT],
            entries: Vec::new(),
            entries_next: Vec::new(),
        }
    }

    /// Clears all entries and linked-list heads while retaining vector capacity.
    pub fn clear(&mut self) {
        self.index.fill(ROUTING_INDEX_NONE);
        self.entries.clear();
        self.entries_next.clear();
    }

    /// Resets only the next-frame candidate fields on all existing entries.
    pub fn clear_next(&mut self) {
        for entry in &mut self.entries {
            entry.routing_next = KEY_OWNER_NO_OWNER;
            entry.routing_next_score = ROUTING_SCORE_NONE;
        }
    }

    /// Returns the number of live routing entries currently tracked.
    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns the head entry for `key`, if any chord using `key` is registered.
    #[inline]
    pub fn get_routing_data_for_key(&self, key: Key) -> Option<&KeyRoutingData> {
        let head = self.index[key.index()];
        if head < 0 {
            None
        } else {
            self.entries.get(head as usize)
        }
    }

    /// Finds the index and immutable reference for `chord`, if present.
    pub fn find_routing_data(&self, chord: KeyChord) -> Option<(usize, &KeyRoutingData)> {
        let normalized = chord.normalized();
        let key = normalized.key();
        let mods = normalized.mods();
        if key == Key::None {
            return None;
        }
        let mut idx = self.index[key.index()];
        while idx >= 0 {
            let entry = &self.entries[idx as usize];
            if entry.mods == mods {
                return Some((idx as usize, entry));
            }
            idx = entry.next_entry_index;
        }
        None
    }

    /// Finds the index and mutable reference for `chord`, if present.
    pub fn find_routing_data_mut(
        &mut self,
        chord: KeyChord,
    ) -> Option<(usize, &mut KeyRoutingData)> {
        let normalized = chord.normalized();
        let key = normalized.key();
        let mods = normalized.mods();
        if key == Key::None {
            return None;
        }
        let mut idx = self.index[key.index()];
        let mut found = None;
        while idx >= 0 {
            let entry_idx = idx as usize;
            if self.entries[entry_idx].mods == mods {
                found = Some(entry_idx);
                break;
            }
            idx = self.entries[entry_idx].next_entry_index;
        }
        found.map(|i| (i, &mut self.entries[i]))
    }

    /// Returns the existing routing entry for `chord`, or appends a new entry
    /// at the head of its key's linked list.
    ///
    /// Panics only if more than `i16::MAX` distinct chords are registered
    /// simultaneously.
    pub fn get_or_create_routing_data(&mut self, chord: KeyChord) -> &mut KeyRoutingData {
        let normalized = chord.normalized();
        let key = normalized.key();
        let mods = normalized.mods();
        let key_idx = key.index();

        let mut idx = self.index[key_idx];
        let mut found = None;
        while idx >= 0 {
            let entry_idx = idx as usize;
            if self.entries[entry_idx].mods == mods {
                found = Some(entry_idx);
                break;
            }
            idx = self.entries[entry_idx].next_entry_index;
        }
        if let Some(i) = found {
            return &mut self.entries[i];
        }

        let new_idx = self.entries.len();
        debug_assert!(new_idx <= i16::MAX as usize);
        let mut entry = KeyRoutingData::new(mods);
        entry.next_entry_index = self.index[key_idx];
        self.index[key_idx] = new_idx as i16;
        self.entries.push(entry);
        &mut self.entries[new_idx]
    }

    /// Iterates over all routing entries associated with `key`.
    pub fn iter_key_entries(&self, key: Key) -> KeyRoutingIter<'_> {
        KeyRoutingIter {
            entries: &self.entries,
            next_idx: self.index[key.index()],
        }
    }

    /// Advances the table to a new frame:
    /// 1. Promotes `routing_next`/`routing_next_score` into `curr`.
    /// 2. Compacts away dead entries (`routing_curr == KEY_OWNER_NO_OWNER`) by
    ///    rebuilding per-key linked lists into `entries_next`.
    /// 3. Swaps `entries` and `entries_next` (zero allocations after warmup).
    pub fn update_for_new_frame(&mut self) {
        let mut new_index = [ROUTING_INDEX_NONE; Key::COUNT];
        self.entries_next.clear();

        for key_idx in 0..Key::COUNT {
            let mut idx = self.index[key_idx];
            while idx >= 0 {
                let mut entry = self.entries[idx as usize];
                let next = entry.next_entry_index;
                entry.promote_to_curr();

                if entry.routing_curr != KEY_OWNER_NO_OWNER {
                    let dst_idx = self.entries_next.len();
                    if dst_idx <= i16::MAX as usize {
                        entry.next_entry_index = new_index[key_idx];
                        new_index[key_idx] = dst_idx as i16;
                        self.entries_next.push(entry);
                    }
                }
                idx = next;
            }
        }

        self.index = new_index;
        core::mem::swap(&mut self.entries, &mut self.entries_next);
        self.entries_next.clear();
    }
}

/// Iterator over [`KeyRoutingData`] entries belonging to a single base [`Key`].
pub struct KeyRoutingIter<'a> {
    entries: &'a [KeyRoutingData],
    next_idx: i16,
}

impl<'a> Iterator for KeyRoutingIter<'a> {
    type Item = &'a KeyRoutingData;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_idx < 0 {
            return None;
        }
        let entry = self.entries.get(self.next_idx as usize)?;
        self.next_idx = entry.next_entry_index;
        Some(entry)
    }
}

// ---------------------------------------------------------------------------
// KeyInputState & FocusContext
// ---------------------------------------------------------------------------

/// Per-key state snapshot used by [`InputRoutingState`] for chord press,
/// repeat, and release evaluation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct KeyInputState {
    /// Whether the key is currently held down.
    pub down: bool,
    /// `true` on the frame the key transitioned from up to down.
    pub pressed_this_frame: bool,
    /// `true` on the frame the key transitioned from down to up.
    pub released_this_frame: bool,
    /// `true` when typematic repeat fired this frame.
    pub repeat_triggered: bool,
    /// Seconds the key has been continuously held (`-1.0` when up).
    pub down_duration: f32,
    /// Previous frame's `down_duration` (`-1.0` when previously up).
    pub down_duration_prev: f32,
}

impl Default for KeyInputState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl KeyInputState {
    /// Creates an idle (up) key state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            down: false,
            pressed_this_frame: false,
            released_this_frame: false,
            repeat_triggered: false,
            down_duration: -1.0,
            down_duration_prev: -1.0,
        }
    }

    /// Updates transition and duration fields for a new frame sample.
    #[inline]
    pub fn update(&mut self, down: bool, dt: f32) {
        let was_down = self.down;
        self.down_duration_prev = self.down_duration;
        self.down = down;
        self.pressed_this_frame = down && !was_down;
        self.released_this_frame = !down && was_down;
        if down {
            self.down_duration = if was_down && self.down_duration >= 0.0 {
                self.down_duration + dt.max(0.0)
            } else {
                0.0
            };
        } else {
            self.down_duration = -1.0;
        }
    }
}

/// Focus and active-item context evaluated by [`calc_routing_score`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FocusContext {
    /// Currently active widget ID (or `Id::INVALID`).
    pub active_id: Id,
    /// Window owning `active_id` (or `Id::INVALID`).
    pub active_id_window_id: Id,
    /// Currently focused window ID (or `Id::INVALID`).
    pub focused_window_id: Id,
    /// Root window ID of the focused stack (or `Id::INVALID`).
    pub root_window_id: Id,
    /// Focus-chain distance from the focused window to the candidate window:
    /// `Some(0)` if the candidate *is* the focused window, `Some(1)` for its
    /// parent, etc., or `None` if outside the focus chain.
    pub focus_depth: Option<u32>,
    /// `true` when no foreground window (background) holds focus.
    pub is_bg_focused: bool,
    /// `true` when the candidate window owns the currently active widget.
    pub is_candidate_active_window: bool,
}

impl Default for FocusContext {
    fn default() -> Self {
        Self::background()
    }
}

impl FocusContext {
    /// Background context with no active item and no focused window.
    #[inline]
    pub const fn background() -> Self {
        Self {
            active_id: Id::INVALID,
            active_id_window_id: Id::INVALID,
            focused_window_id: Id::INVALID,
            root_window_id: Id::INVALID,
            focus_depth: None,
            is_bg_focused: true,
            is_candidate_active_window: false,
        }
    }

    /// Context for a candidate window in the active focus chain at `depth`.
    #[inline]
    pub const fn focused(window_id: Id, depth: u32) -> Self {
        Self {
            active_id: Id::INVALID,
            active_id_window_id: Id::INVALID,
            focused_window_id: window_id,
            root_window_id: window_id,
            focus_depth: Some(depth),
            is_bg_focused: false,
            is_candidate_active_window: false,
        }
    }

    /// Context for a candidate window owning the currently active widget.
    #[inline]
    pub const fn active(window_id: Id, active_id: Id) -> Self {
        Self {
            active_id,
            active_id_window_id: window_id,
            focused_window_id: window_id,
            root_window_id: window_id,
            focus_depth: Some(0),
            is_bg_focused: false,
            is_candidate_active_window: true,
        }
    }

    /// Context for a global route evaluated while a non-background window is
    /// focused.
    #[inline]
    pub const fn global(focused_window_id: Id) -> Self {
        Self {
            active_id: Id::INVALID,
            active_id_window_id: Id::INVALID,
            focused_window_id,
            root_window_id: focused_window_id,
            focus_depth: None,
            is_bg_focused: !focused_window_id.is_valid(),
            is_candidate_active_window: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Scoring (CalcRoutingScore)
// ---------------------------------------------------------------------------

/// Computes the Dear ImGui 1.89+ shortcut routing score for `flags` under
/// `focus`. Lower scores win contention:
///
/// 1. [`ROUTING_SCORE_OVER_ACTIVE`] (`0`): `ROUTE_ALWAYS` or
///    `ROUTE_GLOBAL | ROUTE_OVER_ACTIVE`
/// 2. [`ROUTING_SCORE_ACTIVE`] (`1`): `ROUTE_ACTIVE` when candidate owns the
///    active widget
/// 3. [`ROUTING_SCORE_OVER_FOCUSED`] (`2`): `ROUTE_GLOBAL | ROUTE_OVER_FOCUSED`
/// 4. [`ROUTING_SCORE_FOCUSED_BASE`]..=[`ROUTING_SCORE_FOCUSED_MAX`]
///    (`3..=253`): `ROUTE_FOCUSED` (`base + depth`, saturated)
/// 5. [`ROUTING_SCORE_GLOBAL`] (`254`): plain `ROUTE_GLOBAL`
/// 6. [`ROUTING_SCORE_NONE`] (`255`): ineligible
pub fn calc_routing_score(flags: InputFlags, focus: &FocusContext) -> u8 {
    let route = normalize_route_type(flags);
    let unless_bg = flags.contains(InputFlags::ROUTE_UNLESS_BG_FOCUSED);

    match route {
        InputFlags::ROUTE_ALWAYS => ROUTING_SCORE_OVER_ACTIVE,
        InputFlags::ROUTE_ACTIVE => {
            if focus.is_candidate_active_window {
                ROUTING_SCORE_ACTIVE
            } else {
                ROUTING_SCORE_NONE
            }
        }
        InputFlags::ROUTE_FOCUSED => {
            if unless_bg && focus.is_bg_focused {
                return ROUTING_SCORE_NONE;
            }
            match focus.focus_depth {
                Some(depth) => {
                    let clamped = depth.min((ROUTING_SCORE_FOCUSED_MAX - ROUTING_SCORE_FOCUSED_BASE) as u32) as u8;
                    ROUTING_SCORE_FOCUSED_BASE + clamped
                }
                None => ROUTING_SCORE_NONE,
            }
        }
        InputFlags::ROUTE_GLOBAL => {
            if flags.contains(InputFlags::ROUTE_OVER_ACTIVE) {
                ROUTING_SCORE_OVER_ACTIVE
            } else if flags.contains(InputFlags::ROUTE_OVER_FOCUSED) {
                ROUTING_SCORE_OVER_FOCUSED
            } else if unless_bg && focus.is_bg_focused {
                ROUTING_SCORE_NONE
            } else {
                ROUTING_SCORE_GLOBAL
            }
        }
        _ => ROUTING_SCORE_NONE,
    }
}

/// Computes how many typematic repeat events fired between elapsed hold times
/// `t0` and `t1` (`t0 < t1`), matching Dear ImGui's
/// `CalcTypematicRepeatAmount`.
pub fn calc_typematic_repeat_amount(t0: f32, t1: f32, repeat_delay: f32, repeat_rate: f32) -> i32 {
    if t1 == 0.0 {
        return 1;
    }
    if t0 >= t1 || repeat_rate <= 0.0 {
        return 0;
    }
    let delay = repeat_delay.max(0.0);
    if t1 < delay {
        return 0;
    }
    let prev = if t0 < delay {
        -1
    } else {
        ((t0 - delay) / repeat_rate).floor() as i32
    };
    let curr = ((t1 - delay) / repeat_rate).floor() as i32;
    (curr - prev).max(0)
}

// ---------------------------------------------------------------------------
// InputRoutingState & high-level Dear ImGui 1.89+ API
// ---------------------------------------------------------------------------

/// Self-contained input ownership and shortcut routing state holding per-key
/// owners, input states, active modifier mask, and the double-buffered
/// [`KeyRoutingTable`].
#[derive(Clone, Debug)]
pub struct InputRoutingState {
    /// Per-key ownership and lock data.
    pub owners: [KeyOwnerData; Key::COUNT],
    /// Per-key press/release/repeat state snapshot.
    pub keys: [KeyInputState; Key::COUNT],
    /// Double-buffered shortcut routing table.
    pub routing_table: KeyRoutingTable,
    /// Currently active logical modifier flags (`CTRL | SHIFT | ALT | SUPER`).
    pub key_mods: KeyMods,
    /// Monotonic frame counter incremented on each [`Self::new_frame`].
    pub frame_count: u64,
}

impl Default for InputRoutingState {
    fn default() -> Self {
        Self::new()
    }
}

impl InputRoutingState {
    /// Creates a clean routing state with no owners, keys up, and empty table.
    pub fn new() -> Self {
        Self {
            owners: [KeyOwnerData::new(); Key::COUNT],
            keys: [KeyInputState::new(); Key::COUNT],
            routing_table: KeyRoutingTable::new(),
            key_mods: KeyMods::NONE,
            frame_count: 0,
        }
    }

    /// Advances ownership double buffers, releases expired locks, compacts and
    /// promotes the routing table, and clears one-frame edge flags.
    pub fn new_frame(&mut self) {
        for i in 0..Key::COUNT {
            let down = self.keys[i].down;
            self.owners[i].advance_frame(down);
            self.keys[i].pressed_this_frame = false;
            self.keys[i].released_this_frame = false;
            self.keys[i].repeat_triggered = false;
        }
        self.routing_table.update_for_new_frame();
        self.frame_count = self.frame_count.saturating_add(1);
    }

    /// Updates a single key's down state and recomputes `key_mods` when `key`
    /// is a left/right modifier key.
    pub fn set_key_state(&mut self, key: Key, down: bool, dt: f32) {
        self.keys[key.index()].update(down, dt);
        if is_modifier_key(key) {
            self.recompute_key_mods();
        }
    }

    /// Marks a key's typematic repeat event as triggered for this frame.
    #[inline]
    pub fn set_key_repeat(&mut self, key: Key, repeat_triggered: bool) {
        self.keys[key.index()].repeat_triggered = repeat_triggered;
    }

    /// Recomputes `self.key_mods` from the physical left/right modifier key
    /// states.
    pub fn recompute_key_mods(&mut self) {
        let mut mods = KeyMods::NONE;
        if self.keys[Key::LeftCtrl.index()].down || self.keys[Key::RightCtrl.index()].down {
            mods.insert(KeyMods::CTRL);
        }
        if self.keys[Key::LeftShift.index()].down || self.keys[Key::RightShift.index()].down {
            mods.insert(KeyMods::SHIFT);
        }
        if self.keys[Key::LeftAlt.index()].down || self.keys[Key::RightAlt.index()].down {
            mods.insert(KeyMods::ALT);
        }
        if self.keys[Key::LeftSuper.index()].down || self.keys[Key::RightSuper.index()].down {
            mods.insert(KeyMods::SUPER);
        }
        self.key_mods = mods;
    }

    /// Returns the winning `(owner_id, score)` from the previous frame for
    /// `chord`.
    #[inline]
    pub fn routing_winner_curr(&self, chord: KeyChord) -> (Id, u8) {
        match self.routing_table.find_routing_data(chord) {
            Some((_, entry)) => (entry.routing_curr, entry.routing_curr_score),
            None => (KEY_OWNER_NO_OWNER, ROUTING_SCORE_NONE),
        }
    }

    /// Returns the leading `(owner_id, score)` recorded so far this frame for
    /// `chord`.
    #[inline]
    pub fn routing_winner_next(&self, chord: KeyChord) -> (Id, u8) {
        match self.routing_table.find_routing_data(chord) {
            Some((_, entry)) => (entry.routing_next, entry.routing_next_score),
            None => (KEY_OWNER_NO_OWNER, ROUTING_SCORE_NONE),
        }
    }

    /// Returns `true` if `owner_id` passes [`test_key_owner`] for every
    /// physical modifier key currently held for each bit in `mods`.
    pub fn test_mods_owner(&self, mods: KeyMods, owner_id: Id) -> bool {
        if owner_id == KEY_OWNER_ANY {
            return true;
        }
        const ALL_MODS: [KeyMods; 4] = [
            KeyMods::CTRL,
            KeyMods::SHIFT,
            KeyMods::ALT,
            KeyMods::SUPER,
        ];
        for flag in ALL_MODS {
            if !mods.contains(flag) {
                continue;
            }
            if let Some((left, right)) = mod_to_keys(flag) {
                if self.keys[left.index()].down && !test_key_owner(self, left, owner_id) {
                    return false;
                }
                if self.keys[right.index()].down && !test_key_owner(self, right, owner_id) {
                    return false;
                }
            }
        }
        true
    }
}

/// Assigns `owner_id` as the owner of `key` (`ImGui::SetKeyOwner`).
///
/// - Passing [`KEY_OWNER_ANY`] as `owner_id` is rejected as a no-op (Dear
///   ImGui asserts against assigning the wildcard sentinel).
/// - Without lock flags, ownership is double-buffered into `owner_next` and
///   takes effect on the next [`InputRoutingState::new_frame`].
/// - With [`InputFlags::LOCK_THIS_FRAME`] or
///   [`InputFlags::LOCK_UNTIL_RELEASE`], `owner_curr` is updated immediately so
///   subsequent [`test_key_owner`] queries in the same frame enforce the lock.
pub fn set_key_owner(
    state: &mut InputRoutingState,
    key: Key,
    owner_id: Id,
    flags: InputFlags,
) {
    if key == Key::None || owner_id == KEY_OWNER_ANY {
        return;
    }
    let owner = &mut state.owners[key.index()];
    owner.owner_next = owner_id;

    let lock_this_frame = flags.contains(InputFlags::LOCK_THIS_FRAME);
    let lock_until_release = flags.contains(InputFlags::LOCK_UNTIL_RELEASE);
    if lock_this_frame {
        owner.lock_this_frame = true;
    }
    if lock_until_release {
        owner.lock_until_release = true;
    }
    if lock_this_frame || lock_until_release {
        owner.owner_curr = owner_id;
    }
}

/// Tests whether `owner_id` is allowed to read or consume `key`
/// (`ImGui::TestKeyOwner`).
///
/// - [`KEY_OWNER_ANY`] always returns `true`.
/// - When locked (`LOCK_THIS_FRAME` or `LOCK_UNTIL_RELEASE`), only the exact
///   locked owner matches (even if locked with [`KEY_OWNER_NO_OWNER`]).
/// - When unlocked, returns `true` if unowned or owned by `owner_id`.
#[inline]
pub fn test_key_owner(state: &InputRoutingState, key: Key, owner_id: Id) -> bool {
    if key == Key::None {
        return false;
    }
    state.owners[key.index()].allows_owner(owner_id)
}

/// Returns `true` if `owner_id` currently owns the winning route for `chord`,
/// or if `flags` specifies [`InputFlags::ROUTE_ALWAYS`].
pub fn test_shortcut_routing(
    state: &InputRoutingState,
    chord: KeyChord,
    owner_id: Id,
    flags: InputFlags,
) -> bool {
    if normalize_route_type(flags) == InputFlags::ROUTE_ALWAYS {
        return true;
    }
    if !chord.is_valid() {
        return false;
    }
    match state.routing_table.find_routing_data(chord) {
        Some((_, entry)) => entry.routing_curr == owner_id,
        None => false,
    }
}

/// Registers a candidate shortcut route in `state.routing_table` and returns
/// `true` if `owner_id` holds the winning route from the previous frame
/// (`ImGui::SetShortcutRouting`).
///
/// [`InputFlags::ROUTE_ALWAYS`] bypasses table contention and returns `true`
/// immediately.
pub fn shortcut_routing(
    state: &mut InputRoutingState,
    chord: KeyChord,
    flags: InputFlags,
    owner_id: Id,
    focus: &FocusContext,
) -> bool {
    if !chord.is_valid() {
        return false;
    }
    let route = normalize_route_type(flags);
    if route == InputFlags::ROUTE_ALWAYS {
        return true;
    }

    let score = calc_routing_score(flags, focus);
    if score == ROUTING_SCORE_NONE {
        return false;
    }

    let entry = state.routing_table.get_or_create_routing_data(chord);
    if score < entry.routing_next_score
        || (score == entry.routing_next_score && owner_id == entry.routing_next)
    {
        entry.routing_next = owner_id;
        entry.routing_next_score = score;
    }

    entry.routing_curr == owner_id
}

/// Checks whether `chord` was pressed (or repeated when
/// [`InputFlags::REPEAT`] is set) this frame while respecting `owner_id` on
/// both the base key and any required held modifier keys
/// (`ImGui::IsKeyChordPressed`).
pub fn is_key_chord_pressed(
    state: &InputRoutingState,
    chord: KeyChord,
    flags: InputFlags,
    owner_id: Id,
) -> bool {
    let normalized = chord.normalized();
    let key = normalized.key();
    if key == Key::None {
        return false;
    }

    let key_state = &state.keys[key.index()];
    let triggered = key_state.pressed_this_frame
        || (flags.contains(InputFlags::REPEAT) && key_state.repeat_triggered);
    if !normalized.matches_exact(state.key_mods, triggered) {
        return false;
    }
    if !test_key_owner(state, key, owner_id) {
        return false;
    }
    state.test_mods_owner(normalized.mods(), owner_id)
}

/// Evaluates a routed shortcut (`ImGui::Shortcut`): submits a routing bid via
/// [`shortcut_routing`], checks [`is_key_chord_pressed`], and claims ownership
/// of the base key for the remainder of the frame when triggered.
pub fn shortcut(
    state: &mut InputRoutingState,
    chord: KeyChord,
    flags: InputFlags,
    owner_id: Id,
    focus: &FocusContext,
) -> bool {
    if !shortcut_routing(state, chord, flags, owner_id, focus) {
        return false;
    }
    let chord_flags = flags & InputFlags::SUPPORTED_BY_IS_KEY_CHORD_PRESSED;
    if !is_key_chord_pressed(state, chord, chord_flags, owner_id) {
        return false;
    }
    if owner_id != KEY_OWNER_ANY {
        set_key_owner(state, chord.key(), owner_id, InputFlags::LOCK_THIS_FRAME);
    }
    true
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const WIN_A: Id = Id(0x1001);
    const WIN_B: Id = Id(0x2002);
    const WIN_C: Id = Id(0x3003);

    #[test]
    fn key_chord_pack_unpack_and_display() {
        let chord = KeyMods::CTRL | KeyMods::SHIFT | Key::S;
        assert!(chord.is_valid());
        assert!(!chord.is_empty());
        assert!(!chord.is_pure_modifier());
        assert_eq!(chord.key(), Key::S);
        assert_eq!(chord.mods(), KeyMods::CTRL | KeyMods::SHIFT);
        assert_eq!(chord.to_string(), "Ctrl+Shift+S");

        let bare = chord.without_mods();
        assert_eq!(bare.key(), Key::S);
        assert_eq!(bare.mods(), KeyMods::NONE);
        assert_eq!(bare.to_string(), "S");

        let replaced = bare.with_mods(KeyMods::ALT | KeyMods::SUPER);
        assert_eq!(replaced.mods(), KeyMods::ALT | KeyMods::SUPER);
        assert_eq!(replaced.to_string(), "Alt+Super+S");

        assert_eq!(KeyChord::NONE.to_string(), "None");
        assert!(!KeyChord::NONE.is_valid());
        assert!(KeyChord::NONE.is_empty());

        let from_flags = KeyChord::from_key_and_flags(Key::F4, false, false, true, false);
        assert_eq!(from_flags, Key::F4 | KeyMods::ALT);
        assert_eq!(from_flags.to_string(), "Alt+F4");

        // Normalization strips redundant self-modifier bit.
        let ctrl_key = KeyMods::CTRL | Key::LeftCtrl;
        assert!(ctrl_key.is_pure_modifier());
        assert_eq!(ctrl_key.normalized(), KeyChord::from_key(Key::LeftCtrl));

        // Round-trip via raw bits.
        assert_eq!(KeyChord::from_raw(chord.raw()), chord);
        assert_eq!(KeyChord::from_raw(0xFFFF_FFFF).key(), Key::None);
    }

    #[test]
    fn key_chord_matching_policies() {
        let ctrl_s = KeyMods::CTRL | Key::S;

        assert!(ctrl_s.matches_exact(KeyMods::CTRL, true));
        assert!(!ctrl_s.matches_exact(KeyMods::CTRL, false));
        assert!(!ctrl_s.matches_exact(KeyMods::NONE, true));
        assert!(!ctrl_s.matches_exact(KeyMods::CTRL | KeyMods::SHIFT, true));

        assert!(ctrl_s.matches_with_policy(KeyMods::CTRL | KeyMods::SHIFT, true, true));
        assert!(!ctrl_s.matches_with_policy(KeyMods::CTRL | KeyMods::SHIFT, true, false));
        assert!(ctrl_s.is_subset_of(KeyMods::CTRL | KeyMods::ALT));
        assert!(!ctrl_s.is_subset_of(KeyMods::SHIFT));

        // Standalone modifier key ignores its own mod bit.
        let left_ctrl = KeyChord::from_key(Key::LeftCtrl);
        assert!(left_ctrl.matches_exact(KeyMods::CTRL, true));
        assert!(left_ctrl.matches_exact(KeyMods::NONE, true));
        assert!(!left_ctrl.matches_exact(KeyMods::CTRL | KeyMods::SHIFT, true));

        assert!(!KeyChord::NONE.matches_exact(KeyMods::NONE, true));
    }

    #[test]
    fn input_flags_normalization_and_precedence() {
        assert_eq!(
            normalize_route_type(InputFlags::NONE),
            InputFlags::ROUTE_FOCUSED
        );
        assert_eq!(
            normalize_route_type(InputFlags::ROUTE_ACTIVE),
            InputFlags::ROUTE_ACTIVE
        );
        assert_eq!(
            normalize_route_type(InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_FOCUSED),
            InputFlags::ROUTE_GLOBAL
        );
        assert_eq!(
            normalize_route_type(
                InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_ACTIVE | InputFlags::ROUTE_ALWAYS
            ),
            InputFlags::ROUTE_ALWAYS
        );
        assert_eq!(
            normalize_route_type(InputFlags::ROUTE_ACTIVE | InputFlags::ROUTE_FOCUSED),
            InputFlags::ROUTE_ACTIVE
        );

        assert!(InputFlags::LOCK_THIS_FRAME.has_lock_this_frame());
        assert!(InputFlags::LOCK_UNTIL_RELEASE.has_lock_until_release());
        assert!(InputFlags::ROUTE_ALWAYS.is_route_always());
        assert!(InputFlags::ROUTE_GLOBAL.is_route_global());
        assert!(InputFlags::ROUTE_ACTIVE.is_route_active());
        assert!(InputFlags::NONE.is_route_focused());
    }

    #[test]
    fn key_owner_double_buffering_and_locks() {
        let mut state = InputRoutingState::new();

        // Initially unowned: everyone can access.
        assert!(test_key_owner(&state, Key::A, WIN_A));
        assert!(test_key_owner(&state, Key::A, WIN_B));
        assert!(test_key_owner(&state, Key::A, KEY_OWNER_ANY));

        // KEY_OWNER_ANY cannot be assigned as an owner.
        set_key_owner(&mut state, Key::A, KEY_OWNER_ANY, InputFlags::LOCK_THIS_FRAME);
        assert!(test_key_owner(&state, Key::A, WIN_A));

        // Non-locked ownership is double-buffered until next frame.
        set_key_owner(&mut state, Key::A, WIN_A, InputFlags::NONE);
        assert!(test_key_owner(&state, Key::A, WIN_B));
        state.new_frame();
        assert!(test_key_owner(&state, Key::A, WIN_A));
        assert!(!test_key_owner(&state, Key::A, WIN_B));
        assert!(test_key_owner(&state, Key::A, KEY_OWNER_ANY));

        // Without renewal it expires after one frame.
        state.new_frame();
        assert!(test_key_owner(&state, Key::A, WIN_B));

        // LockThisFrame applies immediately on current frame.
        set_key_owner(&mut state, Key::B, WIN_A, InputFlags::LOCK_THIS_FRAME);
        assert!(test_key_owner(&state, Key::B, WIN_A));
        assert!(!test_key_owner(&state, Key::B, WIN_B));
        assert!(test_key_owner(&state, Key::B, KEY_OWNER_ANY));
        // Rolls to normal ownership on frame N+1, then clears on frame N+2.
        state.new_frame();
        assert!(!state.owners[Key::B.index()].lock_this_frame);
        assert!(test_key_owner(&state, Key::B, WIN_A));
        assert!(!test_key_owner(&state, Key::B, WIN_B));
        state.new_frame();
        assert!(test_key_owner(&state, Key::B, WIN_B));

        // Locking with KEY_OWNER_NO_OWNER blocks all real owners.
        set_key_owner(
            &mut state,
            Key::C,
            KEY_OWNER_NO_OWNER,
            InputFlags::LOCK_THIS_FRAME,
        );
        assert!(!test_key_owner(&state, Key::C, WIN_A));
        assert!(test_key_owner(&state, Key::C, KEY_OWNER_NO_OWNER));
        assert!(test_key_owner(&state, Key::C, KEY_OWNER_ANY));
    }

    #[test]
    fn key_owner_lock_until_release_persists_while_held() {
        let mut state = InputRoutingState::new();

        state.set_key_state(Key::Space, true, 0.016);
        set_key_owner(&mut state, Key::Space, WIN_A, InputFlags::LOCK_UNTIL_RELEASE);
        assert!(test_key_owner(&state, Key::Space, WIN_A));
        assert!(!test_key_owner(&state, Key::Space, WIN_B));

        // Stays locked while held across multiple frames.
        for _ in 0..5 {
            state.new_frame();
            assert!(state.owners[Key::Space.index()].lock_until_release);
            assert!(test_key_owner(&state, Key::Space, WIN_A));
            assert!(!test_key_owner(&state, Key::Space, WIN_B));
        }

        // Release clears lock on next new_frame (owner_curr persists 1 frame while owner_next clears).
        state.set_key_state(Key::Space, false, 0.016);
        state.new_frame();
        assert!(!state.owners[Key::Space.index()].lock_until_release);
        assert!(test_key_owner(&state, Key::Space, WIN_A));
        assert!(!test_key_owner(&state, Key::Space, WIN_B));
        state.new_frame();
        assert!(test_key_owner(&state, Key::Space, WIN_B));

        // Setting LockUntilRelease when key is already up clears on next frame.
        set_key_owner(&mut state, Key::D, WIN_A, InputFlags::LOCK_UNTIL_RELEASE);
        assert!(!test_key_owner(&state, Key::D, WIN_B));
        state.new_frame();
        assert!(!state.owners[Key::D.index()].lock_until_release);
        assert!(test_key_owner(&state, Key::D, WIN_A));
        assert!(!test_key_owner(&state, Key::D, WIN_B));
        state.new_frame();
        assert!(test_key_owner(&state, Key::D, WIN_B));
    }

    #[test]
    fn routing_table_linked_lists_and_compaction() {
        let mut table = KeyRoutingTable::new();
        let s = KeyChord::from_key(Key::S);
        let ctrl_s = KeyMods::CTRL | Key::S;
        let ctrl_shift_s = KeyMods::CTRL | KeyMods::SHIFT | Key::S;
        let ctrl_z = KeyMods::CTRL | Key::Z;

        {
            let e = table.get_or_create_routing_data(s);
            e.routing_next = WIN_A;
            e.routing_next_score = 3;
        }
        {
            let e = table.get_or_create_routing_data(ctrl_s);
            e.routing_next = WIN_B;
            e.routing_next_score = 3;
        }
        {
            // Never assigned a winner -> should be compacted away on rollover.
            let _ = table.get_or_create_routing_data(ctrl_shift_s);
        }
        {
            let e = table.get_or_create_routing_data(ctrl_z);
            e.routing_next = WIN_C;
            e.routing_next_score = 254;
        }

        assert_eq!(table.entry_count(), 4);
        assert_eq!(table.iter_key_entries(Key::S).count(), 3);
        assert_eq!(table.iter_key_entries(Key::Z).count(), 1);
        assert!(table.get_routing_data_for_key(Key::A).is_none());

        table.update_for_new_frame();
        assert_eq!(table.entry_count(), 3);
        assert!(table.find_routing_data(ctrl_shift_s).is_none());
        assert_eq!(
            table.find_routing_data(s).unwrap().1.routing_curr,
            WIN_A
        );
        assert_eq!(
            table.find_routing_data(ctrl_s).unwrap().1.routing_curr,
            WIN_B
        );
        assert_eq!(
            table.find_routing_data(ctrl_z).unwrap().1.routing_curr,
            WIN_C
        );

        // Next rollover with no bids compacts everything cleanly.
        table.update_for_new_frame();
        assert_eq!(table.entry_count(), 0);
        assert!(table.get_routing_data_for_key(Key::S).is_none());

        let cap_before = table.entries.capacity();
        table.clear();
        assert_eq!(table.entries.capacity(), cap_before);
    }

    #[test]
    fn routing_score_hierarchy() {
        let active = FocusContext::active(WIN_A, Id(99));
        let focused_0 = FocusContext::focused(WIN_A, 0);
        let focused_1 = FocusContext::focused(WIN_B, 1);
        let focused_deep = FocusContext::focused(WIN_C, 1000);
        let global = FocusContext::global(WIN_A);
        let bg = FocusContext::background();

        let s_over_active = calc_routing_score(
            InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_ACTIVE,
            &global,
        );
        let s_active = calc_routing_score(InputFlags::ROUTE_ACTIVE, &active);
        let s_over_focused = calc_routing_score(
            InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_FOCUSED,
            &global,
        );
        let s_focus_0 = calc_routing_score(InputFlags::ROUTE_FOCUSED, &focused_0);
        let s_focus_1 = calc_routing_score(InputFlags::ROUTE_FOCUSED, &focused_1);
        let s_focus_deep = calc_routing_score(InputFlags::ROUTE_FOCUSED, &focused_deep);
        let s_global = calc_routing_score(InputFlags::ROUTE_GLOBAL, &global);

        assert_eq!(s_over_active, ROUTING_SCORE_OVER_ACTIVE);
        assert_eq!(s_active, ROUTING_SCORE_ACTIVE);
        assert_eq!(s_over_focused, ROUTING_SCORE_OVER_FOCUSED);
        assert_eq!(s_focus_0, ROUTING_SCORE_FOCUSED_BASE);
        assert_eq!(s_focus_1, ROUTING_SCORE_FOCUSED_BASE + 1);
        assert_eq!(s_focus_deep, ROUTING_SCORE_FOCUSED_MAX);
        assert_eq!(s_global, ROUTING_SCORE_GLOBAL);

        assert!(s_over_active < s_active);
        assert!(s_active < s_over_focused);
        assert!(s_over_focused < s_focus_0);
        assert!(s_focus_0 < s_focus_1);
        assert!(s_focus_1 < s_focus_deep);
        assert!(s_focus_deep < s_global);
        assert!(s_global < ROUTING_SCORE_NONE);

        // Ineligible cases.
        assert_eq!(
            calc_routing_score(InputFlags::ROUTE_ACTIVE, &focused_0),
            ROUTING_SCORE_NONE
        );
        assert_eq!(
            calc_routing_score(InputFlags::ROUTE_FOCUSED, &bg),
            ROUTING_SCORE_NONE
        );
        assert_eq!(
            calc_routing_score(
                InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_UNLESS_BG_FOCUSED,
                &bg
            ),
            ROUTING_SCORE_NONE
        );
        assert_eq!(
            calc_routing_score(
                InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_UNLESS_BG_FOCUSED,
                &global
            ),
            ROUTING_SCORE_GLOBAL
        );
        assert_eq!(
            calc_routing_score(InputFlags::ROUTE_ALWAYS, &bg),
            ROUTING_SCORE_OVER_ACTIVE
        );
    }

    #[test]
    fn multi_frame_shortcut_contention_and_claim() {
        let mut state = InputRoutingState::new();
        let ctrl_s = KeyMods::CTRL | Key::S;
        let parent_focus = FocusContext::focused(WIN_A, 1);
        let child_focus = FocusContext::focused(WIN_B, 0);
        let global_ctx = FocusContext::global(WIN_B);

        // Frame 0: parent (depth 1) registers before child (depth 0).
        // Warmup frame returns false for both so draw order never decides winner.
        assert!(!shortcut_routing(
            &mut state,
            ctrl_s,
            InputFlags::ROUTE_FOCUSED,
            WIN_A,
            &parent_focus
        ));
        assert!(!shortcut_routing(
            &mut state,
            ctrl_s,
            InputFlags::ROUTE_FOCUSED,
            WIN_B,
            &child_focus
        ));
        assert_eq!(state.routing_winner_next(ctrl_s), (WIN_B, 3));

        // Frame 1: press Ctrl+S; child (WIN_B) wins and locks Key::S.
        state.new_frame();
        state.set_key_state(Key::LeftCtrl, true, 0.016);
        state.set_key_state(Key::S, true, 0.016);

        assert!(!shortcut(
            &mut state,
            ctrl_s,
            InputFlags::ROUTE_FOCUSED,
            WIN_A,
            &parent_focus
        ));
        assert!(shortcut(
            &mut state,
            ctrl_s,
            InputFlags::ROUTE_FOCUSED,
            WIN_B,
            &child_focus
        ));
        // Key::S is now locked to WIN_B for this frame.
        assert!(!test_key_owner(&state, Key::S, WIN_A));
        assert!(test_key_owner(&state, Key::S, WIN_B));

        // Global OVER_FOCUSED steals priority from child on the following frame.
        assert!(!shortcut_routing(
            &mut state,
            ctrl_s,
            InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_FOCUSED,
            WIN_C,
            &global_ctx
        ));
        state.new_frame();
        assert_eq!(state.routing_winner_curr(ctrl_s), (WIN_C, 2));
        assert!(test_shortcut_routing(
            &state,
            ctrl_s,
            WIN_C,
            InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_FOCUSED
        ));
        assert!(!test_shortcut_routing(
            &state,
            ctrl_s,
            WIN_B,
            InputFlags::ROUTE_FOCUSED
        ));

        // ROUTE_ALWAYS always passes routing test even without bidding.
        assert!(test_shortcut_routing(
            &state,
            ctrl_s,
            WIN_A,
            InputFlags::ROUTE_ALWAYS
        ));
    }

    #[test]
    fn chord_press_respects_repeat_and_modifier_ownership() {
        let mut state = InputRoutingState::new();
        let ctrl_z = KeyMods::CTRL | Key::Z;

        state.set_key_state(Key::LeftCtrl, true, 0.016);
        state.set_key_state(Key::Z, true, 0.016);
        assert!(is_key_chord_pressed(&state, ctrl_z, InputFlags::NONE, WIN_A));

        // Next frame: still held, no press, repeat fires only with REPEAT flag.
        state.new_frame();
        state.set_key_repeat(Key::Z, true);
        assert!(!is_key_chord_pressed(&state, ctrl_z, InputFlags::NONE, WIN_A));
        assert!(is_key_chord_pressed(&state, ctrl_z, InputFlags::REPEAT, WIN_A));

        // Locking the modifier key to WIN_B blocks WIN_A from matching Ctrl+Z.
        set_key_owner(&mut state, Key::LeftCtrl, WIN_B, InputFlags::LOCK_THIS_FRAME);
        assert!(!is_key_chord_pressed(&state, ctrl_z, InputFlags::REPEAT, WIN_A));
        assert!(is_key_chord_pressed(&state, ctrl_z, InputFlags::REPEAT, WIN_B));
        assert!(is_key_chord_pressed(
            &state,
            ctrl_z,
            InputFlags::REPEAT,
            KEY_OWNER_ANY
        ));
    }

    #[test]
    fn typematic_repeat_amount_matches_imgui() {
        assert_eq!(calc_typematic_repeat_amount(0.0, 0.0, 0.275, 0.05), 1);
        assert_eq!(calc_typematic_repeat_amount(0.0, 0.1, 0.275, 0.05), 0);
        assert_eq!(calc_typematic_repeat_amount(0.20, 0.28, 0.275, 0.05), 1);
        assert_eq!(calc_typematic_repeat_amount(0.275, 0.43, 0.275, 0.05), 3);
        assert_eq!(calc_typematic_repeat_amount(0.5, 0.4, 0.275, 0.05), 0);
        assert_eq!(calc_typematic_repeat_amount(0.0, 1.0, 0.275, 0.0), 0);
    }
}
