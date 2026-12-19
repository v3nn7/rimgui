// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Key-chord representation, input flags, key ownership, and owner/score-based
//! shortcut routing table matching Dear ImGui 1.89+ (`ImGuiKeyChord`,
//! `ImGuiInputFlags_`, `ImGuiKeyOwnerData`, `ImGuiKeyRoutingData`,
//! `ImGuiKeyRoutingTable`).
//!
//! Pure safe Rust, zero external crates, zero global mutable state, and zero
//! heap allocations per frame after warmup.

use core::fmt::Write;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::internal::{Io, Window};
use crate::types::{Id, Key, StackFmt, WindowIdx, hash_str};

// ---------------------------------------------------------------------------
// Key owner sentinel constants (ImGuiKeyOwner_*)
// ---------------------------------------------------------------------------

/// Indicates that no owner currently holds a key (`ImGuiKeyOwner_NoOwner`).
pub const KEY_OWNER_NO_OWNER: Id = Id::INVALID;

/// Wildcard owner accepted by [`ShortcutRoutingState::test_key_owner`]
/// regardless of current owner or locks (`ImGuiKeyOwner_Any`).
pub const KEY_OWNER_ANY: Id = Id(u32::MAX);

/// Legacy alias matching Dear ImGui 1.89's `ImGuiKeyOwner_None`.
pub const KEY_OWNER_NONE: Id = KEY_OWNER_NO_OWNER;

/// Routing score sentinel meaning "no valid route / cannot match".
pub const ROUTING_SCORE_NONE: u8 = u8::MAX;

/// Routing score for `InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_ACTIVE`.
pub const ROUTING_SCORE_OVER_ACTIVE: u8 = 0;

/// Routing score for `InputFlags::ROUTE_ACTIVE`.
pub const ROUTING_SCORE_ACTIVE: u8 = 1;

/// Routing score for `InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_FOCUSED`.
pub const ROUTING_SCORE_OVER_FOCUSED: u8 = 2;

/// Base routing score for `InputFlags::ROUTE_FOCUSED` (`depth = 0`).
/// Higher ancestor depths add `+depth`, clamped below [`ROUTING_SCORE_GLOBAL`].
pub const ROUTING_SCORE_FOCUSED_BASE: u8 = 3;

/// Maximum routing score reserved for focused routes so focused windows always
/// beat plain global routes.
pub const ROUTING_SCORE_FOCUSED_MAX: u8 = 253;

/// Routing score for plain `InputFlags::ROUTE_GLOBAL`.
pub const ROUTING_SCORE_GLOBAL: u8 = 254;

/// Empty sentinel for [`ShortcutRoutingData::next_entry_index`] and
/// [`ShortcutRoutingTable::index`] (`ImGuiKeyRoutingIndex = -1`).
pub const ROUTING_INDEX_NONE: i16 = -1;

/// Default owner ID used when a global shortcut is registered outside any window.
#[inline]
pub fn global_shortcut_owner_id() -> Id {
    hash_str(b"#GLOBAL_SHORTCUT", 0)
}

// ---------------------------------------------------------------------------
// KeyMods (ImGuiMod_*)
// ---------------------------------------------------------------------------

define_flags! {
    /// Keyboard modifier bitflags stored in the upper bits of a [`KeyChord`],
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

/// Returns the [`KeyMods`] bit corresponding to a standalone modifier [`Key`],
/// or [`KeyMods::NONE`] for non-modifier keys.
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

/// Returns `true` if `key` is a left/right modifier key.
#[inline]
pub const fn is_modifier_key(key: Key) -> bool {
    !key_to_mod(key).is_empty()
}

/// Reads the active modifier flags from [`Io`].
#[inline]
pub fn get_key_mods(io: &Io) -> KeyMods {
    let mut mods = KeyMods::NONE;
    if io.key_ctrl {
        mods.insert(KeyMods::CTRL);
    }
    if io.key_shift {
        mods.insert(KeyMods::SHIFT);
    }
    if io.key_alt {
        mods.insert(KeyMods::ALT);
    }
    if io.key_super {
        mods.insert(KeyMods::SUPER);
    }
    mods
}

/// Returns the canonical Dear ImGui display name for a [`Key`].
pub const fn key_name(key: Key) -> &'static str {
    match key {
        Key::None => "None",
        Key::Tab => "Tab",
        Key::LeftArrow => "LeftArrow",
        Key::RightArrow => "RightArrow",
        Key::UpArrow => "UpArrow",
        Key::DownArrow => "DownArrow",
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
        Key::KeyPadEnter => "KeypadEnter",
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
// KeyChord (ImGuiKeyChord)
// ---------------------------------------------------------------------------

/// Packed combination of a [`Key`] (low 12 bits) and [`KeyMods`] (bits 12..16),
/// matching Dear ImGui's `ImGuiKeyChord`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyChord(pub u32);

impl KeyChord {
    /// Empty chord (`Key::None | KeyMods::NONE`).
    pub const NONE: Self = Self(0);

    /// Bitmask selecting the [`Key`] discriminant portion of the chord.
    pub const KEY_MASK: u32 = 0x0FFF;

    /// Bitmask selecting the [`KeyMods`] portion of the chord.
    pub const MOD_MASK: u32 = KeyMods::MASK.0;

    /// Creates a chord from a [`Key`] and modifier flags.
    #[inline]
    pub const fn new(key: Key, mods: KeyMods) -> Self {
        Self((key.index() as u32 & Self::KEY_MASK) | (mods.0 & Self::MOD_MASK))
    }

    /// Creates a chord with a single [`Key`] and no modifiers.
    #[inline]
    pub const fn from_key(key: Key) -> Self {
        Self(key.index() as u32 & Self::KEY_MASK)
    }

    /// Creates a chord containing only modifier flags (`Key::None | mods`).
    #[inline]
    pub const fn from_mods(mods: KeyMods) -> Self {
        Self(mods.0 & Self::MOD_MASK)
    }

    /// Wraps raw packed chord bits.
    #[inline]
    pub const fn from_raw(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw packed chord bits.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` if neither a key nor any modifier bit is set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the raw numeric key index masked from the lower 12 bits.
    #[inline]
    pub const fn key_raw(self) -> u16 {
        (self.0 & Self::KEY_MASK) as u16
    }

    /// Decodes the [`Key`] component, returning [`Key::None`] if invalid.
    #[inline]
    pub const fn key(self) -> Key {
        match Key::from_index(self.key_raw()) {
            Some(k) => k,
            None => Key::None,
        }
    }

    /// Returns `true` if the key component decodes to a valid non-`None` [`Key`].
    #[inline]
    pub const fn has_valid_key(self) -> bool {
        match Key::from_index(self.key_raw()) {
            Some(k) => !matches!(k, Key::None),
            None => false,
        }
    }

    /// Returns the [`KeyMods`] flags stored in the chord.
    #[inline]
    pub const fn mods(self) -> KeyMods {
        KeyMods(self.0 & Self::MOD_MASK)
    }

    /// Returns `true` if all bits in `mods` are present in this chord.
    #[inline]
    pub const fn has_mods(self, mods: KeyMods) -> bool {
        (self.0 & mods.0) == mods.0
    }

    /// Replaces the [`Key`] component while keeping existing modifiers.
    #[inline]
    pub const fn with_key(self, key: Key) -> Self {
        Self((self.0 & Self::MOD_MASK) | (key.index() as u32 & Self::KEY_MASK))
    }

    /// Combines additional [`KeyMods`] bits onto this chord.
    #[inline]
    pub const fn with_mods(self, mods: KeyMods) -> Self {
        Self(self.0 | (mods.0 & Self::MOD_MASK))
    }

    /// Normalizes a chord matching Dear ImGui's `FixupKeyChord`:
    ///
    /// - When `mac_osx_behaviors` is `true`, swaps `KeyMods::CTRL` and
    ///   `KeyMods::SUPER` (matching macOS Command vs Ctrl conventions).
    /// - If the chord's key is itself a modifier key (e.g. `Key::LeftCtrl`),
    ///   strips the redundant matching modifier bit (e.g. `KeyMods::CTRL`).
    #[inline]
    pub fn fixup(self, mac_osx_behaviors: bool) -> Self {
        let key = self.key();
        let mut mods = self.mods();

        if mac_osx_behaviors {
            let has_ctrl = mods.contains(KeyMods::CTRL);
            let has_super = mods.contains(KeyMods::SUPER);
            mods.set(KeyMods::CTRL, has_super);
            mods.set(KeyMods::SUPER, has_ctrl);
        }

        let self_mod = key_to_mod(key);
        if !self_mod.is_empty() {
            mods.remove(self_mod);
        }

        Self::new(key, mods)
    }

    /// Formats the chord into a fixed-capacity [`StackFmt`] buffer with zero
    /// heap allocation (e.g. `"Ctrl+Shift+S"`), matching `ImGui::GetKeyChordName`.
    pub fn format_name<const N: usize>(self, buf: &mut StackFmt<N>, mac_osx_behaviors: bool) -> core::fmt::Result {
        let key = self.key();
        let mods = self.mods();
        if key == Key::None && mods.is_empty() {
            return buf.write_str("None");
        }

        let mut wrote_any = false;
        let mod_order: [(KeyMods, &str); 4] = if mac_osx_behaviors {
            [
                (KeyMods::CTRL, "Ctrl"),
                (KeyMods::ALT, "Opt"),
                (KeyMods::SHIFT, "Shift"),
                (KeyMods::SUPER, "Cmd"),
            ]
        } else {
            [
                (KeyMods::CTRL, "Ctrl"),
                (KeyMods::SHIFT, "Shift"),
                (KeyMods::ALT, "Alt"),
                (KeyMods::SUPER, "Super"),
            ]
        };

        for (flag, label) in mod_order {
            if mods.contains(flag) {
                if wrote_any {
                    buf.write_str("+")?;
                }
                buf.write_str(label)?;
                wrote_any = true;
            }
        }

        if key != Key::None {
            if wrote_any {
                buf.write_str("+")?;
            }
            buf.write_str(key_name(key))?;
        }

        Ok(())
    }
}

impl From<Key> for KeyChord {
    #[inline]
    fn from(key: Key) -> Self {
        Self::from_key(key)
    }
}

impl From<KeyMods> for KeyChord {
    #[inline]
    fn from(mods: KeyMods) -> Self {
        Self::from_mods(mods)
    }
}

impl BitOr<KeyMods> for KeyChord {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: KeyMods) -> Self {
        self.with_mods(rhs)
    }
}

impl BitOr<Key> for KeyChord {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Key) -> Self {
        self.with_key(rhs)
    }
}

impl BitOr<Key> for KeyMods {
    type Output = KeyChord;
    #[inline]
    fn bitor(self, rhs: Key) -> KeyChord {
        KeyChord::new(rhs, self)
    }
}

impl BitOr<KeyChord> for KeyMods {
    type Output = KeyChord;
    #[inline]
    fn bitor(self, rhs: KeyChord) -> KeyChord {
        rhs.with_mods(self)
    }
}

// ---------------------------------------------------------------------------
// InputFlags (ImGuiInputFlags_ + ImGuiInputFlagsPrivate_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Input query, repeat, locking, and shortcut routing flags matching Dear
    /// ImGui 1.89–1.91's `ImGuiInputFlags_` and `ImGuiInputFlagsPrivate_`.
    pub struct InputFlags(u32) {
        const NONE = 0;

        /// Enable key repeat (`MUST BE == 1`).
        const REPEAT = 1 << 0;

        // Private repeat rate & repeat-until options (bits 1..7)
        const REPEAT_RATE_DEFAULT = 1 << 1;
        const REPEAT_RATE_NAV_MOVE = 1 << 2;
        const REPEAT_RATE_NAV_TWEAK = 1 << 3;
        const REPEAT_UNTIL_RELEASE = 1 << 4;
        const REPEAT_UNTIL_KEY_MODS_CHANGE = 1 << 5;
        const REPEAT_UNTIL_KEY_MODS_CHANGE_FROM_NONE = 1 << 6;
        const REPEAT_UNTIL_OTHER_KEY_PRESS = 1 << 7;

        // Routing policies (mutually exclusive!)
        /// Route to active item only.
        const ROUTE_ACTIVE = 1 << 10;
        /// Route to windows in the focus stack (default). Deep-most focused window wins.
        const ROUTE_FOCUSED = 1 << 11;
        /// Global route unless a focused window or active item registered the route.
        const ROUTE_GLOBAL = 1 << 12;
        /// Do not register a route; poll keys directly.
        const ROUTE_ALWAYS = 1 << 13;

        // Routing options
        /// Global route option: higher priority than focused routes (unless active item).
        const ROUTE_OVER_FOCUSED = 1 << 14;
        /// Global route option: higher priority than active items.
        const ROUTE_OVER_ACTIVE = 1 << 15;
        /// Global route option: ignored when no window is focused.
        const ROUTE_UNLESS_BG_FOCUSED = 1 << 16;
        /// Evaluate focused route from the root window instead of current window.
        const ROUTE_FROM_ROOT_WINDOW = 1 << 17;

        // SetNextItemShortcut tooltip flag
        const TOOLTIP = 1 << 18;

        // Private locking options
        const LOCK_THIS_FRAME = 1 << 20;
        const LOCK_UNTIL_RELEASE = 1 << 21;

        // Private item key owner condition options
        const COND_HOVERED = 1 << 22;
        const COND_ACTIVE = 1 << 23;
        const COND_DEFAULT = Self::COND_HOVERED.0 | Self::COND_ACTIVE.0;

        // Composite masks
        const REPEAT_RATE_MASK = Self::REPEAT_RATE_DEFAULT.0
            | Self::REPEAT_RATE_NAV_MOVE.0
            | Self::REPEAT_RATE_NAV_TWEAK.0;
        const REPEAT_UNTIL_MASK = Self::REPEAT_UNTIL_RELEASE.0
            | Self::REPEAT_UNTIL_KEY_MODS_CHANGE.0
            | Self::REPEAT_UNTIL_KEY_MODS_CHANGE_FROM_NONE.0
            | Self::REPEAT_UNTIL_OTHER_KEY_PRESS.0;
        const REPEAT_MASK = Self::REPEAT.0
            | Self::REPEAT_RATE_MASK.0
            | Self::REPEAT_UNTIL_MASK.0;
        const COND_MASK = Self::COND_HOVERED.0 | Self::COND_ACTIVE.0;
        const ROUTE_TYPE_MASK = Self::ROUTE_ACTIVE.0
            | Self::ROUTE_FOCUSED.0
            | Self::ROUTE_GLOBAL.0
            | Self::ROUTE_ALWAYS.0;
        const ROUTE_OPTIONS_MASK = Self::ROUTE_OVER_FOCUSED.0
            | Self::ROUTE_OVER_ACTIVE.0
            | Self::ROUTE_UNLESS_BG_FOCUSED.0
            | Self::ROUTE_FROM_ROOT_WINDOW.0;

        const SUPPORTED_BY_IS_KEY_PRESSED = Self::REPEAT_MASK.0;
        const SUPPORTED_BY_IS_MOUSE_CLICKED = Self::REPEAT.0;
        const SUPPORTED_BY_SHORTCUT = Self::REPEAT_MASK.0
            | Self::ROUTE_TYPE_MASK.0
            | Self::ROUTE_OPTIONS_MASK.0;
        const SUPPORTED_BY_SET_NEXT_ITEM_SHORTCUT = Self::SUPPORTED_BY_SHORTCUT.0
            | Self::TOOLTIP.0;
        const SUPPORTED_BY_SET_KEY_OWNER = Self::LOCK_THIS_FRAME.0
            | Self::LOCK_UNTIL_RELEASE.0;
        const SUPPORTED_BY_SET_ITEM_KEY_OWNER = Self::SUPPORTED_BY_SET_KEY_OWNER.0
            | Self::COND_MASK.0;
    }
}

/// Extracts the routing policy bit from `flags`, defaulting to
/// [`InputFlags::ROUTE_FOCUSED`] when none is set.
#[inline]
pub const fn normalize_route_type(flags: InputFlags) -> InputFlags {
    let rt = InputFlags(flags.0 & InputFlags::ROUTE_TYPE_MASK.0);
    if rt.0 == 0 {
        InputFlags::ROUTE_FOCUSED
    } else {
        rt
    }
}

// ---------------------------------------------------------------------------
// Repeat helper (CalcTypematicRepeatAmount)
// ---------------------------------------------------------------------------

/// Computes the number of key-press events triggered this frame for `key` under
/// the given typematic `repeat_delay` and `repeat_rate` (`0` = not pressed,
/// `1` = initial press or single repeat, `>1` = multiple repeats on a slow frame).
pub fn calc_typematic_repeat_amount(
    io: &Io,
    key: Key,
    repeat_delay: f32,
    repeat_rate: f32,
) -> i32 {
    let t = io.keys_down_duration[key.index()];
    if t < 0.0 {
        return 0;
    }
    if t == 0.0 {
        return 1;
    }
    if repeat_rate <= 0.0 {
        return 0;
    }
    let dt = io.delta_time.max(0.0);
    let prev = (t - dt).max(0.0);
    if t <= repeat_delay {
        return 0;
    }
    let n0 = if prev <= repeat_delay {
        -1
    } else {
        ((prev - repeat_delay) / repeat_rate).floor() as i32
    };
    let n1 = ((t - repeat_delay) / repeat_rate).floor() as i32;
    (n1 - n0).max(0)
}

/// Resolves `(repeat_delay, repeat_rate)` from `io` and `flags`.
#[inline]
pub fn resolve_repeat_params(io: &Io, flags: InputFlags) -> (f32, f32) {
    if flags.contains(InputFlags::REPEAT_RATE_NAV_TWEAK) {
        (io.key_repeat_delay, 0.025)
    } else {
        (io.key_repeat_delay, io.key_repeat_rate)
    }
}

// ---------------------------------------------------------------------------
// KeyOwnerData (ImGuiKeyOwnerData)
// ---------------------------------------------------------------------------

/// Per-key ownership and lock state matching Dear ImGui's `ImGuiKeyOwnerData`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KeyOwnerData {
    /// Owner ID active for queries during the current frame.
    pub owner_curr: Id,
    /// Owner ID accumulated for the next frame.
    pub owner_next: Id,
    /// When `true`, only [`Self::owner_curr`] (and `KEY_OWNER_ANY`) may read the key this frame.
    pub lock_this_frame: bool,
    /// When `true`, ownership and lock persist across frames until the key is released.
    pub lock_until_release: bool,
}

impl KeyOwnerData {
    pub const EMPTY: Self = Self {
        owner_curr: KEY_OWNER_NO_OWNER,
        owner_next: KEY_OWNER_NO_OWNER,
        lock_this_frame: false,
        lock_until_release: false,
    };
}

impl Default for KeyOwnerData {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

// ---------------------------------------------------------------------------
// ShortcutRoutingData (ImGuiKeyRoutingData)
// ---------------------------------------------------------------------------

/// Single entry in the per-key intrusive linked list inside
/// [`ShortcutRoutingTable`], matching Dear ImGui's `ImGuiKeyRoutingData`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShortcutRoutingData {
    /// Index of the next entry in [`ShortcutRoutingTable::entries`] for the
    /// same base [`Key`], or [`ROUTING_INDEX_NONE`] (`-1`) at the tail.
    pub next_entry_index: i16,
    /// Packed [`KeyMods`] bits (`0xF000` mask fits cleanly inside `u16`).
    pub mods: u16,
    /// Winning score from the previous frame (lower is higher priority).
    pub routing_curr_score: u8,
    /// Best score accumulated so far during the current frame.
    pub routing_next_score: u8,
    /// Owner ID that won routing for the current frame.
    pub routing_curr: Id,
    /// Best candidate owner ID for the next frame.
    pub routing_next: Id,
}

impl ShortcutRoutingData {
    pub const EMPTY: Self = Self {
        next_entry_index: ROUTING_INDEX_NONE,
        mods: 0,
        routing_curr_score: ROUTING_SCORE_NONE,
        routing_next_score: ROUTING_SCORE_NONE,
        routing_curr: KEY_OWNER_NO_OWNER,
        routing_next: KEY_OWNER_NO_OWNER,
    };
}

impl Default for ShortcutRoutingData {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

// ---------------------------------------------------------------------------
// ShortcutRoutingTable (ImGuiKeyRoutingTable)
// ---------------------------------------------------------------------------

/// Double-buffered, zero-allocation-after-warmup key-chord routing table
/// matching Dear ImGui's `ImGuiKeyRoutingTable`.
///
/// Each [`Key`] heads an intrusive singly linked list of [`ShortcutRoutingData`]
/// entries indexed by modifier mask inside a flat `Vec`. Every frame in
/// [`Self::update`], entries with a valid `routing_next` roll over to
/// `routing_curr`, dead entries are compacted out, and the backing buffers are
/// swapped and reused without reallocating.
#[derive(Clone, Debug)]
pub struct ShortcutRoutingTable {
    /// Head entry index per [`Key`] (`ROUTING_INDEX_NONE` when empty).
    pub index: [i16; Key::COUNT],
    /// Active routing entries for the current frame.
    pub entries: Vec<ShortcutRoutingData>,
    /// Scratch buffer reused across frames during [`Self::update`].
    entries_next: Vec<ShortcutRoutingData>,
}

impl Default for ShortcutRoutingTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ShortcutRoutingTable {
    /// Creates an empty routing table with no heap allocation until first use.
    #[inline]
    pub const fn new() -> Self {
        Self {
            index: [ROUTING_INDEX_NONE; Key::COUNT],
            entries: Vec::new(),
            entries_next: Vec::new(),
        }
    }

    /// Clears all routing entries while preserving allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.index = [ROUTING_INDEX_NONE; Key::COUNT];
        self.entries.clear();
        self.entries_next.clear();
    }

    /// Advances routing state to a new frame (`NewFrame` rollover).
    ///
    /// Moves `routing_next` / `routing_next_score` into `routing_curr` /
    /// `routing_curr_score`, drops entries that were not requested last frame,
    /// and swaps the flat entry buffers without allocating after warmup.
    pub fn update(&mut self) {
        self.entries_next.clear();
        for key_idx in 0..Key::COUNT {
            let mut entry_idx = self.index[key_idx];
            self.index[key_idx] = ROUTING_INDEX_NONE;
            while entry_idx != ROUTING_INDEX_NONE {
                let entry = self.entries[entry_idx as usize];
                if entry.routing_next != KEY_OWNER_NO_OWNER {
                    let new_idx = self.entries_next.len() as i16;
                    self.entries_next.push(ShortcutRoutingData {
                        next_entry_index: self.index[key_idx],
                        mods: entry.mods,
                        routing_curr_score: entry.routing_next_score,
                        routing_next_score: ROUTING_SCORE_NONE,
                        routing_curr: entry.routing_next,
                        routing_next: KEY_OWNER_NO_OWNER,
                    });
                    self.index[key_idx] = new_idx;
                }
                entry_idx = entry.next_entry_index;
            }
        }
        core::mem::swap(&mut self.entries, &mut self.entries_next);
    }

    /// Returns the index into [`Self::entries`] for `key_chord`, if present.
    pub fn find_entry_index(&self, key_chord: KeyChord) -> Option<usize> {
        let key = key_chord.key();
        if key == Key::None {
            return None;
        }
        let mods = key_chord.mods().bits() as u16;
        let mut entry_idx = self.index[key.index()];
        while entry_idx != ROUTING_INDEX_NONE {
            let idx = entry_idx as usize;
            if self.entries[idx].mods == mods {
                return Some(idx);
            }
            entry_idx = self.entries[idx].next_entry_index;
        }
        None
    }

    /// Returns a shared reference to the routing entry for `key_chord`, if any.
    #[inline]
    pub fn get_entry(&self, key_chord: KeyChord) -> Option<&ShortcutRoutingData> {
        self.find_entry_index(key_chord).map(|idx| &self.entries[idx])
    }

    /// Returns a mutable reference to the routing entry for `key_chord`, if any.
    #[inline]
    pub fn get_entry_mut(&mut self, key_chord: KeyChord) -> Option<&mut ShortcutRoutingData> {
        self.find_entry_index(key_chord)
            .map(|idx| &mut self.entries[idx])
    }

    /// Returns the existing routing entry for `key_chord`, or appends a new
    /// empty entry linked at the head of that key's list.
    ///
    /// Returns `None` if `key_chord` has `Key::None` or the table has reached
    /// `i16::MAX` entries.
    pub fn get_or_add_entry(&mut self, key_chord: KeyChord) -> Option<&mut ShortcutRoutingData> {
        let key = key_chord.key();
        if key == Key::None {
            return None;
        }
        if let Some(idx) = self.find_entry_index(key_chord) {
            return Some(&mut self.entries[idx]);
        }
        if self.entries.len() >= i16::MAX as usize {
            return None;
        }
        let key_idx = key.index();
        let new_idx = self.entries.len() as i16;
        let prev_head = self.index[key_idx];
        self.entries.push(ShortcutRoutingData {
            next_entry_index: prev_head,
            mods: key_chord.mods().bits() as u16,
            routing_curr_score: ROUTING_SCORE_NONE,
            routing_next_score: ROUTING_SCORE_NONE,
            routing_curr: KEY_OWNER_NO_OWNER,
            routing_next: KEY_OWNER_NO_OWNER,
        });
        self.index[key_idx] = new_idx;
        Some(&mut self.entries[new_idx as usize])
    }

    /// Returns the number of live routing entries currently in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the routing table currently holds no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the winning owner ID for `key_chord` during the current frame,
    /// or [`KEY_OWNER_NO_OWNER`] if unrouted.
    #[inline]
    pub fn current_owner(&self, key_chord: KeyChord) -> Id {
        self.get_entry(key_chord)
            .map(|e| e.routing_curr)
            .unwrap_or(KEY_OWNER_NO_OWNER)
    }

    /// Returns `true` if `owner_id` won routing for `key_chord` this frame.
    #[inline]
    pub fn test_routing(&self, key_chord: KeyChord, owner_id: Id) -> bool {
        if owner_id == KEY_OWNER_NO_OWNER {
            return false;
        }
        self.current_owner(key_chord) == owner_id
    }
}

// ---------------------------------------------------------------------------
// Focus-stack depth & routing score calculation
// ---------------------------------------------------------------------------

/// Input snapshot required to compute a shortcut routing score without holding
/// mutable borrows across [`Context`].
#[derive(Copy, Clone, Debug)]
pub struct RoutingFocusInfo {
    pub current_window_idx: WindowIdx,
    pub nav_window_idx: WindowIdx,
    pub active_id: Id,
}

impl RoutingFocusInfo {
    /// Captures the relevant focus/active indices from a [`Context`].
    #[inline]
    pub fn from_context(ctx: &Context) -> Self {
        Self {
            current_window_idx: ctx.current_window_idx,
            nav_window_idx: ctx.nav_window_idx,
            active_id: ctx.active_id,
        }
    }
}

/// Walks from `start` up `parent_window_idx` looking for `target`.
///
/// Returns `Some(0)` if `start == target`, `Some(1)` if `target` is the parent
/// of `start`, etc., or `None` if `target` is not on the focus chain.
/// Iteration is bounded by `windows.len()` to prevent loops on malformed data.
pub fn window_focus_depth(windows: &[Window], start: WindowIdx, target: WindowIdx) -> Option<u32> {
    if !start.is_valid() || !target.is_valid() {
        return None;
    }
    let mut cur = start;
    let mut depth = 0u32;
    let max_steps = windows.len();
    while cur.is_valid() && (depth as usize) <= max_steps {
        if cur == target {
            return Some(depth);
        }
        let win = windows.get(cur.as_usize())?;
        if !win.parent_window_idx.is_valid() || win.parent_window_idx == cur {
            break;
        }
        cur = win.parent_window_idx;
        depth += 1;
    }
    None
}

/// Resolves an explicit or implicit (`KEY_OWNER_NO_OWNER`) owner ID according
/// to the routing policy and current window/active state.
pub fn resolve_shortcut_owner(
    windows: &[Window],
    focus: RoutingFocusInfo,
    flags: InputFlags,
    owner_id: Id,
) -> Id {
    if owner_id != KEY_OWNER_NO_OWNER {
        return owner_id;
    }
    let route_type = normalize_route_type(flags);
    if route_type == InputFlags::ROUTE_ACTIVE {
        return focus.active_id;
    }
    if focus.current_window_idx.is_valid()
        && let Some(win) = windows.get(focus.current_window_idx.as_usize())
    {
        if flags.contains(InputFlags::ROUTE_FROM_ROOT_WINDOW)
            && win.root_window_idx.is_valid()
            && let Some(root) = windows.get(win.root_window_idx.as_usize())
        {
            return root.id;
        }
        return win.id;
    }
    if route_type == InputFlags::ROUTE_GLOBAL {
        return global_shortcut_owner_id();
    }
    KEY_OWNER_NO_OWNER
}

/// Computes the Dear ImGui routing score (`0..=255`, lower is higher priority)
/// for a candidate shortcut registration.
///
/// Priority ordering (lowest wins):
/// 1. [`ROUTING_SCORE_OVER_ACTIVE`] (`0`): `ROUTE_GLOBAL | ROUTE_OVER_ACTIVE`
/// 2. [`ROUTING_SCORE_ACTIVE`] (`1`): `ROUTE_ACTIVE` matching `focus.active_id`
/// 3. [`ROUTING_SCORE_OVER_FOCUSED`] (`2`): `ROUTE_GLOBAL | ROUTE_OVER_FOCUSED`
/// 4. [`ROUTING_SCORE_FOCUSED_BASE`]..=[`ROUTING_SCORE_FOCUSED_MAX`] (`3..=253`):
///    `ROUTE_FOCUSED` with `depth = 0` at `nav_window_idx`, increasing up the parent chain
/// 5. [`ROUTING_SCORE_GLOBAL`] (`254`): plain `ROUTE_GLOBAL`
/// 6. [`ROUTING_SCORE_NONE`] (`255`): cannot route
pub fn calc_routing_score(
    windows: &[Window],
    focus: RoutingFocusInfo,
    flags: InputFlags,
    owner_id: Id,
) -> u8 {
    let route_type = normalize_route_type(flags);
    debug_assert!(
        route_type.bits().is_power_of_two(),
        "InputFlags routing policies are mutually exclusive"
    );

    if route_type == InputFlags::ROUTE_ACTIVE {
        return if focus.active_id.is_valid() && owner_id == focus.active_id {
            ROUTING_SCORE_ACTIVE
        } else {
            ROUTING_SCORE_NONE
        };
    }

    if route_type == InputFlags::ROUTE_GLOBAL {
        if flags.contains(InputFlags::ROUTE_UNLESS_BG_FOCUSED) && !focus.nav_window_idx.is_valid() {
            return ROUTING_SCORE_NONE;
        }
        if flags.contains(InputFlags::ROUTE_OVER_ACTIVE) {
            return ROUTING_SCORE_OVER_ACTIVE;
        }
        if flags.contains(InputFlags::ROUTE_OVER_FOCUSED) {
            return ROUTING_SCORE_OVER_FOCUSED;
        }
        return ROUTING_SCORE_GLOBAL;
    }

    if route_type == InputFlags::ROUTE_FOCUSED {
        if !focus.nav_window_idx.is_valid() || !focus.current_window_idx.is_valid() {
            return ROUTING_SCORE_NONE;
        }
        let mut location = focus.current_window_idx;
        if flags.contains(InputFlags::ROUTE_FROM_ROOT_WINDOW)
            && let Some(win) = windows.get(location.as_usize())
            && win.root_window_idx.is_valid()
        {
            location = win.root_window_idx;
        }
        if let Some(depth) = window_focus_depth(windows, focus.nav_window_idx, location) {
            let max_depth = (ROUTING_SCORE_FOCUSED_MAX - ROUTING_SCORE_FOCUSED_BASE) as u32;
            return ROUTING_SCORE_FOCUSED_BASE + depth.min(max_depth) as u8;
        }
        return ROUTING_SCORE_NONE;
    }

    // ROUTE_ALWAYS does not participate in the routing table.
    ROUTING_SCORE_NONE
}

// ---------------------------------------------------------------------------
// ShortcutRoutingState (combines key ownership + routing table)
// ---------------------------------------------------------------------------

/// Standalone key-ownership and shortcut-routing subsystem designed to live
/// inside [`Context`] with zero allocations per frame after warmup.
#[derive(Clone, Debug)]
pub struct ShortcutRoutingState {
    pub key_owners: [KeyOwnerData; Key::COUNT],
    pub routing_table: ShortcutRoutingTable,
    /// When `true`, swaps Ctrl and Super inside [`KeyChord::fixup`] (macOS behavior).
    pub mac_osx_behaviors: bool,
}

impl Default for ShortcutRoutingState {
    fn default() -> Self {
        Self::new()
    }
}

impl ShortcutRoutingState {
    /// Creates a fresh routing state with empty ownership and routing tables.
    #[inline]
    pub const fn new() -> Self {
        Self {
            key_owners: [KeyOwnerData::EMPTY; Key::COUNT],
            routing_table: ShortcutRoutingTable::new(),
            mac_osx_behaviors: false,
        }
    }

    /// Resets all ownership records and clears routing entries (retaining capacity).
    pub fn clear(&mut self) {
        self.key_owners = [KeyOwnerData::EMPTY; Key::COUNT];
        self.routing_table.clear();
    }

    /// Advances key ownership and shortcut routing state at the start of a new frame.
    ///
    /// Call once inside `new_frame` after input events have updated `io.keys_down`.
    pub fn new_frame(&mut self, io: &Io) {
        for key_idx in 0..Key::COUNT {
            let owner = &mut self.key_owners[key_idx];
            let down = io.keys_down[key_idx];
            if owner.lock_until_release && !down {
                owner.lock_until_release = false;
            }
            owner.owner_curr = owner.owner_next;
            owner.owner_next = if owner.lock_until_release {
                owner.owner_curr
            } else {
                KEY_OWNER_NO_OWNER
            };
            owner.lock_this_frame = owner.lock_until_release;
        }
        self.routing_table.update();
    }

    // -----------------------------------------------------------------------
    // Key ownership API (SetKeyOwner / TestKeyOwner / GetKeyOwner)
    // -----------------------------------------------------------------------

    /// Returns the current owner ID of `key` for this frame.
    #[inline]
    pub fn get_key_owner(&self, key: Key) -> Id {
        self.key_owners[key.index()].owner_curr
    }

    /// Tests whether `owner_id` is allowed to read `key` this frame
    /// (`ImGui::TestKeyOwner`).
    #[inline]
    pub fn test_key_owner(&self, key: Key, owner_id: Id) -> bool {
        if owner_id == KEY_OWNER_ANY {
            return true;
        }
        let data = &self.key_owners[key.index()];
        if data.lock_this_frame {
            return owner_id != KEY_OWNER_NO_OWNER && data.owner_curr == owner_id;
        }
        data.owner_curr == KEY_OWNER_NO_OWNER || data.owner_curr == owner_id
    }

    /// Assigns ownership of `key` to `owner_id` (`ImGui::SetKeyOwner`).
    ///
    /// Supports [`InputFlags::LOCK_THIS_FRAME`] and [`InputFlags::LOCK_UNTIL_RELEASE`].
    #[inline]
    pub fn set_key_owner(&mut self, key: Key, owner_id: Id, flags: InputFlags) {
        if key == Key::None {
            return;
        }
        let data = &mut self.key_owners[key.index()];
        data.owner_curr = owner_id;
        data.owner_next = owner_id;
        if flags.contains(InputFlags::LOCK_UNTIL_RELEASE) {
            data.lock_until_release = true;
            data.lock_this_frame = true;
        } else if flags.contains(InputFlags::LOCK_THIS_FRAME) {
            data.lock_this_frame = true;
        }
    }

    /// Assigns ownership for the base key and any active modifier keys in
    /// `key_chord` (`ImGui::SetKeyOwnersForKeyChord`).
    pub fn set_key_owners_for_key_chord(
        &mut self,
        io: &Io,
        key_chord: KeyChord,
        owner_id: Id,
        flags: InputFlags,
    ) {
        let chord = key_chord.fixup(self.mac_osx_behaviors);
        let key = chord.key();
        if key != Key::None {
            self.set_key_owner(key, owner_id, flags);
        }
        let mods = chord.mods();
        if mods.contains(KeyMods::CTRL) {
            if io.is_key_down(Key::LeftCtrl) {
                self.set_key_owner(Key::LeftCtrl, owner_id, flags);
            }
            if io.is_key_down(Key::RightCtrl) {
                self.set_key_owner(Key::RightCtrl, owner_id, flags);
            }
        }
        if mods.contains(KeyMods::SHIFT) {
            if io.is_key_down(Key::LeftShift) {
                self.set_key_owner(Key::LeftShift, owner_id, flags);
            }
            if io.is_key_down(Key::RightShift) {
                self.set_key_owner(Key::RightShift, owner_id, flags);
            }
        }
        if mods.contains(KeyMods::ALT) {
            if io.is_key_down(Key::LeftAlt) {
                self.set_key_owner(Key::LeftAlt, owner_id, flags);
            }
            if io.is_key_down(Key::RightAlt) {
                self.set_key_owner(Key::RightAlt, owner_id, flags);
            }
        }
        if mods.contains(KeyMods::SUPER) {
            if io.is_key_down(Key::LeftSuper) {
                self.set_key_owner(Key::LeftSuper, owner_id, flags);
            }
            if io.is_key_down(Key::RightSuper) {
                self.set_key_owner(Key::RightSuper, owner_id, flags);
            }
        }
    }

    /// Assigns key ownership when `item_id` is hovered or active according to
    /// `flags` (`ImGui::SetItemKeyOwner`), defaulting to
    /// [`InputFlags::COND_DEFAULT`].
    #[inline]
    pub fn set_item_key_owner(
        &mut self,
        key: Key,
        item_id: Id,
        hovered_id: Id,
        active_id: Id,
        flags: InputFlags,
    ) {
        if key == Key::None || !item_id.is_valid() {
            return;
        }
        let cond = if flags.intersects(InputFlags::COND_MASK) {
            flags & InputFlags::COND_MASK
        } else {
            InputFlags::COND_DEFAULT
        };
        let is_hovered = cond.contains(InputFlags::COND_HOVERED) && hovered_id == item_id;
        let is_active = cond.contains(InputFlags::COND_ACTIVE) && active_id == item_id;
        if is_hovered || is_active {
            self.set_key_owner(key, item_id, flags & InputFlags::SUPPORTED_BY_SET_KEY_OWNER);
        }
    }

    // -----------------------------------------------------------------------
    // Owner-aware key state queries
    // -----------------------------------------------------------------------

    /// Owner-aware `IsKeyDown`.
    #[inline]
    pub fn is_key_down(&self, io: &Io, key: Key, owner_id: Id) -> bool {
        if key == Key::None || !self.test_key_owner(key, owner_id) {
            return false;
        }
        io.is_key_down(key)
    }

    /// Owner-aware `IsKeyPressed` with default repeat behavior.
    #[inline]
    pub fn is_key_pressed(&self, io: &Io, key: Key, repeat: bool, owner_id: Id) -> bool {
        let flags = if repeat {
            InputFlags::REPEAT
        } else {
            InputFlags::NONE
        };
        self.is_key_pressed_ex(io, key, flags, owner_id)
    }

    /// Owner-aware `IsKeyPressed` supporting full [`InputFlags`] repeat options.
    #[inline]
    pub fn is_key_pressed_ex(&self, io: &Io, key: Key, flags: InputFlags, owner_id: Id) -> bool {
        if key == Key::None || !self.test_key_owner(key, owner_id) {
            return false;
        }
        if !flags.contains(InputFlags::REPEAT) {
            return io.keys_down_duration[key.index()] == 0.0;
        }
        let (delay, rate) = resolve_repeat_params(io, flags);
        calc_typematic_repeat_amount(io, key, delay, rate) > 0
    }

    /// Owner-aware `IsKeyReleased`.
    #[inline]
    pub fn is_key_released(&self, io: &Io, key: Key, owner_id: Id) -> bool {
        if key == Key::None || !self.test_key_owner(key, owner_id) {
            return false;
        }
        let idx = key.index();
        !io.keys_down[idx] && io.keys_down_prev[idx]
    }

    /// Owner-aware `IsKeyChordPressed` (default: no repeat, `KEY_OWNER_NO_OWNER`).
    #[inline]
    pub fn is_key_chord_pressed(&self, io: &Io, key_chord: KeyChord) -> bool {
        self.is_key_chord_pressed_ex(io, key_chord, InputFlags::NONE, KEY_OWNER_NO_OWNER)
    }

    /// Owner-aware `IsKeyChordPressed` requiring exact modifier match and
    /// respecting ownership locks and [`InputFlags`] repeat settings.
    #[inline]
    pub fn is_key_chord_pressed_ex(
        &self,
        io: &Io,
        key_chord: KeyChord,
        flags: InputFlags,
        owner_id: Id,
    ) -> bool {
        let chord = key_chord.fixup(self.mac_osx_behaviors);
        let key = chord.key();
        if key == Key::None {
            return false;
        }
        if get_key_mods(io) != chord.mods() {
            return false;
        }
        self.is_key_pressed_ex(io, key, flags, owner_id)
    }

    // -----------------------------------------------------------------------
    // Shortcut routing API (SetShortcutRouting / TestShortcutRouting / Shortcut)
    // -----------------------------------------------------------------------

    /// Registers a shortcut route candidate for the next frame and returns
    /// whether `owner_id` won routing for the current frame
    /// (`ImGui::SetShortcutRouting`).
    ///
    /// Strict `<` comparison preserves Dear ImGui's tie-breaking rule: among
    /// equal scores, the first registrant wins.
    pub fn set_shortcut_routing(
        &mut self,
        windows: &[Window],
        focus: RoutingFocusInfo,
        key_chord: KeyChord,
        flags: InputFlags,
        owner_id: Id,
    ) -> bool {
        let chord = key_chord.fixup(self.mac_osx_behaviors);
        if !chord.has_valid_key() {
            return false;
        }
        let route_type = normalize_route_type(flags);
        if route_type == InputFlags::ROUTE_ALWAYS {
            return true;
        }
        let resolved_owner = resolve_shortcut_owner(windows, focus, flags, owner_id);
        if resolved_owner == KEY_OWNER_NO_OWNER {
            return false;
        }
        let score = calc_routing_score(windows, focus, flags, resolved_owner);
        if score == ROUTING_SCORE_NONE {
            return false;
        }
        let Some(entry) = self.routing_table.get_or_add_entry(chord) else {
            return false;
        };
        if score < entry.routing_next_score {
            entry.routing_next = resolved_owner;
            entry.routing_next_score = score;
        }
        entry.routing_curr == resolved_owner
    }

    /// Returns `true` if `owner_id` is the winning owner for `key_chord` in the
    /// current frame (`ImGui::TestShortcutRouting`).
    #[inline]
    pub fn test_shortcut_routing(&self, key_chord: KeyChord, owner_id: Id) -> bool {
        let chord = key_chord.fixup(self.mac_osx_behaviors);
        self.routing_table.test_routing(chord, owner_id)
    }

    /// Evaluates a shortcut with default options (`ROUTE_FOCUSED`, no repeat).
    #[inline]
    pub fn shortcut(
        &mut self,
        io: &Io,
        windows: &[Window],
        focus: RoutingFocusInfo,
        key_chord: KeyChord,
    ) -> bool {
        self.shortcut_ex(io, windows, focus, key_chord, InputFlags::ROUTE_FOCUSED, KEY_OWNER_NO_OWNER)
    }

    /// Evaluates a shortcut with explicit [`InputFlags`] and owner ID
    /// (`ImGui::Shortcut`).
    ///
    /// When the shortcut fires through a routed policy, the winning owner claims
    /// the chord's base key for the frame so lower-priority listeners or legacy
    /// unowned queries cannot also trigger on the same press.
    pub fn shortcut_ex(
        &mut self,
        io: &Io,
        windows: &[Window],
        focus: RoutingFocusInfo,
        key_chord: KeyChord,
        flags: InputFlags,
        owner_id: Id,
    ) -> bool {
        let chord = key_chord.fixup(self.mac_osx_behaviors);
        let key = chord.key();
        if key == Key::None {
            return false;
        }
        let route_type = normalize_route_type(flags);
        if route_type == InputFlags::ROUTE_ALWAYS {
            return self.is_key_chord_pressed_ex(io, chord, flags, KEY_OWNER_ANY);
        }
        let resolved_owner = resolve_shortcut_owner(windows, focus, flags, owner_id);
        if !self.set_shortcut_routing(windows, focus, chord, flags, resolved_owner) {
            return false;
        }
        if !self.is_key_chord_pressed_ex(io, chord, flags, resolved_owner) {
            return false;
        }
        self.set_key_owner(key, resolved_owner, InputFlags::NONE);
        true
    }

    // -----------------------------------------------------------------------
    // Context convenience wrappers
    // -----------------------------------------------------------------------

    /// Registers a shortcut route using focus state read from `ctx`.
    #[inline]
    pub fn set_shortcut_routing_in_ctx(
        &mut self,
        ctx: &Context,
        key_chord: KeyChord,
        flags: InputFlags,
        owner_id: Id,
    ) -> bool {
        let focus = RoutingFocusInfo::from_context(ctx);
        self.set_shortcut_routing(&ctx.windows, focus, key_chord, flags, owner_id)
    }

    /// Evaluates a default `ROUTE_FOCUSED` shortcut using `ctx`.
    #[inline]
    pub fn shortcut_in_ctx(&mut self, ctx: &Context, key_chord: KeyChord) -> bool {
        let focus = RoutingFocusInfo::from_context(ctx);
        self.shortcut(&ctx.io, &ctx.windows, focus, key_chord)
    }

    /// Evaluates a shortcut with explicit flags and owner ID using `ctx`.
    #[inline]
    pub fn shortcut_in_ctx_ex(
        &mut self,
        ctx: &Context,
        key_chord: KeyChord,
        flags: InputFlags,
        owner_id: Id,
    ) -> bool {
        let focus = RoutingFocusInfo::from_context(ctx);
        self.shortcut_ex(&ctx.io, &ctx.windows, focus, key_chord, flags, owner_id)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_window(idx: usize, id: u32, parent: WindowIdx, root: WindowIdx) -> Window {
        let mut w = Window::new(WindowIdx(idx), Id(id), "w", idx);
        w.parent_window_idx = parent;
        w.root_window_idx = root;
        w
    }

    fn press_key(io: &mut Io, key: Key) {
        io.keys_down_prev = io.keys_down;
        io.keys_down[key.index()] = true;
        io.keys_down_duration[key.index()] = 0.0;
    }

    fn release_key(io: &mut Io, key: Key) {
        io.keys_down_prev = io.keys_down;
        io.keys_down[key.index()] = false;
        io.keys_down_duration[key.index()] = -1.0;
    }

    fn set_mods(io: &mut Io, ctrl: bool, shift: bool, alt: bool, sup: bool) {
        io.key_ctrl = ctrl;
        io.key_shift = shift;
        io.key_alt = alt;
        io.key_super = sup;
    }

    #[test]
    fn key_chord_pack_unpack_and_fixup() {
        let chord = KeyMods::CTRL | KeyMods::SHIFT | Key::S;
        assert_eq!(chord.key(), Key::S);
        assert_eq!(chord.mods(), KeyMods::CTRL | KeyMods::SHIFT);
        assert!(chord.has_mods(KeyMods::CTRL));
        assert!(chord.has_mods(KeyMods::SHIFT));
        assert!(!chord.has_mods(KeyMods::ALT));
        assert!(chord.has_valid_key());
        assert!(!chord.is_empty());

        // macOS swaps Ctrl and Super.
        let mac = KeyChord::new(Key::C, KeyMods::CTRL).fixup(true);
        assert_eq!(mac.key(), Key::C);
        assert_eq!(mac.mods(), KeyMods::SUPER);

        // Both Ctrl & Super stay both when swapped.
        let both = KeyChord::new(Key::C, KeyMods::CTRL | KeyMods::SUPER).fixup(true);
        assert_eq!(both.mods(), KeyMods::CTRL | KeyMods::SUPER);

        // Redundant self-modifier is stripped from modifier keys.
        let self_mod = KeyChord::new(Key::LeftCtrl, KeyMods::CTRL | KeyMods::SHIFT).fixup(false);
        assert_eq!(self_mod.key(), Key::LeftCtrl);
        assert_eq!(self_mod.mods(), KeyMods::SHIFT);

        // Invalid raw key index decodes to Key::None.
        let invalid = KeyChord::from_raw(0x0999);
        assert_eq!(invalid.key(), Key::None);
        assert!(!invalid.has_valid_key());
    }

    #[test]
    fn format_key_chord_name_zero_alloc() {
        let mut buf = StackFmt::<64>::new();
        KeyChord::NONE.format_name(&mut buf, false).unwrap();
        assert_eq!(buf.as_str(), "None");

        buf.clear();
        (KeyMods::CTRL | KeyMods::SHIFT | Key::S)
            .format_name(&mut buf, false)
            .unwrap();
        assert_eq!(buf.as_str(), "Ctrl+Shift+S");

        buf.clear();
        (KeyMods::SUPER | KeyMods::ALT | Key::K)
            .format_name(&mut buf, true)
            .unwrap();
        assert_eq!(buf.as_str(), "Opt+Cmd+K");

        buf.clear();
        KeyChord::from_mods(KeyMods::CTRL)
            .format_name(&mut buf, false)
            .unwrap();
        assert_eq!(buf.as_str(), "Ctrl");
    }

    #[test]
    fn key_owner_lock_this_frame_and_lock_until_release() {
        let mut state = ShortcutRoutingState::new();
        let mut io = Io::new();
        let owner_a = Id(10);
        let owner_b = Id(20);

        press_key(&mut io, Key::Space);
        assert!(state.test_key_owner(Key::Space, KEY_OWNER_NO_OWNER));
        assert!(state.test_key_owner(Key::Space, owner_a));

        // Lock this frame for owner_a.
        state.set_key_owner(Key::Space, owner_a, InputFlags::LOCK_THIS_FRAME);
        assert_eq!(state.get_key_owner(Key::Space), owner_a);
        assert!(state.test_key_owner(Key::Space, owner_a));
        assert!(state.test_key_owner(Key::Space, KEY_OWNER_ANY));
        assert!(!state.test_key_owner(Key::Space, owner_b));
        assert!(!state.test_key_owner(Key::Space, KEY_OWNER_NO_OWNER));
        assert!(state.is_key_down(&io, Key::Space, owner_a));
        assert!(!state.is_key_down(&io, Key::Space, owner_b));

        // Next frame without LockUntilRelease clears ownership & lock.
        state.new_frame(&io);
        assert_eq!(state.get_key_owner(Key::Space), owner_a);
        state.new_frame(&io);
        assert_eq!(state.get_key_owner(Key::Space), KEY_OWNER_NO_OWNER);
        assert!(state.test_key_owner(Key::Space, owner_b));

        // LockUntilRelease persists across frames while key remains held.
        state.set_key_owner(Key::Space, owner_a, InputFlags::LOCK_UNTIL_RELEASE);
        for _ in 0..3 {
            state.new_frame(&io);
            assert_eq!(state.get_key_owner(Key::Space), owner_a);
            assert!(!state.test_key_owner(Key::Space, owner_b));
        }

        // Releasing the key ends LockUntilRelease cleanly.
        release_key(&mut io, Key::Space);
        state.new_frame(&io);
        assert!(state.is_key_released(&io, Key::Space, owner_a));
        assert!(!state.is_key_released(&io, Key::Space, owner_b));
        state.new_frame(&io);
        assert_eq!(state.get_key_owner(Key::Space), KEY_OWNER_NO_OWNER);
        assert!(state.test_key_owner(Key::Space, owner_b));
    }

    #[test]
    fn key_owner_no_owner_lock_blocks_unowned_reads() {
        let mut state = ShortcutRoutingState::new();
        state.set_key_owner(Key::Enter, KEY_OWNER_NO_OWNER, InputFlags::LOCK_THIS_FRAME);
        assert!(!state.test_key_owner(Key::Enter, KEY_OWNER_NO_OWNER));
        assert!(!state.test_key_owner(Key::Enter, Id(42)));
        assert!(state.test_key_owner(Key::Enter, KEY_OWNER_ANY));
    }

    #[test]
    fn routing_score_priority_ordering() {
        let root = make_window(0, 100, WindowIdx::INVALID, WindowIdx(0));
        let child = make_window(1, 200, WindowIdx(0), WindowIdx(0));
        let grandchild = make_window(2, 300, WindowIdx(1), WindowIdx(0));
        let other = make_window(3, 400, WindowIdx::INVALID, WindowIdx(3));
        let windows = [root, child, grandchild, other];

        let active_item = Id(999);
        let focus_gc = RoutingFocusInfo {
            current_window_idx: WindowIdx(2),
            nav_window_idx: WindowIdx(2),
            active_id: active_item,
        };
        let focus_child = RoutingFocusInfo {
            current_window_idx: WindowIdx(1),
            nav_window_idx: WindowIdx(2),
            active_id: active_item,
        };
        let focus_root = RoutingFocusInfo {
            current_window_idx: WindowIdx(0),
            nav_window_idx: WindowIdx(2),
            active_id: active_item,
        };
        let focus_other = RoutingFocusInfo {
            current_window_idx: WindowIdx(3),
            nav_window_idx: WindowIdx(2),
            active_id: active_item,
        };

        let s_over_active = calc_routing_score(
            &windows,
            focus_other,
            InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_ACTIVE,
            Id(400),
        );
        let s_active =
            calc_routing_score(&windows, focus_other, InputFlags::ROUTE_ACTIVE, active_item);
        let s_over_focused = calc_routing_score(
            &windows,
            focus_other,
            InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_OVER_FOCUSED,
            Id(400),
        );
        let s_gc = calc_routing_score(&windows, focus_gc, InputFlags::ROUTE_FOCUSED, Id(300));
        let s_child = calc_routing_score(&windows, focus_child, InputFlags::ROUTE_FOCUSED, Id(200));
        let s_root = calc_routing_score(&windows, focus_root, InputFlags::ROUTE_FOCUSED, Id(100));
        let s_global = calc_routing_score(&windows, focus_other, InputFlags::ROUTE_GLOBAL, Id(400));
        let s_other_focused =
            calc_routing_score(&windows, focus_other, InputFlags::ROUTE_FOCUSED, Id(400));

        assert!(s_over_active < s_active);
        assert!(s_active < s_over_focused);
        assert!(s_over_focused < s_gc);
        assert!(s_gc < s_child);
        assert!(s_child < s_root);
        assert!(s_root < s_global);
        assert_eq!(s_other_focused, ROUTING_SCORE_NONE);

        // RouteUnlessBgFocused drops out when no window is focused.
        let focus_none = RoutingFocusInfo {
            current_window_idx: WindowIdx::INVALID,
            nav_window_idx: WindowIdx::INVALID,
            active_id: Id::INVALID,
        };
        assert_eq!(
            calc_routing_score(
                &windows,
                focus_none,
                InputFlags::ROUTE_GLOBAL | InputFlags::ROUTE_UNLESS_BG_FOCUSED,
                Id(1),
            ),
            ROUTING_SCORE_NONE
        );
        assert_eq!(
            calc_routing_score(&windows, focus_none, InputFlags::ROUTE_GLOBAL, Id(1)),
            ROUTING_SCORE_GLOBAL
        );
    }

    #[test]
    fn route_from_root_window_matches_sibling_child() {
        let root = make_window(0, 100, WindowIdx::INVALID, WindowIdx(0));
        let child_a = make_window(1, 200, WindowIdx(0), WindowIdx(0));
        let child_b = make_window(2, 300, WindowIdx(0), WindowIdx(0));
        let windows = [root, child_a, child_b];

        let focus_a_nav_b = RoutingFocusInfo {
            current_window_idx: WindowIdx(1),
            nav_window_idx: WindowIdx(2),
            active_id: Id::INVALID,
        };
        // Without ROUTE_FROM_ROOT_WINDOW, sibling child_a cannot match nav=child_b.
        assert_eq!(
            calc_routing_score(&windows, focus_a_nav_b, InputFlags::ROUTE_FOCUSED, Id(200)),
            ROUTING_SCORE_NONE
        );
        // With ROUTE_FROM_ROOT_WINDOW, child_a promotes to root (depth=1).
        assert_eq!(
            calc_routing_score(
                &windows,
                focus_a_nav_b,
                InputFlags::ROUTE_FOCUSED | InputFlags::ROUTE_FROM_ROOT_WINDOW,
                Id(100),
            ),
            ROUTING_SCORE_FOCUSED_BASE + 1
        );
    }

    #[test]
    fn routing_table_submission_order_independent_and_compacts() {
        let root = make_window(0, 100, WindowIdx::INVALID, WindowIdx(0));
        let child = make_window(1, 200, WindowIdx(0), WindowIdx(0));
        let windows = [root, child];
        let mut io = Io::new();
        let mut state = ShortcutRoutingState::new();
        let chord = KeyMods::CTRL | Key::S;

        let focus_root = RoutingFocusInfo {
            current_window_idx: WindowIdx(0),
            nav_window_idx: WindowIdx(1),
            active_id: Id::INVALID,
        };
        let focus_child = RoutingFocusInfo {
            current_window_idx: WindowIdx(1),
            nav_window_idx: WindowIdx(1),
            active_id: Id::INVALID,
        };

        // Frame 1: global registers first, root second, child last.
        assert!(!state.set_shortcut_routing(&windows, focus_root, chord, InputFlags::ROUTE_GLOBAL, Id(1)));
        assert!(!state.set_shortcut_routing(&windows, focus_root, chord, InputFlags::ROUTE_FOCUSED, Id(100)));
        assert!(!state.set_shortcut_routing(&windows, focus_child, chord, InputFlags::ROUTE_FOCUSED, Id(200)));

        // Frame 2: child won regardless of submission order.
        state.new_frame(&io);
        set_mods(&mut io, true, false, false, false);
        press_key(&mut io, Key::S);

        // Register in reverse order on frame 2; child still fires and root/global do not.
        assert!(state.shortcut_ex(&io, &windows, focus_child, chord, InputFlags::ROUTE_FOCUSED, Id(200)));
        assert!(!state.shortcut_ex(&io, &windows, focus_root, chord, InputFlags::ROUTE_FOCUSED, Id(100)));
        assert!(!state.shortcut_ex(&io, &windows, focus_root, chord, InputFlags::ROUTE_GLOBAL, Id(1)));

        // Wrong extra modifier must NOT match exact chord.
        set_mods(&mut io, true, true, false, false);
        assert!(!state.is_key_chord_pressed(&io, chord));

        // Frame 3 with no submissions compacts the entry out.
        state.new_frame(&io);
        assert_eq!(state.routing_table.len(), 1);
        state.new_frame(&io);
        assert!(state.routing_table.is_empty());
    }

    #[test]
    fn route_always_bypasses_table_and_owner() {
        let mut state = ShortcutRoutingState::new();
        let mut io = Io::new();
        let focus = RoutingFocusInfo {
            current_window_idx: WindowIdx::INVALID,
            nav_window_idx: WindowIdx::INVALID,
            active_id: Id::INVALID,
        };
        let chord = KeyMods::CTRL | Key::K;

        set_mods(&mut io, true, false, false, false);
        press_key(&mut io, Key::K);
        state.set_key_owner(Key::K, Id(77), InputFlags::LOCK_THIS_FRAME);

        assert!(state.shortcut_ex(&io, &[], focus, chord, InputFlags::ROUTE_ALWAYS, Id::INVALID));
        assert!(state.routing_table.is_empty());
    }

    #[test]
    fn tie_breaking_keeps_first_registrant() {
        let mut state = ShortcutRoutingState::new();
        let io = Io::new();
        let chord = KeyMods::ALT | Key::F;
        let focus = RoutingFocusInfo {
            current_window_idx: WindowIdx::INVALID,
            nav_window_idx: WindowIdx::INVALID,
            active_id: Id::INVALID,
        };

        state.set_shortcut_routing(&[], focus, chord, InputFlags::ROUTE_GLOBAL, Id(11));
        state.set_shortcut_routing(&[], focus, chord, InputFlags::ROUTE_GLOBAL, Id(22));
        state.new_frame(&io);

        assert!(state.test_shortcut_routing(chord, Id(11)));
        assert!(!state.test_shortcut_routing(chord, Id(22)));
    }

    #[test]
    fn typematic_repeat_boundary_and_multi_repeat() {
        let mut io = Io::new();
        io.delta_time = 0.016;
        io.keys_down[Key::A.index()] = true;

        // Initial frame.
        io.keys_down_duration[Key::A.index()] = 0.0;
        assert_eq!(calc_typematic_repeat_amount(&io, Key::A, 0.275, 0.050), 1);

        // Exact delay boundary returns 0; next frame triggers first repeat.
        io.keys_down_duration[Key::A.index()] = 0.275;
        assert_eq!(calc_typematic_repeat_amount(&io, Key::A, 0.275, 0.050), 0);
        io.keys_down_duration[Key::A.index()] = 0.291;
        assert_eq!(calc_typematic_repeat_amount(&io, Key::A, 0.275, 0.050), 1);

        // Large delta fires multiple repeats.
        io.delta_time = 0.120;
        io.keys_down_duration[Key::A.index()] = 0.456;
        assert_eq!(calc_typematic_repeat_amount(&io, Key::A, 0.275, 0.050), 2);
    }

    #[test]
    fn window_focus_depth_guards_cycles() {
        let a = make_window(0, 1, WindowIdx(1), WindowIdx(0));
        let b = make_window(1, 2, WindowIdx(0), WindowIdx(1));
        let windows = [a, b];
        assert_eq!(window_focus_depth(&windows, WindowIdx(0), WindowIdx(1)), Some(1));
        assert_eq!(window_focus_depth(&windows, WindowIdx(0), WindowIdx(9)), None);
    }

    #[test]
    fn context_wrapper_roundtrip() {
        let mut ctx = Context::new();
        ctx.new_frame();
        assert!(ctx.begin("Main"));
        let chord = KeyMods::CTRL | Key::D;
        let mut routing = ShortcutRoutingState::new();
        assert!(!routing.shortcut_in_ctx(&ctx, chord));
        ctx.end();
        ctx.end_frame();

        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::D, true);
        ctx.new_frame();
        routing.new_frame(&ctx.io);
        assert!(ctx.begin("Main"));
        assert!(routing.shortcut_in_ctx(&ctx, chord));
        ctx.end();
        ctx.end_frame();
    }
}
