// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1.87+ `ImGuiInputEvent` queue, coalescing, frame-boundary
//! trickling (`UpdateInputEvents`), platform IME descriptor
//! (`ImGuiPlatformImeData`), and IME pre-edit composition state manager.
//!
//! Pure safe Rust (Edition 2024), zero external crates, zero `unsafe`,
//! zero global mutable state, and zero `Rc<RefCell<_>>`.

use core::fmt;
use std::collections::VecDeque;

use crate::internal::{InputEvent, InputEventData, Io};
use crate::types::{Id, Key, MouseButton, Vec2};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default upper bound on queued input events before overflow protection drops
/// incoming events (prevents unbounded growth if a backend stalls).
pub const DEFAULT_MAX_QUEUE_LEN: usize = 4096;

/// Default epsilon used by [`PlatformImeData::approx_eq`] and
/// [`PlatformImeData::has_changed_significantly`].
pub const DEFAULT_IME_POS_EPSILON: f32 = 0.5;

/// Default capacity of [`EventHistoryRing`].
pub const DEFAULT_EVENT_HISTORY_CAPACITY: usize = 64;

/// Sentinel coordinate indicating an absent/invalid mouse position, matching
/// [`Io::INVALID_MOUSE_POS`] and Dear ImGui's `-FLT_MAX`.
pub const INVALID_MOUSE_POS: Vec2 = Io::INVALID_MOUSE_POS;

/// Default number of candidates displayed per page in [`ImeCompositionState`].
pub const DEFAULT_CANDIDATE_PAGE_SIZE: usize = 9;

/// Minimum allowed line height for a valid [`PlatformImeData`] rectangle.
pub const MIN_IME_LINE_HEIGHT: f32 = 1.0;

// ---------------------------------------------------------------------------
// InputSource (ImGuiInputSource_)
// ---------------------------------------------------------------------------

/// Logical origin of an input event, matching Dear ImGui's `ImGuiInputSource_`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputSource {
    /// Mouse pointer, buttons, or wheel.
    #[default]
    Mouse = 0,
    /// Physical or on-screen keyboard.
    Keyboard = 1,
    /// Gamepad buttons, D-pad, or analog sticks/triggers.
    Gamepad = 2,
    /// Capacitive touch screen or stylus-in-touch mode.
    TouchScreen = 3,
}

impl InputSource {
    /// Total number of [`InputSource`] variants.
    pub const COUNT: usize = 4;

    /// Returns the numeric index (`0..COUNT`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a numeric index into an [`InputSource`], returning `None` if out
    /// of range.
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Mouse),
            1 => Some(Self::Keyboard),
            2 => Some(Self::Gamepad),
            3 => Some(Self::TouchScreen),
            _ => None,
        }
    }

    /// Returns a human-readable static label for diagnostics and logs.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mouse => "Mouse",
            Self::Keyboard => "Keyboard",
            Self::Gamepad => "Gamepad",
            Self::TouchScreen => "TouchScreen",
        }
    }

    /// Returns `true` for pointer-like input sources (`Mouse`, `TouchScreen`).
    #[inline]
    pub const fn is_pointer(self) -> bool {
        matches!(self, Self::Mouse | Self::TouchScreen)
    }

    /// Returns `true` when the source is [`InputSource::Keyboard`].
    #[inline]
    pub const fn is_keyboard(self) -> bool {
        matches!(self, Self::Keyboard)
    }

    /// Returns `true` when the source is [`InputSource::Gamepad`].
    #[inline]
    pub const fn is_gamepad(self) -> bool {
        matches!(self, Self::Gamepad)
    }

    /// Returns `true` when the source is [`InputSource::TouchScreen`].
    #[inline]
    pub const fn is_touch(self) -> bool {
        matches!(self, Self::TouchScreen)
    }
}

impl fmt::Display for InputSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// MouseSource (ImGuiMouseSource_)
// ---------------------------------------------------------------------------

/// Hardware source of a mouse-family event, matching Dear ImGui's
/// `ImGuiMouseSource_`.
///
/// Backends use this to distinguish traditional mice from touch screens and
/// pens so immediate-mode widgets can adapt hover behavior and trickling.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MouseSource {
    /// Traditional mouse, trackpad, or trackball.
    #[default]
    Mouse = 0,
    /// Touch screen emulating pointer events.
    TouchScreen = 1,
    /// Tablet stylus or pen pointer.
    Pen = 2,
}

impl MouseSource {
    /// Total number of [`MouseSource`] variants.
    pub const COUNT: usize = 3;

    /// Returns the numeric index (`0..COUNT`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a numeric index into a [`MouseSource`], returning `None` if out
    /// of range.
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Mouse),
            1 => Some(Self::TouchScreen),
            2 => Some(Self::Pen),
            _ => None,
        }
    }

    /// Returns a human-readable static label.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mouse => "Mouse",
            Self::TouchScreen => "TouchScreen",
            Self::Pen => "Pen",
        }
    }

    /// Maps this [`MouseSource`] to its coarse [`InputSource`].
    #[inline]
    pub const fn to_input_source(self) -> InputSource {
        match self {
            Self::TouchScreen => InputSource::TouchScreen,
            Self::Mouse | Self::Pen => InputSource::Mouse,
        }
    }
}

impl fmt::Display for MouseSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// InputEventKind (ImGuiInputEventType_)
// ---------------------------------------------------------------------------

/// Discriminant matching Dear ImGui's `ImGuiInputEventType_`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputEventKind {
    #[default]
    None = 0,
    MousePos = 1,
    MouseWheel = 2,
    MouseButton = 3,
    MouseViewport = 4,
    Key = 5,
    Text = 6,
    Focus = 7,
}

impl InputEventKind {
    /// Total number of [`InputEventKind`] variants.
    pub const COUNT: usize = 8;

    /// Returns the numeric index (`0..COUNT`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns a human-readable static label.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::MousePos => "MousePos",
            Self::MouseWheel => "MouseWheel",
            Self::MouseButton => "MouseButton",
            Self::MouseViewport => "MouseViewport",
            Self::Key => "Key",
            Self::Text => "Text",
            Self::Focus => "Focus",
        }
    }

    /// Returns `true` for mouse-family event kinds.
    #[inline]
    pub const fn is_mouse(self) -> bool {
        matches!(
            self,
            Self::MousePos | Self::MouseWheel | Self::MouseButton | Self::MouseViewport
        )
    }

    /// Returns `true` for keyboard/text event kinds.
    #[inline]
    pub const fn is_keyboard(self) -> bool {
        matches!(self, Self::Key | Self::Text)
    }
}

impl fmt::Display for InputEventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// QueuedEventData & QueuedInputEvent (ImGuiInputEvent)
// ---------------------------------------------------------------------------

/// Payload variants of a [`QueuedInputEvent`], mirroring the anonymous union
/// inside Dear ImGui's `ImGuiInputEvent`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum QueuedEventData {
    /// Empty / placeholder event.
    #[default]
    None,
    /// Pointer moved to `pos` from `mouse_source`.
    MousePos {
        pos: Vec2,
        mouse_source: MouseSource,
    },
    /// Scroll wheel delta `(wheel_x, wheel_y)` from `mouse_source`.
    MouseWheel {
        wheel_x: f32,
        wheel_y: f32,
        mouse_source: MouseSource,
    },
    /// Mouse button press or release from `mouse_source`.
    MouseButton {
        button: MouseButton,
        down: bool,
        mouse_source: MouseSource,
    },
    /// Viewport currently hovered by the OS pointer (multi-viewport support).
    MouseViewport { hovered_viewport_id: Id },
    /// Digital or analog key transition.
    Key {
        key: Key,
        down: bool,
        analog_value: f32,
    },
    /// Single Unicode scalar character submitted for text input.
    Text { ch: char },
    /// Platform application window focus change.
    Focus { focused: bool },
}

impl QueuedEventData {
    /// Returns the matching [`InputEventKind`] discriminant.
    #[inline]
    pub const fn kind(&self) -> InputEventKind {
        match self {
            Self::None => InputEventKind::None,
            Self::MousePos { .. } => InputEventKind::MousePos,
            Self::MouseWheel { .. } => InputEventKind::MouseWheel,
            Self::MouseButton { .. } => InputEventKind::MouseButton,
            Self::MouseViewport { .. } => InputEventKind::MouseViewport,
            Self::Key { .. } => InputEventKind::Key,
            Self::Text { .. } => InputEventKind::Text,
            Self::Focus { .. } => InputEventKind::Focus,
        }
    }

    /// Converts this payload to `rimgui`'s core [`InputEventData`], returning
    /// `None` for extended variants not represented in the core enum (`None`,
    /// `MouseViewport`).
    #[inline]
    pub const fn to_core_data(&self) -> Option<InputEventData> {
        match *self {
            Self::MousePos { pos, .. } => Some(InputEventData::MousePos { pos }),
            Self::MouseWheel {
                wheel_x, wheel_y, ..
            } => Some(InputEventData::MouseWheel { wheel_x, wheel_y }),
            Self::MouseButton { button, down, .. } => {
                Some(InputEventData::MouseButton { button, down })
            }
            Self::Key { key, down, .. } => Some(InputEventData::Key { key, down }),
            Self::Text { ch } => Some(InputEventData::Text { ch }),
            Self::Focus { focused } => Some(InputEventData::Focus { focused }),
            Self::None | Self::MouseViewport { .. } => None,
        }
    }

    /// Constructs a [`QueuedEventData`] from `rimgui`'s core [`InputEventData`].
    #[inline]
    pub const fn from_core_data(data: InputEventData) -> Self {
        match data {
            InputEventData::MousePos { pos } => Self::MousePos {
                pos,
                mouse_source: MouseSource::Mouse,
            },
            InputEventData::MouseWheel { wheel_x, wheel_y } => Self::MouseWheel {
                wheel_x,
                wheel_y,
                mouse_source: MouseSource::Mouse,
            },
            InputEventData::MouseButton { button, down } => Self::MouseButton {
                button,
                down,
                mouse_source: MouseSource::Mouse,
            },
            InputEventData::Key { key, down } => Self::Key {
                key,
                down,
                analog_value: if down { 1.0 } else { 0.0 },
            },
            InputEventData::Text { ch } => Self::Text { ch },
            InputEventData::Focus { focused } => Self::Focus { focused },
        }
    }
}

/// Complete queued input event mirroring Dear ImGui's `ImGuiInputEvent`.
///
/// Events carry a monotonic `event_id` assigned on enqueue, the originating
/// [`InputSource`], an optional platform timestamp in seconds, a flag for
/// automated test-engine injection, and the strongly-typed [`QueuedEventData`]
/// payload.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct QueuedInputEvent {
    /// Strongly-typed event payload.
    pub data: QueuedEventData,
    /// Coarse originating device class (`ImGuiInputEvent::Source`).
    pub source: InputSource,
    /// Unique monotonic ID assigned when pushed into the queue
    /// (`ImGuiInputEvent::EventId`).
    pub event_id: u32,
    /// Optional monotonic timestamp in seconds (`0.0` if omitted).
    pub timestamp_secs: f64,
    /// `true` when synthesized by an automated test harness
    /// (`ImGuiInputEvent::AddedByTestEngine`).
    pub added_by_test_engine: bool,
}

impl QueuedInputEvent {
    /// Creates a new event with `event_id = 0` and `timestamp_secs = 0.0`.
    #[inline]
    pub const fn new(source: InputSource, data: QueuedEventData) -> Self {
        Self {
            data,
            source,
            event_id: 0,
            timestamp_secs: 0.0,
            added_by_test_engine: false,
        }
    }

    /// Creates a [`QueuedEventData::MousePos`] event.
    #[inline]
    pub const fn mouse_pos(pos: Vec2, mouse_source: MouseSource) -> Self {
        Self::new(
            mouse_source.to_input_source(),
            QueuedEventData::MousePos { pos, mouse_source },
        )
    }

    /// Creates a [`QueuedEventData::MouseWheel`] event.
    #[inline]
    pub const fn mouse_wheel(wheel_x: f32, wheel_y: f32, mouse_source: MouseSource) -> Self {
        Self::new(
            mouse_source.to_input_source(),
            QueuedEventData::MouseWheel {
                wheel_x,
                wheel_y,
                mouse_source,
            },
        )
    }

    /// Creates a [`QueuedEventData::MouseButton`] event.
    #[inline]
    pub const fn mouse_button(
        button: MouseButton,
        down: bool,
        mouse_source: MouseSource,
    ) -> Self {
        Self::new(
            mouse_source.to_input_source(),
            QueuedEventData::MouseButton {
                button,
                down,
                mouse_source,
            },
        )
    }

    /// Creates a [`QueuedEventData::MouseViewport`] event.
    #[inline]
    pub const fn mouse_viewport(hovered_viewport_id: Id) -> Self {
        Self::new(
            InputSource::Mouse,
            QueuedEventData::MouseViewport {
                hovered_viewport_id,
            },
        )
    }

    /// Creates a digital [`QueuedEventData::Key`] event.
    #[inline]
    pub const fn key(key: Key, down: bool, source: InputSource) -> Self {
        Self::new(
            source,
            QueuedEventData::Key {
                key,
                down,
                analog_value: if down { 1.0 } else { 0.0 },
            },
        )
    }

    /// Creates an analog [`QueuedEventData::Key`] event (e.g. gamepad trigger
    /// or stick axis mapped to a key).
    #[inline]
    pub fn key_analog(key: Key, down: bool, analog_value: f32, source: InputSource) -> Self {
        let clamped = if analog_value.is_finite() {
            analog_value.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self::new(
            source,
            QueuedEventData::Key {
                key,
                down,
                analog_value: clamped,
            },
        )
    }

    /// Creates a [`QueuedEventData::Text`] event.
    #[inline]
    pub const fn text(ch: char) -> Self {
        Self::new(InputSource::Keyboard, QueuedEventData::Text { ch })
    }

    /// Creates a [`QueuedEventData::Focus`] event.
    #[inline]
    pub const fn focus(focused: bool) -> Self {
        Self::new(InputSource::Keyboard, QueuedEventData::Focus { focused })
    }

    /// Returns a copy of `self` with the given platform timestamp in seconds.
    #[inline]
    pub const fn with_timestamp(mut self, timestamp_secs: f64) -> Self {
        self.timestamp_secs = timestamp_secs;
        self
    }

    /// Returns a copy of `self` marked as generated by a test engine.
    #[inline]
    pub const fn with_test_engine(mut self, added_by_test_engine: bool) -> Self {
        self.added_by_test_engine = added_by_test_engine;
        self
    }

    /// Returns a copy of `self` with the given `event_id`.
    #[inline]
    pub const fn with_event_id(mut self, event_id: u32) -> Self {
        self.event_id = event_id;
        self
    }

    /// Returns the event kind discriminant.
    #[inline]
    pub const fn kind(&self) -> InputEventKind {
        self.data.kind()
    }

    /// Returns `true` for mouse-family events.
    #[inline]
    pub const fn is_mouse(&self) -> bool {
        self.kind().is_mouse()
    }

    /// Returns `true` for keyboard or text events.
    #[inline]
    pub const fn is_keyboard(&self) -> bool {
        self.kind().is_keyboard()
    }

    /// Returns `true` if `self` followed immediately by `next` can be safely
    /// merged in place without reordering semantic transitions.
    pub fn can_coalesce_with(&self, next: &Self) -> bool {
        if self.source != next.source
            || self.added_by_test_engine != next.added_by_test_engine
        {
            return false;
        }
        match (self.data, next.data) {
            (
                QueuedEventData::MousePos {
                    mouse_source: a, ..
                },
                QueuedEventData::MousePos {
                    mouse_source: b, ..
                },
            ) => a == b,
            (
                QueuedEventData::MouseWheel {
                    mouse_source: a, ..
                },
                QueuedEventData::MouseWheel {
                    mouse_source: b, ..
                },
            ) => a == b,
            (QueuedEventData::MouseViewport { .. }, QueuedEventData::MouseViewport { .. }) => {
                true
            }
            (QueuedEventData::Focus { focused: a }, QueuedEventData::Focus { focused: b }) => {
                a == b
            }
            _ => false,
        }
    }

    /// Converts this event to `rimgui`'s core [`InputEvent`], returning `None`
    /// if the payload is not representable in [`InputEventData`].
    #[inline]
    pub const fn to_core_input_event(&self) -> Option<InputEvent> {
        match self.data.to_core_data() {
            Some(data) => Some(InputEvent {
                data,
                event_id: self.event_id,
            }),
            None => None,
        }
    }

    /// Converts from `rimgui`'s core [`InputEvent`].
    #[inline]
    pub const fn from_core_input_event(ev: &InputEvent) -> Self {
        let data = QueuedEventData::from_core_data(ev.data);
        let source = match data {
            QueuedEventData::MousePos { .. }
            | QueuedEventData::MouseWheel { .. }
            | QueuedEventData::MouseButton { .. }
            | QueuedEventData::MouseViewport { .. } => InputSource::Mouse,
            QueuedEventData::Key { .. }
            | QueuedEventData::Text { .. }
            | QueuedEventData::Focus { .. }
            | QueuedEventData::None => InputSource::Keyboard,
        };
        Self {
            data,
            source,
            event_id: ev.event_id,
            timestamp_secs: 0.0,
            added_by_test_engine: false,
        }
    }
}

// ---------------------------------------------------------------------------
// ModifierFlags helper
// ---------------------------------------------------------------------------

/// Bitflags tracking the four logical keyboard modifiers (`Ctrl`, `Shift`,
/// `Alt`, `Super`) derived from left/right key states.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ModifierFlags(pub u8);

impl ModifierFlags {
    pub const NONE: Self = Self(0);
    pub const CTRL: Self = Self(1 << 0);
    pub const SHIFT: Self = Self(1 << 1);
    pub const ALT: Self = Self(1 << 2);
    pub const SUPER: Self = Self(1 << 3);

    /// Returns `true` if no modifier flags are active.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all bits in `flag` are set.
    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Sets or clears a modifier bit.
    #[inline]
    pub const fn with(self, flag: Self, enabled: bool) -> Self {
        if enabled {
            Self(self.0 | flag.0)
        } else {
            Self(self.0 & !flag.0)
        }
    }

    /// Computes modifier flags directly from a key-down state array.
    #[inline]
    pub fn from_keys_down(keys_down: &[bool; Key::COUNT]) -> Self {
        let mut flags = Self::NONE;
        if keys_down[Key::LeftCtrl.index()] || keys_down[Key::RightCtrl.index()] {
            flags = flags.with(Self::CTRL, true);
        }
        if keys_down[Key::LeftShift.index()] || keys_down[Key::RightShift.index()] {
            flags = flags.with(Self::SHIFT, true);
        }
        if keys_down[Key::LeftAlt.index()] || keys_down[Key::RightAlt.index()] {
            flags = flags.with(Self::ALT, true);
        }
        if keys_down[Key::LeftSuper.index()] || keys_down[Key::RightSuper.index()] {
            flags = flags.with(Self::SUPER, true);
        }
        flags
    }
}

// ---------------------------------------------------------------------------
// PlatformImeData & PlatformImeManager (ImGuiPlatformImeData)
// ---------------------------------------------------------------------------

/// Descriptor communicated to the platform backend to position and toggle the
/// OS Input Method Editor (IME) / software keyboard, matching Dear ImGui's
/// `ImGuiPlatformImeData`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlatformImeData {
    /// Request the OS IME candidate window / soft keyboard to be visible.
    pub want_visible: bool,
    /// Request text input mode even when a candidate window is not anchored.
    pub want_text_input: bool,
    /// Top-left screen-space position of the active text cursor (pixels).
    pub input_pos: Vec2,
    /// Line height of the active text input line (pixels).
    pub input_line_height: f32,
    /// Target platform viewport ID (`Id::INVALID` for the default viewport).
    pub viewport_id: Id,
    /// Optional top-left corner of the active pre-edit / selection rectangle.
    pub selection_rect_min: Vec2,
    /// Optional bottom-right corner of the active pre-edit / selection rectangle.
    pub selection_rect_max: Vec2,
    /// `true` when `selection_rect_min..selection_rect_max` carries an explicit
    /// backend anchor rectangle beyond the caret line.
    pub has_selection_rect: bool,
}

impl Default for PlatformImeData {
    fn default() -> Self {
        Self::hidden()
    }
}

impl PlatformImeData {
    /// Returns a hidden, cleared IME descriptor.
    #[inline]
    pub const fn hidden() -> Self {
        Self {
            want_visible: false,
            want_text_input: false,
            input_pos: Vec2::ZERO,
            input_line_height: 0.0,
            viewport_id: Id::INVALID,
            selection_rect_min: Vec2::ZERO,
            selection_rect_max: Vec2::ZERO,
            has_selection_rect: false,
        }
    }

    /// Creates a visible IME descriptor anchored at `input_pos` with line height
    /// `input_line_height`.
    #[inline]
    pub fn with_cursor(input_pos: Vec2, input_line_height: f32) -> Self {
        Self {
            want_visible: true,
            want_text_input: true,
            input_pos,
            input_line_height: input_line_height.max(0.0),
            viewport_id: Id::INVALID,
            selection_rect_min: input_pos,
            selection_rect_max: Vec2::new(input_pos.x, input_pos.y + input_line_height.max(0.0)),
            has_selection_rect: false,
        }
    }

    /// Sets the target viewport ID.
    #[inline]
    pub const fn with_viewport(mut self, viewport_id: Id) -> Self {
        self.viewport_id = viewport_id;
        self
    }

    /// Sets an explicit selection/pre-edit bounding rectangle.
    #[inline]
    pub fn with_selection_rect(mut self, min: Vec2, max: Vec2) -> Self {
        self.selection_rect_min = min.min(max);
        self.selection_rect_max = min.max(max);
        self.has_selection_rect = true;
        self
    }

    /// Returns `true` if the OS IME should be shown and the anchor coordinates
    /// are finite with a positive line height.
    #[inline]
    pub fn is_visible_and_valid(&self) -> bool {
        self.want_visible
            && self.input_pos.x.is_finite()
            && self.input_pos.y.is_finite()
            && self.input_line_height.is_finite()
            && self.input_line_height > 0.0
    }

    /// Returns the anchor rectangle `(min, max)` that OS backends should use
    /// for positioning the candidate popup.
    #[inline]
    pub fn input_rect(&self) -> (Vec2, Vec2) {
        if self.has_selection_rect {
            (self.selection_rect_min, self.selection_rect_max)
        } else {
            let h = if self.input_line_height.is_finite() {
                self.input_line_height.max(0.0)
            } else {
                0.0
            };
            (self.input_pos, Vec2::new(self.input_pos.x, self.input_pos.y + h))
        }
    }

    /// Clamps anchor coordinates and line height into `[vp_min, vp_max]`.
    pub fn clamp_to_viewport(&mut self, vp_min: Vec2, vp_max: Vec2) {
        let min = vp_min.min(vp_max);
        let max = vp_min.max(vp_max);
        if self.input_pos.x.is_finite() && self.input_pos.y.is_finite() {
            self.input_pos = self.input_pos.clamp(min, max);
        } else {
            self.input_pos = min;
        }
        let max_height = (max.y - self.input_pos.y).max(0.0);
        if self.input_line_height.is_finite() {
            self.input_line_height = self.input_line_height.max(0.0).min(max_height);
        } else {
            self.input_line_height = 0.0;
        }
        if self.has_selection_rect {
            self.selection_rect_min = self.selection_rect_min.clamp(min, max);
            self.selection_rect_max = self.selection_rect_max.clamp(min, max);
        }
    }

    /// Replaces any NaN/infinite fields with safe defaults so backends never
    /// receive invalid coordinates.
    pub fn sanitize(&mut self) {
        if !self.input_pos.x.is_finite() {
            self.input_pos.x = 0.0;
        }
        if !self.input_pos.y.is_finite() {
            self.input_pos.y = 0.0;
        }
        if !self.input_line_height.is_finite() || self.input_line_height < 0.0 {
            self.input_line_height = 0.0;
        } else if self.want_visible && self.input_line_height < MIN_IME_LINE_HEIGHT {
            self.input_line_height = MIN_IME_LINE_HEIGHT;
        }
        if self.has_selection_rect {
            if !self.selection_rect_min.x.is_finite() || !self.selection_rect_min.y.is_finite() {
                self.selection_rect_min = self.input_pos;
            }
            if !self.selection_rect_max.x.is_finite() || !self.selection_rect_max.y.is_finite() {
                self.selection_rect_max =
                    Vec2::new(self.input_pos.x, self.input_pos.y + self.input_line_height);
            }
            let min = self.selection_rect_min.min(self.selection_rect_max);
            let max = self.selection_rect_min.max(self.selection_rect_max);
            self.selection_rect_min = min;
            self.selection_rect_max = max;
        }
    }

    /// Returns `true` when `self` and `other` match within `epsilon` pixels on
    /// numeric fields and match exactly on flags/IDs.
    pub fn approx_eq(&self, other: &Self, epsilon: f32) -> bool {
        let eps = epsilon.max(0.0);
        if self.want_visible != other.want_visible
            || self.want_text_input != other.want_text_input
            || self.viewport_id != other.viewport_id
            || self.has_selection_rect != other.has_selection_rect
        {
            return false;
        }
        if (self.input_pos.x - other.input_pos.x).abs() > eps
            || (self.input_pos.y - other.input_pos.y).abs() > eps
            || (self.input_line_height - other.input_line_height).abs() > eps
        {
            return false;
        }
        if self.has_selection_rect {
            if (self.selection_rect_min.x - other.selection_rect_min.x).abs() > eps
                || (self.selection_rect_min.y - other.selection_rect_min.y).abs() > eps
                || (self.selection_rect_max.x - other.selection_rect_max.x).abs() > eps
                || (self.selection_rect_max.y - other.selection_rect_max.y).abs() > eps
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` when a backend notification should be dispatched relative
    /// to `prev` (matching Dear ImGui's change check on `PlatformImeDataPrev`).
    #[inline]
    pub fn has_changed_significantly(&self, prev: &Self, pos_epsilon: f32) -> bool {
        if self.want_visible != prev.want_visible
            || self.want_text_input != prev.want_text_input
            || self.viewport_id != prev.viewport_id
        {
            return true;
        }
        // Position churn while hidden does not warrant waking the OS IME.
        if !self.want_visible && !prev.want_visible {
            return false;
        }
        !self.approx_eq(prev, pos_epsilon)
    }
}

/// Frame-diffing wrapper for [`PlatformImeData`], mirroring
/// `PlatformImeData` + `PlatformImeDataPrev` inside Dear ImGui's context.
///
/// Widgets populate the descriptor each frame via [`set_data`]; at the end of
/// the frame [`commit_frame`] returns `Some(data)` only when the backend needs
/// to be notified.
#[derive(Clone, Debug)]
pub struct PlatformImeManager {
    current: PlatformImeData,
    prev: PlatformImeData,
    pos_epsilon: f32,
    update_count: u64,
    suppress_redundant: bool,
}

impl Default for PlatformImeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PlatformImeManager {
    /// Creates a new manager with default epsilon [`DEFAULT_IME_POS_EPSILON`].
    pub const fn new() -> Self {
        Self {
            current: PlatformImeData::hidden(),
            prev: PlatformImeData::hidden(),
            pos_epsilon: DEFAULT_IME_POS_EPSILON,
            update_count: 0,
            suppress_redundant: true,
        }
    }

    /// Configures the positional tolerance used to suppress jitter updates.
    #[inline]
    pub fn set_pos_epsilon(&mut self, epsilon: f32) {
        self.pos_epsilon = if epsilon.is_finite() {
            epsilon.max(0.0)
        } else {
            DEFAULT_IME_POS_EPSILON
        };
    }

    /// Controls whether unchanged descriptors are suppressed in [`commit_frame`].
    #[inline]
    pub fn set_suppress_redundant(&mut self, suppress: bool) {
        self.suppress_redundant = suppress;
    }

    /// Clears per-frame request flags (`want_visible`, `want_text_input`) at the
    /// start of a new frame while preserving `prev` for diffing.
    #[inline]
    pub fn begin_frame(&mut self) {
        self.current.want_visible = false;
        self.current.want_text_input = false;
        self.current.has_selection_rect = false;
    }

    /// Updates the current frame's requested IME descriptor.
    #[inline]
    pub fn set_data(&mut self, mut data: PlatformImeData) {
        data.sanitize();
        self.current = data;
    }

    /// Returns the currently staged descriptor for this frame.
    #[inline]
    pub const fn current(&self) -> &PlatformImeData {
        &self.current
    }

    /// Returns the descriptor last emitted to the platform backend.
    #[inline]
    pub const fn prev(&self) -> &PlatformImeData {
        &self.prev
    }

    /// Returns how many times [`commit_frame`] emitted a backend update.
    #[inline]
    pub const fn update_count(&self) -> u64 {
        self.update_count
    }

    /// Finalizes the frame and returns `Some(data)` when the platform backend
    /// should update its OS IME state.
    pub fn commit_frame(&mut self) -> Option<PlatformImeData> {
        let should_emit = if self.suppress_redundant {
            self.current
                .has_changed_significantly(&self.prev, self.pos_epsilon)
        } else {
            true
        };
        if should_emit {
            self.prev = self.current;
            self.update_count = self.update_count.saturating_add(1);
            Some(self.current)
        } else {
            None
        }
    }

    /// Resets both current and previous descriptors and forces the next
    /// visible update to emit.
    pub fn reset(&mut self) {
        self.current = PlatformImeData::hidden();
        self.prev = PlatformImeData::hidden();
        self.update_count = 0;
    }
}

// ---------------------------------------------------------------------------
// CoalescerConfig, InputQueueStats & EventHistoryRing
// ---------------------------------------------------------------------------

/// Tuning parameters controlling coalescing and frame-boundary trickling inside
/// [`InputQueueCoalescer`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CoalescerConfig {
    /// Matches `io.ConfigInputTrickleEventQueue`. When `true`, conflicting
    /// rapid transitions (such as press+release of the same button or key
    /// within one poll) are split across consecutive frames.
    pub trickle_fast_inputs: bool,
    /// When `true`, consecutive `MousePos` events from the same source are
    /// overwritten in place.
    pub coalesce_mouse_pos: bool,
    /// When `true`, consecutive `MouseWheel` events from the same source are
    /// summed in place.
    pub coalesce_mouse_wheel: bool,
    /// When `true`, consecutive `MouseViewport` events are overwritten in place.
    pub coalesce_mouse_viewport: bool,
    /// When `true`, zero-delta `MouseWheel` events are dropped (and cancelled
    /// coalesced wheels are removed).
    pub drop_noop_wheel: bool,
    /// When `true`, pushing an identical `MousePos` back-to-back is ignored.
    pub drop_redundant_mouse_pos: bool,
    /// When `true`, identical consecutive `Focus` events are deduplicated while
    /// preserving `true -> false -> true` transitions.
    pub drop_redundant_focus: bool,
    /// When `true`, applying `Focus { focused: false }` clears held keys and
    /// mouse buttons in the frame state so inputs never get stuck.
    pub clear_state_on_focus_loss: bool,
    /// When `true`, a touch-screen `MouseButton::down = true` event occurring
    /// immediately after a touch `MousePos` defers the press by one frame so
    /// immediate-mode widgets observe a hover frame first.
    pub trickle_touch_hover_frame: bool,
    /// Maximum number of pending events allowed in the queue.
    pub max_queue_len: usize,
    /// Sentinel coordinate used when mouse position is cleared/invalid.
    pub invalid_mouse_pos: Vec2,
}

impl Default for CoalescerConfig {
    fn default() -> Self {
        Self {
            trickle_fast_inputs: true,
            coalesce_mouse_pos: true,
            coalesce_mouse_wheel: true,
            coalesce_mouse_viewport: true,
            drop_noop_wheel: true,
            drop_redundant_mouse_pos: false,
            drop_redundant_focus: true,
            clear_state_on_focus_loss: true,
            trickle_touch_hover_frame: false,
            max_queue_len: DEFAULT_MAX_QUEUE_LEN,
            invalid_mouse_pos: INVALID_MOUSE_POS,
        }
    }
}

/// Cumulative diagnostics counters tracked by [`InputQueueCoalescer`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct InputQueueStats {
    /// Total events submitted via `push*` helpers.
    pub pushed: u64,
    /// Number of `MousePos` events merged into an existing trailing entry.
    pub coalesced_mouse_pos: u64,
    /// Number of `MouseWheel` events accumulated into an existing trailing entry.
    pub coalesced_mouse_wheel: u64,
    /// Number of `MouseViewport` events merged into an existing trailing entry.
    pub coalesced_mouse_viewport: u64,
    /// Number of redundant `Focus` events skipped.
    pub coalesced_focus: u64,
    /// Number of no-op events dropped (zero wheel, cancelled wheel, exact dup pos).
    pub dropped_noop: u64,
    /// Number of events dropped because `queue.len() == max_queue_len`.
    pub dropped_overflow: u64,
    /// Number of events applied via [`InputQueueCoalescer::update_input_events`].
    pub flushed_events: u64,
    /// Number of frames where trickling left remaining events in the queue.
    pub trickled_batches: u64,
    /// High-water mark of `queue.len()`.
    pub peak_queue_len: usize,
}

impl InputQueueStats {
    /// Returns the total count of coalesced events across all types.
    #[inline]
    pub const fn total_coalesced(&self) -> u64 {
        self.coalesced_mouse_pos
            + self.coalesced_mouse_wheel
            + self.coalesced_mouse_viewport
            + self.coalesced_focus
    }
}

/// Fixed-capacity ring buffer recording recently processed input events for
/// diagnostics, debug logs, or deterministic replay inspection.
#[derive(Clone, Debug)]
pub struct EventHistoryRing {
    buf: VecDeque<QueuedInputEvent>,
    capacity: usize,
}

impl Default for EventHistoryRing {
    fn default() -> Self {
        Self::new(DEFAULT_EVENT_HISTORY_CAPACITY)
    }
}

impl EventHistoryRing {
    /// Creates a new ring buffer with the given maximum entry count.
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: VecDeque::with_capacity(capacity.min(256)),
            capacity,
        }
    }

    /// Appends an event, evicting the oldest entry if at capacity.
    pub fn record(&mut self, event: QueuedInputEvent) {
        if self.capacity == 0 {
            return;
        }
        if self.buf.len() == self.capacity {
            self.buf.pop_front();
        }
        self.buf.push_back(event);
    }

    /// Returns the number of recorded events.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if no events are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Returns the maximum capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Clears all stored entries.
    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Iterates oldest-to-newest over stored events.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &QueuedInputEvent> {
        self.buf.iter()
    }

    /// Returns the most recently recorded event, if any.
    #[inline]
    pub fn latest(&self) -> Option<&QueuedInputEvent> {
        self.buf.back()
    }
}

// ---------------------------------------------------------------------------
// InputFrameState
// ---------------------------------------------------------------------------

/// Snapshot of the input state produced by draining one frame's worth of events
/// through [`InputQueueCoalescer::update_input_events`].
#[derive(Clone, Debug)]
pub struct InputFrameState {
    pub mouse_pos: Vec2,
    pub mouse_source: MouseSource,
    pub mouse_down: [bool; MouseButton::COUNT],
    pub mouse_wheel: Vec2,
    pub mouse_hovered_viewport: Id,
    pub keys_down: [bool; Key::COUNT],
    pub keys_analog: [f32; Key::COUNT],
    pub app_focused: bool,
    pub active_input_source: InputSource,
    pub text_chars: Vec<char>,
    pub modifiers: ModifierFlags,
    /// Per-frame edge summary flags set during `update_input_events`.
    pub mouse_pos_changed: bool,
    pub mouse_button_changed: [bool; MouseButton::COUNT],
    pub mouse_wheel_changed: bool,
    pub mouse_viewport_changed: bool,
    pub key_changed: [bool; Key::COUNT],
    pub focus_changed: bool,
    pub focus_lost_cleared_state: bool,
    pub events_applied: usize,
    pub trickled_remaining: usize,
}

impl Default for InputFrameState {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFrameState {
    /// Constructs a clean initial input state matching [`Io::new`].
    pub fn new() -> Self {
        Self {
            mouse_pos: INVALID_MOUSE_POS,
            mouse_source: MouseSource::Mouse,
            mouse_down: [false; MouseButton::COUNT],
            mouse_wheel: Vec2::ZERO,
            mouse_hovered_viewport: Id::INVALID,
            keys_down: [false; Key::COUNT],
            keys_analog: [0.0; Key::COUNT],
            app_focused: true,
            active_input_source: InputSource::Mouse,
            text_chars: Vec::new(),
            modifiers: ModifierFlags::NONE,
            mouse_pos_changed: false,
            mouse_button_changed: [false; MouseButton::COUNT],
            mouse_wheel_changed: false,
            mouse_viewport_changed: false,
            key_changed: [false; Key::COUNT],
            focus_changed: false,
            focus_lost_cleared_state: false,
            events_applied: 0,
            trickled_remaining: 0,
        }
    }

    /// Resets per-frame deltas and edge flags while keeping persistent held
    /// state (mouse position, button down flags, keys down flags, focus).
    pub fn begin_frame(&mut self) {
        self.mouse_wheel = Vec2::ZERO;
        self.text_chars.clear();
        self.mouse_pos_changed = false;
        self.mouse_button_changed = [false; MouseButton::COUNT];
        self.mouse_wheel_changed = false;
        self.mouse_viewport_changed = false;
        self.key_changed = [false; Key::COUNT];
        self.focus_changed = false;
        self.focus_lost_cleared_state = false;
        self.events_applied = 0;
        self.trickled_remaining = 0;
    }

    /// Clears all held keys, analog values, mouse buttons, and modifiers
    /// (typically called on application focus loss).
    pub fn clear_keys_and_buttons(&mut self) {
        self.mouse_down = [false; MouseButton::COUNT];
        self.keys_down = [false; Key::COUNT];
        self.keys_analog = [0.0; Key::COUNT];
        self.modifiers = ModifierFlags::NONE;
        self.text_chars.clear();
    }

    /// Returns `true` if any mouse button changed state this frame.
    #[inline]
    pub fn any_mouse_button_changed(&self) -> bool {
        self.mouse_button_changed.iter().any(|&c| c)
    }

    /// Returns `true` if any keyboard key changed state this frame.
    #[inline]
    pub fn any_key_changed(&self) -> bool {
        self.key_changed.iter().any(|&c| c)
    }

    /// Recomputes [`Self::modifiers`] from [`Self::keys_down`].
    #[inline]
    pub fn refresh_modifiers(&mut self) {
        self.modifiers = ModifierFlags::from_keys_down(&self.keys_down);
    }

    /// Copies the latest applied input state into `rimgui`'s core [`Io`].
    ///
    /// Persistent fields (`mouse_pos`, `mouse_down`, `keys_down`, modifiers,
    /// `app_focused`) are updated, per-frame deltas (`mouse_wheel`,
    /// `mouse_wheel_h`) are assigned, and emitted text characters are appended
    /// to `io.input_queue_characters`.
    pub fn apply_to_io(&self, io: &mut Io) {
        io.mouse_pos = self.mouse_pos;
        io.mouse_down = self.mouse_down;
        io.mouse_wheel = self.mouse_wheel.y;
        io.mouse_wheel_h = self.mouse_wheel.x;
        io.keys_down = self.keys_down;
        io.key_ctrl = self.modifiers.contains(ModifierFlags::CTRL);
        io.key_shift = self.modifiers.contains(ModifierFlags::SHIFT);
        io.key_alt = self.modifiers.contains(ModifierFlags::ALT);
        io.key_super = self.modifiers.contains(ModifierFlags::SUPER);
        io.app_focused = self.app_focused;
        for &ch in &self.text_chars {
            io.input_queue_characters.push(ch);
        }
    }
}

// ---------------------------------------------------------------------------
// InputQueueCoalescer (ImGuiInputEvent queue + UpdateInputEvents)
// ---------------------------------------------------------------------------

/// Event queue, coalescer, and frame-boundary trickler matching Dear ImGui's
/// `InputEventsQueue` and `UpdateInputEvents(bool trickle_fast_inputs)`.
///
/// Guarantees:
/// - Consecutive `MousePos` events from the same source overwrite in place.
/// - Consecutive `MouseWheel` events from the same source sum in place.
/// - Consecutive `MouseViewport` events overwrite in place.
/// - Identical consecutive `Focus` events are deduplicated while `true -> false
///   -> true` focus loss/regain transitions remain intact.
/// - Ordering across `MouseButton`, `Key`, `Text`, and `Focus` boundaries is
///   strictly preserved (a move before a click stays before that click; a move
///   after a click never jumps ahead of it).
/// - Sub-frame rapid click (`Down` + `Up`) or key tap (`Down` + `Up`) pairs are
///   trickled across consecutive frames when `trickle_fast_inputs` is enabled.
#[derive(Clone, Debug)]
pub struct InputQueueCoalescer {
    config: CoalescerConfig,
    queue: VecDeque<QueuedInputEvent>,
    state: InputFrameState,
    stats: InputQueueStats,
    next_event_id: u32,
    history: Option<EventHistoryRing>,
}

impl Default for InputQueueCoalescer {
    fn default() -> Self {
        Self::new(CoalescerConfig::default())
    }
}

impl InputQueueCoalescer {
    /// Creates a new queue with the specified configuration and no history ring.
    pub fn new(config: CoalescerConfig) -> Self {
        let mut state = InputFrameState::new();
        state.mouse_pos = config.invalid_mouse_pos;
        Self {
            config,
            queue: VecDeque::new(),
            state,
            stats: InputQueueStats::default(),
            next_event_id: 1,
            history: None,
        }
    }

    /// Creates a new queue with an attached [`EventHistoryRing`] of `capacity`.
    pub fn with_history(config: CoalescerConfig, capacity: usize) -> Self {
        let mut q = Self::new(config);
        q.history = Some(EventHistoryRing::new(capacity));
        q
    }

    /// Returns a reference to the current configuration.
    #[inline]
    pub const fn config(&self) -> &CoalescerConfig {
        &self.config
    }

    /// Replaces the configuration at runtime.
    #[inline]
    pub fn set_config(&mut self, config: CoalescerConfig) {
        self.config = config;
    }

    /// Toggles `trickle_fast_inputs` (`io.ConfigInputTrickleEventQueue`).
    #[inline]
    pub fn set_trickle_fast_inputs(&mut self, enabled: bool) {
        self.config.trickle_fast_inputs = enabled;
    }

    /// Returns the most recently computed [`InputFrameState`].
    #[inline]
    pub const fn state(&self) -> &InputFrameState {
        &self.state
    }

    /// Returns mutable access to the internal [`InputFrameState`] (for tests or
    /// backend synchronization).
    #[inline]
    pub fn state_mut(&mut self) -> &mut InputFrameState {
        &mut self.state
    }

    /// Returns cumulative queue statistics.
    #[inline]
    pub const fn stats(&self) -> &InputQueueStats {
        &self.stats
    }

    /// Returns the optional event history ring buffer.
    #[inline]
    pub const fn history(&self) -> Option<&EventHistoryRing> {
        self.history.as_ref()
    }

    /// Returns the next event ID that will be assigned.
    #[inline]
    pub const fn next_event_id(&self) -> u32 {
        self.next_event_id
    }

    /// Returns the number of events currently waiting in the queue.
    #[inline]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Returns `true` if no events are pending.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Returns the oldest pending event without removing it.
    #[inline]
    pub fn peek_front(&self) -> Option<&QueuedInputEvent> {
        self.queue.front()
    }

    /// Returns the newest pending event without removing it.
    #[inline]
    pub fn peek_back(&self) -> Option<&QueuedInputEvent> {
        self.queue.back()
    }

    /// Iterates oldest-to-newest over pending events.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &QueuedInputEvent> {
        self.queue.iter()
    }

    /// Drops all pending events without mutating [`Self::state`].
    #[inline]
    pub fn clear_queue(&mut self) {
        self.queue.clear();
    }

    /// Resets pending events, frame state, stats, and history back to initial
    /// defaults.
    pub fn reset(&mut self) {
        self.queue.clear();
        self.state = InputFrameState::new();
        self.state.mouse_pos = self.config.invalid_mouse_pos;
        self.stats = InputQueueStats::default();
        self.next_event_id = 1;
        if let Some(history) = &mut self.history {
            history.clear();
        }
    }

    /// Removes pending events matching `predicate` and returns how many were
    /// removed.
    pub fn remove_matching<F>(&mut self, mut predicate: F) -> usize
    where
        F: FnMut(&QueuedInputEvent) -> bool,
    {
        let before = self.queue.len();
        self.queue.retain(|ev| !predicate(ev));
        before - self.queue.len()
    }

    /// Assigns the next monotonic non-zero event ID (wrapping skips `0`).
    #[inline]
    fn alloc_event_id(&mut self) -> u32 {
        let id = self.next_event_id;
        self.next_event_id = self.next_event_id.wrapping_add(1);
        if self.next_event_id == 0 {
            self.next_event_id = 1;
        }
        id
    }

    /// Enqueues a [`QueuedInputEvent`], applying configured coalescing and
    /// no-op filtering. Returns the assigned (or merged) `event_id`, or `None`
    /// if the event was dropped (no-op or overflow).
    pub fn push(&mut self, mut event: QueuedInputEvent) -> Option<u32> {
        self.stats.pushed = self.stats.pushed.saturating_add(1);

        // Sanitize wheel and analog floats at the boundary.
        match &mut event.data {
            QueuedEventData::MouseWheel {
                wheel_x, wheel_y, ..
            } => {
                if !wheel_x.is_finite() {
                    *wheel_x = 0.0;
                }
                if !wheel_y.is_finite() {
                    *wheel_y = 0.0;
                }
                if self.config.drop_noop_wheel && *wheel_x == 0.0 && *wheel_y == 0.0 {
                    self.stats.dropped_noop = self.stats.dropped_noop.saturating_add(1);
                    return None;
                }
            }
            QueuedEventData::MousePos { pos, .. } => {
                if !pos.x.is_finite() || !pos.y.is_finite() {
                    *pos = self.config.invalid_mouse_pos;
                }
            }
            QueuedEventData::Key { analog_value, .. } => {
                if !analog_value.is_finite() {
                    *analog_value = 0.0;
                } else {
                    *analog_value = analog_value.clamp(0.0, 1.0);
                }
            }
            QueuedEventData::None => {
                self.stats.dropped_noop = self.stats.dropped_noop.saturating_add(1);
                return None;
            }
            _ => {}
        }

        // Attempt in-place coalescing with the trailing queue element.
        let mut cancel_trailing_wheel: Option<u32> = None;
        if let Some(back) = self.queue.back_mut() {
            if back.can_coalesce_with(&event) {
                match (back.data, event.data) {
                    (
                        QueuedEventData::MousePos {
                            pos: prev_pos,
                            mouse_source,
                        },
                        QueuedEventData::MousePos { pos: new_pos, .. },
                    ) => {
                        if self.config.drop_redundant_mouse_pos && prev_pos == new_pos {
                            self.stats.dropped_noop = self.stats.dropped_noop.saturating_add(1);
                            return Some(back.event_id);
                        }
                        if self.config.coalesce_mouse_pos {
                            back.data = QueuedEventData::MousePos {
                                pos: new_pos,
                                mouse_source,
                            };
                            if event.timestamp_secs > 0.0 {
                                back.timestamp_secs = event.timestamp_secs;
                            }
                            self.stats.coalesced_mouse_pos =
                                self.stats.coalesced_mouse_pos.saturating_add(1);
                            return Some(back.event_id);
                        }
                    }
                    (
                        QueuedEventData::MouseWheel {
                            wheel_x: px,
                            wheel_y: py,
                            mouse_source,
                        },
                        QueuedEventData::MouseWheel {
                            wheel_x: nx,
                            wheel_y: ny,
                            ..
                        },
                    ) if self.config.coalesce_mouse_wheel => {
                        let sx = px + nx;
                        let sy = py + ny;
                        let merged_id = back.event_id;
                        if self.config.drop_noop_wheel && sx == 0.0 && sy == 0.0 {
                            // Net-zero wheel cancels out cleanly once the borrow ends.
                            cancel_trailing_wheel = Some(merged_id);
                        } else {
                            back.data = QueuedEventData::MouseWheel {
                                wheel_x: sx,
                                wheel_y: sy,
                                mouse_source,
                            };
                            if event.timestamp_secs > 0.0 {
                                back.timestamp_secs = event.timestamp_secs;
                            }
                            self.stats.coalesced_mouse_wheel =
                                self.stats.coalesced_mouse_wheel.saturating_add(1);
                            return Some(merged_id);
                        }
                    }
                    (
                        QueuedEventData::MouseViewport { .. },
                        QueuedEventData::MouseViewport {
                            hovered_viewport_id,
                        },
                    ) if self.config.coalesce_mouse_viewport => {
                        back.data = QueuedEventData::MouseViewport {
                            hovered_viewport_id,
                        };
                        if event.timestamp_secs > 0.0 {
                            back.timestamp_secs = event.timestamp_secs;
                        }
                        self.stats.coalesced_mouse_viewport =
                            self.stats.coalesced_mouse_viewport.saturating_add(1);
                        return Some(back.event_id);
                    }
                    (
                        QueuedEventData::Focus { focused: prev },
                        QueuedEventData::Focus { focused: next },
                    ) if self.config.drop_redundant_focus && prev == next => {
                        self.stats.coalesced_focus = self.stats.coalesced_focus.saturating_add(1);
                        return Some(back.event_id);
                    }
                    _ => {}
                }
            }
        }
        if let Some(merged_id) = cancel_trailing_wheel {
            self.queue.pop_back();
            self.stats.coalesced_mouse_wheel =
                self.stats.coalesced_mouse_wheel.saturating_add(1);
            self.stats.dropped_noop = self.stats.dropped_noop.saturating_add(1);
            return Some(merged_id);
        }

        // Enforce overflow cap so stalled consumers cannot exhaust memory.
        if self.queue.len() >= self.config.max_queue_len {
            self.stats.dropped_overflow = self.stats.dropped_overflow.saturating_add(1);
            return None;
        }

        let id = if event.event_id != 0 {
            if event.event_id >= self.next_event_id {
                self.next_event_id = event.event_id.wrapping_add(1);
                if self.next_event_id == 0 {
                    self.next_event_id = 1;
                }
            }
            event.event_id
        } else {
            self.alloc_event_id()
        };
        event.event_id = id;
        self.queue.push_back(event);
        if self.queue.len() > self.stats.peak_queue_len {
            self.stats.peak_queue_len = self.queue.len();
        }
        Some(id)
    }

    /// Convenience helper for `AddMousePosEvent`.
    #[inline]
    pub fn push_mouse_pos(&mut self, pos: Vec2, mouse_source: MouseSource) -> Option<u32> {
        self.push(QueuedInputEvent::mouse_pos(pos, mouse_source))
    }

    /// Convenience helper for `AddMouseWheelEvent`.
    #[inline]
    pub fn push_mouse_wheel(
        &mut self,
        wheel_x: f32,
        wheel_y: f32,
        mouse_source: MouseSource,
    ) -> Option<u32> {
        self.push(QueuedInputEvent::mouse_wheel(wheel_x, wheel_y, mouse_source))
    }

    /// Convenience helper for `AddMouseButtonEvent`.
    #[inline]
    pub fn push_mouse_button(
        &mut self,
        button: MouseButton,
        down: bool,
        mouse_source: MouseSource,
    ) -> Option<u32> {
        self.push(QueuedInputEvent::mouse_button(button, down, mouse_source))
    }

    /// Convenience helper for `AddMouseViewportEvent`.
    #[inline]
    pub fn push_mouse_viewport(&mut self, viewport_id: Id) -> Option<u32> {
        self.push(QueuedInputEvent::mouse_viewport(viewport_id))
    }

    /// Convenience helper for `AddKeyEvent`.
    #[inline]
    pub fn push_key(&mut self, key: Key, down: bool, source: InputSource) -> Option<u32> {
        self.push(QueuedInputEvent::key(key, down, source))
    }

    /// Convenience helper for `AddKeyAnalogEvent`.
    #[inline]
    pub fn push_key_analog(
        &mut self,
        key: Key,
        down: bool,
        analog_value: f32,
        source: InputSource,
    ) -> Option<u32> {
        self.push(QueuedInputEvent::key_analog(key, down, analog_value, source))
    }

    /// Convenience helper for `AddInputCharacter`.
    #[inline]
    pub fn push_text_char(&mut self, ch: char) -> Option<u32> {
        self.push(QueuedInputEvent::text(ch))
    }

    /// Pushes every Unicode scalar character in `text` as ordered `Text` events.
    pub fn push_text_str(&mut self, text: &str) -> usize {
        let mut count = 0usize;
        for ch in text.chars() {
            if self.push_text_char(ch).is_some() {
                count += 1;
            }
        }
        count
    }

    /// Convenience helper for `AddFocusEvent`.
    #[inline]
    pub fn push_focus(&mut self, focused: bool) -> Option<u32> {
        self.push(QueuedInputEvent::focus(focused))
    }

    /// Pushes a core [`InputEvent`] from `rimgui::internal`.
    #[inline]
    pub fn push_core_event(&mut self, ev: &InputEvent) -> Option<u32> {
        self.push(QueuedInputEvent::from_core_input_event(ev))
    }

    /// Returns `true` if `event` would conflict with work already applied in the
    /// current frame and must therefore be trickled to the next frame (matching
    /// Dear ImGui's `UpdateInputEvents` stop conditions).
    fn should_trickle_before(&self, event: &QueuedInputEvent, wheel_source: Option<MouseSource>) -> bool {
        if !self.config.trickle_fast_inputs {
            return false;
        }
        match event.data {
            QueuedEventData::MousePos { pos, mouse_source } => {
                // Defer a post-click or post-wheel move so the click/wheel is
                // observed at the pointer coordinate that preceded it.
                if (self.state.any_mouse_button_changed() || self.state.mouse_wheel_changed)
                    && (pos != self.state.mouse_pos || mouse_source != self.state.mouse_source)
                {
                    return true;
                }
                // Defer switching pointer source mid-frame when a move already landed.
                if self.state.mouse_pos_changed && mouse_source != self.state.mouse_source {
                    return true;
                }
                false
            }
            QueuedEventData::MouseButton {
                button,
                down,
                mouse_source,
            } => {
                let idx = button.index();
                // Same button transitioning twice in one frame (e.g. click Down+Up).
                if self.state.mouse_button_changed[idx] && self.state.mouse_down[idx] != down {
                    return true;
                }
                // Optional touch hover frame: if touch just moved this frame,
                // let widgets hover before receiving the press.
                if self.config.trickle_touch_hover_frame
                    && mouse_source == MouseSource::TouchScreen
                    && down
                    && self.state.mouse_pos_changed
                    && !self.state.mouse_down[idx]
                {
                    return true;
                }
                false
            }
            QueuedEventData::MouseWheel { mouse_source, .. } => {
                // Preserve ordering when wheel arrives after a button change.
                if self.state.any_mouse_button_changed() {
                    return true;
                }
                // Keep different wheel hardware sources in separate frames.
                if let Some(prev_src) = wheel_source {
                    if prev_src != mouse_source {
                        return true;
                    }
                }
                false
            }
            QueuedEventData::MouseViewport { hovered_viewport_id } => {
                self.state.mouse_viewport_changed
                    && self.state.mouse_hovered_viewport != hovered_viewport_id
            }
            QueuedEventData::Key { key, down, .. } => {
                let idx = key.index();
                // Same key transitioning twice in one frame (fast tap Down+Up).
                if self.state.key_changed[idx] && self.state.keys_down[idx] != down {
                    return true;
                }
                // If focus already flipped this frame, keep subsequent keys in next frame.
                if self.state.focus_changed {
                    return true;
                }
                false
            }
            QueuedEventData::Text { .. } => {
                // Keep text ordered after a focus transition.
                self.state.focus_changed
            }
            QueuedEventData::Focus { focused } => {
                // Split focus transitions (e.g. false -> true) across frames.
                self.state.focus_changed && self.state.app_focused != focused
            }
            QueuedEventData::None => false,
        }
    }

    /// Drains queued events for one frame using Dear ImGui's
    /// `UpdateInputEvents(trickle_fast_inputs)` semantics.
    ///
    /// Returns a reference to the updated [`InputFrameState`]. Remaining events
    /// that were held back by trickling stay in the queue for subsequent calls.
    pub fn update_input_events(&mut self) -> &InputFrameState {
        self.state.begin_frame();

        let mut wheel_source_this_frame: Option<MouseSource> = None;

        while let Some(front) = self.queue.front() {
            if self.should_trickle_before(front, wheel_source_this_frame) {
                break;
            }
            let Some(event) = self.queue.pop_front() else {
                break;
            };
            self.apply_single_event(event, &mut wheel_source_this_frame);
            if let Some(history) = &mut self.history {
                history.record(event);
            }
        }

        self.state.trickled_remaining = self.queue.len();
        if self.state.trickled_remaining > 0 {
            self.stats.trickled_batches = self.stats.trickled_batches.saturating_add(1);
        }
        self.state.refresh_modifiers();
        &self.state
    }

    /// Temporarily overrides `trickle_fast_inputs` to flush the entire queue in
    /// a single frame, returning a reference to the updated [`InputFrameState`].
    pub fn flush_all(&mut self) -> &InputFrameState {
        let prev = self.config.trickle_fast_inputs;
        self.config.trickle_fast_inputs = false;
        self.update_input_events();
        self.config.trickle_fast_inputs = prev;
        &self.state
    }

    /// Drains up to one frame's worth of events (honoring `trickle_fast_inputs`)
    /// into `out` as core [`InputEvent`] values while also updating internal
    /// [`InputFrameState`]. Returns the number of core events pushed.
    pub fn drain_to_core_events(&mut self, out: &mut Vec<InputEvent>) -> usize {
        self.state.begin_frame();
        let mut wheel_source_this_frame: Option<MouseSource> = None;
        let mut emitted = 0usize;

        while let Some(front) = self.queue.front() {
            if self.should_trickle_before(front, wheel_source_this_frame) {
                break;
            }
            let Some(event) = self.queue.pop_front() else {
                break;
            };
            if let Some(core_ev) = event.to_core_input_event() {
                out.push(core_ev);
                emitted += 1;
            }
            self.apply_single_event(event, &mut wheel_source_this_frame);
            if let Some(history) = &mut self.history {
                history.record(event);
            }
        }

        self.state.trickled_remaining = self.queue.len();
        if self.state.trickled_remaining > 0 {
            self.stats.trickled_batches = self.stats.trickled_batches.saturating_add(1);
        }
        self.state.refresh_modifiers();
        emitted
    }

    /// Applies one popped event directly to `self.state`.
    fn apply_single_event(
        &mut self,
        event: QueuedInputEvent,
        wheel_source_this_frame: &mut Option<MouseSource>,
    ) {
        self.state.active_input_source = event.source;
        self.state.events_applied += 1;
        self.stats.flushed_events = self.stats.flushed_events.saturating_add(1);

        match event.data {
            QueuedEventData::MousePos { pos, mouse_source } => {
                if self.state.mouse_pos != pos || self.state.mouse_source != mouse_source {
                    self.state.mouse_pos_changed = true;
                }
                self.state.mouse_pos = pos;
                self.state.mouse_source = mouse_source;
            }
            QueuedEventData::MouseWheel {
                wheel_x,
                wheel_y,
                mouse_source,
            } => {
                self.state.mouse_wheel.x += wheel_x;
                self.state.mouse_wheel.y += wheel_y;
                self.state.mouse_wheel_changed = true;
                self.state.mouse_source = mouse_source;
                *wheel_source_this_frame = Some(mouse_source);
            }
            QueuedEventData::MouseButton {
                button,
                down,
                mouse_source,
            } => {
                let idx = button.index();
                if self.state.mouse_down[idx] != down {
                    self.state.mouse_button_changed[idx] = true;
                }
                self.state.mouse_down[idx] = down;
                self.state.mouse_source = mouse_source;
            }
            QueuedEventData::MouseViewport {
                hovered_viewport_id,
            } => {
                if self.state.mouse_hovered_viewport != hovered_viewport_id {
                    self.state.mouse_viewport_changed = true;
                }
                self.state.mouse_hovered_viewport = hovered_viewport_id;
            }
            QueuedEventData::Key {
                key,
                down,
                analog_value,
            } => {
                let idx = key.index();
                if self.state.keys_down[idx] != down {
                    self.state.key_changed[idx] = true;
                }
                self.state.keys_down[idx] = down;
                self.state.keys_analog[idx] = analog_value;
            }
            QueuedEventData::Text { ch } => {
                self.state.text_chars.push(ch);
            }
            QueuedEventData::Focus { focused } => {
                if self.state.app_focused != focused {
                    self.state.focus_changed = true;
                }
                self.state.app_focused = focused;
                if !focused && self.config.clear_state_on_focus_loss {
                    self.state.clear_keys_and_buttons();
                    self.state.focus_lost_cleared_state = true;
                }
            }
            QueuedEventData::None => {}
        }
    }

    /// Runs [`update_input_events`] and immediately writes the resulting frame
    /// snapshot into `io`.
    pub fn update_io(&mut self, io: &mut Io) -> &InputFrameState {
        self.update_input_events();
        self.state.apply_to_io(io);
        &self.state
    }
}

// ---------------------------------------------------------------------------
// UTF-8 / UTF-16 / Char offset conversion helpers for IME APIs
// ---------------------------------------------------------------------------

/// Clamps `byte_offset` down to the nearest valid UTF-8 character boundary in
/// `s`.
#[inline]
pub fn clamp_to_char_boundary(s: &str, byte_offset: usize) -> usize {
    let mut idx = byte_offset.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Converts a Unicode scalar index (`char_offset`) to a UTF-8 byte offset in `s`.
/// Out-of-range offsets saturate to `s.len()`.
#[inline]
pub fn char_to_byte_offset(s: &str, char_offset: usize) -> usize {
    if char_offset == 0 {
        return 0;
    }
    s.char_indices()
        .nth(char_offset)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

/// Converts a UTF-8 byte offset (clamped to a char boundary) into a Unicode
/// scalar count.
#[inline]
pub fn byte_to_char_offset(s: &str, byte_offset: usize) -> usize {
    let clamped = clamp_to_char_boundary(s, byte_offset);
    s[..clamped].chars().count()
}

/// Converts a UTF-16 code-unit offset (used by Win32 IMM32/TSF, Cocoa, and Web
/// CompositionEvents) into a valid UTF-8 byte offset in `s`.
///
/// If `utf16_offset` lands inside a surrogate pair, the returned offset snaps
/// to the start of that scalar character so UTF-8 invariants always hold.
pub fn utf16_to_byte_offset(s: &str, utf16_offset: usize) -> usize {
    let mut units = 0usize;
    for (byte_idx, ch) in s.char_indices() {
        if units >= utf16_offset {
            return byte_idx;
        }
        let width = ch.len_utf16();
        if units + width > utf16_offset {
            return byte_idx;
        }
        units += width;
    }
    s.len()
}

/// Converts a UTF-8 byte offset (clamped to a char boundary) into a UTF-16
/// code-unit offset.
#[inline]
pub fn byte_to_utf16_offset(s: &str, byte_offset: usize) -> usize {
    let clamped = clamp_to_char_boundary(s, byte_offset);
    s[..clamped].encode_utf16().count()
}

// ---------------------------------------------------------------------------
// ImeClauseStyle, ImeClause, ImeEvent & ImeCompositionState
// ---------------------------------------------------------------------------

/// Visual styling category for an IME conversion clause (used by CJK input
/// methods such as Japanese, Korean, and Chinese).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImeClauseStyle {
    /// Unconverted raw phonetic input (typically dotted underline).
    #[default]
    Raw = 0,
    /// Converted non-target clause (typically thin solid underline).
    Converted = 1,
    /// Currently focused conversion clause (typically thick underline / highlight).
    Target = 2,
    /// Fixed/confirmed segment awaiting final commit.
    Fixed = 3,
}

impl ImeClauseStyle {
    /// Returns a human-readable static label.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Raw => "Raw",
            Self::Converted => "Converted",
            Self::Target => "Target",
            Self::Fixed => "Fixed",
        }
    }
}

/// Byte span and styling hint describing a single clause inside
/// [`ImeCompositionState::composition_text`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ImeClause {
    /// Inclusive start byte offset into `composition_text`.
    pub byte_start: usize,
    /// Exclusive end byte offset into `composition_text`.
    pub byte_end: usize,
    /// Rendering hint for underline/background styling.
    pub style: ImeClauseStyle,
}

impl ImeClause {
    /// Constructs a new clause descriptor.
    #[inline]
    pub const fn new(byte_start: usize, byte_end: usize, style: ImeClauseStyle) -> Self {
        Self {
            byte_start,
            byte_end,
            style,
        }
    }

    /// Returns the slice of `composition_text` covered by this clause, or `""`
    /// if offsets are out of bounds or unaligned.
    #[inline]
    pub fn slice<'a>(&self, composition_text: &'a str) -> &'a str {
        let start = clamp_to_char_boundary(composition_text, self.byte_start);
        let end = clamp_to_char_boundary(composition_text, self.byte_end);
        if start < end {
            &composition_text[start..end]
        } else {
            ""
        }
    }
}

/// High-level event enum representing OS IME lifecycle notifications.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImeEvent {
    /// Platform initiated a new composition session.
    Start,
    /// Pre-edit text, caret byte offset, and optional selection range updated.
    Update {
        text: String,
        cursor_byte: usize,
        selection: Option<(usize, usize)>,
    },
    /// Conversion clause segmentation updated.
    UpdateClauses { clauses: Vec<ImeClause> },
    /// Candidate popup list updated.
    UpdateCandidates {
        candidates: Vec<String>,
        selected: Option<usize>,
        page_size: usize,
    },
    /// Composition finalized and committed into the document buffer.
    Commit { text: String },
    /// Composition aborted without committing text.
    Cancel,
}

/// Complete state machine tracking an active IME pre-edit composition session,
/// clause attributes, candidate pagination, document splicing, and conversion
/// into [`PlatformImeData`].
#[derive(Clone, Debug)]
pub struct ImeCompositionState {
    is_composing: bool,
    composition_text: String,
    cursor_byte_offset: usize,
    selection_range: Option<(usize, usize)>,
    clauses: Vec<ImeClause>,
    candidates: Vec<String>,
    selected_candidate: Option<usize>,
    candidate_page_start: usize,
    candidate_page_size: usize,
    last_committed: Option<String>,
    anchor_doc_byte_offset: Option<usize>,
    anchor_pos: Vec2,
    anchor_line_height: f32,
    viewport_id: Id,
    generation: u64,
}

impl Default for ImeCompositionState {
    fn default() -> Self {
        Self::new()
    }
}

impl ImeCompositionState {
    /// Creates an idle composition state.
    pub const fn new() -> Self {
        Self {
            is_composing: false,
            composition_text: String::new(),
            cursor_byte_offset: 0,
            selection_range: None,
            clauses: Vec::new(),
            candidates: Vec::new(),
            selected_candidate: None,
            candidate_page_start: 0,
            candidate_page_size: DEFAULT_CANDIDATE_PAGE_SIZE,
            last_committed: None,
            anchor_doc_byte_offset: None,
            anchor_pos: Vec2::ZERO,
            anchor_line_height: 0.0,
            viewport_id: Id::INVALID,
            generation: 0,
        }
    }

    /// Returns `true` while a composition session is active.
    #[inline]
    pub const fn is_composing(&self) -> bool {
        self.is_composing
    }

    /// Returns the current pre-edit / marked string.
    #[inline]
    pub fn composition_text(&self) -> &str {
        &self.composition_text
    }

    /// Returns the caret byte offset inside [`Self::composition_text`].
    #[inline]
    pub const fn cursor_byte_offset(&self) -> usize {
        self.cursor_byte_offset
    }

    /// Returns the caret Unicode scalar index inside [`Self::composition_text`].
    #[inline]
    pub fn cursor_char_offset(&self) -> usize {
        byte_to_char_offset(&self.composition_text, self.cursor_byte_offset)
    }

    /// Returns the caret UTF-16 code-unit index inside [`Self::composition_text`].
    #[inline]
    pub fn cursor_utf16_offset(&self) -> usize {
        byte_to_utf16_offset(&self.composition_text, self.cursor_byte_offset)
    }

    /// Returns the highlighted target clause byte range inside
    /// [`Self::composition_text`], if any.
    #[inline]
    pub const fn selection_range(&self) -> Option<(usize, usize)> {
        self.selection_range
    }

    /// Returns the highlighted substring slice if a non-empty selection is set.
    #[inline]
    pub fn selected_text(&self) -> Option<&str> {
        let (start, end) = self.selection_range?;
        if start < end && end <= self.composition_text.len() {
            Some(&self.composition_text[start..end])
        } else {
            None
        }
    }

    /// Returns the active conversion clauses.
    #[inline]
    pub fn clauses(&self) -> &[ImeClause] {
        &self.clauses
    }

    /// Returns all candidates supplied by the platform IME.
    #[inline]
    pub fn candidates(&self) -> &[String] {
        &self.candidates
    }

    /// Returns the currently highlighted candidate index, if any.
    #[inline]
    pub const fn selected_candidate(&self) -> Option<usize> {
        self.selected_candidate
    }

    /// Returns the slice of candidates visible on the current page.
    #[inline]
    pub fn visible_candidate_page(&self) -> &[String] {
        if self.candidates.is_empty() || self.candidate_page_size == 0 {
            return &[];
        }
        let start = self.candidate_page_start.min(self.candidates.len());
        let end = (start + self.candidate_page_size).min(self.candidates.len());
        &self.candidates[start..end]
    }

    /// Returns the starting index of the visible candidate page.
    #[inline]
    pub const fn candidate_page_start(&self) -> usize {
        self.candidate_page_start
    }

    /// Returns the configured candidate page size.
    #[inline]
    pub const fn candidate_page_size(&self) -> usize {
        self.candidate_page_size
    }

    /// Returns the most recently committed text string, if any.
    #[inline]
    pub fn last_committed(&self) -> Option<&str> {
        self.last_committed.as_deref()
    }

    /// Returns the document byte offset captured when composition began.
    #[inline]
    pub const fn anchor_doc_byte_offset(&self) -> Option<usize> {
        self.anchor_doc_byte_offset
    }

    /// Returns the monotonic mutation counter incremented on every state change.
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Sets the screen-space cursor anchor used when building [`PlatformImeData`].
    #[inline]
    pub fn set_anchor_geometry(&mut self, pos: Vec2, line_height: f32, viewport_id: Id) {
        self.anchor_pos = pos;
        self.anchor_line_height = if line_height.is_finite() {
            line_height.max(0.0)
        } else {
            0.0
        };
        self.viewport_id = viewport_id;
    }

    /// Begins a composition session anchored at `anchor_doc_byte_offset`.
    pub fn begin_composition(&mut self, anchor_doc_byte_offset: Option<usize>) {
        self.is_composing = true;
        self.composition_text.clear();
        self.cursor_byte_offset = 0;
        self.selection_range = None;
        self.clauses.clear();
        self.candidates.clear();
        self.selected_candidate = None;
        self.candidate_page_start = 0;
        self.anchor_doc_byte_offset = anchor_doc_byte_offset;
        self.generation = self.generation.saturating_add(1);
    }

    /// Updates pre-edit text using UTF-8 byte offsets (clamped safely to char
    /// boundaries). Empty text ends the visual pre-edit while keeping session
    /// active until [`commit`] or [`cancel`] unless `text` is handled by backend.
    pub fn update_composition(
        &mut self,
        text: &str,
        cursor_byte: usize,
        selection: Option<(usize, usize)>,
    ) {
        self.is_composing = true;
        self.composition_text.clear();
        self.composition_text.push_str(text);
        self.cursor_byte_offset = clamp_to_char_boundary(&self.composition_text, cursor_byte);
        self.selection_range = selection.map(|(a, b)| {
            let ca = clamp_to_char_boundary(&self.composition_text, a);
            let cb = clamp_to_char_boundary(&self.composition_text, b);
            (ca.min(cb), ca.max(cb))
        });
        // Invalidate stale clause spans that exceed the new pre-edit length.
        let new_len = self.composition_text.len();
        self.clauses
            .retain(|c| c.byte_start < c.byte_end && c.byte_end <= new_len);
        self.generation = self.generation.saturating_add(1);
    }

    /// Updates pre-edit text using Unicode scalar (`char`) indices.
    pub fn update_composition_with_chars(
        &mut self,
        text: &str,
        cursor_char: usize,
        selection_chars: Option<(usize, usize)>,
    ) {
        let cursor_byte = char_to_byte_offset(text, cursor_char);
        let selection = selection_chars
            .map(|(a, b)| (char_to_byte_offset(text, a), char_to_byte_offset(text, b)));
        self.update_composition(text, cursor_byte, selection);
    }

    /// Updates pre-edit text using UTF-16 code-unit indices (Win32 / macOS / Web).
    pub fn update_composition_with_utf16(
        &mut self,
        text: &str,
        cursor_utf16: usize,
        selection_utf16: Option<(usize, usize)>,
    ) {
        let cursor_byte = utf16_to_byte_offset(text, cursor_utf16);
        let selection = selection_utf16
            .map(|(a, b)| (utf16_to_byte_offset(text, a), utf16_to_byte_offset(text, b)));
        self.update_composition(text, cursor_byte, selection);
    }

    /// Replaces clause attributes, sanitizing and clamping spans to valid UTF-8
    /// boundaries inside `composition_text`.
    pub fn set_clauses(&mut self, clauses: Vec<ImeClause>) {
        self.clauses.clear();
        for clause in clauses {
            let start = clamp_to_char_boundary(&self.composition_text, clause.byte_start);
            let end = clamp_to_char_boundary(&self.composition_text, clause.byte_end);
            if start < end {
                self.clauses.push(ImeClause::new(start, end, clause.style));
            }
        }
        self.generation = self.generation.saturating_add(1);
    }

    /// Replaces the candidate list and aligns the visible page to `selected`.
    pub fn set_candidates(
        &mut self,
        candidates: Vec<String>,
        selected: Option<usize>,
        page_size: usize,
    ) {
        self.candidates = candidates;
        self.candidate_page_size = page_size.max(1);
        self.selected_candidate = selected.filter(|&idx| idx < self.candidates.len());
        self.sync_page_to_selected();
        self.generation = self.generation.saturating_add(1);
    }

    /// Moves selection to the next candidate (wrapping around).
    pub fn select_next_candidate(&mut self) -> Option<usize> {
        let len = self.candidates.len();
        if len == 0 {
            self.selected_candidate = None;
            return None;
        }
        let next = match self.selected_candidate {
            Some(i) => (i + 1) % len,
            None => 0,
        };
        self.selected_candidate = Some(next);
        self.sync_page_to_selected();
        self.generation = self.generation.saturating_add(1);
        Some(next)
    }

    /// Moves selection to the previous candidate (wrapping around).
    pub fn select_prev_candidate(&mut self) -> Option<usize> {
        let len = self.candidates.len();
        if len == 0 {
            self.selected_candidate = None;
            return None;
        }
        let prev = match self.selected_candidate {
            Some(0) | None => len - 1,
            Some(i) => i - 1,
        };
        self.selected_candidate = Some(prev);
        self.sync_page_to_selected();
        self.generation = self.generation.saturating_add(1);
        Some(prev)
    }

    /// Advances the visible candidate window by one page and selects its first
    /// item.
    pub fn page_next(&mut self) -> bool {
        let len = self.candidates.len();
        if len == 0 || self.candidate_page_start + self.candidate_page_size >= len {
            return false;
        }
        self.candidate_page_start += self.candidate_page_size;
        self.selected_candidate = Some(self.candidate_page_start);
        self.generation = self.generation.saturating_add(1);
        true
    }

    /// Moves the visible candidate window back by one page and selects its first
    /// item.
    pub fn page_prev(&mut self) -> bool {
        if self.candidates.is_empty() || self.candidate_page_start == 0 {
            return false;
        }
        self.candidate_page_start = self
            .candidate_page_start
            .saturating_sub(self.candidate_page_size);
        self.selected_candidate = Some(self.candidate_page_start);
        self.generation = self.generation.saturating_add(1);
        true
    }

    #[inline]
    fn sync_page_to_selected(&mut self) {
        if let Some(sel) = self.selected_candidate {
            let ps = self.candidate_page_size.max(1);
            self.candidate_page_start = (sel / ps) * ps;
        } else {
            self.candidate_page_start = 0;
        }
    }

    /// Finalizes the composition with `committed_text`, clears transient
    /// pre-edit/clause/candidate state, stores `last_committed`, and returns
    /// the committed string.
    pub fn commit(&mut self, committed_text: &str) -> String {
        let owned = committed_text.to_owned();
        self.is_composing = false;
        self.composition_text.clear();
        self.cursor_byte_offset = 0;
        self.selection_range = None;
        self.clauses.clear();
        self.candidates.clear();
        self.selected_candidate = None;
        self.candidate_page_start = 0;
        self.anchor_doc_byte_offset = None;
        self.last_committed = Some(owned.clone());
        self.generation = self.generation.saturating_add(1);
        owned
    }

    /// Commits the currently selected candidate if available, otherwise commits
    /// the raw [`Self::composition_text`].
    pub fn commit_current(&mut self) -> String {
        let chosen = self
            .selected_candidate
            .and_then(|idx| self.candidates.get(idx))
            .cloned()
            .unwrap_or_else(|| self.composition_text.clone());
        self.commit(&chosen)
    }

    /// Aborts an active composition session and returns the discarded pre-edit
    /// text if a session was active.
    pub fn cancel(&mut self) -> Option<String> {
        if !self.is_composing {
            return None;
        }
        let discarded = core::mem::take(&mut self.composition_text);
        self.is_composing = false;
        self.cursor_byte_offset = 0;
        self.selection_range = None;
        self.clauses.clear();
        self.candidates.clear();
        self.selected_candidate = None;
        self.candidate_page_start = 0;
        self.anchor_doc_byte_offset = None;
        self.generation = self.generation.saturating_add(1);
        Some(discarded)
    }

    /// Applies an [`ImeEvent`], returning `Some(committed)` when a [`ImeEvent::Commit`]
    /// completes.
    pub fn apply_event(&mut self, event: ImeEvent) -> Option<String> {
        match event {
            ImeEvent::Start => {
                self.begin_composition(self.anchor_doc_byte_offset);
                None
            }
            ImeEvent::Update {
                text,
                cursor_byte,
                selection,
            } => {
                self.update_composition(&text, cursor_byte, selection);
                None
            }
            ImeEvent::UpdateClauses { clauses } => {
                self.set_clauses(clauses);
                None
            }
            ImeEvent::UpdateCandidates {
                candidates,
                selected,
                page_size,
            } => {
                self.set_candidates(candidates, selected, page_size);
                None
            }
            ImeEvent::Commit { text } => Some(self.commit(&text)),
            ImeEvent::Cancel => {
                let _ = self.cancel();
                None
            }
        }
    }

    /// Builds a preview buffer with the active pre-edit string spliced at
    /// `anchor_doc_byte_offset` (or appended at the end if unset), returning
    /// `(preview_text, caret_byte_offset)`.
    pub fn splice_into_buffer(&self, buffer: &str) -> (String, usize) {
        let insert_at = self
            .anchor_doc_byte_offset
            .map_or(buffer.len(), |off| clamp_to_char_boundary(buffer, off));
        if !self.is_composing || self.composition_text.is_empty() {
            return (buffer.to_owned(), insert_at);
        }
        let mut out = String::with_capacity(buffer.len() + self.composition_text.len());
        out.push_str(&buffer[..insert_at]);
        out.push_str(&self.composition_text);
        out.push_str(&buffer[insert_at..]);
        let caret = insert_at + clamp_to_char_boundary(&self.composition_text, self.cursor_byte_offset);
        (out, caret)
    }

    /// Converts this composition state and its anchor geometry into a
    /// [`PlatformImeData`] descriptor for the platform backend.
    pub fn to_platform_ime_data(&self, want_text_input: bool) -> PlatformImeData {
        let mut data = PlatformImeData::with_cursor(self.anchor_pos, self.anchor_line_height)
            .with_viewport(self.viewport_id);
        data.want_visible = want_text_input || self.is_composing;
        data.want_text_input = want_text_input || self.is_composing;
        data.sanitize();
        data
    }

    /// Enqueues every character of `committed_text` into `queue` as ordered
    /// `Text` input events and returns the number of characters enqueued.
    pub fn enqueue_committed_text(
        committed_text: &str,
        queue: &mut InputQueueCoalescer,
    ) -> usize {
        queue.push_text_str(committed_text)
    }

    /// Clears all composition state, history, and anchor geometry.
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    // --- InputSource / MouseSource / InputEventKind ---

    #[test]
    fn input_source_metadata_and_roundtrip() {
        for idx in 0..InputSource::COUNT {
            let src = InputSource::from_index(idx).expect("valid InputSource index");
            assert_eq!(src.index(), idx);
            assert!(!src.name().is_empty());
            assert_eq!(format!("{src}"), src.name());
        }
        assert_eq!(InputSource::from_index(InputSource::COUNT), None);
        assert!(InputSource::Mouse.is_pointer());
        assert!(InputSource::TouchScreen.is_pointer());
        assert!(!InputSource::Keyboard.is_pointer());
        assert!(!InputSource::Gamepad.is_pointer());
        assert!(InputSource::Keyboard.is_keyboard());
        assert!(InputSource::Gamepad.is_gamepad());
        assert!(InputSource::TouchScreen.is_touch());
    }

    #[test]
    fn mouse_source_mapping() {
        for idx in 0..MouseSource::COUNT {
            let src = MouseSource::from_index(idx).expect("valid MouseSource index");
            assert_eq!(src.index(), idx);
            assert!(!src.name().is_empty());
        }
        assert_eq!(MouseSource::from_index(99), None);
        assert_eq!(MouseSource::Mouse.to_input_source(), InputSource::Mouse);
        assert_eq!(MouseSource::Pen.to_input_source(), InputSource::Mouse);
        assert_eq!(
            MouseSource::TouchScreen.to_input_source(),
            InputSource::TouchScreen
        );
    }

    #[test]
    fn event_kind_classification() {
        assert!(InputEventKind::MousePos.is_mouse());
        assert!(InputEventKind::MouseWheel.is_mouse());
        assert!(InputEventKind::MouseButton.is_mouse());
        assert!(InputEventKind::MouseViewport.is_mouse());
        assert!(!InputEventKind::Key.is_mouse());
        assert!(InputEventKind::Key.is_keyboard());
        assert!(InputEventKind::Text.is_keyboard());
        assert!(!InputEventKind::Focus.is_keyboard());
        assert_eq!(InputEventKind::None.name(), "None");
    }

    // --- QueuedInputEvent & core bridge ---

    #[test]
    fn queued_event_core_roundtrip() {
        let ev = QueuedInputEvent::mouse_pos(Vec2::new(42.5, 99.0), MouseSource::Mouse)
            .with_event_id(7)
            .with_timestamp(1.25)
            .with_test_engine(true);
        assert_eq!(ev.kind(), InputEventKind::MousePos);
        assert!(ev.is_mouse());
        assert!(ev.added_by_test_engine);
        assert_eq!(ev.timestamp_secs, 1.25);

        let core = ev.to_core_input_event().expect("convertible to core");
        assert_eq!(core.event_id, 7);
        assert_eq!(
            core.data,
            InputEventData::MousePos {
                pos: Vec2::new(42.5, 99.0)
            }
        );

        let back = QueuedInputEvent::from_core_input_event(&core);
        assert_eq!(back.event_id, 7);
        assert_eq!(back.source, InputSource::Mouse);
        assert_eq!(back.data, ev.data);

        let vp = QueuedInputEvent::mouse_viewport(Id(123));
        assert_eq!(vp.to_core_input_event(), None);
        assert_eq!(QueuedInputEvent::default().to_core_input_event(), None);
    }

    #[test]
    fn queued_event_analog_clamping() {
        let hi = QueuedInputEvent::key_analog(Key::Space, true, 5.0, InputSource::Gamepad);
        assert_eq!(
            hi.data,
            QueuedEventData::Key {
                key: Key::Space,
                down: true,
                analog_value: 1.0,
            }
        );
        let nan = QueuedInputEvent::key_analog(Key::Space, false, f32::NAN, InputSource::Gamepad);
        assert_eq!(
            nan.data,
            QueuedEventData::Key {
                key: Key::Space,
                down: false,
                analog_value: 0.0,
            }
        );
    }

    // --- ModifierFlags ---

    #[test]
    fn modifier_flags_from_keys() {
        let mut keys = [false; Key::COUNT];
        assert!(ModifierFlags::from_keys_down(&keys).is_empty());
        keys[Key::RightCtrl.index()] = true;
        keys[Key::LeftShift.index()] = true;
        let mods = ModifierFlags::from_keys_down(&keys);
        assert!(mods.contains(ModifierFlags::CTRL));
        assert!(mods.contains(ModifierFlags::SHIFT));
        assert!(!mods.contains(ModifierFlags::ALT));
        assert!(!mods.contains(ModifierFlags::SUPER));
    }

    // --- PlatformImeData & PlatformImeManager ---

    #[test]
    fn platform_ime_data_sanitize_clamp_and_rect() {
        let mut data = PlatformImeData::with_cursor(Vec2::new(f32::NAN, 50.0), 0.25)
            .with_viewport(Id(9));
        data.sanitize();
        assert_eq!(data.input_pos, Vec2::new(0.0, 50.0));
        assert_eq!(data.input_line_height, MIN_IME_LINE_HEIGHT);
        assert!(data.is_visible_and_valid());

        let (min, max) = data.input_rect();
        assert_eq!(min, Vec2::new(0.0, 50.0));
        assert_eq!(max, Vec2::new(0.0, 50.0 + MIN_IME_LINE_HEIGHT));

        data = data.with_selection_rect(Vec2::new(200.0, 90.0), Vec2::new(100.0, 70.0));
        let (smin, smax) = data.input_rect();
        assert_eq!(smin, Vec2::new(100.0, 70.0));
        assert_eq!(smax, Vec2::new(200.0, 90.0));

        data.clamp_to_viewport(Vec2::new(0.0, 0.0), Vec2::new(150.0, 80.0));
        assert_eq!(data.selection_rect_max, Vec2::new(150.0, 80.0));
    }

    #[test]
    fn platform_ime_manager_suppresses_jitter_and_hidden_moves() {
        let mut mgr = PlatformImeManager::new();
        mgr.set_pos_epsilon(0.5);

        // Hidden -> hidden position changes must not wake backend.
        mgr.begin_frame();
        let mut hidden = PlatformImeData::hidden();
        hidden.input_pos = Vec2::new(99.0, 99.0);
        mgr.set_data(hidden);
        assert_eq!(mgr.commit_frame(), None);
        assert_eq!(mgr.update_count(), 0);

        // Hidden -> visible emits.
        mgr.begin_frame();
        mgr.set_data(PlatformImeData::with_cursor(Vec2::new(100.0, 200.0), 18.0));
        assert!(mgr.commit_frame().is_some());
        assert_eq!(mgr.update_count(), 1);

        // Sub-epsilon jitter is suppressed.
        mgr.begin_frame();
        mgr.set_data(PlatformImeData::with_cursor(Vec2::new(100.3, 199.8), 18.2));
        assert_eq!(mgr.commit_frame(), None);
        assert_eq!(mgr.update_count(), 1);

        // Meaningful move emits.
        mgr.begin_frame();
        mgr.set_data(PlatformImeData::with_cursor(Vec2::new(112.0, 200.0), 18.0));
        assert!(mgr.commit_frame().is_some());
        assert_eq!(mgr.update_count(), 2);

        // Visible -> hidden emits.
        mgr.begin_frame();
        assert_eq!(mgr.commit_frame(), Some(PlatformImeData::hidden()));
        assert_eq!(mgr.update_count(), 3);
    }

    // --- InputQueueCoalescer coalescing ---

    #[test]
    fn coalesces_consecutive_mouse_pos_same_source() {
        let mut q = InputQueueCoalescer::default();
        let id1 = q.push_mouse_pos(Vec2::new(1.0, 2.0), MouseSource::Mouse);
        let id2 = q.push_mouse_pos(Vec2::new(3.0, 4.0), MouseSource::Mouse);
        let id3 = q.push_mouse_pos(Vec2::new(5.0, 6.0), MouseSource::TouchScreen);

        assert_eq!(id1, id2);
        assert_ne!(id1, id3);
        assert_eq!(q.len(), 2);
        assert_eq!(q.stats().coalesced_mouse_pos, 1);

        assert_eq!(
            q.peek_front().unwrap().data,
            QueuedEventData::MousePos {
                pos: Vec2::new(3.0, 4.0),
                mouse_source: MouseSource::Mouse,
            }
        );
    }

    #[test]
    fn coalesces_consecutive_mouse_wheel_and_cancels_zero() {
        let mut q = InputQueueCoalescer::default();
        assert_eq!(q.push_mouse_wheel(0.0, 0.0, MouseSource::Mouse), None);
        assert_eq!(q.stats().dropped_noop, 1);

        q.push_mouse_wheel(1.5, -2.0, MouseSource::Mouse);
        q.push_mouse_wheel(0.5, 1.0, MouseSource::Mouse);
        assert_eq!(q.len(), 1);
        assert_eq!(q.stats().coalesced_mouse_wheel, 1);
        assert_eq!(
            q.peek_front().unwrap().data,
            QueuedEventData::MouseWheel {
                wheel_x: 2.0,
                wheel_y: -1.0,
                mouse_source: MouseSource::Mouse,
            }
        );

        // Opposite delta cancels to zero and pops the entry.
        q.push_mouse_wheel(-2.0, 1.0, MouseSource::Mouse);
        assert!(q.is_empty());
        assert_eq!(q.stats().coalesced_mouse_wheel, 2);
        assert_eq!(q.stats().dropped_noop, 2);
    }

    #[test]
    fn preserves_click_ordering_across_mouse_moves() {
        let mut q = InputQueueCoalescer::default();
        q.push_mouse_pos(Vec2::new(10.0, 10.0), MouseSource::Mouse);
        q.push_mouse_pos(Vec2::new(20.0, 20.0), MouseSource::Mouse);
        q.push_mouse_button(MouseButton::Left, true, MouseSource::Mouse);
        q.push_mouse_pos(Vec2::new(50.0, 50.0), MouseSource::Mouse);
        q.push_mouse_pos(Vec2::new(80.0, 80.0), MouseSource::Mouse);
        q.push_mouse_button(MouseButton::Left, false, MouseSource::Mouse);

        // Should have: Pos(20,20), Down, Pos(80,80), Up.
        assert_eq!(q.len(), 4);

        // Frame 1: click down lands at (20,20); post-click move is trickled.
        let s1 = q.update_input_events();
        assert_eq!(s1.mouse_pos, Vec2::new(20.0, 20.0));
        assert!(s1.mouse_down[MouseButton::Left.index()]);
        assert_eq!(s1.trickled_remaining, 2);

        // Frame 2: drag move to (80,80) and release.
        let s2 = q.update_input_events();
        assert_eq!(s2.mouse_pos, Vec2::new(80.0, 80.0));
        assert!(!s2.mouse_down[MouseButton::Left.index()]);
        assert_eq!(s2.trickled_remaining, 0);
    }

    #[test]
    fn trickles_subframe_click_down_and_up() {
        let mut q = InputQueueCoalescer::default();
        q.push_mouse_pos(Vec2::new(100.0, 150.0), MouseSource::Mouse);
        q.push_mouse_button(MouseButton::Left, true, MouseSource::Mouse);
        q.push_mouse_button(MouseButton::Left, false, MouseSource::Mouse);

        let f1 = q.update_input_events();
        assert_eq!(f1.mouse_pos, Vec2::new(100.0, 150.0));
        assert!(f1.mouse_down[MouseButton::Left.index()]);
        assert!(f1.mouse_button_changed[MouseButton::Left.index()]);
        assert_eq!(f1.trickled_remaining, 1);

        let f2 = q.update_input_events();
        assert!(!f2.mouse_down[MouseButton::Left.index()]);
        assert!(f2.mouse_button_changed[MouseButton::Left.index()]);
        assert_eq!(f2.trickled_remaining, 0);
        assert_eq!(q.stats().trickled_batches, 1);
    }

    #[test]
    fn trickles_subframe_key_tap() {
        let mut q = InputQueueCoalescer::default();
        q.push_key(Key::Enter, true, InputSource::Keyboard);
        q.push_key(Key::Enter, false, InputSource::Keyboard);

        let f1 = q.update_input_events();
        assert!(f1.keys_down[Key::Enter.index()]);
        assert_eq!(f1.trickled_remaining, 1);

        let f2 = q.update_input_events();
        assert!(!f2.keys_down[Key::Enter.index()]);
        assert_eq!(f2.trickled_remaining, 0);
    }

    #[test]
    fn flush_all_bypasses_trickling() {
        let mut q = InputQueueCoalescer::default();
        q.push_mouse_pos(Vec2::new(10.0, 10.0), MouseSource::Mouse);
        q.push_mouse_button(MouseButton::Left, true, MouseSource::Mouse);
        q.push_mouse_button(MouseButton::Left, false, MouseSource::Mouse);
        q.push_mouse_pos(Vec2::new(90.0, 90.0), MouseSource::Mouse);

        let state = q.flush_all();
        assert_eq!(state.mouse_pos, Vec2::new(90.0, 90.0));
        assert!(!state.mouse_down[MouseButton::Left.index()]);
        assert_eq!(state.events_applied, 4);
        assert!(q.is_empty());
        // Original config stays intact.
        assert!(q.config().trickle_fast_inputs);
    }

    #[test]
    fn focus_dedup_and_loss_regain_trickling() {
        let mut q = InputQueueCoalescer::default();
        q.push_key(Key::A, true, InputSource::Keyboard);
        q.push_mouse_button(MouseButton::Left, true, MouseSource::Mouse);
        q.update_input_events();

        // Duplicate `true` focus is coalesced, then `false` -> `true` preserved.
        q.push_focus(false);
        q.push_focus(false);
        q.push_focus(true);
        assert_eq!(q.len(), 2);
        assert_eq!(q.stats().coalesced_focus, 1);

        // Frame 1: focus lost -> clears stuck keys/buttons; regain trickled.
        let f1 = q.update_input_events();
        assert!(!f1.app_focused);
        assert!(f1.focus_lost_cleared_state);
        assert!(!f1.keys_down[Key::A.index()]);
        assert!(!f1.mouse_down[MouseButton::Left.index()]);
        assert_eq!(f1.trickled_remaining, 1);

        // Frame 2: focus regained.
        let f2 = q.update_input_events();
        assert!(f2.app_focused);
        assert!(f2.focus_changed);
        assert_eq!(f2.trickled_remaining, 0);
    }

    #[test]
    fn touch_hover_frame_trickle() {
        let mut cfg = CoalescerConfig::default();
        cfg.trickle_touch_hover_frame = true;
        let mut q = InputQueueCoalescer::new(cfg);
        q.push_mouse_pos(Vec2::new(250.0, 300.0), MouseSource::TouchScreen);
        q.push_mouse_button(MouseButton::Left, true, MouseSource::TouchScreen);

        let f1 = q.update_input_events();
        assert_eq!(f1.mouse_pos, Vec2::new(250.0, 300.0));
        assert_eq!(f1.mouse_source, MouseSource::TouchScreen);
        assert!(!f1.mouse_down[MouseButton::Left.index()]);
        assert_eq!(f1.trickled_remaining, 1);

        let f2 = q.update_input_events();
        assert!(f2.mouse_down[MouseButton::Left.index()]);
        assert_eq!(f2.trickled_remaining, 0);
    }

    #[test]
    fn mouse_viewport_coalescing_and_trickling() {
        let mut q = InputQueueCoalescer::default();
        q.push_mouse_viewport(Id(1));
        q.push_mouse_viewport(Id(2));
        assert_eq!(q.len(), 1);
        assert_eq!(q.stats().coalesced_mouse_viewport, 1);

        let f1 = q.update_input_events();
        assert_eq!(f1.mouse_hovered_viewport, Id(2));
        assert!(f1.mouse_viewport_changed);
    }

    #[test]
    fn queue_overflow_and_history_ring() {
        let mut cfg = CoalescerConfig::default();
        cfg.max_queue_len = 2;
        let mut q = InputQueueCoalescer::with_history(cfg, 2);
        assert!(q.push_text_char('a').is_some());
        assert!(q.push_text_char('b').is_some());
        assert!(q.push_text_char('c').is_none());
        assert_eq!(q.stats().dropped_overflow, 1);

        let mut core_out = Vec::new();
        assert_eq!(q.drain_to_core_events(&mut core_out), 2);
        assert_eq!(core_out.len(), 2);

        let hist = q.history().expect("history enabled");
        assert_eq!(hist.len(), 2);
        assert_eq!(hist.latest().unwrap().data, QueuedEventData::Text { ch: 'b' });

        // Overflowing ring evicts oldest entry.
        q.push_text_char('d');
        q.update_input_events();
        assert_eq!(q.history().unwrap().len(), 2);
        let chars: Vec<QueuedEventData> = q.history().unwrap().iter().map(|e| e.data).collect();
        assert_eq!(
            chars,
            vec![
                QueuedEventData::Text { ch: 'b' },
                QueuedEventData::Text { ch: 'd' }
            ]
        );
    }

    #[test]
    fn wheel_source_switch_trickles_and_io_updates() {
        let mut q = InputQueueCoalescer::default();
        let mut io = Io::new();
        q.push_key(Key::LeftCtrl, true, InputSource::Keyboard);
        q.push_mouse_wheel(0.5, 1.0, MouseSource::Mouse);
        q.push_mouse_wheel(0.0, 2.0, MouseSource::TouchScreen);
        q.push_text_str("hi");

        q.update_io(&mut io);
        assert!(io.key_ctrl);
        assert!(approx_eq(io.mouse_wheel_h, 0.5, 1e-6));
        assert!(approx_eq(io.mouse_wheel, 1.0, 1e-6));
        assert_eq!(q.len(), 3);

        q.update_io(&mut io);
        assert!(approx_eq(io.mouse_wheel, 2.0, 1e-6));
        assert_eq!(io.input_queue_characters, vec!['h', 'i']);
        assert!(q.is_empty());
    }

    #[test]
    fn remove_matching_filters_queue() {
        let mut q = InputQueueCoalescer::default();
        q.push_text_char('x');
        q.push_key(Key::Space, true, InputSource::Keyboard);
        q.push_text_char('y');
        let removed = q.remove_matching(|ev| ev.kind() == InputEventKind::Text);
        assert_eq!(removed, 2);
        assert_eq!(q.len(), 1);
        assert_eq!(q.peek_front().unwrap().kind(), InputEventKind::Key);
    }

    // --- UTF-8 / UTF-16 / Char helpers ---

    #[test]
    fn utf16_and_char_offset_conversions_with_cjk_and_emoji() {
        // 'a' (1B, 1 u16), '漢' (3B, 1 u16), '😀' (4B, 2 u16), 'z' (1B, 1 u16)
        let s = "a漢😀z";
        assert_eq!(char_to_byte_offset(s, 0), 0);
        assert_eq!(char_to_byte_offset(s, 1), 1);
        assert_eq!(char_to_byte_offset(s, 2), 4);
        assert_eq!(char_to_byte_offset(s, 3), 8);
        assert_eq!(char_to_byte_offset(s, 99), s.len());

        assert_eq!(utf16_to_byte_offset(s, 0), 0);
        assert_eq!(utf16_to_byte_offset(s, 1), 1);
        assert_eq!(utf16_to_byte_offset(s, 2), 4);
        // Landing in the middle of the surrogate pair snaps to start of '😀'.
        assert_eq!(utf16_to_byte_offset(s, 3), 4);
        assert_eq!(utf16_to_byte_offset(s, 4), 8);
        assert_eq!(utf16_to_byte_offset(s, 5), s.len());
        assert_eq!(utf16_to_byte_offset(s, 50), s.len());

        assert_eq!(byte_to_utf16_offset(s, 8), 4);
        assert_eq!(byte_to_char_offset(s, 5), 2);
        assert_eq!(clamp_to_char_boundary(s, 6), 4);
    }

    // --- ImeCompositionState ---

    #[test]
    fn ime_composition_lifecycle_clauses_and_splice() {
        let mut ime = ImeCompositionState::new();
        ime.set_anchor_geometry(Vec2::new(64.0, 128.0), 20.0, Id(3));
        assert!(!ime.is_composing());

        ime.begin_composition(Some(6));
        assert!(ime.is_composing());
        assert_eq!(ime.anchor_doc_byte_offset(), Some(6));

        // UTF-16 update with Japanese pre-edit "にほんご" (4 chars, 4 UTF-16 units, 12 bytes).
        ime.update_composition_with_utf16("にほんご", 2, Some((0, 2)));
        assert_eq!(ime.composition_text(), "にほんご");
        assert_eq!(ime.cursor_byte_offset(), 6);
        assert_eq!(ime.cursor_char_offset(), 2);
        assert_eq!(ime.cursor_utf16_offset(), 2);
        assert_eq!(ime.selected_text(), Some("にほ"));

        // Invalid mid-char clause boundaries are safely snapped.
        ime.set_clauses(vec![
            ImeClause::new(0, 7, ImeClauseStyle::Target),
            ImeClause::new(6, 12, ImeClauseStyle::Raw),
        ]);
        assert_eq!(ime.clauses().len(), 2);
        assert_eq!(ime.clauses()[0].slice(ime.composition_text()), "にほ");
        assert_eq!(ime.clauses()[1].slice(ime.composition_text()), "んご");

        // Splice into existing document buffer at byte offset 6.
        let (preview, caret) = ime.splice_into_buffer("Hello world");
        assert_eq!(preview, "Hello にほんごworld");
        assert_eq!(caret, 12);

        // Bridge to PlatformImeData.
        let plat = ime.to_platform_ime_data(false);
        assert!(plat.want_visible);
        assert!(plat.want_text_input);
        assert_eq!(plat.input_pos, Vec2::new(64.0, 128.0));
        assert_eq!(plat.input_line_height, 20.0);
        assert_eq!(plat.viewport_id, Id(3));

        // Commit clears session and enqueues characters cleanly.
        let committed = ime.commit("日本語");
        assert_eq!(committed, "日本語");
        assert!(!ime.is_composing());
        assert_eq!(ime.last_committed(), Some("日本語"));

        let mut q = InputQueueCoalescer::default();
        assert_eq!(ImeCompositionState::enqueue_committed_text(&committed, &mut q), 3);
        let state = q.update_input_events();
        assert_eq!(state.text_chars, vec!['日', '本', '語']);
    }

    #[test]
    fn ime_candidates_pagination_and_cancel() {
        let mut ime = ImeCompositionState::new();
        ime.begin_composition(Some(0));
        ime.update_composition("kan", 3, None);

        let list = vec![
            "漢".to_owned(),
            "感".to_owned(),
            "館".to_owned(),
            "缶".to_owned(),
            "間".to_owned(),
        ];
        ime.set_candidates(list, Some(0), 2);
        assert_eq!(ime.visible_candidate_page(), &["漢", "感"]);
        assert_eq!(ime.selected_candidate(), Some(0));

        assert_eq!(ime.select_next_candidate(), Some(1));
        assert_eq!(ime.select_next_candidate(), Some(2));
        assert_eq!(ime.candidate_page_start(), 2);
        assert_eq!(ime.visible_candidate_page(), &["館", "缶"]);

        assert!(ime.page_next());
        assert_eq!(ime.candidate_page_start(), 4);
        assert_eq!(ime.visible_candidate_page(), &["間"]);
        assert!(!ime.page_next());

        assert!(ime.page_prev());
        assert_eq!(ime.candidate_page_start(), 2);
        assert_eq!(ime.select_prev_candidate(), Some(1));
        assert_eq!(ime.select_prev_candidate(), Some(0));
        assert_eq!(ime.select_prev_candidate(), Some(4));

        // Commit currently selected candidate ("間").
        let committed = ime.commit_current();
        assert_eq!(committed, "間");
        assert!(ime.candidates().is_empty());

        // Start + Cancel returns discarded pre-edit.
        ime.apply_event(ImeEvent::Start);
        ime.apply_event(ImeEvent::Update {
            text: "tmp".to_owned(),
            cursor_byte: 3,
            selection: None,
        });
        assert_eq!(ime.cancel().as_deref(), Some("tmp"));
        assert_eq!(ime.cancel(), None);
        assert!(!ime.is_composing());
    }

    #[test]
    fn ime_commit_via_apply_event_and_utf8_char_api() {
        let mut ime = ImeCompositionState::new();
        ime.update_composition_with_chars("😀éx", 2, Some((1, 3)));
        assert_eq!(ime.cursor_byte_offset(), 6);
        assert_eq!(ime.selected_text(), Some("éx"));
        let committed = ime.apply_event(ImeEvent::Commit {
            text: "😀é!".to_owned(),
        });
        assert_eq!(committed.as_deref(), Some("😀é!"));
        assert_eq!(ime.last_committed(), Some("😀é!"));
        assert!(ime.generation() >= 2);

        ime.reset();
        assert_eq!(ime.generation(), 0);
        assert_eq!(ime.last_committed(), None);
    }

    #[test]
    fn reset_restores_initial_state() {
        let mut q = InputQueueCoalescer::with_history(CoalescerConfig::default(), 4);
        q.push_mouse_pos(Vec2::new(10.0, 20.0), MouseSource::Mouse);
        q.update_input_events();
        q.reset();
        assert!(q.is_empty());
        assert_eq!(q.next_event_id(), 1);
        assert_eq!(q.stats().pushed, 0);
        assert_eq!(q.state().mouse_pos, INVALID_MOUSE_POS);
        assert!(q.history().unwrap().is_empty());
    }
}
