// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 gamepad and keyboard navigation controller.
//!
//! Pure safe Rust (Edition 2024), zero external dependencies, zero `unsafe`,
//! zero global mutable state, and zero per-frame heap allocations. Covers:
//!
//! - Standard 16-button gamepad layout ([`GamepadButton`], [`GamepadButtonMask`])
//!   and 6-axis analog state with edge detection and Schmitt-trigger hysteresis
//!   ([`GamepadState`]).
//! - Configurable analog stick processing ([`StickConfig`], [`DeadzoneMode`],
//!   [`ResponseCurve`]) including radial/axial/hybrid deadzones
//!   ([`apply_radial_deadzone`], [`apply_axial_deadzone`],
//!   [`apply_response_curve`]) and cardinal hysteresis.
//! - Typematic repeat tracking with optional hold-duration rate acceleration
//!   and analog tilt scaling ([`DpadRepeatTracker`], [`TypematicConfig`]),
//!   plus a 1:1 port of Dear ImGui's `CalcTypematicRepeatAmount`.
//! - Virtual mouse cursor speed, hold acceleration, exponential deceleration,
//!   slow/fast modifiers, and sub-pixel accumulation ([`VirtualCursorConfig`],
//!   [`VirtualCursorState`]).
//! - Gamepad windowing chord controller (`LB+RB` and optional `FaceLeft` hold)
//!   matching Dear ImGui's `NavUpdateWindowing` (`WindowingChordState`).
//! - Unified gamepad + keyboard navigation state machine ([`GamepadNavState`])
//!   emitting semantic actions (`NavActivate`, `Cancel`, `Menu`, `Input`,
//!   `Windowing`, `FocusPrev`/`FocusNext`, `TweakSlow`/`TweakFast`, scroll,
//!   and virtual cursor deltas).

use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::{Direction, Key, Vec2};

// ---------------------------------------------------------------------------
// Constants (matching Dear ImGui imgui.cpp / imgui.h defaults)
// ---------------------------------------------------------------------------

/// Default delay (seconds) before held navigation inputs begin repeating.
/// Matches Dear ImGui's `io.KeyRepeatDelay = 0.275f`.
pub const KEY_REPEAT_DELAY_DEFAULT: f32 = 0.275;

/// Default interval (seconds) between repeats once repeating starts.
/// Matches Dear ImGui's `io.KeyRepeatRate = 0.050f`.
pub const KEY_REPEAT_RATE_DEFAULT: f32 = 0.050;

/// Default hold duration (seconds) before typematic acceleration begins.
pub const DPAD_REPEAT_ACCEL_DELAY_DEFAULT: f32 = 0.85;

/// Default duration (seconds) over which repeat interval ramps down to
/// [`DPAD_REPEAT_ACCEL_MIN_RATE_DEFAULT`].
pub const DPAD_REPEAT_ACCEL_DURATION_DEFAULT: f32 = 1.60;

/// Default minimum (fastest) repeat interval (seconds, ~62.5 Hz).
pub const DPAD_REPEAT_ACCEL_MIN_RATE_DEFAULT: f32 = 0.016;

/// Maximum repeat events emitted in a single frame on very large `dt` spikes.
pub const MAX_REPEAT_BURST_PER_FRAME: u32 = 16;

/// Default inner radial deadzone for analog navigation sticks.
pub const STICK_INNER_DEADZONE_DEFAULT: f32 = 0.20;

/// Default outer saturation zone for analog navigation sticks.
pub const STICK_OUTER_DEADZONE_DEFAULT: f32 = 0.95;

/// Default digital engagement threshold for stick-to-direction conversion.
pub const STICK_ACTIVATION_THRESHOLD_DEFAULT: f32 = 0.35;

/// Default digital release threshold (below activation for hysteresis).
pub const STICK_RELEASE_THRESHOLD_DEFAULT: f32 = 0.25;

/// Default power-curve exponent for analog stick navigation / cursor aiming.
pub const STICK_CURVE_EXPONENT_DEFAULT: f32 = 1.5;

/// Default inner deadzone for analog triggers (`L2`/`R2`).
pub const TRIGGER_INNER_DEADZONE_DEFAULT: f32 = 0.05;

/// Default outer saturation zone for analog triggers (`L2`/`R2`).
pub const TRIGGER_OUTER_DEADZONE_DEFAULT: f32 = 0.95;

/// Default digital press threshold for analog triggers (Schmitt upper edge).
pub const TRIGGER_PRESS_THRESHOLD_DEFAULT: f32 = 0.50;

/// Default digital release threshold for analog triggers (Schmitt lower edge).
pub const TRIGGER_RELEASE_THRESHOLD_DEFAULT: f32 = 0.35;

/// Default base virtual cursor speed (pixels/second).
pub const VIRTUAL_CURSOR_BASE_SPEED_DEFAULT: f32 = 420.0;

/// Default maximum accelerated virtual cursor speed (pixels/second).
pub const VIRTUAL_CURSOR_MAX_SPEED_DEFAULT: f32 = 1400.0;

/// Default virtual cursor hold acceleration (pixels/second^2).
pub const VIRTUAL_CURSOR_ACCEL_DEFAULT: f32 = 900.0;

/// Default virtual cursor braking deceleration when stick returns to neutral.
pub const VIRTUAL_CURSOR_DECEL_DEFAULT: f32 = 3200.0;

/// Default virtual cursor speed multiplier when `TweakSlow` (`L2`) is held.
pub const VIRTUAL_CURSOR_SLOW_SCALE_DEFAULT: f32 = 0.35;

/// Default virtual cursor speed multiplier when `TweakFast` (`R2`) is held.
pub const VIRTUAL_CURSOR_FAST_SCALE_DEFAULT: f32 = 1.85;

/// Default right-stick scrolling speed (pixels/second at full deflection).
pub const NAV_SCROLL_SPEED_DEFAULT: f32 = 600.0;

/// Default hold delay (seconds) for chord-based windowing activation.
/// Matches Dear ImGui's `NAV_WINDOWING_HIGHLIGHT_DELAY = 0.20f`.
pub const NAV_WINDOWING_HOLD_DELAY_DEFAULT: f32 = 0.20;

/// Default hold duration (seconds) on `FaceLeft` (`X`/`Square`) to enter
/// windowing mode instead of triggering a menu-bar toggle tap.
pub const NAV_MENU_HOLD_TO_WINDOWING_DEFAULT: f32 = 0.25;

/// Default tweak step multiplier when `TweakSlow` (`L2`) is held.
pub const NAV_TWEAK_SLOW_SCALE_DEFAULT: f32 = 0.10;

/// Default tweak step multiplier when `TweakFast` (`R2`) is held.
pub const NAV_TWEAK_FAST_SCALE_DEFAULT: f32 = 4.00;

/// Default stick deflection above which a controller is considered active.
pub const GAMEPAD_ACTIVITY_DEADZONE_DEFAULT: f32 = 0.25;

/// Default window move speed (pixels/second) when moving via gamepad windowing.
pub const WINDOWING_MOVE_SPEED_DEFAULT: f32 = 520.0;

/// Default window resize speed (pixels/second) when resizing via gamepad windowing.
pub const WINDOWING_RESIZE_SPEED_DEFAULT: f32 = 420.0;

// ---------------------------------------------------------------------------
// GamepadButton, GamepadAxis, GamepadButtonMask
// ---------------------------------------------------------------------------

/// Standard 16-button gamepad layout matching Dear ImGui's `ImGuiKey_Gamepad*`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GamepadButton {
    /// Menu / Start / Options button (`ImGuiKey_GamepadStart`).
    Start = 0,
    /// Back / View / Share / Select button (`ImGuiKey_GamepadBack`).
    Back = 1,
    /// West face button: Xbox X / PlayStation Square (`ImGuiKey_GamepadFaceLeft`).
    FaceLeft = 2,
    /// East face button: Xbox B / PlayStation Circle (`ImGuiKey_GamepadFaceRight`).
    FaceRight = 3,
    /// North face button: Xbox Y / PlayStation Triangle (`ImGuiKey_GamepadFaceUp`).
    FaceUp = 4,
    /// South face button: Xbox A / PlayStation Cross (`ImGuiKey_GamepadFaceDown`).
    FaceDown = 5,
    /// D-pad Left (`ImGuiKey_GamepadDpadLeft`).
    DpadLeft = 6,
    /// D-pad Right (`ImGuiKey_GamepadDpadRight`).
    DpadRight = 7,
    /// D-pad Up (`ImGuiKey_GamepadDpadUp`).
    DpadUp = 8,
    /// D-pad Down (`ImGuiKey_GamepadDpadDown`).
    DpadDown = 9,
    /// Left bumper / shoulder (`ImGuiKey_GamepadL1`).
    L1 = 10,
    /// Right bumper / shoulder (`ImGuiKey_GamepadR1`).
    R1 = 11,
    /// Left trigger digital threshold (`ImGuiKey_GamepadL2`).
    L2 = 12,
    /// Right trigger digital threshold (`ImGuiKey_GamepadR2`).
    R2 = 13,
    /// Left stick click (`ImGuiKey_GamepadL3`).
    L3 = 14,
    /// Right stick click (`ImGuiKey_GamepadR3`).
    R3 = 15,
}

impl GamepadButton {
    /// Total number of standard gamepad buttons.
    pub const COUNT: usize = 16;

    /// Ordered slice of all standard gamepad buttons.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Start,
        Self::Back,
        Self::FaceLeft,
        Self::FaceRight,
        Self::FaceUp,
        Self::FaceDown,
        Self::DpadLeft,
        Self::DpadRight,
        Self::DpadUp,
        Self::DpadDown,
        Self::L1,
        Self::R1,
        Self::L2,
        Self::R2,
        Self::L3,
        Self::R3,
    ];

    /// Returns the zero-based array index (`0..16`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a zero-based index (`0..16`) back into a [`GamepadButton`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        Some(match idx {
            0 => Self::Start,
            1 => Self::Back,
            2 => Self::FaceLeft,
            3 => Self::FaceRight,
            4 => Self::FaceUp,
            5 => Self::FaceDown,
            6 => Self::DpadLeft,
            7 => Self::DpadRight,
            8 => Self::DpadUp,
            9 => Self::DpadDown,
            10 => Self::L1,
            11 => Self::R1,
            12 => Self::L2,
            13 => Self::R2,
            14 => Self::L3,
            15 => Self::R3,
            _ => return None,
        })
    }

    /// Returns the single-bit [`GamepadButtonMask`] for this button.
    #[inline]
    pub const fn mask(self) -> GamepadButtonMask {
        GamepadButtonMask(1u32 << (self as u32))
    }

    /// Returns the canonical Dear ImGui-style name for this button.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Start => "GamepadStart",
            Self::Back => "GamepadBack",
            Self::FaceLeft => "GamepadFaceLeft",
            Self::FaceRight => "GamepadFaceRight",
            Self::FaceUp => "GamepadFaceUp",
            Self::FaceDown => "GamepadFaceDown",
            Self::DpadLeft => "GamepadDpadLeft",
            Self::DpadRight => "GamepadDpadRight",
            Self::DpadUp => "GamepadDpadUp",
            Self::DpadDown => "GamepadDpadDown",
            Self::L1 => "GamepadL1",
            Self::R1 => "GamepadR1",
            Self::L2 => "GamepadL2",
            Self::R2 => "GamepadR2",
            Self::L3 => "GamepadL3",
            Self::R3 => "GamepadR3",
        }
    }

    /// Returns a short Xbox-style label for glyph display.
    #[inline]
    pub const fn xbox_label(self) -> &'static str {
        match self {
            Self::Start => "Menu",
            Self::Back => "View",
            Self::FaceLeft => "X",
            Self::FaceRight => "B",
            Self::FaceUp => "Y",
            Self::FaceDown => "A",
            Self::DpadLeft => "Left",
            Self::DpadRight => "Right",
            Self::DpadUp => "Up",
            Self::DpadDown => "Down",
            Self::L1 => "LB",
            Self::R1 => "RB",
            Self::L2 => "LT",
            Self::R2 => "RT",
            Self::L3 => "LS",
            Self::R3 => "RS",
        }
    }

    /// Returns a short PlayStation-style label for glyph display.
    #[inline]
    pub const fn playstation_label(self) -> &'static str {
        match self {
            Self::Start => "Options",
            Self::Back => "Share",
            Self::FaceLeft => "Square",
            Self::FaceRight => "Circle",
            Self::FaceUp => "Triangle",
            Self::FaceDown => "Cross",
            Self::DpadLeft => "Left",
            Self::DpadRight => "Right",
            Self::DpadUp => "Up",
            Self::DpadDown => "Down",
            Self::L1 => "L1",
            Self::R1 => "R1",
            Self::L2 => "L2",
            Self::R2 => "R2",
            Self::L3 => "L3",
            Self::R3 => "R3",
        }
    }

    /// Returns `true` if this button belongs to the D-pad.
    #[inline]
    pub const fn is_dpad(self) -> bool {
        matches!(
            self,
            Self::DpadLeft | Self::DpadRight | Self::DpadUp | Self::DpadDown
        )
    }

    /// Returns `true` if this button is one of the four main face buttons.
    #[inline]
    pub const fn is_face(self) -> bool {
        matches!(
            self,
            Self::FaceLeft | Self::FaceRight | Self::FaceUp | Self::FaceDown
        )
    }

    /// Returns `true` if this button is a bumper (`L1` / `R1`).
    #[inline]
    pub const fn is_bumper(self) -> bool {
        matches!(self, Self::L1 | Self::R1)
    }

    /// Returns `true` if this button is a trigger (`L2` / `R2`).
    #[inline]
    pub const fn is_trigger(self) -> bool {
        matches!(self, Self::L2 | Self::R2)
    }

    /// Returns `true` if this button is a thumbstick click (`L3` / `R3`).
    #[inline]
    pub const fn is_stick_click(self) -> bool {
        matches!(self, Self::L3 | Self::R3)
    }

    /// Maps D-pad buttons to their cardinal [`Direction`].
    #[inline]
    pub const fn to_direction(self) -> Direction {
        match self {
            Self::DpadLeft => Direction::Left,
            Self::DpadRight => Direction::Right,
            Self::DpadUp => Direction::Up,
            Self::DpadDown => Direction::Down,
            _ => Direction::None,
        }
    }

    /// Maps a cardinal [`Direction`] to the corresponding D-pad button.
    #[inline]
    pub const fn from_direction(dir: Direction) -> Option<Self> {
        Some(match dir {
            Direction::Left => Self::DpadLeft,
            Direction::Right => Self::DpadRight,
            Direction::Up => Self::DpadUp,
            Direction::Down => Self::DpadDown,
            Direction::None => return None,
        })
    }
}

impl fmt::Display for GamepadButton {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Standard analog axes on a dual-stick gamepad.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GamepadAxis {
    LeftStickX = 0,
    LeftStickY = 1,
    RightStickX = 2,
    RightStickY = 3,
    LeftTrigger = 4,
    RightTrigger = 5,
}

impl GamepadAxis {
    pub const COUNT: usize = 6;

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        Some(match idx {
            0 => Self::LeftStickX,
            1 => Self::LeftStickY,
            2 => Self::RightStickX,
            3 => Self::RightStickY,
            4 => Self::LeftTrigger,
            5 => Self::RightTrigger,
            _ => return None,
        })
    }

    /// Returns `true` for trigger axes (normalized to `[0, 1]`).
    #[inline]
    pub const fn is_trigger(self) -> bool {
        matches!(self, Self::LeftTrigger | Self::RightTrigger)
    }
}

define_flags! {
    /// Bitmask representing any subset of [`GamepadButton`] values.
    pub struct GamepadButtonMask(u32) {
        const NONE = 0;
        const START = 1 << 0;
        const BACK = 1 << 1;
        const FACE_LEFT = 1 << 2;
        const FACE_RIGHT = 1 << 3;
        const FACE_UP = 1 << 4;
        const FACE_DOWN = 1 << 5;
        const DPAD_LEFT = 1 << 6;
        const DPAD_RIGHT = 1 << 7;
        const DPAD_UP = 1 << 8;
        const DPAD_DOWN = 1 << 9;
        const L1 = 1 << 10;
        const R1 = 1 << 11;
        const L2 = 1 << 12;
        const R2 = 1 << 13;
        const L3 = 1 << 14;
        const R3 = 1 << 15;
        const DPAD_ALL = Self::DPAD_LEFT.0
            | Self::DPAD_RIGHT.0
            | Self::DPAD_UP.0
            | Self::DPAD_DOWN.0;
        const FACE_ALL = Self::FACE_LEFT.0
            | Self::FACE_RIGHT.0
            | Self::FACE_UP.0
            | Self::FACE_DOWN.0;
        const SHOULDERS = Self::L1.0 | Self::R1.0;
        const TRIGGERS = Self::L2.0 | Self::R2.0;
        const ALL = (1u32 << 16) - 1;
    }
}

impl GamepadButtonMask {
    /// Returns `true` if `btn` is set in the mask.
    #[inline]
    pub const fn has_button(self, btn: GamepadButton) -> bool {
        self.contains(btn.mask())
    }

    /// Returns the number of active buttons in the mask.
    #[inline]
    pub const fn count(self) -> u32 {
        (self.0 & Self::ALL.0).count_ones()
    }
}

define_flags! {
    /// High-level semantic navigation actions matching Dear ImGui's
    /// `ImGuiNavInput` / `NavActivate` / `NavCancel` / `NavMenu` / `NavInput`
    /// / `NavWindowing` model.
    pub struct NavInputFlags(u32) {
        const NONE = 0;
        /// Primary activate (`FaceDown` / A / Cross / Space / Enter).
        const ACTIVATE = 1 << 0;
        /// Cancel / close popup / unfocus (`FaceRight` / B / Circle / Escape).
        const CANCEL = 1 << 1;
        /// Toggle edit/input mode on focused widget (`FaceUp` / Y / Triangle).
        const INPUT = 1 << 2;
        /// Toggle menu layer / windowing (`FaceLeft` / X / Square / Alt).
        const MENU = 1 << 3;
        /// Windowing switcher chord (`L1 + R1` or held `FaceLeft` or `Ctrl+Tab`).
        const WINDOWING = 1 << 4;
        /// Digital D-pad or Arrow move requests.
        const MOVE_LEFT = 1 << 5;
        const MOVE_RIGHT = 1 << 6;
        const MOVE_UP = 1 << 7;
        const MOVE_DOWN = 1 << 8;
        /// Analog left-stick scroll/move activity.
        const LSTICK_ACTIVE = 1 << 9;
        /// Analog right-stick scroll activity.
        const RSTICK_SCROLL = 1 << 10;
        /// Previous window / tab / focus group (`L1` / Shift+Tab).
        const FOCUS_PREV = 1 << 11;
        /// Next window / tab / focus group (`R1` / Tab).
        const FOCUS_NEXT = 1 << 12;
        /// Fine-precision tweak modifier (`L2` / Shift).
        const TWEAK_SLOW = 1 << 13;
        /// Coarse/accelerated tweak modifier (`R2` / Ctrl).
        const TWEAK_FAST = 1 << 14;
        /// Left stick click (`L3`) — optional virtual cursor toggle.
        const TOGGLE_VIRTUAL_CURSOR = 1 << 15;
        /// Start / Menu pressed.
        const START = 1 << 16;
        /// Back / View pressed.
        const BACK = 1 << 17;
        /// Page up / down keyboard shortcuts.
        const PAGE_UP = 1 << 18;
        const PAGE_DOWN = 1 << 19;
        /// Home / End keyboard shortcuts.
        const HOME = 1 << 20;
        const END = 1 << 21;
        const MOVE_MASK = Self::MOVE_LEFT.0
            | Self::MOVE_RIGHT.0
            | Self::MOVE_UP.0
            | Self::MOVE_DOWN.0;
    }
}

/// Active input modality driving navigation focus, mirroring Dear ImGui's
/// `ImGuiInputSource`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavInputSource {
    #[default]
    None = 0,
    Mouse = 1,
    Keyboard = 2,
    Gamepad = 3,
}

impl NavInputSource {
    /// Returns `true` for keyboard or gamepad navigation (non-pointer).
    #[inline]
    pub const fn is_directional_nav(self) -> bool {
        matches!(self, Self::Keyboard | Self::Gamepad)
    }
}

/// Kind of activation triggered this frame, mirroring Dear ImGui's
/// `NavActivateFlags_`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavActivateKind {
    #[default]
    None = 0,
    /// Standard activation (e.g. click button, toggle checkbox).
    Activate = 1,
    /// Input/edit activation (e.g. edit text or drag/slider value via `Y`/Triangle).
    Input = 2,
    /// Repeated activation on a `ButtonRepeat` item.
    Repeat = 3,
}

/// Action emitted by the gamepad windowing switcher chord controller.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum WindowingAction {
    #[default]
    None,
    /// Entered windowing mode (e.g. `L1+R1` chord engaged or `FaceLeft` held).
    Started,
    /// Cycle focus highlight to the previous window.
    CycledPrev,
    /// Cycle focus highlight to the next window.
    CycledNext,
    /// Move the currently targeted window by a delta (pixels) in move/resize layer.
    MoveWindow(Vec2),
    /// Resize the currently targeted window by a delta (pixels) in move/resize layer.
    ResizeWindow(Vec2),
    /// Toggle between window-list cycling and window move/resize layer.
    ToggledLayer(bool),
    /// Committed selection to the highlighted window.
    Committed,
    /// Cancelled windowing mode and restored original focus.
    Cancelled,
}

// ---------------------------------------------------------------------------
// Analog stick deadzone & response curves
// ---------------------------------------------------------------------------

/// How an analog stick's deadzone is evaluated.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum DeadzoneMode {
    /// Circular radial deadzone preserving full 360-degree angular precision.
    #[default]
    Radial,
    /// Independent X and Y axis deadzones (naturally snaps near cardinals).
    Axial,
    /// Blends radial remapping with optional axial bias (`0.0` = pure radial,
    /// `1.0` = pure axial). Ideal for 2D grid menus with slight cardinal pull.
    Hybrid { axial_bias: f32 },
}

/// Transfer function mapping normalized stick magnitude `[0, 1]` to `[0, 1]`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum ResponseCurve {
    /// Identity curve `y = x`.
    Linear,
    /// Quadratic ease-in `y = x^2` for smooth micro-control.
    Quadratic,
    /// Cubic ease-in `y = x^3` for high low-end precision.
    Cubic,
    /// Configurable power curve `y = x^exponent` (`exponent > 0`).
    #[default]
    PowerDefault,
    /// Arbitrary power curve `y = x^exponent`.
    Power(f32),
    /// Smoothstep S-curve `y = 3x^2 - 2x^3`.
    CubicSmooth,
    /// Blend between linear and power curve: `(1 - b)*x + b*x^p`.
    HybridLinearPower { linear_blend: f32, exponent: f32 },
    /// Normalized logistic S-curve centered at `0.5` with slope `steepness`.
    Sigmoid { steepness: f32 },
    /// Two-segment precision curve: maps `[0, knee_in]` -> `[0, knee_out]`
    /// and `[knee_in, 1]` -> `[knee_out, 1]`.
    PiecewisePrecision { knee_in: f32, knee_out: f32 },
}

/// Complete configuration for processing a 2D analog stick.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StickConfig {
    /// Inner deadzone radius in `[0.0, 1.0)`. Deflections below this become 0.
    pub inner_deadzone: f32,
    /// Outer saturation radius in `(inner_deadzone, 1.0]`. Deflections above
    /// this saturate to unit magnitude.
    pub outer_deadzone: f32,
    /// Deadzone geometry mode.
    pub mode: DeadzoneMode,
    /// Magnitude response curve applied after deadzone remapping.
    pub curve: ResponseCurve,
    /// Negate the horizontal axis before deadzone processing.
    pub invert_x: bool,
    /// Negate the vertical axis before deadzone processing.
    pub invert_y: bool,
    /// Per-axis output multiplier applied after curve shaping.
    pub sensitivity: Vec2,
    /// Threshold at which a processed axis engages a digital direction.
    pub activation_threshold: f32,
    /// Threshold below which an engaged digital direction releases (hysteresis).
    pub release_threshold: f32,
    /// If `true`, clamps output length to `1.0` (before sensitivity scaling).
    pub clamp_unit_circle: bool,
}

impl Default for StickConfig {
    fn default() -> Self {
        Self::default_nav()
    }
}

impl StickConfig {
    /// Balanced configuration for directional UI menu navigation.
    pub const fn default_nav() -> Self {
        Self {
            inner_deadzone: STICK_INNER_DEADZONE_DEFAULT,
            outer_deadzone: STICK_OUTER_DEADZONE_DEFAULT,
            mode: DeadzoneMode::Radial,
            curve: ResponseCurve::Power(STICK_CURVE_EXPONENT_DEFAULT),
            invert_x: false,
            invert_y: false,
            sensitivity: Vec2::ONE,
            activation_threshold: STICK_ACTIVATION_THRESHOLD_DEFAULT,
            release_threshold: STICK_RELEASE_THRESHOLD_DEFAULT,
            clamp_unit_circle: true,
        }
    }

    /// Precision-tuned configuration for virtual mouse cursor aiming.
    pub const fn default_cursor() -> Self {
        Self {
            inner_deadzone: 0.14,
            outer_deadzone: 0.96,
            mode: DeadzoneMode::Radial,
            curve: ResponseCurve::HybridLinearPower {
                linear_blend: 0.25,
                exponent: 2.2,
            },
            invert_x: false,
            invert_y: false,
            sensitivity: Vec2::ONE,
            activation_threshold: 0.25,
            release_threshold: 0.18,
            clamp_unit_circle: true,
        }
    }

    /// Smooth configuration for right-stick scrolling.
    pub const fn default_scroll() -> Self {
        Self {
            inner_deadzone: 0.18,
            outer_deadzone: 0.95,
            mode: DeadzoneMode::Hybrid { axial_bias: 0.35 },
            curve: ResponseCurve::Quadratic,
            invert_x: false,
            invert_y: false,
            sensitivity: Vec2::ONE,
            activation_threshold: 0.30,
            release_threshold: 0.20,
            clamp_unit_circle: true,
        }
    }

    /// Returns a copy with all numeric bounds sanitized against invalid/NaN values.
    pub fn sanitized(self) -> Self {
        let inner = finite_or(self.inner_deadzone, STICK_INNER_DEADZONE_DEFAULT).clamp(0.0, 0.99);
        let outer = finite_or(self.outer_deadzone, STICK_OUTER_DEADZONE_DEFAULT).clamp(inner + 0.001, 1.0);
        let act = finite_or(self.activation_threshold, STICK_ACTIVATION_THRESHOLD_DEFAULT).clamp(0.01, 1.0);
        let rel = finite_or(self.release_threshold, STICK_RELEASE_THRESHOLD_DEFAULT).clamp(0.0, act);
        let sx = finite_or(self.sensitivity.x, 1.0).max(0.0);
        let sy = finite_or(self.sensitivity.y, 1.0).max(0.0);
        Self {
            inner_deadzone: inner,
            outer_deadzone: outer,
            mode: match self.mode {
                DeadzoneMode::Hybrid { axial_bias } => DeadzoneMode::Hybrid {
                    axial_bias: finite_or(axial_bias, 0.0).clamp(0.0, 1.0),
                },
                other => other,
            },
            curve: self.curve,
            invert_x: self.invert_x,
            invert_y: self.invert_y,
            sensitivity: Vec2::new(sx, sy),
            activation_threshold: act,
            release_threshold: rel,
            clamp_unit_circle: self.clamp_unit_circle,
        }
    }
}

#[inline]
fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

#[inline]
fn sanitize_vec2(v: Vec2) -> Vec2 {
    Vec2::new(finite_or(v.x, 0.0), finite_or(v.y, 0.0))
}

#[inline]
fn sanitize_dt(dt: f32) -> f32 {
    if dt.is_finite() && dt > 0.0 { dt } else { 0.0 }
}

/// Applies a scaled radial deadzone to a raw 2D analog stick vector.
///
/// Vectors with length `<= inner_deadzone` collapse to [`Vec2::ZERO`].
/// Lengths in `[inner_deadzone, outer_deadzone]` remap linearly to `[0, 1]`
/// while preserving direction angle. Non-finite inputs return [`Vec2::ZERO`].
#[inline]
pub fn apply_radial_deadzone(raw: Vec2, inner_deadzone: f32, outer_deadzone: f32) -> Vec2 {
    let v = sanitize_vec2(raw);
    let inner = finite_or(inner_deadzone, 0.0).clamp(0.0, 0.9999);
    let outer = finite_or(outer_deadzone, 1.0).clamp(0.0, 1.0);

    let mag_sq = v.length_sqr();
    if mag_sq <= 0.0 {
        return Vec2::ZERO;
    }
    let mag = mag_sq.sqrt();
    if mag <= inner {
        return Vec2::ZERO;
    }

    let dir = Vec2::new(v.x / mag, v.y / mag);
    let span = outer - inner;
    let rescaled = if span <= 1e-6 {
        1.0
    } else {
        ((mag - inner) / span).clamp(0.0, 1.0)
    };
    Vec2::new(dir.x * rescaled, dir.y * rescaled)
}

/// Applies independent X/Y axial deadzones with linear rescaling to `[0, 1]`.
#[inline]
pub fn apply_axial_deadzone(raw: Vec2, inner_deadzone: f32, outer_deadzone: f32) -> Vec2 {
    fn remap_axis(a: f32, inner: f32, outer: f32) -> f32 {
        let abs = a.abs();
        if abs <= inner {
            return 0.0;
        }
        let span = outer - inner;
        let scaled = if span <= 1e-6 {
            1.0
        } else {
            ((abs - inner) / span).clamp(0.0, 1.0)
        };
        scaled.copysign(a)
    }

    let v = sanitize_vec2(raw);
    let inner = finite_or(inner_deadzone, 0.0).clamp(0.0, 0.9999);
    let outer = finite_or(outer_deadzone, 1.0).clamp(0.0, 1.0);
    Vec2::new(
        remap_axis(v.x, inner, outer),
        remap_axis(v.y, inner, outer),
    )
}

/// Evaluates the configured [`DeadzoneMode`] on a raw stick vector.
#[inline]
pub fn apply_deadzone(raw: Vec2, cfg: &StickConfig) -> Vec2 {
    let inner = finite_or(cfg.inner_deadzone, 0.0).clamp(0.0, 0.9999);
    let outer = finite_or(cfg.outer_deadzone, 1.0).clamp(0.0, 1.0);
    match cfg.mode {
        DeadzoneMode::Radial => apply_radial_deadzone(raw, inner, outer),
        DeadzoneMode::Axial => apply_axial_deadzone(raw, inner, outer),
        DeadzoneMode::Hybrid { axial_bias } => {
            let b = finite_or(axial_bias, 0.0).clamp(0.0, 1.0);
            let r = apply_radial_deadzone(raw, inner, outer);
            let a = apply_axial_deadzone(raw, inner, outer);
            Vec2::new(r.x + (a.x - r.x) * b, r.y + (a.y - r.y) * b)
        }
    }
}

/// Applies a monotonic [`ResponseCurve`] to a normalized magnitude in `[0, 1]`.
///
/// Endpoints are anchored so `0.0 -> 0.0` and `1.0 -> 1.0` for all curve types.
#[inline]
pub fn apply_response_curve(magnitude: f32, curve: ResponseCurve) -> f32 {
    let x = finite_or(magnitude, 0.0).clamp(0.0, 1.0);
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let y = match curve {
        ResponseCurve::Linear => x,
        ResponseCurve::Quadratic => x * x,
        ResponseCurve::Cubic => x * x * x,
        ResponseCurve::PowerDefault => x.powf(STICK_CURVE_EXPONENT_DEFAULT),
        ResponseCurve::Power(exp) => {
            let p = finite_or(exp, 1.0).clamp(0.05, 10.0);
            x.powf(p)
        }
        ResponseCurve::CubicSmooth => x * x * (3.0 - 2.0 * x),
        ResponseCurve::HybridLinearPower {
            linear_blend,
            exponent,
        } => {
            let b = finite_or(linear_blend, 0.25).clamp(0.0, 1.0);
            let p = finite_or(exponent, STICK_CURVE_EXPONENT_DEFAULT).clamp(0.05, 10.0);
            b * x + (1.0 - b) * x.powf(p)
        }
        ResponseCurve::Sigmoid { steepness } => {
            let k = finite_or(steepness, 6.0).clamp(0.1, 30.0);
            let s = |t: f32| 1.0 / (1.0 + (-k * (t - 0.5)).exp());
            let s0 = s(0.0);
            let s1 = s(1.0);
            let denom = s1 - s0;
            if denom.abs() <= 1e-6 {
                x
            } else {
                (s(x) - s0) / denom
            }
        }
        ResponseCurve::PiecewisePrecision { knee_in, knee_out } => {
            let ki = finite_or(knee_in, 0.6).clamp(0.05, 0.95);
            let ko = finite_or(knee_out, 0.3).clamp(0.0, 1.0);
            if x <= ki {
                (x / ki) * ko
            } else {
                ko + ((x - ki) / (1.0 - ki)) * (1.0 - ko)
            }
        }
    };
    finite_or(y, 0.0).clamp(0.0, 1.0)
}

/// Applies [`apply_response_curve`] to a 2D vector's magnitude while preserving
/// its direction. Optionally clamps output magnitude to `1.0`.
#[inline]
pub fn apply_stick_curve(v: Vec2, curve: ResponseCurve, clamp_unit: bool) -> Vec2 {
    let s = sanitize_vec2(v);
    let mag_sq = s.length_sqr();
    if mag_sq <= 0.0 {
        return Vec2::ZERO;
    }
    let mag = mag_sq.sqrt();
    let clamped_mag = if clamp_unit { mag.min(1.0) } else { mag };
    let mapped = apply_response_curve(clamped_mag.min(1.0), curve);
    let scale = mapped / mag;
    Vec2::new(s.x * scale, s.y * scale)
}

/// Runs the full stick processing pipeline: sanitize -> axis invert ->
/// deadzone -> response curve -> unit-circle clamp -> sensitivity scaling.
#[inline]
pub fn process_stick(raw: Vec2, cfg: &StickConfig) -> Vec2 {
    let mut v = sanitize_vec2(raw);
    if cfg.invert_x {
        v.x = -v.x;
    }
    if cfg.invert_y {
        v.y = -v.y;
    }
    let dz = apply_deadzone(v, cfg);
    let curved = match cfg.mode {
        DeadzoneMode::Axial => Vec2::new(
            apply_response_curve(dz.x.abs(), cfg.curve).copysign(dz.x),
            apply_response_curve(dz.y.abs(), cfg.curve).copysign(dz.y),
        ),
        DeadzoneMode::Radial | DeadzoneMode::Hybrid { .. } => {
            apply_stick_curve(dz, cfg.curve, cfg.clamp_unit_circle)
        }
    };
    let out = if cfg.clamp_unit_circle {
        let m = curved.length();
        if m > 1.0 {
            Vec2::new(curved.x / m, curved.y / m)
        } else {
            curved
        }
    } else {
        curved
    };
    Vec2::new(
        out.x * finite_or(cfg.sensitivity.x, 1.0),
        out.y * finite_or(cfg.sensitivity.y, 1.0),
    )
}

/// Remaps an analog trigger value in `[0, 1]` through inner/outer deadzones.
#[inline]
pub fn normalize_trigger(raw: f32, inner_deadzone: f32, outer_deadzone: f32) -> f32 {
    let v = finite_or(raw, 0.0).clamp(0.0, 1.0);
    let inner = finite_or(inner_deadzone, 0.0).clamp(0.0, 0.9999);
    let outer = finite_or(outer_deadzone, 1.0).clamp(0.0, 1.0);
    if v <= inner {
        return 0.0;
    }
    let span = outer - inner;
    if span <= 1e-6 {
        1.0
    } else {
        ((v - inner) / span).clamp(0.0, 1.0)
    }
}

/// Remaps an analog trigger through deadzones and a [`ResponseCurve`].
#[inline]
pub fn apply_trigger_curve(
    raw: f32,
    inner_deadzone: f32,
    outer_deadzone: f32,
    curve: ResponseCurve,
) -> f32 {
    apply_response_curve(normalize_trigger(raw, inner_deadzone, outer_deadzone), curve)
}

/// Converts a processed stick vector into a dominant cardinal [`Direction`]
/// using Schmitt hysteresis (`activate` to engage, `release` to disengage).
///
/// The currently held `prev` direction stays engaged until its projection falls
/// below `release` or another axis strongly dominates beyond `activate`.
pub fn stick_to_direction_hysteresis(
    stick: Vec2,
    prev: Direction,
    activate: f32,
    release: f32,
) -> Direction {
    let v = sanitize_vec2(stick);
    let act = finite_or(activate, STICK_ACTIVATION_THRESHOLD_DEFAULT).clamp(0.01, 1.0);
    let rel = finite_or(release, STICK_RELEASE_THRESHOLD_DEFAULT).clamp(0.0, act);
    let ax = v.x.abs();
    let ay = v.y.abs();

    // Check if previous direction is still held above the release threshold
    // and not decisively beaten by the perpendicular axis.
    let prev_still_valid = match prev {
        Direction::Left => v.x <= -rel && ax >= ay * 0.75,
        Direction::Right => v.x >= rel && ax >= ay * 0.75,
        Direction::Up => v.y <= -rel && ay >= ax * 0.75,
        Direction::Down => v.y >= rel && ay >= ax * 0.75,
        Direction::None => false,
    };

    if prev_still_valid {
        // Allow switching directly to the dominant perpendicular direction if
        // it clearly crosses activation and exceeds the held axis.
        match prev {
            Direction::Left | Direction::Right if ay >= act && ay > ax * 1.15 => {
                return if v.y < 0.0 {
                    Direction::Up
                } else {
                    Direction::Down
                };
            }
            Direction::Up | Direction::Down if ax >= act && ax > ay * 1.15 => {
                return if v.x < 0.0 {
                    Direction::Left
                } else {
                    Direction::Right
                };
            }
            _ => return prev,
        }
    }

    // No valid previous direction — engage whichever axis crosses activation.
    if ax < act && ay < act {
        return Direction::None;
    }
    if ax >= ay {
        if v.x < 0.0 {
            Direction::Left
        } else {
            Direction::Right
        }
    } else if v.y < 0.0 {
        Direction::Up
    } else {
        Direction::Down
    }
}

/// Returns the unit cardinal vector corresponding to a [`Direction`].
#[inline]
pub const fn direction_to_vec2(dir: Direction) -> Vec2 {
    match dir {
        Direction::Left => Vec2::new(-1.0, 0.0),
        Direction::Right => Vec2::new(1.0, 0.0),
        Direction::Up => Vec2::new(0.0, -1.0),
        Direction::Down => Vec2::new(0.0, 1.0),
        Direction::None => Vec2::ZERO,
    }
}

/// Returns the opposite cardinal [`Direction`].
#[inline]
pub const fn opposite_direction(dir: Direction) -> Direction {
    match dir {
        Direction::Left => Direction::Right,
        Direction::Right => Direction::Left,
        Direction::Up => Direction::Down,
        Direction::Down => Direction::Up,
        Direction::None => Direction::None,
    }
}

/// Maps a cardinal [`Direction`] to a dense array index (`0..4`).
#[inline]
pub const fn direction_slot_index(dir: Direction) -> Option<usize> {
    match dir {
        Direction::Left => Some(0),
        Direction::Right => Some(1),
        Direction::Up => Some(2),
        Direction::Down => Some(3),
        Direction::None => None,
    }
}

/// Converts a dense slot index (`0..4`) back to a cardinal [`Direction`].
#[inline]
pub const fn direction_from_slot_index(idx: usize) -> Direction {
    match idx {
        0 => Direction::Left,
        1 => Direction::Right,
        2 => Direction::Up,
        3 => Direction::Down,
        _ => Direction::None,
    }
}

// ---------------------------------------------------------------------------
// GamepadState — raw & edge-tracked snapshot
// ---------------------------------------------------------------------------

/// Per-frame gamepad state snapshot with previous-frame edge detection,
/// per-button hold timers, and analog trigger Schmitt-trigger digitization.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GamepadState {
    /// Whether a gamepad is currently connected and reporting input.
    pub connected: bool,
    /// Current-frame button bitmask (includes digitized trigger bits `L2`/`R2`).
    pub buttons: GamepadButtonMask,
    /// Previous-frame button bitmask.
    pub prev_buttons: GamepadButtonMask,
    /// Raw left thumbstick deflection (conventionally X right+, Y down+ in UI).
    pub left_stick: Vec2,
    /// Raw right thumbstick deflection.
    pub right_stick: Vec2,
    /// Raw left trigger value in `[0.0, 1.0]`.
    pub left_trigger: f32,
    /// Raw right trigger value in `[0.0, 1.0]`.
    pub right_trigger: f32,
    /// Previous-frame left trigger value.
    pub prev_left_trigger: f32,
    /// Previous-frame right trigger value.
    pub prev_right_trigger: f32,
    /// Continuous hold duration (seconds) for each button.
    pub button_hold_time: [f32; GamepadButton::COUNT],
    /// Upper Schmitt threshold for digitizing analog triggers into `L2`/`R2`.
    pub trigger_press_threshold: f32,
    /// Lower Schmitt threshold for releasing digitized `L2`/`R2`.
    pub trigger_release_threshold: f32,
    /// Seconds elapsed since any button or stick exceeded activity deadzone.
    pub idle_time: f32,
}

impl Default for GamepadState {
    fn default() -> Self {
        Self::new()
    }
}

impl GamepadState {
    /// Creates a connected, neutral [`GamepadState`].
    pub const fn new() -> Self {
        Self {
            connected: true,
            buttons: GamepadButtonMask::NONE,
            prev_buttons: GamepadButtonMask::NONE,
            left_stick: Vec2::ZERO,
            right_stick: Vec2::ZERO,
            left_trigger: 0.0,
            right_trigger: 0.0,
            prev_left_trigger: 0.0,
            prev_right_trigger: 0.0,
            button_hold_time: [0.0; GamepadButton::COUNT],
            trigger_press_threshold: TRIGGER_PRESS_THRESHOLD_DEFAULT,
            trigger_release_threshold: TRIGGER_RELEASE_THRESHOLD_DEFAULT,
            idle_time: 0.0,
        }
    }

    /// Creates a disconnected [`GamepadState`].
    pub const fn disconnected() -> Self {
        let mut s = Self::new();
        s.connected = false;
        s
    }

    /// Shifts current state into `prev_*` and advances hold timers by `dt`.
    /// Call once per frame before writing new platform gamepad inputs.
    pub fn begin_frame(&mut self, dt: f32) {
        let safe_dt = sanitize_dt(dt);
        self.prev_buttons = self.buttons;
        self.prev_left_trigger = self.left_trigger;
        self.prev_right_trigger = self.right_trigger;

        if !self.connected {
            self.clear_inputs();
            self.idle_time += safe_dt;
            return;
        }

        for btn in GamepadButton::ALL {
            let idx = btn.index();
            if self.buttons.has_button(btn) {
                self.button_hold_time[idx] += safe_dt;
            } else {
                self.button_hold_time[idx] = 0.0;
            }
        }

        if self.any_activity(GAMEPAD_ACTIVITY_DEADZONE_DEFAULT) {
            self.idle_time = 0.0;
        } else {
            self.idle_time += safe_dt;
        }
    }

    /// Resets all buttons, sticks, triggers, and hold timers to neutral.
    pub fn clear_inputs(&mut self) {
        self.buttons = GamepadButtonMask::NONE;
        self.prev_buttons = GamepadButtonMask::NONE;
        self.left_stick = Vec2::ZERO;
        self.right_stick = Vec2::ZERO;
        self.left_trigger = 0.0;
        self.right_trigger = 0.0;
        self.prev_left_trigger = 0.0;
        self.prev_right_trigger = 0.0;
        self.button_hold_time = [0.0; GamepadButton::COUNT];
    }

    /// Sets the digital state of a single [`GamepadButton`].
    #[inline]
    pub fn set_button(&mut self, btn: GamepadButton, down: bool) {
        self.buttons.set(btn.mask(), down);
        if !down {
            self.button_hold_time[btn.index()] = 0.0;
        }
    }

    /// Replaces the current digital button bitmask (preserving trigger bits if
    /// desired via `sync_trigger_buttons` afterwards).
    #[inline]
    pub fn set_buttons_mask(&mut self, mask: GamepadButtonMask) {
        self.buttons = mask & GamepadButtonMask::ALL;
        for btn in GamepadButton::ALL {
            if !self.buttons.has_button(btn) {
                self.button_hold_time[btn.index()] = 0.0;
            }
        }
    }

    /// Sets the raw left thumbstick vector (sanitized against non-finite values).
    #[inline]
    pub fn set_left_stick(&mut self, raw: Vec2) {
        let v = sanitize_vec2(raw);
        self.left_stick = Vec2::new(v.x.clamp(-1.0, 1.0), v.y.clamp(-1.0, 1.0));
    }

    /// Sets the raw right thumbstick vector (sanitized against non-finite values).
    #[inline]
    pub fn set_right_stick(&mut self, raw: Vec2) {
        let v = sanitize_vec2(raw);
        self.right_stick = Vec2::new(v.x.clamp(-1.0, 1.0), v.y.clamp(-1.0, 1.0));
    }

    /// Sets the raw left trigger value in `[0.0, 1.0]` and updates `L2` via
    /// Schmitt-trigger hysteresis.
    #[inline]
    pub fn set_left_trigger(&mut self, raw: f32) {
        self.left_trigger = finite_or(raw, 0.0).clamp(0.0, 1.0);
        self.sync_single_trigger(GamepadButton::L2, self.left_trigger);
    }

    /// Sets the raw right trigger value in `[0.0, 1.0]` and updates `R2` via
    /// Schmitt-trigger hysteresis.
    #[inline]
    pub fn set_right_trigger(&mut self, raw: f32) {
        self.right_trigger = finite_or(raw, 0.0).clamp(0.0, 1.0);
        self.sync_single_trigger(GamepadButton::R2, self.right_trigger);
    }

    /// Sets any [`GamepadAxis`] by enum discriminant.
    #[inline]
    pub fn set_axis(&mut self, axis: GamepadAxis, value: f32) {
        let v = finite_or(value, 0.0);
        match axis {
            GamepadAxis::LeftStickX => self.left_stick.x = v.clamp(-1.0, 1.0),
            GamepadAxis::LeftStickY => self.left_stick.y = v.clamp(-1.0, 1.0),
            GamepadAxis::RightStickX => self.right_stick.x = v.clamp(-1.0, 1.0),
            GamepadAxis::RightStickY => self.right_stick.y = v.clamp(-1.0, 1.0),
            GamepadAxis::LeftTrigger => self.set_left_trigger(v),
            GamepadAxis::RightTrigger => self.set_right_trigger(v),
        }
    }

    /// Reads any [`GamepadAxis`] by enum discriminant.
    #[inline]
    pub fn axis(&self, axis: GamepadAxis) -> f32 {
        match axis {
            GamepadAxis::LeftStickX => self.left_stick.x,
            GamepadAxis::LeftStickY => self.left_stick.y,
            GamepadAxis::RightStickX => self.right_stick.x,
            GamepadAxis::RightStickY => self.right_stick.y,
            GamepadAxis::LeftTrigger => self.left_trigger,
            GamepadAxis::RightTrigger => self.right_trigger,
        }
    }

    /// Synchronizes both `L2` and `R2` digital bits with current analog trigger
    /// values using Schmitt-trigger hysteresis.
    #[inline]
    pub fn sync_trigger_buttons(&mut self) {
        self.sync_single_trigger(GamepadButton::L2, self.left_trigger);
        self.sync_single_trigger(GamepadButton::R2, self.right_trigger);
    }

    #[inline]
    fn sync_single_trigger(&mut self, btn: GamepadButton, value: f32) {
        let press = finite_or(self.trigger_press_threshold, TRIGGER_PRESS_THRESHOLD_DEFAULT)
            .clamp(0.05, 1.0);
        let release = finite_or(
            self.trigger_release_threshold,
            TRIGGER_RELEASE_THRESHOLD_DEFAULT,
        )
        .clamp(0.0, press);
        let was_down = self.prev_buttons.has_button(btn);
        let down = if was_down {
            value >= release
        } else {
            value >= press
        };
        self.buttons.set(btn.mask(), down);
        if !down {
            self.button_hold_time[btn.index()] = 0.0;
        }
    }

    /// Returns `true` if `btn` is held down this frame.
    #[inline]
    pub const fn is_down(&self, btn: GamepadButton) -> bool {
        self.connected && self.buttons.has_button(btn)
    }

    /// Returns `true` if `btn` was held down on the previous frame.
    #[inline]
    pub const fn was_down(&self, btn: GamepadButton) -> bool {
        self.prev_buttons.has_button(btn)
    }

    /// Returns `true` on the rising edge when `btn` transitions up -> down.
    #[inline]
    pub const fn is_pressed(&self, btn: GamepadButton) -> bool {
        self.connected && self.buttons.has_button(btn) && !self.prev_buttons.has_button(btn)
    }

    /// Returns `true` on the falling edge when `btn` transitions down -> up.
    #[inline]
    pub const fn is_released(&self, btn: GamepadButton) -> bool {
        !self.buttons.has_button(btn) && self.prev_buttons.has_button(btn)
    }

    /// Returns how long `btn` has been continuously held (seconds).
    #[inline]
    pub const fn hold_time(&self, btn: GamepadButton) -> f32 {
        self.button_hold_time[btn.index()]
    }

    /// Returns the bitmask of buttons pressed this frame (rising edges).
    #[inline]
    pub fn pressed_mask(&self) -> GamepadButtonMask {
        if !self.connected {
            return GamepadButtonMask::NONE;
        }
        self.buttons & !self.prev_buttons
    }

    /// Returns the bitmask of buttons released this frame (falling edges).
    #[inline]
    pub fn released_mask(&self) -> GamepadButtonMask {
        self.prev_buttons & !self.buttons
    }

    /// Returns `true` if both buttons of a chord are held down simultaneously.
    #[inline]
    pub const fn is_chord_down(&self, a: GamepadButton, b: GamepadButton) -> bool {
        self.is_down(a) && self.is_down(b)
    }

    /// Returns `true` on the frame a two-button chord becomes fully engaged.
    #[inline]
    pub const fn is_chord_pressed(&self, a: GamepadButton, b: GamepadButton) -> bool {
        self.is_chord_down(a, b) && !(self.was_down(a) && self.was_down(b))
    }

    /// Returns `true` on the frame a previously held two-button chord breaks.
    #[inline]
    pub const fn is_chord_released(&self, a: GamepadButton, b: GamepadButton) -> bool {
        (self.was_down(a) && self.was_down(b)) && !self.is_chord_down(a, b)
    }

    /// Returns `true` if any button is held down.
    #[inline]
    pub const fn any_button_down(&self) -> bool {
        self.connected && !self.buttons.is_empty()
    }

    /// Returns `true` if any button was pressed this frame.
    #[inline]
    pub fn any_button_pressed(&self) -> bool {
        !self.pressed_mask().is_empty()
    }

    /// Returns `true` if any button, trigger, or stick exceeds `stick_deadzone`.
    pub fn any_activity(&self, stick_deadzone: f32) -> bool {
        if !self.connected {
            return false;
        }
        if !self.buttons.is_empty() {
            return true;
        }
        let dz = finite_or(stick_deadzone, GAMEPAD_ACTIVITY_DEADZONE_DEFAULT).max(0.0);
        let dz_sq = dz * dz;
        self.left_stick.length_sqr() > dz_sq
            || self.right_stick.length_sqr() > dz_sq
            || self.left_trigger > dz
            || self.right_trigger > dz
    }

    /// Resolves the D-pad into a 2D vector with opposing directions cancelling.
    #[inline]
    pub fn dpad_vector(&self) -> Vec2 {
        if !self.connected {
            return Vec2::ZERO;
        }
        let x = (self.is_down(GamepadButton::DpadRight) as i32
            - self.is_down(GamepadButton::DpadLeft) as i32) as f32;
        let y = (self.is_down(GamepadButton::DpadDown) as i32
            - self.is_down(GamepadButton::DpadUp) as i32) as f32;
        Vec2::new(x, y)
    }

    /// Resolves the D-pad into a single dominant cardinal [`Direction`].
    /// Opposing pairs (`Left+Right` or `Up+Down`) cancel to `None` on that axis.
    /// Vertical/horizontal ties prefer whichever button was pressed more recently
    /// (shorter hold time).
    pub fn dpad_direction(&self) -> Direction {
        if !self.connected {
            return Direction::None;
        }
        let l = self.is_down(GamepadButton::DpadLeft);
        let r = self.is_down(GamepadButton::DpadRight);
        let u = self.is_down(GamepadButton::DpadUp);
        let d = self.is_down(GamepadButton::DpadDown);

        let h = match (l, r) {
            (true, false) => Some(GamepadButton::DpadLeft),
            (false, true) => Some(GamepadButton::DpadRight),
            _ => None,
        };
        let v = match (u, d) {
            (true, false) => Some(GamepadButton::DpadUp),
            (false, true) => Some(GamepadButton::DpadDown),
            _ => None,
        };

        match (h, v) {
            (Some(hb), None) => hb.to_direction(),
            (None, Some(vb)) => vb.to_direction(),
            (Some(hb), Some(vb)) => {
                if self.hold_time(hb) <= self.hold_time(vb) {
                    hb.to_direction()
                } else {
                    vb.to_direction()
                }
            }
            (None, None) => Direction::None,
        }
    }
}

// ---------------------------------------------------------------------------
// Keyboard navigation input snapshot
// ---------------------------------------------------------------------------

/// Lightweight keyboard navigation snapshot fed alongside [`GamepadState`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyboardNavSnapshot {
    pub left: bool,
    pub right: bool,
    pub up: bool,
    pub down: bool,
    pub enter: bool,
    pub space: bool,
    pub escape: bool,
    pub tab: bool,
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub home: bool,
    pub end: bool,
    pub page_up: bool,
    pub page_down: bool,
}

impl KeyboardNavSnapshot {
    /// Creates an all-released keyboard navigation snapshot.
    pub const fn new() -> Self {
        Self {
            left: false,
            right: false,
            up: false,
            down: false,
            enter: false,
            space: false,
            escape: false,
            tab: false,
            shift: false,
            ctrl: false,
            alt: false,
            home: false,
            end: false,
            page_up: false,
            page_down: false,
        }
    }

    /// Populates a snapshot from any key-down predicate matching `crate::types::Key`.
    pub fn from_key_down<F>(mut is_down: F) -> Self
    where
        F: FnMut(Key) -> bool,
    {
        Self {
            left: is_down(Key::LeftArrow),
            right: is_down(Key::RightArrow),
            up: is_down(Key::UpArrow),
            down: is_down(Key::DownArrow),
            enter: is_down(Key::Enter) || is_down(Key::KeyPadEnter),
            space: is_down(Key::Space),
            escape: is_down(Key::Escape),
            tab: is_down(Key::Tab),
            shift: is_down(Key::LeftShift) || is_down(Key::RightShift),
            ctrl: is_down(Key::LeftCtrl) || is_down(Key::RightCtrl),
            alt: is_down(Key::LeftAlt) || is_down(Key::RightAlt),
            home: is_down(Key::Home),
            end: is_down(Key::End),
            page_up: is_down(Key::PageUp),
            page_down: is_down(Key::PageDown),
        }
    }

    /// Returns `true` if any arrow key is held.
    #[inline]
    pub const fn any_direction(&self) -> bool {
        self.left || self.right || self.up || self.down
    }

    /// Returns `true` if any navigation-relevant key (excluding bare modifiers) is held.
    #[inline]
    pub const fn any_nav_key(&self) -> bool {
        self.any_direction()
            || self.enter
            || self.space
            || self.escape
            || self.tab
            || self.home
            || self.end
            || self.page_up
            || self.page_down
    }

    /// Returns `true` if `Ctrl+Tab` windowing chord is held.
    #[inline]
    pub const fn is_windowing_chord(&self) -> bool {
        self.ctrl && self.tab
    }

    /// Resolves arrow keys to a cardinal [`Direction`] (opposing keys cancel).
    #[inline]
    pub const fn arrow_direction(&self) -> Direction {
        let h = match (self.left, self.right) {
            (true, false) => Some(Direction::Left),
            (false, true) => Some(Direction::Right),
            _ => None,
        };
        let v = match (self.up, self.down) {
            (true, false) => Some(Direction::Up),
            (false, true) => Some(Direction::Down),
            _ => None,
        };
        match (h, v) {
            (Some(d), None) | (None, Some(d)) => d,
            (Some(_), Some(vd)) => vd,
            (None, None) => Direction::None,
        }
    }
}

// ---------------------------------------------------------------------------
// DpadRepeatTracker — typematic delay + rate acceleration
// ---------------------------------------------------------------------------

/// Configuration for typematic press-and-repeat behavior with optional
/// hold-duration acceleration and analog-deflection rate scaling.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TypematicConfig {
    /// Delay (seconds) after initial press before the first repeat fires.
    pub initial_delay: f32,
    /// Base repeat interval (seconds) once repeating begins.
    pub base_rate: f32,
    /// Whether holding longer accelerates repeat rate down toward `min_rate`.
    pub accel_enabled: bool,
    /// Hold duration (seconds) before acceleration starts ramping.
    pub accel_start_delay: f32,
    /// Ramp duration (seconds) from `base_rate` to `min_rate`.
    pub accel_duration: f32,
    /// Fastest allowed repeat interval (seconds) when fully accelerated.
    pub min_rate: f32,
    /// When `true`, analog magnitudes `< 1.0` slow down repeat rate smoothly.
    pub analog_rate_scaling: bool,
    /// Speed multiplier applied at minimum analog engagement (default `0.45`).
    pub min_analog_speed_scale: f32,
    /// Maximum repeat pulses emitted in a single frame.
    pub max_burst: u32,
}

impl Default for TypematicConfig {
    fn default() -> Self {
        Self::accelerated_default()
    }
}

impl TypematicConfig {
    /// Standard Dear ImGui non-accelerated repeat (`0.275s` delay, `0.050s` rate).
    pub const fn imgui_default() -> Self {
        Self {
            initial_delay: KEY_REPEAT_DELAY_DEFAULT,
            base_rate: KEY_REPEAT_RATE_DEFAULT,
            accel_enabled: false,
            accel_start_delay: DPAD_REPEAT_ACCEL_DELAY_DEFAULT,
            accel_duration: DPAD_REPEAT_ACCEL_DURATION_DEFAULT,
            min_rate: KEY_REPEAT_RATE_DEFAULT,
            analog_rate_scaling: false,
            min_analog_speed_scale: 1.0,
            max_burst: MAX_REPEAT_BURST_PER_FRAME,
        }
    }

    /// Accelerated D-pad/stick repeat profile for fast list and grid traversal.
    pub const fn accelerated_default() -> Self {
        Self {
            initial_delay: KEY_REPEAT_DELAY_DEFAULT,
            base_rate: KEY_REPEAT_RATE_DEFAULT,
            accel_enabled: true,
            accel_start_delay: DPAD_REPEAT_ACCEL_DELAY_DEFAULT,
            accel_duration: DPAD_REPEAT_ACCEL_DURATION_DEFAULT,
            min_rate: DPAD_REPEAT_ACCEL_MIN_RATE_DEFAULT,
            analog_rate_scaling: true,
            min_analog_speed_scale: 0.45,
            max_burst: MAX_REPEAT_BURST_PER_FRAME,
        }
    }

    /// Slightly slower repeat profile suited for shoulder window/tab cycling.
    pub const fn shoulder_default() -> Self {
        Self {
            initial_delay: 0.35,
            base_rate: 0.14,
            accel_enabled: true,
            accel_start_delay: 1.0,
            accel_duration: 1.2,
            min_rate: 0.06,
            analog_rate_scaling: false,
            min_analog_speed_scale: 1.0,
            max_burst: 8,
        }
    }

    /// Returns a sanitized copy preventing zero/negative/NaN intervals.
    pub fn sanitized(self) -> Self {
        let initial_delay = finite_or(self.initial_delay, KEY_REPEAT_DELAY_DEFAULT).max(0.0);
        let base_rate = finite_or(self.base_rate, KEY_REPEAT_RATE_DEFAULT).max(0.001);
        let min_rate = finite_or(self.min_rate, base_rate).clamp(0.001, base_rate);
        let accel_start_delay =
            finite_or(self.accel_start_delay, DPAD_REPEAT_ACCEL_DELAY_DEFAULT).max(0.0);
        let accel_duration =
            finite_or(self.accel_duration, DPAD_REPEAT_ACCEL_DURATION_DEFAULT).max(0.001);
        let min_analog = finite_or(self.min_analog_speed_scale, 0.45).clamp(0.05, 1.0);
        let max_burst = self.max_burst.max(1);
        Self {
            initial_delay,
            base_rate,
            accel_enabled: self.accel_enabled,
            accel_start_delay,
            accel_duration,
            min_rate,
            analog_rate_scaling: self.analog_rate_scaling,
            min_analog_speed_scale: min_analog,
            max_burst,
        }
    }
}

/// 1:1 Rust port of Dear ImGui's `CalcTypematicRepeatAmount`.
///
/// Computes how many repeat ticks occur within the elapsed time interval
/// `(t0, t1]` given `repeat_delay` and constant `repeat_rate`.
///
/// Matches exact edge semantics:
/// - `repeat_rate <= 0.0` disables repeating (returns `0` unless crossing `0`).
/// - Initial press is NOT counted here; callers handle rising-edge activation.
#[inline]
pub fn calc_typematic_repeat_amount(t0: f32, t1: f32, repeat_delay: f32, repeat_rate: f32) -> i32 {
    if !t0.is_finite() || !t1.is_finite() || t1 < 0.0 || t1 <= t0 {
        return 0;
    }
    if t0 == 0.0 {
        return 1;
    }
    if t0 < repeat_delay && t1 >= repeat_delay {
        return 1;
    }
    if t1 < repeat_delay || repeat_rate <= 0.0 || !repeat_rate.is_finite() {
        return 0;
    }
    let count0 = ((t0 - repeat_delay) / repeat_rate).floor() as i32;
    let count1 = ((t1 - repeat_delay) / repeat_rate).floor() as i32;
    (count1 - count0).max(0)
}

/// Computes the instantaneous repeat interval (seconds) for a held input
/// given total `hold_time`, optional `analog_magnitude` in `[0, 1]`, and config.
pub fn calc_effective_repeat_rate(
    hold_time: f32,
    analog_magnitude: f32,
    cfg: &TypematicConfig,
) -> f32 {
    let c = cfg.sanitized();
    let ht = finite_or(hold_time, 0.0).max(0.0);

    let mut interval = if c.accel_enabled && ht > c.accel_start_delay {
        let t = ((ht - c.accel_start_delay) / c.accel_duration).clamp(0.0, 1.0);
        // Smooth quadratic ease toward faster interval (smaller period).
        let eased = t * t;
        c.base_rate + (c.min_rate - c.base_rate) * eased
    } else {
        c.base_rate
    };

    if c.analog_rate_scaling {
        let m = finite_or(analog_magnitude, 1.0).clamp(0.0, 1.0);
        let speed_scale = c.min_analog_speed_scale + (1.0 - c.min_analog_speed_scale) * m;
        interval /= speed_scale;
    }

    interval.max(0.001)
}

/// Single-channel typematic repeat state machine with rate acceleration.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RepeatSlot {
    /// Whether this channel is currently held down.
    pub down: bool,
    /// Total continuous hold duration (seconds).
    pub hold_time: f32,
    /// Scheduled `hold_time` timestamp for the next repeat fire.
    pub next_repeat_at: f32,
    /// Total triggers emitted during the current press (including initial press).
    pub repeat_count: u32,
    /// Last computed repeat interval (seconds).
    pub current_interval: f32,
    /// Whether hold-duration acceleration is actively ramping.
    pub accelerating: bool,
}

impl RepeatSlot {
    /// Creates an idle [`RepeatSlot`].
    pub const fn new() -> Self {
        Self {
            down: false,
            hold_time: 0.0,
            next_repeat_at: 0.0,
            repeat_count: 0,
            current_interval: KEY_REPEAT_RATE_DEFAULT,
            accelerating: false,
        }
    }

    /// Resets the slot to idle.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advances the repeat state for one frame and returns the number of
    /// action fires (`1` on initial press, `0+` on subsequent held frames).
    pub fn update(&mut self, down: bool, dt: f32, analog_magnitude: f32, cfg: &TypematicConfig) -> u32 {
        let c = cfg.sanitized();
        let safe_dt = sanitize_dt(dt);

        if !down {
            if self.down {
                self.reset();
            }
            return 0;
        }

        if !self.down {
            // Rising edge: fire immediately and schedule first repeat after initial_delay.
            self.down = true;
            self.hold_time = 0.0;
            self.next_repeat_at = c.initial_delay;
            self.repeat_count = 1;
            self.current_interval = calc_effective_repeat_rate(0.0, analog_magnitude, &c);
            self.accelerating = false;
            return 1;
        }

        self.hold_time += safe_dt;
        self.accelerating = c.accel_enabled && self.hold_time > c.accel_start_delay;

        let mut fires: u32 = 0;
        while self.hold_time >= self.next_repeat_at && fires < c.max_burst {
            let interval = calc_effective_repeat_rate(self.next_repeat_at, analog_magnitude, &c);
            self.current_interval = interval;
            self.next_repeat_at += interval;
            fires += 1;
            self.repeat_count = self.repeat_count.saturating_add(1);
        }

        // Prevent backlog drift after long hitches where burst cap was hit.
        if self.hold_time >= self.next_repeat_at {
            let interval = calc_effective_repeat_rate(self.hold_time, analog_magnitude, &c);
            self.current_interval = interval;
            self.next_repeat_at = self.hold_time + interval;
        }

        fires
    }

    /// Returns acceleration progress in `[0.0, 1.0]` for diagnostics / UI feedback.
    pub fn accel_progress(&self, cfg: &TypematicConfig) -> f32 {
        let c = cfg.sanitized();
        if !self.down || !c.accel_enabled || self.hold_time <= c.accel_start_delay {
            return 0.0;
        }
        ((self.hold_time - c.accel_start_delay) / c.accel_duration).clamp(0.0, 1.0)
    }
}

/// Four-direction typematic repeat tracker for D-pad, arrow keys, or analog sticks.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DpadRepeatTracker {
    /// Repeat timing configuration.
    pub config: TypematicConfig,
    /// Per-direction slots ordered `[Left, Right, Up, Down]`.
    pub slots: [RepeatSlot; 4],
    /// Direction currently owning the active hold, if any.
    pub active_direction: Direction,
}

impl Default for DpadRepeatTracker {
    fn default() -> Self {
        Self::new(TypematicConfig::accelerated_default())
    }
}

impl DpadRepeatTracker {
    /// Creates a new tracker with the given [`TypematicConfig`].
    pub const fn new(config: TypematicConfig) -> Self {
        Self {
            config,
            slots: [RepeatSlot::new(); 4],
            active_direction: Direction::None,
        }
    }

    /// Resets all four direction slots.
    pub fn reset(&mut self) {
        self.slots = [RepeatSlot::new(); 4];
        self.active_direction = Direction::None;
    }

    /// Resets a single cardinal direction slot.
    pub fn reset_direction(&mut self, dir: Direction) {
        if let Some(idx) = direction_slot_index(dir) {
            self.slots[idx].reset();
            if self.active_direction == dir {
                self.active_direction = Direction::None;
            }
        }
    }

    /// Updates the tracker with a single dominant direction (e.g. from D-pad or
    /// stick hysteresis). Returns `(dir, repeat_count)` for this frame.
    pub fn update_cardinal(&mut self, dir: Direction, dt: f32, analog_magnitude: f32) -> (Direction, u32) {
        let mut fired_count = 0u32;
        for idx in 0..4 {
            let slot_dir = direction_from_slot_index(idx);
            let is_down = slot_dir == dir;
            let n = self.slots[idx].update(is_down, dt, analog_magnitude, &self.config);
            if is_down {
                fired_count = n;
            }
        }
        self.active_direction = dir;
        if fired_count > 0 {
            (dir, fired_count)
        } else {
            (Direction::None, 0)
        }
    }

    /// Updates all four directions independently (useful for simultaneous keys
    /// or diagnostics). Returns `[left, right, up, down]` pulse counts.
    pub fn update_axes(
        &mut self,
        left: bool,
        right: bool,
        up: bool,
        down: bool,
        dt: f32,
        analog_magnitude: f32,
    ) -> [u32; 4] {
        let flags = [left, right, up, down];
        let mut counts = [0u32; 4];
        let mut newest_dir = Direction::None;
        let mut shortest_hold = f32::MAX;

        for idx in 0..4 {
            counts[idx] = self.slots[idx].update(flags[idx], dt, analog_magnitude, &self.config);
            if self.slots[idx].down && self.slots[idx].hold_time < shortest_hold {
                shortest_hold = self.slots[idx].hold_time;
                newest_dir = direction_from_slot_index(idx);
            }
        }
        self.active_direction = newest_dir;
        counts
    }

    /// Returns the hold time (seconds) for a cardinal direction.
    #[inline]
    pub fn hold_time(&self, dir: Direction) -> f32 {
        match direction_slot_index(dir) {
            Some(i) => self.slots[i].hold_time,
            None => 0.0,
        }
    }

    /// Returns the total repeat fire count for the current hold on `dir`.
    #[inline]
    pub fn repeat_count(&self, dir: Direction) -> u32 {
        match direction_slot_index(dir) {
            Some(i) => self.slots[i].repeat_count,
            None => 0,
        }
    }

    /// Returns the current repeat interval (seconds) for `dir`.
    #[inline]
    pub fn current_interval(&self, dir: Direction) -> f32 {
        match direction_slot_index(dir) {
            Some(i) => self.slots[i].current_interval,
            None => self.config.base_rate,
        }
    }

    /// Returns `true` if `dir` is currently in hold-acceleration ramp.
    #[inline]
    pub fn is_accelerating(&self, dir: Direction) -> bool {
        match direction_slot_index(dir) {
            Some(i) => self.slots[i].accelerating,
            None => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Virtual cursor speed & acceleration
// ---------------------------------------------------------------------------

/// Configuration for analog-stick driven virtual mouse cursor emulation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VirtualCursorConfig {
    /// Base speed (pixels/second) at full stick deflection before acceleration.
    pub base_speed: f32,
    /// Maximum speed (pixels/second) after continuous hold acceleration.
    pub max_speed: f32,
    /// Hold acceleration (pixels/second^2) applied while stick is deflected.
    pub acceleration: f32,
    /// Braking deceleration (pixels/second^2) when stick returns to neutral.
    pub deceleration: f32,
    /// Hold duration (seconds) before speed ramps past `base_speed`.
    pub accel_delay: f32,
    /// Speed multiplier when `TweakSlow` (`L2`) is held.
    pub slow_scale: f32,
    /// Speed multiplier when `TweakFast` (`R2`) is held.
    pub fast_scale: f32,
    /// Exponential velocity smoothing time constant (seconds; `0` = instant).
    pub smoothing_tau: f32,
    /// Optional minimum viewport clamp bound (top-left).
    pub bounds_min: Option<Vec2>,
    /// Optional maximum viewport clamp bound (bottom-right).
    pub bounds_max: Option<Vec2>,
    /// If `true`, cursor wraps around viewport bounds instead of clamping.
    pub wrap_bounds: bool,
    /// Whether virtual cursor emulation is active.
    pub enabled: bool,
}

impl Default for VirtualCursorConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualCursorConfig {
    /// Returns the default virtual cursor configuration (disabled until enabled).
    pub const fn new() -> Self {
        Self {
            base_speed: VIRTUAL_CURSOR_BASE_SPEED_DEFAULT,
            max_speed: VIRTUAL_CURSOR_MAX_SPEED_DEFAULT,
            acceleration: VIRTUAL_CURSOR_ACCEL_DEFAULT,
            deceleration: VIRTUAL_CURSOR_DECEL_DEFAULT,
            accel_delay: 0.25,
            slow_scale: VIRTUAL_CURSOR_SLOW_SCALE_DEFAULT,
            fast_scale: VIRTUAL_CURSOR_FAST_SCALE_DEFAULT,
            smoothing_tau: 0.02,
            bounds_min: None,
            bounds_max: None,
            wrap_bounds: false,
            enabled: false,
        }
    }

    /// Returns a sanitized copy with valid positive speeds and bounds.
    pub fn sanitized(self) -> Self {
        let base = finite_or(self.base_speed, VIRTUAL_CURSOR_BASE_SPEED_DEFAULT).max(0.0);
        let max_s = finite_or(self.max_speed, VIRTUAL_CURSOR_MAX_SPEED_DEFAULT).max(base);
        Self {
            base_speed: base,
            max_speed: max_s,
            acceleration: finite_or(self.acceleration, VIRTUAL_CURSOR_ACCEL_DEFAULT).max(0.0),
            deceleration: finite_or(self.deceleration, VIRTUAL_CURSOR_DECEL_DEFAULT).max(0.0),
            accel_delay: finite_or(self.accel_delay, 0.25).max(0.0),
            slow_scale: finite_or(self.slow_scale, VIRTUAL_CURSOR_SLOW_SCALE_DEFAULT).clamp(0.05, 1.0),
            fast_scale: finite_or(self.fast_scale, VIRTUAL_CURSOR_FAST_SCALE_DEFAULT).clamp(1.0, 10.0),
            smoothing_tau: finite_or(self.smoothing_tau, 0.0).max(0.0),
            bounds_min: self.bounds_min.map(sanitize_vec2),
            bounds_max: self.bounds_max.map(sanitize_vec2),
            wrap_bounds: self.wrap_bounds,
            enabled: self.enabled,
        }
    }
}

/// Stateful analog virtual cursor integrator with hold acceleration,
/// deceleration, modifier scaling, and sub-pixel accumulation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VirtualCursorState {
    /// Current floating-point cursor position.
    pub position: Vec2,
    /// Current smoothed velocity (pixels/second).
    pub velocity: Vec2,
    /// Instantaneous speed ceiling ramp (pixels/second).
    pub current_speed: f32,
    /// Continuous stick-deflection duration (seconds).
    pub hold_time: f32,
    /// Fractional sub-pixel remainder carried across frames.
    pub subpixel_remainder: Vec2,
    /// Exact floating-point delta emitted on the most recent `update`.
    pub last_delta: Vec2,
    /// Whole-pixel integer delta emitted on the most recent `update`.
    pub last_pixel_delta: Vec2,
}

impl Default for VirtualCursorState {
    fn default() -> Self {
        Self::new(Vec2::ZERO)
    }
}

impl VirtualCursorState {
    /// Creates a stationary virtual cursor at `initial_pos`.
    pub const fn new(initial_pos: Vec2) -> Self {
        Self {
            position: initial_pos,
            velocity: Vec2::ZERO,
            current_speed: VIRTUAL_CURSOR_BASE_SPEED_DEFAULT,
            hold_time: 0.0,
            subpixel_remainder: Vec2::ZERO,
            last_delta: Vec2::ZERO,
            last_pixel_delta: Vec2::ZERO,
        }
    }

    /// Teleports the cursor and clears residual velocity/sub-pixel state.
    pub fn set_position(&mut self, pos: Vec2) {
        self.position = sanitize_vec2(pos);
        self.reset_motion();
    }

    /// Clears velocity, hold acceleration, and fractional remainder.
    pub fn reset_motion(&mut self) {
        self.velocity = Vec2::ZERO;
        self.current_speed = VIRTUAL_CURSOR_BASE_SPEED_DEFAULT;
        self.hold_time = 0.0;
        self.subpixel_remainder = Vec2::ZERO;
        self.last_delta = Vec2::ZERO;
        self.last_pixel_delta = Vec2::ZERO;
    }

    /// Advances the virtual cursor by `dt` given a processed stick vector
    /// (already deadzoned & curved), modifier flags, and config.
    ///
    /// Returns the floating-point movement delta applied this frame.
    pub fn update(
        &mut self,
        processed_stick: Vec2,
        slow_mod: bool,
        fast_mod: bool,
        dt: f32,
        cfg: &VirtualCursorConfig,
    ) -> Vec2 {
        let c = cfg.sanitized();
        let safe_dt = sanitize_dt(dt);
        if !c.enabled || safe_dt == 0.0 {
            self.last_delta = Vec2::ZERO;
            self.last_pixel_delta = Vec2::ZERO;
            return Vec2::ZERO;
        }

        let stick = sanitize_vec2(processed_stick);
        let mag = stick.length();
        let mod_scale = match (slow_mod, fast_mod) {
            (true, false) => c.slow_scale,
            (false, true) => c.fast_scale,
            _ => 1.0,
        };

        if mag > 1e-4 {
            self.hold_time += safe_dt;
            if self.hold_time > c.accel_delay {
                let target_max = c.max_speed;
                self.current_speed = (self.current_speed + c.acceleration * safe_dt).min(target_max);
            } else {
                self.current_speed = c.base_speed;
            }
            let effective_speed = self.current_speed * mod_scale;
            let target_vel = Vec2::new(stick.x * effective_speed, stick.y * effective_speed);
            if c.smoothing_tau > 1e-6 {
                let alpha = 1.0 - (-safe_dt / c.smoothing_tau).exp();
                self.velocity = Vec2::new(
                    self.velocity.x + (target_vel.x - self.velocity.x) * alpha,
                    self.velocity.y + (target_vel.y - self.velocity.y) * alpha,
                );
            } else {
                self.velocity = target_vel;
            }
        } else {
            self.hold_time = 0.0;
            self.current_speed = c.base_speed;
            let speed = self.velocity.length();
            if speed > 0.0 {
                let drop = c.deceleration * safe_dt;
                if drop >= speed {
                    self.velocity = Vec2::ZERO;
                } else {
                    let scale = (speed - drop) / speed;
                    self.velocity = Vec2::new(self.velocity.x * scale, self.velocity.y * scale);
                }
            }
        }

        let delta = Vec2::new(self.velocity.x * safe_dt, self.velocity.y * safe_dt);
        let prev_pos = self.position;
        self.position = Vec2::new(self.position.x + delta.x, self.position.y + delta.y);

        // Apply optional bounds clamping or wrap-around.
        if let (Some(bmin), Some(bmax)) = (c.bounds_min, c.bounds_max) {
            if bmax.x > bmin.x && bmax.y > bmin.y {
                if c.wrap_bounds {
                    let w = bmax.x - bmin.x;
                    let h = bmax.y - bmin.y;
                    self.position.x = bmin.x + (self.position.x - bmin.x).rem_euclid(w);
                    self.position.y = bmin.y + (self.position.y - bmin.y).rem_euclid(h);
                } else {
                    self.position = self.position.clamp(bmin, bmax);
                }
            }
        }

        let applied = Vec2::new(self.position.x - prev_pos.x, self.position.y - prev_pos.y);
        let accum_x = self.subpixel_remainder.x + applied.x;
        let accum_y = self.subpixel_remainder.y + applied.y;
        let px_x = accum_x.trunc();
        let px_y = accum_y.trunc();
        self.subpixel_remainder = Vec2::new(accum_x - px_x, accum_y - px_y);
        self.last_delta = if c.wrap_bounds { delta } else { applied };
        self.last_pixel_delta = Vec2::new(px_x, px_y);
        self.last_delta
    }

    /// Returns normalized acceleration progress in `[0.0, 1.0]`.
    pub fn speed_ratio(&self, cfg: &VirtualCursorConfig) -> f32 {
        let c = cfg.sanitized();
        let span = c.max_speed - c.base_speed;
        if span <= 1e-4 {
            return 0.0;
        }
        ((self.current_speed - c.base_speed) / span).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Windowing chord controller (LB+RB & FaceLeft hold)
// ---------------------------------------------------------------------------

/// Stateful controller for gamepad windowing mode (`L1 + R1` chord, or
/// holding `FaceLeft` / `X` / `Square` matching Dear ImGui).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct WindowingChordState {
    /// Whether windowing switcher mode is currently active.
    pub active: bool,
    /// Whether the session is in move/resize manipulation layer (vs list cycle).
    pub move_resize_layer: bool,
    /// True when the session was opened via the `L1 + R1` chord.
    pub opened_by_lb_rb: bool,
    /// True when the session was opened via holding `FaceLeft` (`X`/`Square`).
    pub opened_by_menu_hold: bool,
    /// True when the session was opened via keyboard `Ctrl+Tab`.
    pub opened_by_keyboard: bool,
    /// Seconds spent holding the initiating chord before activation (if delayed).
    pub chord_hold_time: f32,
    /// Seconds elapsed since entering active windowing mode.
    pub active_time: f32,
    /// Number of window cycle steps performed in the current session.
    pub cycle_count: u32,
}

impl WindowingChordState {
    /// Creates an inactive windowing chord controller.
    pub const fn new() -> Self {
        Self {
            active: false,
            move_resize_layer: false,
            opened_by_lb_rb: false,
            opened_by_menu_hold: false,
            opened_by_keyboard: false,
            chord_hold_time: 0.0,
            active_time: 0.0,
            cycle_count: 0,
        }
    }

    /// Resets windowing state immediately.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advances the windowing chord state machine for one frame.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        pad: &GamepadState,
        kb: &KeyboardNavSnapshot,
        left_stick: Vec2,
        right_stick: Vec2,
        dpad_fired: Direction,
        shoulder_prev_fired: bool,
        shoulder_next_fired: bool,
        menu_hold_triggered: bool,
        hold_delay: f32,
        move_speed: f32,
        resize_speed: f32,
        dt: f32,
    ) -> WindowingAction {
        let safe_dt = sanitize_dt(dt);
        let lb_rb_down = pad.is_chord_down(GamepadButton::L1, GamepadButton::R1);
        let kb_chord_down = kb.is_windowing_chord();

        if !self.active {
            // Check LB+RB chord initiation.
            if lb_rb_down {
                self.chord_hold_time += safe_dt;
                let required = finite_or(hold_delay, 0.0).max(0.0);
                if self.chord_hold_time >= required {
                    self.active = true;
                    self.opened_by_lb_rb = true;
                    self.move_resize_layer = false;
                    self.active_time = 0.0;
                    self.cycle_count = 0;
                    self.chord_hold_time = 0.0;
                    return WindowingAction::Started;
                }
                return WindowingAction::None;
            }
            self.chord_hold_time = 0.0;

            // Check FaceLeft hold fallback (matches Dear ImGui gamepad windowing).
            if menu_hold_triggered {
                self.active = true;
                self.opened_by_menu_hold = true;
                self.move_resize_layer = false;
                self.active_time = 0.0;
                self.cycle_count = 0;
                return WindowingAction::Started;
            }

            // Check Ctrl+Tab keyboard initiation.
            if kb_chord_down {
                self.active = true;
                self.opened_by_keyboard = true;
                self.move_resize_layer = false;
                self.active_time = 0.0;
                self.cycle_count = 0;
                return WindowingAction::Started;
            }

            return WindowingAction::None;
        }

        // Currently active inside windowing mode.
        self.active_time += safe_dt;

        // Cancel via FaceRight (B/Circle) or Escape.
        if pad.is_pressed(GamepadButton::FaceRight) || kb.escape {
            self.reset();
            return WindowingAction::Cancelled;
        }

        // Commit via FaceDown (A/Cross), Enter, or releasing initiating chord.
        if pad.is_pressed(GamepadButton::FaceDown) || kb.enter {
            self.reset();
            return WindowingAction::Committed;
        }
        if self.opened_by_menu_hold && !pad.is_down(GamepadButton::FaceLeft) {
            self.reset();
            return WindowingAction::Committed;
        }
        if self.opened_by_keyboard && !kb.ctrl {
            self.reset();
            return WindowingAction::Committed;
        }
        // For LB+RB sessions, allow committing when the chord is released if user
        // already cycled or tapped both bumpers cleanly and stopped holding both.
        if self.opened_by_lb_rb && !pad.is_down(GamepadButton::L1) && !pad.is_down(GamepadButton::R1)
        {
            if self.cycle_count > 0 {
                self.reset();
                return WindowingAction::Committed;
            }
        }

        // Toggle move/resize manipulation layer via FaceUp (Y/Triangle).
        if pad.is_pressed(GamepadButton::FaceUp) {
            self.move_resize_layer = !self.move_resize_layer;
            return WindowingAction::ToggledLayer(self.move_resize_layer);
        }

        if self.move_resize_layer {
            let ls = sanitize_vec2(left_stick);
            if ls.length_sqr() > 1e-4 {
                let speed = finite_or(move_speed, WINDOWING_MOVE_SPEED_DEFAULT).max(0.0);
                return WindowingAction::MoveWindow(Vec2::new(
                    ls.x * speed * safe_dt,
                    ls.y * speed * safe_dt,
                ));
            }
            let rs = sanitize_vec2(right_stick);
            if rs.length_sqr() > 1e-4 {
                let speed = finite_or(resize_speed, WINDOWING_RESIZE_SPEED_DEFAULT).max(0.0);
                return WindowingAction::ResizeWindow(Vec2::new(
                    rs.x * speed * safe_dt,
                    rs.y * speed * safe_dt,
                ));
            }
            return WindowingAction::None;
        }

        // Window list cycling via D-pad Left/Right or shoulder taps.
        if dpad_fired == Direction::Left || shoulder_prev_fired {
            self.cycle_count = self.cycle_count.saturating_add(1);
            return WindowingAction::CycledPrev;
        }
        if dpad_fired == Direction::Right || shoulder_next_fired {
            self.cycle_count = self.cycle_count.saturating_add(1);
            return WindowingAction::CycledNext;
        }

        WindowingAction::None
    }
}

// ---------------------------------------------------------------------------
// NavConfig, NavActionFrame, NavDiagnostics & GamepadNavState
// ---------------------------------------------------------------------------

/// Master configuration bundle for [`GamepadNavState`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavConfig {
    /// Left thumbstick deadzone/curve configuration (navigation & virtual cursor).
    pub left_stick: StickConfig,
    /// Right thumbstick deadzone/curve configuration (scrolling & resize).
    pub right_stick: StickConfig,
    /// Typematic repeat config for D-pad and arrow keys.
    pub dpad_repeat: TypematicConfig,
    /// Typematic repeat config for left analog stick directional navigation.
    pub stick_repeat: TypematicConfig,
    /// Typematic repeat config for `L1`/`R1` focus cycling.
    pub shoulder_repeat: TypematicConfig,
    /// Typematic repeat config for held `Activate` (`ButtonRepeat` items).
    pub activate_repeat: TypematicConfig,
    /// Virtual cursor speed, acceleration, deceleration, and bounds config.
    pub virtual_cursor: VirtualCursorConfig,
    /// Right-stick scroll speed (pixels/second at full deflection).
    pub scroll_speed: f32,
    /// Trigger inner deadzone for analog tweak scaling.
    pub trigger_inner_deadzone: f32,
    /// Trigger outer saturation zone for analog tweak scaling.
    pub trigger_outer_deadzone: f32,
    /// Digital press threshold for `L2`/`R2`.
    pub trigger_press_threshold: f32,
    /// Digital release threshold for `L2`/`R2`.
    pub trigger_release_threshold: f32,
    /// Hold delay before `LB+RB` chord enters windowing mode (`0.0` = instant).
    pub windowing_hold_delay: f32,
    /// Hold duration on `FaceLeft` (`X`/`Square`) to enter windowing mode.
    pub menu_hold_to_windowing: f32,
    /// Multiplier returned for `TweakSlow` (`L2` / `Shift`).
    pub tweak_slow_scale: f32,
    /// Multiplier returned for `TweakFast` (`R2` / `Ctrl`).
    pub tweak_fast_scale: f32,
    /// Enable keyboard arrow/enter/escape/tab navigation.
    pub allow_keyboard_nav: bool,
    /// Enable gamepad navigation.
    pub allow_gamepad_nav: bool,
    /// Allow `L3` click to toggle virtual cursor mode.
    pub l3_toggles_virtual_cursor: bool,
    /// Window move speed (px/s) in windowing move/resize layer.
    pub windowing_move_speed: f32,
    /// Window resize speed (px/s) in windowing move/resize layer.
    pub windowing_resize_speed: f32,
}

impl Default for NavConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl NavConfig {
    /// Creates a balanced Dear ImGui-compatible navigation configuration.
    pub const fn new() -> Self {
        Self {
            left_stick: StickConfig::default_nav(),
            right_stick: StickConfig::default_scroll(),
            dpad_repeat: TypematicConfig::accelerated_default(),
            stick_repeat: TypematicConfig::accelerated_default(),
            shoulder_repeat: TypematicConfig::shoulder_default(),
            activate_repeat: TypematicConfig::imgui_default(),
            virtual_cursor: VirtualCursorConfig::new(),
            scroll_speed: NAV_SCROLL_SPEED_DEFAULT,
            trigger_inner_deadzone: TRIGGER_INNER_DEADZONE_DEFAULT,
            trigger_outer_deadzone: TRIGGER_OUTER_DEADZONE_DEFAULT,
            trigger_press_threshold: TRIGGER_PRESS_THRESHOLD_DEFAULT,
            trigger_release_threshold: TRIGGER_RELEASE_THRESHOLD_DEFAULT,
            windowing_hold_delay: 0.0,
            menu_hold_to_windowing: NAV_MENU_HOLD_TO_WINDOWING_DEFAULT,
            tweak_slow_scale: NAV_TWEAK_SLOW_SCALE_DEFAULT,
            tweak_fast_scale: NAV_TWEAK_FAST_SCALE_DEFAULT,
            allow_keyboard_nav: true,
            allow_gamepad_nav: true,
            l3_toggles_virtual_cursor: true,
            windowing_move_speed: WINDOWING_MOVE_SPEED_DEFAULT,
            windowing_resize_speed: WINDOWING_RESIZE_SPEED_DEFAULT,
        }
    }
}

/// Per-frame output emitted by [`GamepadNavState::update`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct NavActionFrame {
    /// Active input modality after resolving this frame's events.
    pub active_source: NavInputSource,
    /// Semantic action flags raised this frame.
    pub actions: NavInputFlags,
    /// Effective directional move emitted this frame (after typematic repeat).
    pub move_dir: Direction,
    /// Number of discrete move steps to advance this frame.
    pub move_repeat_count: u32,
    /// `true` when `move_dir` came from the analog left stick.
    pub move_from_analog: bool,
    /// Processed left thumbstick vector (after deadzone, curve, sensitivity).
    pub left_stick: Vec2,
    /// Processed right thumbstick vector (after deadzone, curve, sensitivity).
    pub right_stick: Vec2,
    /// Scroll rate (pixels/second) derived from right stick.
    pub scroll_rate: Vec2,
    /// Scroll delta (pixels) for this frame (`scroll_rate * dt`).
    pub scroll_delta: Vec2,
    /// Effective tweak multiplier (`tweak_slow_scale`, `1.0`, or `tweak_fast_scale`).
    pub tweak_scale: f32,
    /// Normalized left trigger value `[0, 1]`.
    pub left_trigger: f32,
    /// Normalized right trigger value `[0, 1]`.
    pub right_trigger: f32,
    /// Rising edge of primary activate (`FaceDown` / Enter / Space).
    pub activate_pressed: bool,
    /// Held state of primary activate.
    pub activate_held: bool,
    /// Falling edge of primary activate.
    pub activate_released: bool,
    /// Repeat count for `ButtonRepeat`-capable activation.
    pub activate_repeat_count: u32,
    /// Kind of activation raised this frame.
    pub activate_kind: NavActivateKind,
    /// Rising edge of cancel (`FaceRight` / Escape).
    pub cancel_pressed: bool,
    /// Falling edge of cancel.
    pub cancel_released: bool,
    /// Rising edge of edit/input mode (`FaceUp` / Y / Triangle).
    pub input_pressed: bool,
    /// Short tap release of menu button (`FaceLeft` / X / Square).
    pub menu_tapped: bool,
    /// Held state of menu button.
    pub menu_held: bool,
    /// Previous focus/tab/window step (`L1` / `Shift+Tab`).
    pub focus_prev_repeats: u32,
    /// Next focus/tab/window step (`R1` / `Tab`).
    pub focus_next_repeats: u32,
    /// Action produced by the windowing switcher chord controller.
    pub windowing_action: WindowingAction,
    /// Whether windowing switcher mode is currently active.
    pub windowing_active: bool,
    /// Floating-point virtual cursor delta applied this frame.
    pub cursor_delta: Vec2,
    /// Whole-pixel virtual cursor delta accumulated this frame.
    pub cursor_pixel_delta: Vec2,
    /// Current virtual cursor position.
    pub cursor_pos: Vec2,
    /// Whether virtual cursor emulation is currently enabled.
    pub virtual_cursor_enabled: bool,
    /// Whether the navigation focus rectangle should be drawn.
    pub nav_cursor_visible: bool,
    /// Whether the navigation highlight is actively owned by directional input.
    pub nav_highlight_active: bool,
    /// `true` if any navigation input fired this frame.
    pub any_nav_input: bool,
}

/// Compact diagnostic snapshot for debug overlays and metrics windows.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct NavDiagnostics {
    pub frame_count: u64,
    pub active_source: NavInputSource,
    pub gamepad_connected: bool,
    pub buttons_down_count: u32,
    pub left_stick_mag: f32,
    pub right_stick_mag: f32,
    pub dpad_accel_progress: f32,
    pub stick_accel_progress: f32,
    pub cursor_speed_ratio: f32,
    pub windowing_active: bool,
    pub windowing_move_layer: bool,
    pub virtual_cursor_enabled: bool,
    pub nav_cursor_visible: bool,
}

/// Complete gamepad and keyboard navigation state machine matching Dear ImGui's
/// navigation input, repeat acceleration, windowing chord, and virtual cursor
/// subsystems.
#[derive(Clone, Debug, PartialEq)]
pub struct GamepadNavState {
    /// Tunable configuration.
    pub config: NavConfig,
    /// Raw and edge-tracked gamepad state.
    pub gamepad: GamepadState,
    /// Typematic repeat tracker for digital D-pad / arrow keys.
    pub dpad_repeat: DpadRepeatTracker,
    /// Typematic repeat tracker for analog left-stick directions.
    pub stick_repeat: DpadRepeatTracker,
    /// Typematic repeat slot for `FocusPrev` (`L1` / `Shift+Tab`).
    pub shoulder_prev_repeat: RepeatSlot,
    /// Typematic repeat slot for `FocusNext` (`R1` / `Tab`).
    pub shoulder_next_repeat: RepeatSlot,
    /// Typematic repeat slot for held `Activate`.
    pub activate_repeat: RepeatSlot,
    /// Virtual mouse cursor controller.
    pub virtual_cursor: VirtualCursorState,
    /// Windowing chord switcher state (`LB+RB`, `FaceLeft` hold, `Ctrl+Tab`).
    pub windowing: WindowingChordState,
    /// Currently active input modality.
    pub active_source: NavInputSource,
    /// Whether the navigation cursor rectangle should be visible (`NavCursorVisible`).
    pub nav_cursor_visible: bool,
    /// Whether navigation highlight is currently enabled (`NavHighlightItemUnderNav`).
    pub nav_highlight_active: bool,
    /// Processed left stick from last `update`.
    pub processed_left_stick: Vec2,
    /// Processed right stick from last `update`.
    pub processed_right_stick: Vec2,
    /// Normalized left trigger `[0, 1]` from last `update`.
    pub normalized_left_trigger: f32,
    /// Normalized right trigger `[0, 1]` from last `update`.
    pub normalized_right_trigger: f32,
    /// Previous dominant left-stick cardinal direction (for hysteresis).
    pub last_stick_dir: Direction,
    /// Continuous hold timer for `FaceLeft` (`X`/`Square`) menu-vs-windowing.
    pub menu_hold_time: f32,
    /// True once a `FaceLeft` hold triggered windowing mode so release won't tap menu.
    pub menu_hold_consumed: bool,
    /// Previous-frame keyboard snapshot for edge detection.
    pub prev_kb: KeyboardNavSnapshot,
    /// Monotonic frame counter.
    pub frame_count: u64,
    /// Accumulated elapsed time (seconds).
    pub total_time: f64,
    /// Output frame produced by the most recent `update`.
    pub last_frame: NavActionFrame,
}

impl Default for GamepadNavState {
    fn default() -> Self {
        Self::with_default_config()
    }
}

impl GamepadNavState {
    /// Creates a new navigation controller with the given [`NavConfig`].
    pub fn new(config: NavConfig) -> Self {
        let mut gamepad = GamepadState::new();
        gamepad.trigger_press_threshold = config.trigger_press_threshold;
        gamepad.trigger_release_threshold = config.trigger_release_threshold;
        Self {
            dpad_repeat: DpadRepeatTracker::new(config.dpad_repeat),
            stick_repeat: DpadRepeatTracker::new(config.stick_repeat),
            config,
            gamepad,
            shoulder_prev_repeat: RepeatSlot::new(),
            shoulder_next_repeat: RepeatSlot::new(),
            activate_repeat: RepeatSlot::new(),
            virtual_cursor: VirtualCursorState::new(Vec2::ZERO),
            windowing: WindowingChordState::new(),
            active_source: NavInputSource::None,
            nav_cursor_visible: false,
            nav_highlight_active: false,
            processed_left_stick: Vec2::ZERO,
            processed_right_stick: Vec2::ZERO,
            normalized_left_trigger: 0.0,
            normalized_right_trigger: 0.0,
            last_stick_dir: Direction::None,
            menu_hold_time: 0.0,
            menu_hold_consumed: false,
            prev_kb: KeyboardNavSnapshot::new(),
            frame_count: 0,
            total_time: 0.0,
            last_frame: NavActionFrame::default(),
        }
    }

    /// Creates a controller with [`NavConfig::new`].
    pub fn with_default_config() -> Self {
        Self::new(NavConfig::new())
    }

    /// Resets transient navigation state while keeping user configuration.
    pub fn reset(&mut self) {
        self.gamepad.clear_inputs();
        self.dpad_repeat.reset();
        self.stick_repeat.reset();
        self.shoulder_prev_repeat.reset();
        self.shoulder_next_repeat.reset();
        self.activate_repeat.reset();
        self.virtual_cursor.reset_motion();
        self.windowing.reset();
        self.active_source = NavInputSource::None;
        self.nav_cursor_visible = false;
        self.nav_highlight_active = false;
        self.processed_left_stick = Vec2::ZERO;
        self.processed_right_stick = Vec2::ZERO;
        self.normalized_left_trigger = 0.0;
        self.normalized_right_trigger = 0.0;
        self.last_stick_dir = Direction::None;
        self.menu_hold_time = 0.0;
        self.menu_hold_consumed = false;
        self.prev_kb = KeyboardNavSnapshot::new();
        self.last_frame = NavActionFrame::default();
    }

    /// Synchronizes repeat tracker configs and trigger thresholds after the
    /// caller mutates `self.config`.
    pub fn sync_config(&mut self) {
        self.dpad_repeat.config = self.config.dpad_repeat;
        self.stick_repeat.config = self.config.stick_repeat;
        self.gamepad.trigger_press_threshold = self.config.trigger_press_threshold;
        self.gamepad.trigger_release_threshold = self.config.trigger_release_threshold;
    }

    /// Shifts gamepad state into previous-frame slots and advances button hold timers.
    #[inline]
    pub fn begin_gamepad_frame(&mut self, dt: f32) {
        self.gamepad.begin_frame(dt);
    }

    /// Notifies the controller that physical mouse movement or clicking occurred.
    /// Switches active source to [`NavInputSource::Mouse`] and hides the nav cursor,
    /// matching Dear ImGui's pointer-overrides-nav behavior.
    pub fn notify_mouse_activity(&mut self) {
        self.active_source = NavInputSource::Mouse;
        self.nav_cursor_visible = false;
        self.nav_highlight_active = false;
    }

    /// Explicitly enables or disables virtual cursor emulation.
    pub fn set_virtual_cursor_enabled(&mut self, enabled: bool) {
        self.config.virtual_cursor.enabled = enabled;
        if !enabled {
            self.virtual_cursor.reset_motion();
        }
    }

    /// Computes the tweak multiplier from slow/fast modifier flags.
    #[inline]
    pub fn compute_tweak_scale(&self, slow: bool, fast: bool) -> f32 {
        match (slow, fast) {
            (true, false) => finite_or(self.config.tweak_slow_scale, NAV_TWEAK_SLOW_SCALE_DEFAULT),
            (false, true) => finite_or(self.config.tweak_fast_scale, NAV_TWEAK_FAST_SCALE_DEFAULT),
            _ => 1.0,
        }
    }

    /// Runs one tick of gamepad-only navigation.
    #[inline]
    pub fn update(&mut self, dt: f32) -> NavActionFrame {
        self.update_with_keyboard(&KeyboardNavSnapshot::new(), dt)
    }

    /// Runs one tick of unified gamepad + keyboard navigation.
    pub fn update_with_keyboard(&mut self, kb: &KeyboardNavSnapshot, dt: f32) -> NavActionFrame {
        let safe_dt = sanitize_dt(dt);
        self.frame_count = self.frame_count.saturating_add(1);
        self.total_time += safe_dt as f64;
        self.sync_config();

        let use_pad = self.config.allow_gamepad_nav && self.gamepad.connected;
        let use_kb = self.config.allow_keyboard_nav;
        let kb_in = if use_kb { *kb } else { KeyboardNavSnapshot::new() };

        // 1. Process analog sticks & triggers.
        let left_cfg = if self.config.virtual_cursor.enabled {
            StickConfig::default_cursor()
        } else {
            self.config.left_stick
        };
        let ls = if use_pad {
            process_stick(self.gamepad.left_stick, &left_cfg)
        } else {
            Vec2::ZERO
        };
        let rs = if use_pad {
            process_stick(self.gamepad.right_stick, &self.config.right_stick)
        } else {
            Vec2::ZERO
        };
        let lt = if use_pad {
            normalize_trigger(
                self.gamepad.left_trigger,
                self.config.trigger_inner_deadzone,
                self.config.trigger_outer_deadzone,
            )
        } else {
            0.0
        };
        let rt = if use_pad {
            normalize_trigger(
                self.gamepad.right_trigger,
                self.config.trigger_inner_deadzone,
                self.config.trigger_outer_deadzone,
            )
        } else {
            0.0
        };
        self.processed_left_stick = ls;
        self.processed_right_stick = rs;
        self.normalized_left_trigger = lt;
        self.normalized_right_trigger = rt;

        let mut actions = NavInputFlags::NONE;

        // 2. Virtual cursor toggle via L3.
        if use_pad
            && self.config.l3_toggles_virtual_cursor
            && self.gamepad.is_pressed(GamepadButton::L3)
        {
            let next = !self.config.virtual_cursor.enabled;
            self.set_virtual_cursor_enabled(next);
            actions.insert(NavInputFlags::TOGGLE_VIRTUAL_CURSOR);
        }

        // 3. Modifiers (TweakSlow / TweakFast).
        let tweak_slow = (use_pad && self.gamepad.is_down(GamepadButton::L2)) || (use_kb && kb_in.shift);
        let tweak_fast = (use_pad && self.gamepad.is_down(GamepadButton::R2)) || (use_kb && kb_in.ctrl);
        if tweak_slow {
            actions.insert(NavInputFlags::TWEAK_SLOW);
        }
        if tweak_fast {
            actions.insert(NavInputFlags::TWEAK_FAST);
        }
        let tweak_scale = self.compute_tweak_scale(tweak_slow, tweak_fast);

        // 4. Virtual cursor integration (consumes left stick when enabled and not windowing).
        let cursor_stick = if self.config.virtual_cursor.enabled && !self.windowing.active {
            ls
        } else {
            Vec2::ZERO
        };
        let cursor_delta = self.virtual_cursor.update(
            cursor_stick,
            tweak_slow,
            tweak_fast,
            safe_dt,
            &self.config.virtual_cursor,
        );

        // 5. D-pad + keyboard arrow repeat.
        let pad_dpad_dir = if use_pad {
            self.gamepad.dpad_direction()
        } else {
            Direction::None
        };
        let kb_dir = if use_kb {
            kb_in.arrow_direction()
        } else {
            Direction::None
        };
        let digital_dir = if pad_dpad_dir != Direction::None {
            pad_dpad_dir
        } else {
            kb_dir
        };
        let (dpad_fired_dir, dpad_repeat_count) =
            self.dpad_repeat.update_cardinal(digital_dir, safe_dt, 1.0);

        // 6. Analog left-stick directional hysteresis + repeat (disabled while
        //    virtual cursor owns the stick or windowing move/resize layer is open).
        let stick_nav_allowed = use_pad
            && !self.config.virtual_cursor.enabled
            && !(self.windowing.active && self.windowing.move_resize_layer);
        let stick_dir = if stick_nav_allowed {
            stick_to_direction_hysteresis(
                ls,
                self.last_stick_dir,
                self.config.left_stick.activation_threshold,
                self.config.left_stick.release_threshold,
            )
        } else {
            Direction::None
        };
        self.last_stick_dir = stick_dir;
        let stick_mag = ls.length().clamp(0.0, 1.0);
        let (stick_fired_dir, stick_repeat_count) =
            self.stick_repeat.update_cardinal(stick_dir, safe_dt, stick_mag);
        if stick_dir != Direction::None {
            actions.insert(NavInputFlags::LSTICK_ACTIVE);
        }

        // 7. Shoulder focus cycling (L1/R1 & Tab/Shift+Tab). Suppress while
        //    LB+RB chord is held simultaneously so it opens windowing cleanly.
        let lb_rb_both = use_pad && self.gamepad.is_chord_down(GamepadButton::L1, GamepadButton::R1);
        let kb_tab_pressed = use_kb && kb_in.tab && !self.prev_kb.tab && !kb_in.ctrl;
        let prev_down = (use_pad && !lb_rb_both && self.gamepad.is_down(GamepadButton::L1))
            || (use_kb && kb_in.tab && kb_in.shift && !kb_in.ctrl);
        let next_down = (use_pad && !lb_rb_both && self.gamepad.is_down(GamepadButton::R1))
            || (use_kb && kb_in.tab && !kb_in.shift && !kb_in.ctrl);
        let mut focus_prev_repeats =
            self.shoulder_prev_repeat
                .update(prev_down, safe_dt, 1.0, &self.config.shoulder_repeat);
        let mut focus_next_repeats =
            self.shoulder_next_repeat
                .update(next_down, safe_dt, 1.0, &self.config.shoulder_repeat);
        if kb_tab_pressed && kb_in.shift && focus_prev_repeats == 0 {
            focus_prev_repeats = 1;
        } else if kb_tab_pressed && !kb_in.shift && focus_next_repeats == 0 {
            focus_next_repeats = 1;
        }

        // 8. Menu tap vs hold-to-windowing (`FaceLeft` / X / Square).
        let menu_down = use_pad && self.gamepad.is_down(GamepadButton::FaceLeft);
        let menu_released = use_pad && self.gamepad.is_released(GamepadButton::FaceLeft);
        let mut menu_tapped = false;
        let mut menu_hold_triggered = false;
        if menu_down {
            self.menu_hold_time += safe_dt;
            let hold_thresh =
                finite_or(self.config.menu_hold_to_windowing, NAV_MENU_HOLD_TO_WINDOWING_DEFAULT)
                    .max(0.05);
            if !self.menu_hold_consumed && self.menu_hold_time >= hold_thresh {
                self.menu_hold_consumed = true;
                menu_hold_triggered = true;
            }
        } else {
            if menu_released && !self.menu_hold_consumed {
                menu_tapped = true;
            }
            self.menu_hold_time = 0.0;
            self.menu_hold_consumed = false;
        }

        // 9. Windowing chord controller (`LB+RB`, `FaceLeft` hold, `Ctrl+Tab`).
        let pad_ref = if use_pad {
            self.gamepad
        } else {
            GamepadState::disconnected()
        };
        let windowing_action = self.windowing.update(
            &pad_ref,
            &kb_in,
            ls,
            rs,
            dpad_fired_dir,
            focus_prev_repeats > 0,
            focus_next_repeats > 0,
            menu_hold_triggered,
            self.config.windowing_hold_delay,
            self.config.windowing_move_speed,
            self.config.windowing_resize_speed,
            safe_dt,
        );
        let windowing_active = self.windowing.active;
        if windowing_active || windowing_action != WindowingAction::None {
            actions.insert(NavInputFlags::WINDOWING);
        }

        // 10. Resolve primary move output (suppress while windowing consumes input).
        let (move_dir, move_repeat_count, move_from_analog) = if windowing_active {
            (Direction::None, 0, false)
        } else if dpad_repeat_count > 0 {
            (dpad_fired_dir, dpad_repeat_count, false)
        } else if stick_repeat_count > 0 {
            (stick_fired_dir, stick_repeat_count, true)
        } else {
            (Direction::None, 0, false)
        };

        match move_dir {
            Direction::Left => actions.insert(NavInputFlags::MOVE_LEFT),
            Direction::Right => actions.insert(NavInputFlags::MOVE_RIGHT),
            Direction::Up => actions.insert(NavInputFlags::MOVE_UP),
            Direction::Down => actions.insert(NavInputFlags::MOVE_DOWN),
            Direction::None => {}
        }

        // 11. Activate / Cancel / Input / Menu semantic actions.
        let kb_enter_pressed = use_kb && kb_in.enter && !self.prev_kb.enter;
        let kb_space_pressed = use_kb && kb_in.space && !self.prev_kb.space;
        let kb_escape_pressed = use_kb && kb_in.escape && !self.prev_kb.escape;
        let kb_escape_released = use_kb && !kb_in.escape && self.prev_kb.escape;
        let kb_activate_down = use_kb && (kb_in.enter || kb_in.space);
        let kb_activate_was_down = use_kb && (self.prev_kb.enter || self.prev_kb.space);

        let raw_activate_down =
            (use_pad && self.gamepad.is_down(GamepadButton::FaceDown)) || kb_activate_down;
        let raw_activate_pressed =
            (use_pad && self.gamepad.is_pressed(GamepadButton::FaceDown))
                || kb_enter_pressed
                || kb_space_pressed;
        let raw_activate_released =
            (use_pad && self.gamepad.is_released(GamepadButton::FaceDown))
                || (!kb_activate_down && kb_activate_was_down);

        // Suppress widget activation on the same frame windowing commits/cancels.
        let suppress_buttons = windowing_active
            || matches!(
                windowing_action,
                WindowingAction::Committed | WindowingAction::Cancelled
            );

        let activate_held = !suppress_buttons && raw_activate_down;
        let activate_pressed = !suppress_buttons && raw_activate_pressed;
        let activate_released = !suppress_buttons && raw_activate_released;
        let activate_repeat_count = self.activate_repeat.update(
            activate_held,
            safe_dt,
            1.0,
            &self.config.activate_repeat,
        );
        let input_pressed =
            !suppress_buttons && use_pad && self.gamepad.is_pressed(GamepadButton::FaceUp);
        let cancel_pressed = !suppress_buttons
            && ((use_pad && self.gamepad.is_pressed(GamepadButton::FaceRight)) || kb_escape_pressed);
        let cancel_released = !suppress_buttons
            && ((use_pad && self.gamepad.is_released(GamepadButton::FaceRight))
                || kb_escape_released);

        if suppress_buttons {
            focus_prev_repeats = 0;
            focus_next_repeats = 0;
        }

        let activate_kind = if input_pressed {
            NavActivateKind::Input
        } else if activate_pressed {
            NavActivateKind::Activate
        } else if activate_repeat_count > 0 {
            NavActivateKind::Repeat
        } else {
            NavActivateKind::None
        };

        if activate_pressed || activate_repeat_count > 0 {
            actions.insert(NavInputFlags::ACTIVATE);
        }
        if cancel_pressed {
            actions.insert(NavInputFlags::CANCEL);
        }
        if input_pressed {
            actions.insert(NavInputFlags::INPUT);
        }
        if menu_tapped && !windowing_active {
            actions.insert(NavInputFlags::MENU);
        }
        if focus_prev_repeats > 0 {
            actions.insert(NavInputFlags::FOCUS_PREV);
        }
        if focus_next_repeats > 0 {
            actions.insert(NavInputFlags::FOCUS_NEXT);
        }
        if use_pad && self.gamepad.is_pressed(GamepadButton::Start) {
            actions.insert(NavInputFlags::START);
        }
        if use_pad && self.gamepad.is_pressed(GamepadButton::Back) {
            actions.insert(NavInputFlags::BACK);
        }
        if use_kb && kb_in.page_up && !self.prev_kb.page_up {
            actions.insert(NavInputFlags::PAGE_UP);
        }
        if use_kb && kb_in.page_down && !self.prev_kb.page_down {
            actions.insert(NavInputFlags::PAGE_DOWN);
        }
        if use_kb && kb_in.home && !self.prev_kb.home {
            actions.insert(NavInputFlags::HOME);
        }
        if use_kb && kb_in.end && !self.prev_kb.end {
            actions.insert(NavInputFlags::END);
        }

        // 12. Right-stick scrolling (suppressed while windowing resize layer owns it).
        let scroll_speed = finite_or(self.config.scroll_speed, NAV_SCROLL_SPEED_DEFAULT).max(0.0);
        let (scroll_rate, scroll_delta) = if !windowing_active && rs.length_sqr() > 1e-4 {
            actions.insert(NavInputFlags::RSTICK_SCROLL);
            let r = Vec2::new(rs.x * scroll_speed * tweak_scale, rs.y * scroll_speed * tweak_scale);
            (r, Vec2::new(r.x * safe_dt, r.y * safe_dt))
        } else {
            (Vec2::ZERO, Vec2::ZERO)
        };

        // 13. Update active input source and nav-cursor visibility.
        let pad_had_input = use_pad
            && (self.gamepad.any_button_pressed()
                || self.gamepad.dpad_direction() != Direction::None
                || stick_dir != Direction::None
                || rs.length_sqr() > 1e-4
                || cursor_delta.length_sqr() > 1e-6);
        let kb_had_input = use_kb && kb_in.any_nav_key();

        if pad_had_input {
            self.active_source = NavInputSource::Gamepad;
            self.nav_cursor_visible = !self.config.virtual_cursor.enabled;
            self.nav_highlight_active = !self.config.virtual_cursor.enabled;
        } else if kb_had_input {
            self.active_source = NavInputSource::Keyboard;
            self.nav_cursor_visible = true;
            self.nav_highlight_active = true;
        }

        let any_nav_input = !actions.is_empty()
            || move_repeat_count > 0
            || cursor_delta.length_sqr() > 1e-6
            || scroll_delta.length_sqr() > 1e-6;

        self.prev_kb = kb_in;

        let frame = NavActionFrame {
            active_source: self.active_source,
            actions,
            move_dir,
            move_repeat_count,
            move_from_analog: move_from_analog,
            left_stick: ls,
            right_stick: rs,
            scroll_rate,
            scroll_delta,
            tweak_scale,
            left_trigger: lt,
            right_trigger: rt,
            activate_pressed,
            activate_held,
            activate_released,
            activate_repeat_count,
            activate_kind,
            cancel_pressed,
            cancel_released,
            input_pressed,
            menu_tapped: menu_tapped && !windowing_active,
            menu_held: menu_down,
            focus_prev_repeats,
            focus_next_repeats,
            windowing_action,
            windowing_active,
            cursor_delta,
            cursor_pixel_delta: self.virtual_cursor.last_pixel_delta,
            cursor_pos: self.virtual_cursor.position,
            virtual_cursor_enabled: self.config.virtual_cursor.enabled,
            nav_cursor_visible: self.nav_cursor_visible,
            nav_highlight_active: self.nav_highlight_active,
            any_nav_input,
        };
        self.last_frame = frame;
        frame
    }

    /// Returns a compact diagnostic snapshot of current controller state.
    pub fn diagnostics(&self) -> NavDiagnostics {
        let dpad_idx = direction_slot_index(self.dpad_repeat.active_direction);
        let stick_idx = direction_slot_index(self.stick_repeat.active_direction);
        NavDiagnostics {
            frame_count: self.frame_count,
            active_source: self.active_source,
            gamepad_connected: self.gamepad.connected,
            buttons_down_count: self.gamepad.buttons.count(),
            left_stick_mag: self.processed_left_stick.length(),
            right_stick_mag: self.processed_right_stick.length(),
            dpad_accel_progress: match dpad_idx {
                Some(i) => self.dpad_repeat.slots[i].accel_progress(&self.config.dpad_repeat),
                None => 0.0,
            },
            stick_accel_progress: match stick_idx {
                Some(i) => self.stick_repeat.slots[i].accel_progress(&self.config.stick_repeat),
                None => 0.0,
            },
            cursor_speed_ratio: self.virtual_cursor.speed_ratio(&self.config.virtual_cursor),
            windowing_active: self.windowing.active,
            windowing_move_layer: self.windowing.move_resize_layer,
            virtual_cursor_enabled: self.config.virtual_cursor.enabled,
            nav_cursor_visible: self.nav_cursor_visible,
        }
    }
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    fn vec_approx_eq(a: Vec2, b: Vec2, tol: f32) -> bool {
        approx_eq(a.x, b.x, tol) && approx_eq(a.y, b.y, tol)
    }

    // -- GamepadButton & Mask ------------------------------------------------

    #[test]
    fn gamepad_button_roundtrip_and_labels() {
        assert_eq!(GamepadButton::ALL.len(), GamepadButton::COUNT);
        for (i, &btn) in GamepadButton::ALL.iter().enumerate() {
            assert_eq!(btn.index(), i);
            assert_eq!(GamepadButton::from_index(i), Some(btn));
            assert!(!btn.name().is_empty());
            assert!(!btn.xbox_label().is_empty());
            assert!(!btn.playstation_label().is_empty());
            assert_eq!(format!("{btn}"), btn.name());
            assert!(btn.mask().has_button(btn));
            assert_eq!(btn.mask().count(), 1);
        }
        assert_eq!(GamepadButton::from_index(GamepadButton::COUNT), None);
        assert_eq!(GamepadButton::from_index(999), None);
    }

    #[test]
    fn gamepad_button_categories_and_directions() {
        assert!(GamepadButton::DpadLeft.is_dpad());
        assert!(GamepadButton::DpadRight.is_dpad());
        assert!(GamepadButton::DpadUp.is_dpad());
        assert!(GamepadButton::DpadDown.is_dpad());
        assert!(!GamepadButton::FaceDown.is_dpad());

        assert!(GamepadButton::FaceLeft.is_face());
        assert!(GamepadButton::FaceRight.is_face());
        assert!(GamepadButton::FaceUp.is_face());
        assert!(GamepadButton::FaceDown.is_face());
        assert!(!GamepadButton::L1.is_face());

        assert!(GamepadButton::L1.is_bumper() && GamepadButton::R1.is_bumper());
        assert!(GamepadButton::L2.is_trigger() && GamepadButton::R2.is_trigger());
        assert!(GamepadButton::L3.is_stick_click() && GamepadButton::R3.is_stick_click());

        for dir in [
            Direction::Left,
            Direction::Right,
            Direction::Up,
            Direction::Down,
        ] {
            let btn = GamepadButton::from_direction(dir).unwrap();
            assert_eq!(btn.to_direction(), dir);
        }
        assert_eq!(GamepadButton::from_direction(Direction::None), None);
        assert_eq!(GamepadButton::FaceDown.to_direction(), Direction::None);
    }

    #[test]
    fn gamepad_axis_roundtrip() {
        for idx in 0..GamepadAxis::COUNT {
            let axis = GamepadAxis::from_index(idx).unwrap();
            assert_eq!(axis.index(), idx);
        }
        assert_eq!(GamepadAxis::from_index(6), None);
        assert!(GamepadAxis::LeftTrigger.is_trigger());
        assert!(GamepadAxis::RightTrigger.is_trigger());
        assert!(!GamepadAxis::LeftStickX.is_trigger());
    }

    #[test]
    fn button_mask_aggregates() {
        let m = GamepadButtonMask::DPAD_ALL | GamepadButtonMask::FACE_ALL;
        assert_eq!(m.count(), 8);
        assert!(m.contains(GamepadButtonMask::DPAD_ALL));
        assert!(m.has_button(GamepadButton::FaceDown));
        assert!(!m.has_button(GamepadButton::L1));
        assert_eq!(GamepadButtonMask::ALL.count(), 16);
    }

    // -- Radial & axial deadzones --------------------------------------------

    #[test]
    fn radial_deadzone_zeroes_inside_and_preserves_angle() {
        assert_eq!(apply_radial_deadzone(Vec2::ZERO, 0.2, 0.95), Vec2::ZERO);
        assert_eq!(
            apply_radial_deadzone(Vec2::new(0.1, 0.1), 0.2, 0.95),
            Vec2::ZERO
        );
        assert_eq!(
            apply_radial_deadzone(Vec2::new(0.2, 0.0), 0.2, 0.95),
            Vec2::ZERO
        );

        // Midpoint between inner=0.2 and outer=1.0 is 0.6 -> remaps to 0.5.
        let r = apply_radial_deadzone(Vec2::new(0.6, 0.0), 0.2, 1.0);
        assert!(vec_approx_eq(r, Vec2::new(0.5, 0.0), EPS));

        // Diagonal preserves 45-degree unit angle and exact rescaled length.
        let inv = core::f32::consts::FRAC_1_SQRT_2;
        let d = apply_radial_deadzone(Vec2::new(0.6 * inv, 0.6 * inv), 0.2, 1.0);
        assert!(approx_eq(d.length(), 0.5, EPS));
        assert!(approx_eq(d.x, d.y, EPS));

        // Outer saturation clamps length to 1.0.
        let sat = apply_radial_deadzone(Vec2::new(0.98, 0.5), 0.2, 0.95);
        assert!(approx_eq(sat.length(), 1.0, EPS));
    }

    #[test]
    fn radial_deadzone_handles_degenerate_and_nan_inputs() {
        assert_eq!(
            apply_radial_deadzone(Vec2::new(f32::NAN, 0.5), 0.2, 0.95),
            Vec2::new(0.0, 0.4)
        );
        assert_eq!(
            apply_radial_deadzone(Vec2::new(f32::INFINITY, f32::NEG_INFINITY), 0.2, 0.95),
            Vec2::ZERO
        );
        // outer == inner acts as a step function beyond inner.
        let step = apply_radial_deadzone(Vec2::new(0.5, 0.0), 0.4, 0.4);
        assert!(vec_approx_eq(step, Vec2::new(1.0, 0.0), EPS));
        assert_eq!(
            apply_radial_deadzone(Vec2::new(0.3, 0.0), 0.4, 0.4),
            Vec2::ZERO
        );
    }

    #[test]
    fn axial_deadzone_snaps_small_off_axis_to_zero() {
        let out = apply_axial_deadzone(Vec2::new(0.6, 0.1), 0.2, 1.0);
        assert!(approx_eq(out.x, 0.5, EPS));
        assert_eq!(out.y, 0.0);

        let neg = apply_axial_deadzone(Vec2::new(-1.0, -0.6), 0.2, 1.0);
        assert!(approx_eq(neg.x, -1.0, EPS));
        assert!(approx_eq(neg.y, -0.5, EPS));
    }

    #[test]
    fn hybrid_deadzone_blends_radial_and_axial() {
        let input = Vec2::new(0.6, 0.1);
        let mut cfg = StickConfig::default_nav();
        cfg.inner_deadzone = 0.2;
        cfg.outer_deadzone = 1.0;

        cfg.mode = DeadzoneMode::Hybrid { axial_bias: 0.0 };
        let r0 = apply_deadzone(input, &cfg);
        assert!(vec_approx_eq(r0, apply_radial_deadzone(input, 0.2, 1.0), EPS));

        cfg.mode = DeadzoneMode::Hybrid { axial_bias: 1.0 };
        let r1 = apply_deadzone(input, &cfg);
        assert!(vec_approx_eq(r1, apply_axial_deadzone(input, 0.2, 1.0), EPS));

        cfg.mode = DeadzoneMode::Hybrid { axial_bias: 0.5 };
        let rm = apply_deadzone(input, &cfg);
        assert!(approx_eq(rm.y, 0.5 * r0.y, EPS));
    }

    // -- Response curves -----------------------------------------------------

    #[test]
    fn response_curves_anchor_endpoints_and_monotonic() {
        let curves = [
            ResponseCurve::Linear,
            ResponseCurve::Quadratic,
            ResponseCurve::Cubic,
            ResponseCurve::PowerDefault,
            ResponseCurve::Power(2.4),
            ResponseCurve::Power(0.6),
            ResponseCurve::CubicSmooth,
            ResponseCurve::HybridLinearPower {
                linear_blend: 0.3,
                exponent: 2.5,
            },
            ResponseCurve::Sigmoid { steepness: 8.0 },
            ResponseCurve::PiecewisePrecision {
                knee_in: 0.6,
                knee_out: 0.25,
            },
        ];

        for curve in curves {
            assert_eq!(apply_response_curve(0.0, curve), 0.0);
            assert_eq!(apply_response_curve(-0.5, curve), 0.0);
            assert_eq!(apply_response_curve(1.0, curve), 1.0);
            assert_eq!(apply_response_curve(1.5, curve), 1.0);
            assert_eq!(apply_response_curve(f32::NAN, curve), 0.0);

            let mut prev = 0.0;
            for step in 1..=20 {
                let x = step as f32 / 20.0;
                let y = apply_response_curve(x, curve);
                assert!(y >= prev - 1e-6, "non-monotonic curve {curve:?} at {x}: {y} < {prev}");
                assert!(y <= 1.0 + 1e-6);
                prev = y;
            }
        }
    }

    #[test]
    fn response_curve_exact_values() {
        assert!(approx_eq(apply_response_curve(0.5, ResponseCurve::Linear), 0.5, EPS));
        assert!(approx_eq(apply_response_curve(0.5, ResponseCurve::Quadratic), 0.25, EPS));
        assert!(approx_eq(apply_response_curve(0.5, ResponseCurve::Cubic), 0.125, EPS));
        assert!(approx_eq(apply_response_curve(0.5, ResponseCurve::CubicSmooth), 0.5, EPS));
        assert!(approx_eq(
            apply_response_curve(0.5, ResponseCurve::Sigmoid { steepness: 6.0 }),
            0.5,
            EPS
        ));
        let pw = ResponseCurve::PiecewisePrecision {
            knee_in: 0.6,
            knee_out: 0.3,
        };
        assert!(approx_eq(apply_response_curve(0.3, pw), 0.15, EPS));
        assert!(approx_eq(apply_response_curve(0.6, pw), 0.3, EPS));
        assert!(approx_eq(apply_response_curve(0.8, pw), 0.65, EPS));
    }

    #[test]
    fn process_stick_applies_invert_sensitivity_and_clamp() {
        let mut cfg = StickConfig::default_nav();
        cfg.inner_deadzone = 0.0;
        cfg.outer_deadzone = 1.0;
        cfg.curve = ResponseCurve::Linear;
        cfg.invert_x = true;
        cfg.invert_y = true;
        cfg.sensitivity = Vec2::new(2.0, 0.5);

        let out = process_stick(Vec2::new(0.5, -0.5), &cfg);
        assert!(vec_approx_eq(out, Vec2::new(-1.0, 0.25), EPS));
    }

    #[test]
    fn trigger_normalization_and_curve() {
        assert_eq!(normalize_trigger(0.02, 0.05, 0.95), 0.0);
        assert_eq!(normalize_trigger(0.98, 0.05, 0.95), 1.0);
        assert!(approx_eq(normalize_trigger(0.50, 0.05, 0.95), 0.5, EPS));
        assert!(approx_eq(
            apply_trigger_curve(0.50, 0.05, 0.95, ResponseCurve::Quadratic),
            0.25,
            EPS
        ));
    }

    // -- Stick-to-direction hysteresis ---------------------------------------

    #[test]
    fn stick_hysteresis_prevents_chatter_between_thresholds() {
        let act = 0.35;
        let rel = 0.25;

        // Below activation from neutral stays None.
        assert_eq!(
            stick_to_direction_hysteresis(Vec2::new(0.30, 0.0), Direction::None, act, rel),
            Direction::None
        );
        // Crossing activation engages Right.
        assert_eq!(
            stick_to_direction_hysteresis(Vec2::new(0.40, 0.0), Direction::None, act, rel),
            Direction::Right
        );
        // Dropping into hysteresis band [0.25, 0.35] holds Right.
        assert_eq!(
            stick_to_direction_hysteresis(Vec2::new(0.28, 0.0), Direction::Right, act, rel),
            Direction::Right
        );
        // Dropping below release returns None.
        assert_eq!(
            stick_to_direction_hysteresis(Vec2::new(0.20, 0.0), Direction::Right, act, rel),
            Direction::None
        );
        // Strong perpendicular deflection switches directly.
        assert_eq!(
            stick_to_direction_hysteresis(Vec2::new(0.30, 0.60), Direction::Right, act, rel),
            Direction::Down
        );
    }

    // -- GamepadState edge detection & Schmitt triggers ----------------------

    #[test]
    fn gamepad_state_edges_hold_time_and_chords() {
        let mut pad = GamepadState::new();
        pad.begin_frame(0.016);
        pad.set_button(GamepadButton::FaceDown, true);
        assert!(pad.is_down(GamepadButton::FaceDown));
        assert!(pad.is_pressed(GamepadButton::FaceDown));
        assert!(!pad.is_released(GamepadButton::FaceDown));

        pad.begin_frame(0.10);
        assert!(pad.is_down(GamepadButton::FaceDown));
        assert!(!pad.is_pressed(GamepadButton::FaceDown));
        assert!(approx_eq(pad.hold_time(GamepadButton::FaceDown), 0.10, EPS));

        pad.set_button(GamepadButton::FaceDown, false);
        assert!(pad.is_released(GamepadButton::FaceDown));
        assert_eq!(pad.hold_time(GamepadButton::FaceDown), 0.0);

        // Chord detection (LB + RB).
        pad.begin_frame(0.016);
        pad.set_button(GamepadButton::L1, true);
        assert!(!pad.is_chord_down(GamepadButton::L1, GamepadButton::R1));
        pad.begin_frame(0.016);
        pad.set_button(GamepadButton::R1, true);
        assert!(pad.is_chord_down(GamepadButton::L1, GamepadButton::R1));
        assert!(pad.is_chord_pressed(GamepadButton::L1, GamepadButton::R1));
        pad.begin_frame(0.016);
        assert!(!pad.is_chord_pressed(GamepadButton::L1, GamepadButton::R1));
        pad.set_button(GamepadButton::L1, false);
        assert!(pad.is_chord_released(GamepadButton::L1, GamepadButton::R1));
    }

    #[test]
    fn gamepad_trigger_schmitt_hysteresis() {
        let mut pad = GamepadState::new();
        pad.begin_frame(0.016);
        pad.set_left_trigger(0.45); // below press threshold 0.50
        assert!(!pad.is_down(GamepadButton::L2));

        pad.begin_frame(0.016);
        pad.set_left_trigger(0.55); // crosses press threshold
        assert!(pad.is_down(GamepadButton::L2));
        assert!(pad.is_pressed(GamepadButton::L2));

        pad.begin_frame(0.016);
        pad.set_left_trigger(0.40); // between release 0.35 and press 0.50 -> stays held
        assert!(pad.is_down(GamepadButton::L2));

        pad.begin_frame(0.016);
        pad.set_left_trigger(0.30); // drops below release threshold -> released
        assert!(!pad.is_down(GamepadButton::L2));
        assert!(pad.is_released(GamepadButton::L2));
    }

    #[test]
    fn gamepad_dpad_opposing_cancel_and_newest_wins() {
        let mut pad = GamepadState::new();
        pad.begin_frame(0.016);
        pad.set_button(GamepadButton::DpadLeft, true);
        pad.set_button(GamepadButton::DpadRight, true);
        assert_eq!(pad.dpad_direction(), Direction::None);
        assert_eq!(pad.dpad_vector(), Vec2::ZERO);

        pad.begin_frame(0.10);
        pad.set_button(GamepadButton::DpadRight, false);
        assert_eq!(pad.dpad_direction(), Direction::Left);

        // Press Up more recently while holding Left -> newest wins.
        pad.begin_frame(0.10);
        pad.set_button(GamepadButton::DpadUp, true);
        assert_eq!(pad.dpad_direction(), Direction::Up);
    }

    #[test]
    fn disconnected_gamepad_clears_and_reports_inactive() {
        let mut pad = GamepadState::new();
        pad.set_button(GamepadButton::FaceDown, true);
        pad.set_left_stick(Vec2::new(0.9, 0.0));
        pad.connected = false;
        pad.begin_frame(0.016);
        assert!(!pad.any_button_down());
        assert!(!pad.any_activity(0.1));
        assert_eq!(pad.left_stick, Vec2::ZERO);
    }

    // -- Typematic repeat & acceleration -------------------------------------

    #[test]
    fn calc_typematic_repeat_amount_matches_imgui() {
        assert_eq!(calc_typematic_repeat_amount(-1.0, 0.0, 0.275, 0.05), 0);
        assert_eq!(calc_typematic_repeat_amount(0.0, 0.016, 0.275, 0.05), 1);
        assert_eq!(calc_typematic_repeat_amount(0.25, 0.28, 0.275, 0.05), 1);
        assert_eq!(calc_typematic_repeat_amount(0.28, 0.30, 0.275, 0.05), 0);
        assert_eq!(calc_typematic_repeat_amount(0.28, 0.38, 0.275, 0.05), 2);
        assert_eq!(calc_typematic_repeat_amount(0.30, 0.40, 0.275, 0.0), 0);
    }

    #[test]
    fn dpad_repeat_fires_delay_then_accelerates() {
        let cfg = TypematicConfig {
            initial_delay: 0.25,
            base_rate: 0.10,
            accel_enabled: true,
            accel_start_delay: 0.50,
            accel_duration: 1.00,
            min_rate: 0.02,
            analog_rate_scaling: true,
            min_analog_speed_scale: 0.50,
            max_burst: 16,
        };
        let mut tracker = DpadRepeatTracker::new(cfg);

        // Initial rising edge fires once.
        let (d, n) = tracker.update_cardinal(Direction::Down, 0.016, 1.0);
        assert_eq!((d, n), (Direction::Down, 1));

        // Before initial_delay -> no repeats.
        let (_, n) = tracker.update_cardinal(Direction::Down, 0.20, 1.0);
        assert_eq!(n, 0);

        // Crossing initial_delay -> emits repeat.
        let (d, n) = tracker.update_cardinal(Direction::Down, 0.06, 1.0);
        assert_eq!((d, n), (Direction::Down, 1));
        assert!(!tracker.is_accelerating(Direction::Down));

        let base_interval = tracker.current_interval(Direction::Down);
        assert!(approx_eq(base_interval, 0.10, EPS));

        // Hold past accel_start_delay + accel_duration -> faster repeat interval.
        let mut total_fires = 0u32;
        for _ in 0..80 {
            let (_, fires) = tracker.update_cardinal(Direction::Down, 0.02, 1.0);
            total_fires += fires;
        }
        assert!(tracker.is_accelerating(Direction::Down));
        assert!(tracker.current_interval(Direction::Down) < base_interval);
        assert!(approx_eq(tracker.current_interval(Direction::Down), 0.02, 0.005));
        assert!(total_fires > 20);

        // Releasing resets hold and acceleration state.
        let (d, n) = tracker.update_cardinal(Direction::None, 0.016, 0.0);
        assert_eq!((d, n), (Direction::None, 0));
        assert_eq!(tracker.hold_time(Direction::Down), 0.0);
        assert!(!tracker.is_accelerating(Direction::Down));
    }

    #[test]
    fn analog_repeat_rate_scales_with_tilt_magnitude() {
        let cfg = TypematicConfig::accelerated_default();
        let slow = calc_effective_repeat_rate(0.3, 0.0, &cfg);
        let fast = calc_effective_repeat_rate(0.3, 1.0, &cfg);
        assert!(slow > fast * 2.0);
    }

    #[test]
    fn repeat_slot_burst_cap_prevents_runaway() {
        let cfg = TypematicConfig {
            initial_delay: 0.1,
            base_rate: 0.01,
            accel_enabled: false,
            max_burst: 5,
            ..TypematicConfig::imgui_default()
        };
        let mut slot = RepeatSlot::new();
        assert_eq!(slot.update(true, 0.016, 1.0, &cfg), 1);
        // Huge hitch (10 seconds) should cap at max_burst = 5.
        assert_eq!(slot.update(true, 10.0, 1.0, &cfg), 5);
        // Next normal frame should not replay old backlog.
        assert!(slot.update(true, 0.005, 1.0, &cfg) <= 1);
    }

    // -- Virtual cursor ------------------------------------------------------

    #[test]
    fn virtual_cursor_accelerates_decelerates_and_scales_modifiers() {
        let mut cfg = VirtualCursorConfig::new();
        cfg.enabled = true;
        cfg.smoothing_tau = 0.0; // instant velocity for exact checks
        cfg.base_speed = 200.0;
        cfg.max_speed = 800.0;
        cfg.acceleration = 600.0;
        cfg.deceleration = 2000.0;
        cfg.accel_delay = 0.10;
        cfg.slow_scale = 0.25;
        cfg.fast_scale = 2.0;

        let mut cursor = VirtualCursorState::new(Vec2::new(100.0, 100.0));

        // First 0.10s moves at base speed (200 px/s -> 20 px).
        let d1 = cursor.update(Vec2::new(1.0, 0.0), false, false, 0.10, &cfg);
        assert!(vec_approx_eq(d1, Vec2::new(20.0, 0.0), 0.1));

        // Hold for another 0.50s accelerates past base speed.
        for _ in 0..5 {
            cursor.update(Vec2::new(1.0, 0.0), false, false, 0.10, &cfg);
        }
        assert!(cursor.current_speed > cfg.base_speed);
        assert!(cursor.speed_ratio(&cfg) > 0.0);

        // Slow modifier reduces velocity to 25%.
        let full_speed = cursor.current_speed;
        let ds = cursor.update(Vec2::new(1.0, 0.0), true, false, 0.01, &cfg);
        assert!(ds.x < full_speed * 0.01 * 0.35);

        // Fast modifier increases velocity.
        let df = cursor.update(Vec2::new(1.0, 0.0), false, true, 0.01, &cfg);
        assert!(df.x > full_speed * 0.01 * 1.5);

        // Releasing stick decelerates to zero cleanly.
        for _ in 0..10 {
            cursor.update(Vec2::ZERO, false, false, 0.10, &cfg);
        }
        assert_eq!(cursor.velocity, Vec2::ZERO);
        assert_eq!(cursor.current_speed, cfg.base_speed);
    }

    #[test]
    fn virtual_cursor_bounds_clamp_wrap_and_subpixel_accum() {
        let mut cfg = VirtualCursorConfig::new();
        cfg.enabled = true;
        cfg.smoothing_tau = 0.0;
        cfg.base_speed = 100.0;
        cfg.max_speed = 100.0;
        cfg.bounds_min = Some(Vec2::new(0.0, 0.0));
        cfg.bounds_max = Some(Vec2::new(200.0, 100.0));
        cfg.wrap_bounds = false;

        let mut cursor = VirtualCursorState::new(Vec2::new(195.0, 50.0));
        cursor.update(Vec2::new(1.0, 0.0), false, false, 0.20, &cfg);
        assert!(vec_approx_eq(cursor.position, Vec2::new(200.0, 50.0), EPS));

        // Wrap mode loops back around min edge.
        cfg.wrap_bounds = true;
        cursor.set_position(Vec2::new(195.0, 50.0));
        cursor.update(Vec2::new(1.0, 0.0), false, false, 0.20, &cfg);
        assert!(approx_eq(cursor.position.x, 15.0, EPS));

        // Subpixel accumulation accumulates 0.4 px across 3 frames -> 1.0 px emitted.
        cfg.wrap_bounds = false;
        cfg.bounds_min = None;
        cfg.bounds_max = None;
        cfg.base_speed = 40.0;
        cfg.max_speed = 40.0;
        cursor.set_position(Vec2::ZERO);
        let d1 = cursor.update(Vec2::new(1.0, 0.0), false, false, 0.01, &cfg);
        assert!(approx_eq(d1.x, 0.4, EPS));
        assert_eq!(cursor.last_pixel_delta.x, 0.0);
        cursor.update(Vec2::new(1.0, 0.0), false, false, 0.01, &cfg);
        assert_eq!(cursor.last_pixel_delta.x, 0.0);
        cursor.update(Vec2::new(1.0, 0.0), false, false, 0.01, &cfg);
        assert_eq!(cursor.last_pixel_delta.x, 1.0);
    }

    // -- GamepadNavState end-to-end ------------------------------------------

    #[test]
    fn nav_state_lb_rb_windowing_cycle_layer_and_commit() {
        let mut nav = GamepadNavState::with_default_config();

        // Engage LB + RB simultaneously -> starts windowing.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::L1, true);
        nav.gamepad.set_button(GamepadButton::R1, true);
        let f = nav.update(0.016);
        assert_eq!(f.windowing_action, WindowingAction::Started);
        assert!(f.windowing_active);
        assert!(f.actions.contains(NavInputFlags::WINDOWING));
        assert_eq!(f.focus_prev_repeats, 0);
        assert_eq!(f.focus_next_repeats, 0);

        // Press D-pad Right to cycle next window (move_dir suppressed during windowing).
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::DpadRight, true);
        let f = nav.update(0.016);
        assert_eq!(f.windowing_action, WindowingAction::CycledNext);
        assert_eq!(f.move_dir, Direction::None);

        // Toggle move/resize layer via FaceUp (Y/Triangle).
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::DpadRight, false);
        nav.gamepad.set_button(GamepadButton::FaceUp, true);
        let f = nav.update(0.016);
        assert_eq!(f.windowing_action, WindowingAction::ToggledLayer(true));

        // Move window with left stick while in move layer.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceUp, false);
        nav.gamepad.set_left_stick(Vec2::new(1.0, 0.0));
        let f = nav.update(0.016);
        match f.windowing_action {
            WindowingAction::MoveWindow(d) => assert!(d.x > 0.0 && approx_eq(d.y, 0.0, EPS)),
            other => panic!("expected MoveWindow, got {other:?}"),
        }

        // Resize window with right stick when left stick is neutral.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_left_stick(Vec2::ZERO);
        nav.gamepad.set_right_stick(Vec2::new(0.0, 1.0));
        let f = nav.update(0.016);
        match f.windowing_action {
            WindowingAction::ResizeWindow(d) => assert!(d.y > 0.0),
            other => panic!("expected ResizeWindow, got {other:?}"),
        }

        // Commit via FaceDown (A/Cross); activation suppressed on commit frame.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_right_stick(Vec2::ZERO);
        nav.gamepad.set_button(GamepadButton::FaceDown, true);
        let f = nav.update(0.016);
        assert_eq!(f.windowing_action, WindowingAction::Committed);
        assert!(!f.windowing_active);
        assert!(!f.activate_pressed);
    }

    #[test]
    fn nav_state_menu_tap_vs_hold_windowing_and_cancel() {
        let mut nav = GamepadNavState::with_default_config();

        // Short tap of FaceLeft emits menu_tapped on release without windowing.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceLeft, true);
        let f1 = nav.update(0.05);
        assert!(!f1.windowing_active);
        assert!(!f1.menu_tapped);

        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceLeft, false);
        let f2 = nav.update(0.016);
        assert!(f2.menu_tapped);
        assert!(f2.actions.contains(NavInputFlags::MENU));
        assert!(!f2.windowing_active);

        // Long hold of FaceLeft enters windowing, then FaceRight cancels.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceLeft, true);
        let f3 = nav.update(0.30);
        assert_eq!(f3.windowing_action, WindowingAction::Started);
        assert!(f3.windowing_active);

        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceRight, true);
        let f4 = nav.update(0.016);
        assert_eq!(f4.windowing_action, WindowingAction::Cancelled);
        assert!(!f4.windowing_active);
        assert!(!f4.cancel_pressed);

        // Release consumed FaceLeft -> must NOT trigger menu tap.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceRight, false);
        nav.gamepad.set_button(GamepadButton::FaceLeft, false);
        let f5 = nav.update(0.016);
        assert!(!f5.menu_tapped);
    }

    #[test]
    fn nav_state_actions_tweak_scroll_and_mouse_override() {
        let mut nav = GamepadNavState::with_default_config();

        // FaceUp triggers Input activation; R2 applies fast tweak scale.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceUp, true);
        nav.gamepad.set_right_trigger(0.90);
        nav.gamepad.set_right_stick(Vec2::new(0.0, 1.0));
        let f = nav.update(0.016);
        assert!(f.input_pressed);
        assert_eq!(f.activate_kind, NavActivateKind::Input);
        assert!(f.actions.contains(NavInputFlags::INPUT | NavInputFlags::TWEAK_FAST | NavInputFlags::RSTICK_SCROLL));
        assert!(approx_eq(f.tweak_scale, nav.config.tweak_fast_scale, EPS));
        assert!(f.scroll_delta.y > 0.0);
        assert_eq!(f.active_source, NavInputSource::Gamepad);
        assert!(f.nav_cursor_visible);

        // Mouse takeover hides nav cursor and changes active source.
        nav.notify_mouse_activity();
        assert_eq!(nav.active_source, NavInputSource::Mouse);
        assert!(!nav.nav_cursor_visible);
        assert!(!nav.nav_highlight_active);

        // L3 toggles virtual cursor on.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::FaceUp, false);
        nav.gamepad.set_right_trigger(0.0);
        nav.gamepad.set_right_stick(Vec2::ZERO);
        nav.gamepad.set_button(GamepadButton::L3, true);
        let f2 = nav.update(0.016);
        assert!(f2.virtual_cursor_enabled);
        assert!(f2.actions.contains(NavInputFlags::TOGGLE_VIRTUAL_CURSOR));
        assert!(!f2.nav_cursor_visible);

        // Left stick now drives virtual cursor instead of directional nav move.
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::L3, false);
        nav.gamepad.set_left_stick(Vec2::new(1.0, 0.0));
        let f3 = nav.update(0.05);
        assert_eq!(f3.move_dir, Direction::None);
        assert!(f3.cursor_delta.x > 0.0);
        assert!(f3.cursor_pos.x > 0.0);

        let diag = nav.diagnostics();
        assert_eq!(diag.frame_count, 3);
        assert!(diag.virtual_cursor_enabled);
        assert!(diag.gamepad_connected);
    }

    #[test]
    fn nav_state_keyboard_navigation_and_ctrl_tab_windowing() {
        let mut nav = GamepadNavState::with_default_config();
        let mut kb = KeyboardNavSnapshot::new();
        kb.down = true;
        kb.enter = true;

        let f1 = nav.update_with_keyboard(&kb, 0.016);
        assert_eq!(f1.active_source, NavInputSource::Keyboard);
        assert!(f1.nav_cursor_visible);
        assert_eq!(f1.move_dir, Direction::Down);
        assert_eq!(f1.move_repeat_count, 1);
        assert!(f1.activate_pressed);
        assert!(!f1.move_from_analog);

        // Keyboard Tab / Shift+Tab focus cycling.
        let mut kb2 = KeyboardNavSnapshot::new();
        kb2.tab = true;
        let f2 = nav.update_with_keyboard(&kb2, 0.016);
        assert_eq!(f2.focus_next_repeats, 1);
        assert!(f2.actions.contains(NavInputFlags::FOCUS_NEXT));

        // Ctrl+Tab opens windowing, releasing Ctrl commits.
        let mut kb3 = KeyboardNavSnapshot::new();
        kb3.ctrl = true;
        kb3.tab = true;
        let f3 = nav.update_with_keyboard(&kb3, 0.016);
        assert_eq!(f3.windowing_action, WindowingAction::Started);
        assert!(f3.windowing_active);

        let f4 = nav.update_with_keyboard(&KeyboardNavSnapshot::new(), 0.016);
        assert_eq!(f4.windowing_action, WindowingAction::Committed);
        assert!(!f4.windowing_active);
    }

    #[test]
    fn nav_state_reset_and_sanitize_safety() {
        let mut nav = GamepadNavState::with_default_config();
        nav.begin_gamepad_frame(0.016);
        nav.gamepad.set_button(GamepadButton::DpadRight, true);
        nav.gamepad.set_left_stick(Vec2::new(f32::NAN, 0.5));
        let f = nav.update(f32::NAN);
        assert!(f.left_stick.x.is_finite() && f.left_stick.y.is_finite());

        nav.reset();
        assert_eq!(nav.active_source, NavInputSource::None);
        assert!(!nav.nav_cursor_visible);
        assert!(!nav.windowing.active);
        assert_eq!(nav.gamepad.buttons, GamepadButtonMask::NONE);
        assert_eq!(nav.processed_left_stick, Vec2::ZERO);
    }

    #[test]
    fn direction_helpers_and_keyboard_from_closure() {
        assert_eq!(opposite_direction(Direction::Left), Direction::Right);
        assert_eq!(opposite_direction(Direction::Right), Direction::Left);
        assert_eq!(opposite_direction(Direction::Up), Direction::Down);
        assert_eq!(opposite_direction(Direction::Down), Direction::Up);
        assert_eq!(opposite_direction(Direction::None), Direction::None);

        assert_eq!(direction_to_vec2(Direction::Left), Vec2::new(-1.0, 0.0));
        assert_eq!(direction_to_vec2(Direction::Down), Vec2::new(0.0, 1.0));
        assert_eq!(direction_to_vec2(Direction::None), Vec2::ZERO);

        let kb = KeyboardNavSnapshot::from_key_down(|k| {
            matches!(k, Key::LeftArrow | Key::KeyPadEnter | Key::LeftShift)
        });
        assert!(kb.left && kb.enter && kb.shift);
        assert!(!kb.right && !kb.ctrl);
        assert_eq!(kb.arrow_direction(), Direction::Left);
    }
}
