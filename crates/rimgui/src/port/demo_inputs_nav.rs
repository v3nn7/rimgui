// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Faithful 1:1 Dear ImGui `imgui_demo.cpp` port of the **Inputs, Navigation & Focus**
//! gallery sections built on top of `rimgui`'s core context, widgets, tables,
//! focus scopes, and drag-and-drop subsystems.
//!
//! Provided entry points:
//! - [`InputsNavDemoState`]: caller-owned persistent state (no globals, no `Rc<RefCell<_>>`)
//! - [`inputs_nav_new_frame`]: optional per-frame hook to advance drag-drop, focus scope, and input logging
//! - [`show_inputs_mouse_demo`]: mouse position, delta, buttons, wheel, drag line, capture, and cursor preview
//! - [`show_inputs_keyboard_demo`]: modifiers, categorized key matrix, character queue, and shortcut probes
//! - [`show_inputs_event_log_demo`]: ring-buffered input event logger with per-category filters
//! - [`show_tabbing_focus_demo`]: Tab/Shift+Tab traversal, programmatic focus requests, modal default focus, and item status flags
//! - [`show_drag_drop_demo`]: 3x3 Copy/Move/Swap grid, color swatch transfer, drop slots, flags, and payload inspector
//! - [`show_inputs_nav_gallery_demo`]: unified gallery wrapper offering collapsing-header or tab-bar layout
//!
//! Hot rendering loops format strings into stack-allocated [`StackFmt`] buffers and
//! reuse ring-buffer storage for zero per-frame heap allocations after warmup.

use core::fmt::Write as _;

use crate::context::Context;
use crate::port::drag_drop::{
    DragDropContext, DragDropFlags, accept_drag_drop_payload_ex, begin_drag_drop_source_ex,
    begin_drag_drop_target, drag_drop_new_frame, end_drag_drop_source, end_drag_drop_target,
    is_drag_drop_active, is_drag_drop_payload_being_accepted, set_drag_drop_payload,
};
use crate::port::focus_scope::{
    FocusScopeState, get_current_focus_scope, notify_item_added, pop_focus_scope, push_focus_scope,
    set_item_default_focus, set_keyboard_focus_here,
};
use crate::port::help_marker::help_marker;
use crate::port::separator_text::separator_text;
use crate::tables::{
    TableBgTarget, TableColumnFlags, TableFlags, begin_table_ex, end_table, table_headers_row,
    table_next_column, table_next_row, table_set_bg_color, table_setup_column_ex,
};
use crate::tabs_menus::{begin_tab_bar, begin_tab_item, end_tab_bar, end_tab_item};
use crate::types::{
    ButtonFlags, Col, DrawFlags, FocusedFlags, HoveredFlags, Id, InputTextFlags, ItemFlags,
    Key, MouseButton, MouseCursor, Rect, StackFmt, StyleVar, Vec2, Vec4, WindowFlags, im_col32,
};
use crate::widgets::{
    align_text_to_frame_padding, begin_item_tooltip, bullet_text, button, button_ex, checkbox,
    collapsing_header_ex, color_button, color_edit4, end_tooltip, input_text, input_text_ex,
    invisible_button, radio_button, selectable, separator, slider_float, small_button,
    text, text_colored, text_disabled, text_unformatted, text_wrapped,
};

// ---------------------------------------------------------------------------
// Constants & static tables
// ---------------------------------------------------------------------------

/// Default maximum number of entries retained in the input event ring buffer.
pub const DEFAULT_EVENT_LOG_CAP: usize = 128;

/// Maximum number of recent cursor positions stored for the mouse trail canvas.
pub const MOUSE_HISTORY_CAP: usize = 32;

/// Maximum number of recently typed characters displayed by the keyboard demo.
pub const CHAR_HISTORY_CAP: usize = 32;

/// Number of text fields inside the `imgui_demo.cpp` Tabbing section.
pub const TAB_INPUT_COUNT: usize = 5;

/// Number of target inputs inside the `Focus from code` section.
pub const FOCUS_TARGET_COUNT: usize = 3;

/// Number of cells in the 3x3 drag-and-drop reorderable grid.
pub const DND_GRID_COUNT: usize = 9;

/// Number of quick-access drop slots accepting cell payloads.
pub const DND_SLOT_COUNT: usize = 4;

/// Number of color drop target swatches accepting color payloads.
pub const DND_COLOR_TARGET_COUNT: usize = 4;

/// Payload type tag for 3x3 cell drag-and-drop transfers (`"DND_DEMO_CELL"`).
pub const DND_PAYLOAD_CELL: &str = "DND_DEMO_CELL";

/// Payload type tag for RGBA color drag-and-drop transfers (`"DND_DEMO_COLOR"`).
pub const DND_PAYLOAD_COLOR: &str = "DND_DEMO_COLOR";

/// Default names for the 3x3 drag-and-drop grid matching `imgui_demo.cpp`.
pub const DEFAULT_DND_NAMES: [&str; DND_GRID_COUNT] = [
    "Bobby", "Beatrice", "Betty", "Brianna", "Barry", "Bernard", "Bibi", "Blaine", "Bryn",
];

/// Every key cursor-iterated by the keyboard state demo (all variants except `Key::None`).
pub const ALL_DEMO_KEYS: [Key; Key::COUNT - 1] = [
    Key::Tab,
    Key::LeftArrow,
    Key::RightArrow,
    Key::UpArrow,
    Key::DownArrow,
    Key::PageUp,
    Key::PageDown,
    Key::Home,
    Key::End,
    Key::Insert,
    Key::Delete,
    Key::Backspace,
    Key::Space,
    Key::Enter,
    Key::Escape,
    Key::KeyPadEnter,
    Key::A,
    Key::B,
    Key::C,
    Key::D,
    Key::E,
    Key::F,
    Key::G,
    Key::H,
    Key::I,
    Key::J,
    Key::K,
    Key::L,
    Key::M,
    Key::N,
    Key::O,
    Key::P,
    Key::Q,
    Key::R,
    Key::S,
    Key::T,
    Key::U,
    Key::V,
    Key::W,
    Key::X,
    Key::Y,
    Key::Z,
    Key::Num0,
    Key::Num1,
    Key::Num2,
    Key::Num3,
    Key::Num4,
    Key::Num5,
    Key::Num6,
    Key::Num7,
    Key::Num8,
    Key::Num9,
    Key::F1,
    Key::F2,
    Key::F3,
    Key::F4,
    Key::F5,
    Key::F6,
    Key::F7,
    Key::F8,
    Key::F9,
    Key::F10,
    Key::F11,
    Key::F12,
    Key::LeftCtrl,
    Key::LeftShift,
    Key::LeftAlt,
    Key::LeftSuper,
    Key::RightCtrl,
    Key::RightShift,
    Key::RightAlt,
    Key::RightSuper,
];

/// Every [`MouseCursor`] variant in enum order for the cursor preview demo.
pub const ALL_MOUSE_CURSORS: [MouseCursor; MouseCursor::COUNT] = [
    MouseCursor::None,
    MouseCursor::Arrow,
    MouseCursor::TextInput,
    MouseCursor::ResizeAll,
    MouseCursor::ResizeNS,
    MouseCursor::ResizeEW,
    MouseCursor::ResizeNESW,
    MouseCursor::ResizeNWSE,
    MouseCursor::Hand,
    MouseCursor::NotAllowed,
];

/// Fixed synthetic color palette for the 4 color drag-and-drop target swatches.
const DEFAULT_DND_COLOR_TARGETS: [[f32; 4]; DND_COLOR_TARGET_COUNT] = [
    [0.25, 0.55, 0.90, 1.00],
    [0.90, 0.35, 0.25, 1.00],
    [0.25, 0.80, 0.45, 1.00],
    [0.95, 0.78, 0.20, 0.75],
];

// ---------------------------------------------------------------------------
// Enums & value types
// ---------------------------------------------------------------------------

/// Transfer mode for the 3x3 drag-and-drop grid matching `imgui_demo.cpp`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DndMode {
    #[default]
    Copy = 0,
    Move = 1,
    Swap = 2,
}

impl DndMode {
    /// Human-readable label for the mode radio buttons and status summary.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Copy => "Copy",
            Self::Move => "Move",
            Self::Swap => "Swap",
        }
    }
}

/// Logical category of a [`LoggedInputEvent`] captured by the event log demo.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputEventKind {
    #[default]
    MousePos = 0,
    MouseButton = 1,
    MouseWheel = 2,
    Key = 3,
    Text = 4,
    Focus = 5,
}

impl InputEventKind {
    /// Short uppercase tag displayed in the event log table.
    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::MousePos => "MOUSE_POS",
            Self::MouseButton => "MOUSE_BTN",
            Self::MouseWheel => "WHEEL",
            Self::Key => "KEY",
            Self::Text => "TEXT",
            Self::Focus => "FOCUS",
        }
    }

    /// Accent color used to distinguish event categories in the log table.
    #[inline]
    pub const fn badge_color(self) -> u32 {
        match self {
            Self::MousePos => im_col32(130, 195, 255, 255),
            Self::MouseButton => im_col32(255, 195, 100, 255),
            Self::MouseWheel => im_col32(120, 230, 210, 255),
            Self::Key => im_col32(190, 155, 255, 255),
            Self::Text => im_col32(150, 240, 140, 255),
            Self::Focus => im_col32(255, 130, 150, 255),
        }
    }
}

/// Classification bucket for keyboard filtering in [`show_inputs_keyboard_demo`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KeyCategory {
    Navigation = 0,
    Editing = 1,
    Alpha = 2,
    Digit = 3,
    Function = 4,
    Modifier = 5,
}

/// Single recorded input transition stored in [`InputsNavDemoState`]'s ring buffer.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct LoggedInputEvent {
    pub seq: u64,
    pub frame: i32,
    pub time: f64,
    pub kind: InputEventKind,
    pub pos: Vec2,
    pub mouse_button: MouseButton,
    pub key: Key,
    pub ch: char,
    pub flag: bool,
    pub click_count: u16,
}

// ---------------------------------------------------------------------------
// Static key/button/cursor name & category helpers
// ---------------------------------------------------------------------------

/// Returns the Dear ImGui display name for a [`Key`].
pub const fn key_display_name(key: Key) -> &'static str {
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

/// Returns the [`KeyCategory`] used to group and filter keys in the keyboard demo.
pub const fn key_category(key: Key) -> KeyCategory {
    match key {
        Key::Tab
        | Key::LeftArrow
        | Key::RightArrow
        | Key::UpArrow
        | Key::DownArrow
        | Key::PageUp
        | Key::PageDown
        | Key::Home
        | Key::End => KeyCategory::Navigation,
        Key::Insert
        | Key::Delete
        | Key::Backspace
        | Key::Space
        | Key::Enter
        | Key::Escape
        | Key::KeyPadEnter
        | Key::None => KeyCategory::Editing,
        Key::A
        | Key::B
        | Key::C
        | Key::D
        | Key::E
        | Key::F
        | Key::G
        | Key::H
        | Key::I
        | Key::J
        | Key::K
        | Key::L
        | Key::M
        | Key::N
        | Key::O
        | Key::P
        | Key::Q
        | Key::R
        | Key::S
        | Key::T
        | Key::U
        | Key::V
        | Key::W
        | Key::X
        | Key::Y
        | Key::Z => KeyCategory::Alpha,
        Key::Num0
        | Key::Num1
        | Key::Num2
        | Key::Num3
        | Key::Num4
        | Key::Num5
        | Key::Num6
        | Key::Num7
        | Key::Num8
        | Key::Num9 => KeyCategory::Digit,
        Key::F1
        | Key::F2
        | Key::F3
        | Key::F4
        | Key::F5
        | Key::F6
        | Key::F7
        | Key::F8
        | Key::F9
        | Key::F10
        | Key::F11
        | Key::F12 => KeyCategory::Function,
        Key::LeftCtrl
        | Key::LeftShift
        | Key::LeftAlt
        | Key::LeftSuper
        | Key::RightCtrl
        | Key::RightShift
        | Key::RightAlt
        | Key::RightSuper => KeyCategory::Modifier,
    }
}

/// Returns the display name for a [`MouseButton`].
pub const fn mouse_button_name(button: MouseButton) -> &'static str {
    match button {
        MouseButton::Left => "Left",
        MouseButton::Right => "Right",
        MouseButton::Middle => "Middle",
        MouseButton::Button3 => "Button3",
        MouseButton::Button4 => "Button4",
    }
}

/// Returns the Dear ImGui display name for a [`MouseCursor`].
pub const fn mouse_cursor_name(cursor: MouseCursor) -> &'static str {
    match cursor {
        MouseCursor::None => "None",
        MouseCursor::Arrow => "Arrow",
        MouseCursor::TextInput => "TextInput",
        MouseCursor::ResizeAll => "ResizeAll",
        MouseCursor::ResizeNS => "ResizeNS",
        MouseCursor::ResizeEW => "ResizeEW",
        MouseCursor::ResizeNESW => "ResizeNESW",
        MouseCursor::ResizeNWSE => "ResizeNWSE",
        MouseCursor::Hand => "Hand",
        MouseCursor::NotAllowed => "NotAllowed",
    }
}

/// Formats a [`LoggedInputEvent`] detail payload into a stack buffer with zero allocation.
fn format_event_detail(ev: &LoggedInputEvent, out: &mut StackFmt<128>) {
    out.clear();
    match ev.kind {
        InputEventKind::MousePos => {
            let _ = write!(out, "pos=({:.1}, {:.1})", ev.pos.x, ev.pos.y);
        }
        InputEventKind::MouseButton => {
            let state = if ev.flag { "DOWN" } else { "UP" };
            let _ = write!(
                out,
                "{} {} (clicks={}) at ({:.0}, {:.0})",
                mouse_button_name(ev.mouse_button),
                state,
                ev.click_count,
                ev.pos.x,
                ev.pos.y
            );
        }
        InputEventKind::MouseWheel => {
            let _ = write!(out, "wheel=({:+.2}, {:+.2})", ev.pos.x, ev.pos.y);
        }
        InputEventKind::Key => {
            let state = if ev.flag { "DOWN" } else { "UP" };
            let _ = write!(out, "{} {}", key_display_name(ev.key), state);
        }
        InputEventKind::Text => {
            let _ = write!(out, "char='{}' (U+{:04X})", ev.ch, ev.ch as u32);
        }
        InputEventKind::Focus => {
            let state = if ev.flag { "GAINED" } else { "LOST" };
            let _ = write!(out, "app focus {state}");
        }
    }
}

/// Formats active modifier keys into a short `"Ctrl+Shift+..."` badge string.
fn format_mods_summary(ctx: &Context, out: &mut StackFmt<64>) {
    out.clear();
    let mut any = false;
    let mut push = |name: &str| {
        if any {
            let _ = out.write_str("+");
        }
        let _ = out.write_str(name);
        any = true;
    };
    if ctx.io.key_ctrl {
        push("Ctrl");
    }
    if ctx.io.key_shift {
        push("Shift");
    }
    if ctx.io.key_alt {
        push("Alt");
    }
    if ctx.io.key_super {
        push("Super");
    }
    if !any {
        let _ = out.write_str("None");
    }
}

// ---------------------------------------------------------------------------
// InputsNavDemoState
// ---------------------------------------------------------------------------

/// Caller-owned persistent state for all **Inputs, Navigation & Focus** demo sections.
///
/// Mirrors C++ `static` locals inside `ImGui::ShowDemoWindow` while keeping all
/// state explicit, cloneable, and free of globals or `Rc<RefCell<_>>`.
#[derive(Clone, Debug)]
pub struct InputsNavDemoState {
    // --- Mouse demo state ---
    pub mouse_track_history: bool,
    pub mouse_pos_history: [Vec2; MOUSE_HISTORY_CAP],
    pub mouse_pos_history_head: usize,
    pub mouse_pos_history_len: usize,
    pub mouse_last_click_count: [u16; MouseButton::COUNT],
    pub mouse_double_click_events: [u32; MouseButton::COUNT],
    pub total_wheel_x: f32,
    pub total_wheel_y: f32,
    pub mouse_cursor_override: Option<MouseCursor>,
    pub mouse_cursor_override_enabled: bool,
    pub mouse_show_drag_lines: bool,
    pub mouse_show_trail: bool,
    pub mouse_drag_button_idx: usize,
    last_mouse_snapshot_frame: i32,

    // --- Keyboard demo state ---
    pub key_press_counts: [u32; Key::COUNT],
    pub last_key_pressed: Key,
    pub last_key_released: Key,
    pub key_repeat_enabled: bool,
    pub char_history: [char; CHAR_HISTORY_CAP],
    pub char_history_head: usize,
    pub char_history_len: usize,
    pub show_only_active_keys: bool,
    pub filter_nav_keys: bool,
    pub filter_editing_keys: bool,
    pub filter_alpha_keys: bool,
    pub filter_digit_keys: bool,
    pub filter_function_keys: bool,
    pub filter_modifier_keys: bool,
    pub shortcut_triggered_count: u32,
    pub last_shortcut_name: &'static str,
    last_keyboard_snapshot_frame: i32,

    // --- Input event log state ---
    pub log_events: Vec<LoggedInputEvent>,
    pub log_head: usize,
    pub log_len: usize,
    pub log_capacity: usize,
    pub log_next_seq: u64,
    pub log_dropped_count: u64,
    pub log_enabled: bool,
    pub log_auto_scroll: bool,
    pub log_mouse_pos: bool,
    pub log_mouse_buttons: bool,
    pub log_mouse_wheel: bool,
    pub log_keys: bool,
    pub log_text: bool,
    pub log_focus: bool,
    last_log_snapshot_frame: i32,
    prev_mouse_pos: Vec2,
    prev_mouse_down: [bool; MouseButton::COUNT],
    prev_keys_down: [bool; Key::COUNT],
    prev_app_focused: bool,

    // --- Tabbing & focus state ---
    pub focus_scope: FocusScopeState,
    pub tab_inputs: [String; TAB_INPUT_COUNT],
    pub tab_skip_indices: [bool; TAB_INPUT_COUNT],
    pub focus_targets: [String; FOCUS_TARGET_COUNT],
    pub pending_focus_idx: Option<usize>,
    pub last_focused_slot: Option<usize>,
    pub focus_modal_open: bool,
    pub modal_ok_count: u32,
    pub modal_cancel_count: u32,
    pub probe_counter: u32,
    pub probe_toggle: bool,
    pub focus_scope_active_enabled: bool,
    last_focus_frame: i32,

    // --- Drag & drop state ---
    pub drag_drop: DragDropContext,
    pub dnd_mode: DndMode,
    pub dnd_names: [&'static str; DND_GRID_COUNT],
    pub dnd_slots: [Option<usize>; DND_SLOT_COUNT],
    pub dnd_color_source: [f32; 4],
    pub dnd_color_targets: [[f32; 4]; DND_COLOR_TARGET_COUNT],
    pub dnd_source_no_preview_tooltip: bool,
    pub dnd_source_no_disable_hover: bool,
    pub dnd_source_no_hold_to_open: bool,
    pub dnd_accept_before_delivery: bool,
    pub dnd_accept_no_default_rect: bool,
    pub dnd_transfer_count: u32,
    pub dnd_last_payload_desc: StackFmt<64>,
    last_dnd_frame: i32,

    // --- Gallery layout toggles ---
    pub use_tab_layout: bool,
    pub open_mouse: bool,
    pub open_keyboard: bool,
    pub open_event_log: bool,
    pub open_tabbing_focus: bool,
    pub open_drag_drop: bool,
}

impl Default for InputsNavDemoState {
    fn default() -> Self {
        Self::new()
    }
}

impl InputsNavDemoState {
    /// Creates a new demo state initialized with Dear ImGui defaults and a
    /// pre-allocated ring buffer of capacity [`DEFAULT_EVENT_LOG_CAP`].
    pub fn new() -> Self {
        let mut last_payload = StackFmt::new();
        let _ = last_payload.write_str("None");
        Self {
            mouse_track_history: true,
            mouse_pos_history: [Vec2::ZERO; MOUSE_HISTORY_CAP],
            mouse_pos_history_head: 0,
            mouse_pos_history_len: 0,
            mouse_last_click_count: [0; MouseButton::COUNT],
            mouse_double_click_events: [0; MouseButton::COUNT],
            total_wheel_x: 0.0,
            total_wheel_y: 0.0,
            mouse_cursor_override: None,
            mouse_cursor_override_enabled: false,
            mouse_show_drag_lines: true,
            mouse_show_trail: true,
            mouse_drag_button_idx: MouseButton::Left.index(),
            last_mouse_snapshot_frame: -1,

            key_press_counts: [0; Key::COUNT],
            last_key_pressed: Key::None,
            last_key_released: Key::None,
            key_repeat_enabled: true,
            char_history: ['\0'; CHAR_HISTORY_CAP],
            char_history_head: 0,
            char_history_len: 0,
            show_only_active_keys: false,
            filter_nav_keys: true,
            filter_editing_keys: true,
            filter_alpha_keys: true,
            filter_digit_keys: true,
            filter_function_keys: true,
            filter_modifier_keys: true,
            shortcut_triggered_count: 0,
            last_shortcut_name: "None",
            last_keyboard_snapshot_frame: -1,

            log_events: vec![LoggedInputEvent::default(); DEFAULT_EVENT_LOG_CAP],
            log_head: 0,
            log_len: 0,
            log_capacity: DEFAULT_EVENT_LOG_CAP,
            log_next_seq: 1,
            log_dropped_count: 0,
            log_enabled: true,
            log_auto_scroll: true,
            log_mouse_pos: false,
            log_mouse_buttons: true,
            log_mouse_wheel: true,
            log_keys: true,
            log_text: true,
            log_focus: true,
            last_log_snapshot_frame: -1,
            prev_mouse_pos: Vec2::new(-f32::MAX, -f32::MAX),
            prev_mouse_down: [false; MouseButton::COUNT],
            prev_keys_down: [false; Key::COUNT],
            prev_app_focused: true,

            focus_scope: FocusScopeState::new(),
            tab_inputs: [
                String::from("dummy 0"),
                String::from("dummy 1"),
                String::from("dummy 2"),
                String::from("dummy 3"),
                String::from("dummy 4"),
            ],
            tab_skip_indices: [false, false, true, false, false],
            focus_targets: [
                String::from("Alpha"),
                String::from("Beta"),
                String::from("Gamma"),
            ],
            pending_focus_idx: None,
            last_focused_slot: None,
            focus_modal_open: false,
            modal_ok_count: 0,
            modal_cancel_count: 0,
            probe_counter: 0,
            probe_toggle: false,
            focus_scope_active_enabled: true,
            last_focus_frame: -1,

            drag_drop: DragDropContext::new(),
            dnd_mode: DndMode::Copy,
            dnd_names: DEFAULT_DND_NAMES,
            dnd_slots: [None; DND_SLOT_COUNT],
            dnd_color_source: [0.90, 0.45, 0.15, 1.00],
            dnd_color_targets: DEFAULT_DND_COLOR_TARGETS,
            dnd_source_no_preview_tooltip: false,
            dnd_source_no_disable_hover: false,
            dnd_source_no_hold_to_open: false,
            dnd_accept_before_delivery: false,
            dnd_accept_no_default_rect: false,
            dnd_transfer_count: 0,
            dnd_last_payload_desc: last_payload,
            last_dnd_frame: -1,

            use_tab_layout: false,
            open_mouse: true,
            open_keyboard: true,
            open_event_log: true,
            open_tabbing_focus: true,
            open_drag_drop: true,
        }
    }

    /// Creates a demo state with a custom event log ring-buffer capacity (minimum 1).
    pub fn with_event_log_capacity(capacity: usize) -> Self {
        let mut s = Self::new();
        let cap = capacity.max(1);
        s.log_events = vec![LoggedInputEvent::default(); cap];
        s.log_capacity = cap;
        s
    }

    /// Clears all mouse trail samples, cumulative wheel totals, and double-click counters.
    pub fn clear_mouse_history(&mut self) {
        self.mouse_pos_history = [Vec2::ZERO; MOUSE_HISTORY_CAP];
        self.mouse_pos_history_head = 0;
        self.mouse_pos_history_len = 0;
        self.mouse_last_click_count = [0; MouseButton::COUNT];
        self.mouse_double_click_events = [0; MouseButton::COUNT];
        self.total_wheel_x = 0.0;
        self.total_wheel_y = 0.0;
    }

    /// Clears keyboard press counters, recent character history, and shortcut telemetry.
    pub fn clear_keyboard_stats(&mut self) {
        self.key_press_counts = [0; Key::COUNT];
        self.last_key_pressed = Key::None;
        self.last_key_released = Key::None;
        self.char_history = ['\0'; CHAR_HISTORY_CAP];
        self.char_history_head = 0;
        self.char_history_len = 0;
        self.shortcut_triggered_count = 0;
        self.last_shortcut_name = "None";
    }

    /// Clears the event log ring buffer while preserving its allocated capacity.
    pub fn clear_event_log(&mut self) {
        self.log_head = 0;
        self.log_len = 0;
        self.log_dropped_count = 0;
    }

    /// Resets the drag-and-drop 3x3 grid, slots, colors, and active payload.
    pub fn reset_drag_drop_items(&mut self) {
        self.dnd_names = DEFAULT_DND_NAMES;
        self.dnd_slots = [None; DND_SLOT_COUNT];
        self.dnd_color_source = [0.90, 0.45, 0.15, 1.00];
        self.dnd_color_targets = DEFAULT_DND_COLOR_TARGETS;
        self.dnd_transfer_count = 0;
        self.dnd_last_payload_desc.clear();
        let _ = self.dnd_last_payload_desc.write_str("None");
        self.drag_drop.clear_drag_drop();
    }

    /// Pushes one event into the fixed-capacity ring buffer without allocating.
    pub fn push_event(&mut self, mut ev: LoggedInputEvent) {
        if self.log_capacity == 0 || self.log_events.is_empty() {
            return;
        }
        ev.seq = self.log_next_seq;
        self.log_next_seq = self.log_next_seq.wrapping_add(1);
        let write_idx = (self.log_head + self.log_len) % self.log_capacity;
        self.log_events[write_idx] = ev;
        if self.log_len < self.log_capacity {
            self.log_len += 1;
        } else {
            self.log_head = (self.log_head + 1) % self.log_capacity;
            self.log_dropped_count = self.log_dropped_count.saturating_add(1);
        }
    }

    /// Returns the number of events currently retained in the ring buffer.
    #[inline]
    pub const fn event_count(&self) -> usize {
        self.log_len
    }

    /// Retrieves retained event `logical_idx` (`0` is oldest retained event).
    #[inline]
    pub fn event_at(&self, logical_idx: usize) -> Option<&LoggedInputEvent> {
        if logical_idx >= self.log_len || self.log_capacity == 0 {
            return None;
        }
        let idx = (self.log_head + logical_idx) % self.log_capacity;
        self.log_events.get(idx)
    }

    /// Returns an iterator over retained events from oldest to newest.
    pub fn iter_events(&self) -> impl Iterator<Item = &LoggedInputEvent> {
        (0..self.log_len).filter_map(|i| self.event_at(i))
    }

    /// Samples mouse history, wheel totals, and double-click stats once per frame.
    pub fn sample_mouse_frame(&mut self, ctx: &Context) {
        if self.last_mouse_snapshot_frame == ctx.frame_count {
            return;
        }
        self.last_mouse_snapshot_frame = ctx.frame_count;

        self.total_wheel_x += ctx.io.mouse_wheel_h;
        self.total_wheel_y += ctx.io.mouse_wheel;

        for i in 0..MouseButton::COUNT {
            if ctx.io.mouse_clicked[i] {
                self.mouse_last_click_count[i] = ctx.io.mouse_clicked_last_count[i];
            }
            if ctx.io.mouse_double_clicked[i] {
                self.mouse_double_click_events[i] =
                    self.mouse_double_click_events[i].saturating_add(1);
            }
        }

        if self.mouse_track_history && ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
            let should_push = if self.mouse_pos_history_len == 0 {
                true
            } else {
                let last_idx =
                    (self.mouse_pos_history_head + self.mouse_pos_history_len - 1)
                        % MOUSE_HISTORY_CAP;
                let d = ctx.io.mouse_pos - self.mouse_pos_history[last_idx];
                d.length_sqr() >= 1.0
            };
            if should_push {
                let idx = (self.mouse_pos_history_head + self.mouse_pos_history_len)
                    % MOUSE_HISTORY_CAP;
                self.mouse_pos_history[idx] = ctx.io.mouse_pos;
                if self.mouse_pos_history_len < MOUSE_HISTORY_CAP {
                    self.mouse_pos_history_len += 1;
                } else {
                    self.mouse_pos_history_head =
                        (self.mouse_pos_history_head + 1) % MOUSE_HISTORY_CAP;
                }
            }
        }
    }

    /// Returns retained mouse trail point `logical_idx` (oldest first).
    #[inline]
    pub fn mouse_history_at(&self, logical_idx: usize) -> Option<Vec2> {
        if logical_idx >= self.mouse_pos_history_len {
            return None;
        }
        Some(self.mouse_pos_history[(self.mouse_pos_history_head + logical_idx) % MOUSE_HISTORY_CAP])
    }

    /// Samples key transitions, character queue, and demo shortcuts once per frame.
    pub fn sample_keyboard_frame(&mut self, ctx: &Context) {
        if self.last_keyboard_snapshot_frame == ctx.frame_count {
            return;
        }
        self.last_keyboard_snapshot_frame = ctx.frame_count;

        for &key in &ALL_DEMO_KEYS {
            let idx = key.index();
            let down = ctx.io.keys_down[idx];
            let prev = ctx.io.keys_down_prev[idx];
            if ctx.io.is_key_pressed(key, self.key_repeat_enabled) {
                self.key_press_counts[idx] = self.key_press_counts[idx].saturating_add(1);
                self.last_key_pressed = key;
            }
            if !down && prev {
                self.last_key_released = key;
            }
        }

        for &ch in &ctx.io.input_queue_characters {
            let write_idx = (self.char_history_head + self.char_history_len) % CHAR_HISTORY_CAP;
            self.char_history[write_idx] = ch;
            if self.char_history_len < CHAR_HISTORY_CAP {
                self.char_history_len += 1;
            } else {
                self.char_history_head = (self.char_history_head + 1) % CHAR_HISTORY_CAP;
            }
        }

        // Common chord shortcut probe matching imgui_demo.cpp.
        let ctrl = ctx.io.key_ctrl;
        let shift = ctx.io.key_shift;
        let matched = if ctrl && shift && ctx.io.is_key_pressed(Key::Z, false) {
            Some("Ctrl+Shift+Z (Redo)")
        } else if ctrl && ctx.io.is_key_pressed(Key::Z, false) {
            Some("Ctrl+Z (Undo)")
        } else if ctrl && ctx.io.is_key_pressed(Key::A, false) {
            Some("Ctrl+A (Select All)")
        } else if ctrl && ctx.io.is_key_pressed(Key::C, false) {
            Some("Ctrl+C (Copy)")
        } else if ctrl && ctx.io.is_key_pressed(Key::V, false) {
            Some("Ctrl+V (Paste)")
        } else if ctrl && ctx.io.is_key_pressed(Key::S, false) {
            Some("Ctrl+S (Save)")
        } else if ctx.io.is_key_pressed(Key::Escape, false) {
            Some("Escape (Cancel)")
        } else if ctx.io.is_key_pressed(Key::Enter, false)
            || ctx.io.is_key_pressed(Key::KeyPadEnter, false)
        {
            Some("Enter (Confirm)")
        } else {
            None
        };
        if let Some(name) = matched {
            self.last_shortcut_name = name;
            self.shortcut_triggered_count = self.shortcut_triggered_count.saturating_add(1);
        }
    }

    /// Returns retained typed character `logical_idx` (oldest first).
    #[inline]
    pub fn char_history_at(&self, logical_idx: usize) -> Option<char> {
        if logical_idx >= self.char_history_len {
            return None;
        }
        Some(self.char_history[(self.char_history_head + logical_idx) % CHAR_HISTORY_CAP])
    }

    /// Diffs `ctx.io` against the previous snapshot and appends matching events
    /// into the ring buffer. Idempotent within the same `ctx.frame_count`.
    pub fn record_frame_events(&mut self, ctx: &Context) {
        if self.last_log_snapshot_frame == ctx.frame_count {
            return;
        }
        let first_snapshot = self.last_log_snapshot_frame < 0;
        self.last_log_snapshot_frame = ctx.frame_count;

        let frame = ctx.frame_count;
        let time = ctx.time;
        let cur_pos = ctx.io.mouse_pos;
        let pos_valid = ctx.io.is_mouse_pos_valid(cur_pos);

        if self.log_enabled {
            if self.log_mouse_pos && pos_valid && (first_snapshot || cur_pos != self.prev_mouse_pos)
            {
                self.push_event(LoggedInputEvent {
                    frame,
                    time,
                    kind: InputEventKind::MousePos,
                    pos: cur_pos,
                    ..LoggedInputEvent::default()
                });
            }

            if self.log_mouse_buttons {
                for i in 0..MouseButton::COUNT {
                    let down = ctx.io.mouse_down[i];
                    if down != self.prev_mouse_down[i]
                        && let Some(btn) = MouseButton::from_index(i)
                    {
                        self.push_event(LoggedInputEvent {
                            frame,
                            time,
                            kind: InputEventKind::MouseButton,
                            pos: if pos_valid { cur_pos } else { Vec2::ZERO },
                            mouse_button: btn,
                            flag: down,
                            click_count: if down {
                                ctx.io.mouse_clicked_last_count[i]
                            } else {
                                0
                            },
                            ..LoggedInputEvent::default()
                        });
                    }
                }
            }

            if self.log_mouse_wheel && (ctx.io.mouse_wheel_h != 0.0 || ctx.io.mouse_wheel != 0.0) {
                self.push_event(LoggedInputEvent {
                    frame,
                    time,
                    kind: InputEventKind::MouseWheel,
                    pos: Vec2::new(ctx.io.mouse_wheel_h, ctx.io.mouse_wheel),
                    ..LoggedInputEvent::default()
                });
            }

            if self.log_keys {
                for &key in &ALL_DEMO_KEYS {
                    let idx = key.index();
                    let down = ctx.io.keys_down[idx];
                    if down != self.prev_keys_down[idx] {
                        self.push_event(LoggedInputEvent {
                            frame,
                            time,
                            kind: InputEventKind::Key,
                            key,
                            flag: down,
                            ..LoggedInputEvent::default()
                        });
                    }
                }
            }

            if self.log_text {
                for &ch in &ctx.io.input_queue_characters {
                    self.push_event(LoggedInputEvent {
                        frame,
                        time,
                        kind: InputEventKind::Text,
                        ch,
                        ..LoggedInputEvent::default()
                    });
                }
            }

            if self.log_focus && !first_snapshot && ctx.io.app_focused != self.prev_app_focused {
                self.push_event(LoggedInputEvent {
                    frame,
                    time,
                    kind: InputEventKind::Focus,
                    flag: ctx.io.app_focused,
                    ..LoggedInputEvent::default()
                });
            }
        }

        self.prev_mouse_pos = cur_pos;
        self.prev_mouse_down = ctx.io.mouse_down;
        self.prev_keys_down = ctx.io.keys_down;
        self.prev_app_focused = ctx.io.app_focused;
    }

    /// Applies a cell transfer from `src` to `dst` using the current [`DndMode`].
    ///
    /// Matches `imgui_demo.cpp`'s Copy / Move / Swap semantics:
    /// - `Copy`: overwrites `dst` with `src`'s label
    /// - `Move`: overwrites `dst` with `src`'s label and clears `src` to `""`
    /// - `Swap`: exchanges `src` and `dst` labels in place
    pub fn apply_dnd_transfer(&mut self, src: usize, dst: usize) -> bool {
        if src >= DND_GRID_COUNT || dst >= DND_GRID_COUNT || src == dst {
            return false;
        }
        let src_name = self.dnd_names[src];
        let dst_name = self.dnd_names[dst];
        match self.dnd_mode {
            DndMode::Copy => {
                self.dnd_names[dst] = src_name;
            }
            DndMode::Move => {
                self.dnd_names[dst] = src_name;
                self.dnd_names[src] = "";
            }
            DndMode::Swap => {
                self.dnd_names[src] = dst_name;
                self.dnd_names[dst] = src_name;
            }
        }
        self.dnd_transfer_count = self.dnd_transfer_count.saturating_add(1);
        self.dnd_last_payload_desc.clear();
        let _ = write!(
            &mut self.dnd_last_payload_desc,
            "{}: {} -> {} ({})",
            self.dnd_mode.label(),
            src,
            dst,
            if src_name.is_empty() {
                "<empty>"
            } else {
                src_name
            }
        );
        true
    }

    /// Computes active [`DragDropFlags`] for drag sources from the demo checkboxes.
    #[inline]
    pub fn current_source_flags(&self) -> DragDropFlags {
        let mut flags = DragDropFlags::NONE;
        if self.dnd_source_no_preview_tooltip {
            flags.insert(DragDropFlags::SOURCE_NO_PREVIEW_TOOLTIP);
        }
        if self.dnd_source_no_disable_hover {
            flags.insert(DragDropFlags::SOURCE_NO_DISABLE_HOVER);
        }
        if self.dnd_source_no_hold_to_open {
            flags.insert(DragDropFlags::SOURCE_NO_HOLD_TO_OPEN_OTHERS);
        }
        flags
    }

    /// Computes active [`DragDropFlags`] for drop targets from the demo checkboxes.
    #[inline]
    pub fn current_accept_flags(&self) -> DragDropFlags {
        let mut flags = DragDropFlags::NONE;
        if self.dnd_accept_before_delivery {
            flags.insert(DragDropFlags::ACCEPT_BEFORE_DELIVERY);
        }
        if self.dnd_accept_no_default_rect {
            flags.insert(DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT);
        }
        flags
    }

    /// Ensures the internal [`FocusScopeState`] is synced for `frame_count`.
    #[inline]
    fn ensure_focus_scope_frame(&mut self, frame_count: i32) {
        if self.last_focus_frame != frame_count {
            self.focus_scope.new_frame(frame_count);
            self.last_focus_frame = frame_count;
        }
    }

    /// Ensures the internal [`DragDropContext`] is synced for `ctx.frame_count`.
    #[inline]
    fn ensure_drag_drop_frame(&mut self, ctx: &Context) {
        if self.last_dnd_frame != ctx.frame_count {
            drag_drop_new_frame(&mut self.drag_drop, ctx);
            self.last_dnd_frame = ctx.frame_count;
        }
    }
}

/// Optional per-frame hook advancing mouse/keyboard samplers, input event log,
/// focus scope state, and drag-and-drop arbitration.
///
/// Each demo function also guards and invokes the slices it depends on so
/// callers may either call this once right after `ctx.new_frame()` or rely on
/// lazy per-section syncing.
pub fn inputs_nav_new_frame(ctx: &Context, state: &mut InputsNavDemoState) {
    state.sample_mouse_frame(ctx);
    state.sample_keyboard_frame(ctx);
    state.record_frame_events(ctx);
    state.ensure_focus_scope_frame(ctx.frame_count);
    state.ensure_drag_drop_frame(ctx);
}

// ---------------------------------------------------------------------------
// 1. Mouse Inputs Demo
// ---------------------------------------------------------------------------

/// Renders the **Mouse** subsection of `imgui_demo.cpp`'s *Inputs, Navigation & Focus* gallery.
pub fn show_inputs_mouse_demo(ctx: &mut Context, state: &mut InputsNavDemoState) {
    state.sample_mouse_frame(ctx);
    let mut fmt = StackFmt::<128>::new();

    separator_text(ctx, "Mouse State");
    let pos = ctx.io.mouse_pos;
    if ctx.io.is_mouse_pos_valid(pos) {
        fmt.clear();
        let _ = write!(&mut fmt, "Mouse pos: ({:.1}, {:.1})", pos.x, pos.y);
        text(ctx, fmt.as_str());
    } else {
        text(ctx, "Mouse pos: <INVALID>");
    }

    ctx.same_line();
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Delta: ({:+.1}, {:+.1})",
        ctx.io.mouse_delta.x, ctx.io.mouse_delta.y
    );
    text(ctx, fmt.as_str());

    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Display: {:.0}x{:.0}  FB Scale: ({:.2}, {:.2})",
        ctx.io.display_size.x,
        ctx.io.display_size.y,
        ctx.io.display_framebuffer_scale.x,
        ctx.io.display_framebuffer_scale.y
    );
    text_disabled(ctx, fmt.as_str());

    // Compact button status pills (matching imgui_demo.cpp "Mouse down / clicked / released").
    fmt.clear();
    let _ = fmt.write_str("Mouse down:");
    text(ctx, fmt.as_str());
    for i in 0..MouseButton::COUNT {
        ctx.same_line();
        let down = ctx.io.mouse_down[i];
        let col = if down {
            im_col32(120, 245, 130, 255)
        } else {
            ctx.get_color_u32(Col::TextDisabled)
        };
        fmt.clear();
        let _ = write!(
            &mut fmt,
            "b{i} ({:.2}s)",
            ctx.io.mouse_down_duration[i].max(0.0)
        );
        text_colored(ctx, col, fmt.as_str());
    }

    // Detailed button telemetry table.
    let table_flags = TableFlags::BORDERS | TableFlags::ROW_BG | TableFlags::SIZING_STRETCH_PROP;
    if begin_table_ex(ctx, "##MouseButtonMatrix", 7, table_flags, Vec2::ZERO, 0.0) {
        table_setup_column_ex(ctx, "Button", TableColumnFlags::NONE, 1.0, Id::INVALID);
        table_setup_column_ex(ctx, "Down", TableColumnFlags::NONE, 0.7, Id::INVALID);
        table_setup_column_ex(ctx, "Duration", TableColumnFlags::NONE, 0.9, Id::INVALID);
        table_setup_column_ex(ctx, "Clicks", TableColumnFlags::NONE, 0.7, Id::INVALID);
        table_setup_column_ex(ctx, "DblClk", TableColumnFlags::NONE, 0.7, Id::INVALID);
        table_setup_column_ex(ctx, "DragDist", TableColumnFlags::NONE, 0.9, Id::INVALID);
        table_setup_column_ex(ctx, "ClickPos", TableColumnFlags::NONE, 1.3, Id::INVALID);
        table_headers_row(ctx);

        for i in 0..MouseButton::COUNT {
            let btn = MouseButton::from_index(i).unwrap_or(MouseButton::Left);
            table_next_row(ctx);
            if ctx.io.mouse_down[i] {
                table_set_bg_color(
                    ctx,
                    TableBgTarget::RowBg1,
                    im_col32(55, 125, 210, 75),
                    -1,
                );
            }

            table_next_column(ctx);
            text(ctx, mouse_button_name(btn));

            table_next_column(ctx);
            if ctx.io.mouse_clicked[i] {
                text_colored(ctx, im_col32(255, 230, 90, 255), "CLICK");
            } else if ctx.io.mouse_released[i] {
                text_colored(ctx, im_col32(255, 145, 110, 255), "UP");
            } else if ctx.io.mouse_down[i] {
                text_colored(ctx, im_col32(120, 245, 130, 255), "DOWN");
            } else {
                text_disabled(ctx, "-");
            }

            table_next_column(ctx);
            fmt.clear();
            if ctx.io.mouse_down_duration[i] >= 0.0 {
                let _ = write!(&mut fmt, "{:.2}s", ctx.io.mouse_down_duration[i]);
            } else {
                let _ = fmt.write_str("-");
            }
            text(ctx, fmt.as_str());

            table_next_column(ctx);
            fmt.clear();
            let _ = write!(
                &mut fmt,
                "{} / {}",
                ctx.io.mouse_clicked_count[i], state.mouse_last_click_count[i]
            );
            text(ctx, fmt.as_str());

            table_next_column(ctx);
            fmt.clear();
            let _ = write!(&mut fmt, "{}", state.mouse_double_click_events[i]);
            text(ctx, fmt.as_str());

            table_next_column(ctx);
            let drag_dist = ctx.io.mouse_drag_max_distance_sqr[i].sqrt();
            fmt.clear();
            if ctx.io.is_mouse_dragging(btn, -1.0) {
                let _ = write!(&mut fmt, "{drag_dist:.1}*");
                text_colored(ctx, im_col32(135, 210, 255, 255), fmt.as_str());
            } else {
                let _ = write!(&mut fmt, "{drag_dist:.1}");
                text(ctx, fmt.as_str());
            }

            table_next_column(ctx);
            let cp = ctx.io.mouse_clicked_pos[i];
            fmt.clear();
            let _ = write!(&mut fmt, "({:.0}, {:.0})", cp.x, cp.y);
            text(ctx, fmt.as_str());
        }
        end_table(ctx);
    }

    separator_text(ctx, "Wheel & Thresholds");
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Mouse wheel: ({:+.2}, {:+.2})  Total: ({:+.2}, {:+.2})",
        ctx.io.mouse_wheel_h, ctx.io.mouse_wheel, state.total_wheel_x, state.total_wheel_y
    );
    text(ctx, fmt.as_str());
    ctx.same_line();
    if small_button(ctx, "Reset Mouse Stats") {
        state.clear_mouse_history();
    }

    let mut dc_time = ctx.io.mouse_double_click_time;
    if slider_float(ctx, "Double-click time (s)", &mut dc_time, 0.05, 1.0) {
        ctx.io.mouse_double_click_time = dc_time;
    }
    let mut drag_thr = ctx.io.mouse_drag_threshold;
    if slider_float(ctx, "Drag threshold (px)", &mut drag_thr, 0.0, 32.0) {
        ctx.io.mouse_drag_threshold = drag_thr;
    }

    separator_text(ctx, "Capture & Hover Status");
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "want_capture_mouse: {}  hovered_window: {}  moving_window: {}",
        ctx.io.want_capture_mouse,
        if ctx.hovered_window_idx.is_valid() {
            "yes"
        } else {
            "no"
        },
        if ctx.moving_window_idx.is_valid() {
            "yes"
        } else {
            "no"
        }
    );
    text(ctx, fmt.as_str());
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "is_window_hovered: {}  is_window_focused: {}  active_id: {:#010X}  hovered_id: {:#010X}",
        ctx.is_window_hovered(HoveredFlags::NONE),
        ctx.is_window_focused(FocusedFlags::NONE),
        ctx.active_id.raw(),
        ctx.hovered_id.raw()
    );
    text_disabled(ctx, fmt.as_str());

    // Interactive drag & trail canvas.
    separator_text(ctx, "Mouse Drag & Trail Canvas");
    checkbox(ctx, "Track history", &mut state.mouse_track_history);
    ctx.same_line();
    checkbox(ctx, "Show trail", &mut state.mouse_show_trail);
    ctx.same_line();
    checkbox(ctx, "Show drag lines", &mut state.mouse_show_drag_lines);
    ctx.same_line();
    help_marker(
        ctx,
        "Click and drag inside the canvas to inspect mouse_clicked_pos -> mouse_pos vectors and trail points.",
    );

    let canvas_pos = ctx.get_cursor_screen_pos();
    let avail_w = ctx.get_content_region_avail().x.max(120.0);
    let canvas_size = Vec2::new(avail_w, 96.0);
    let canvas_bb = Rect::from_pos_size(canvas_pos, canvas_size);
    let _ = invisible_button(
        ctx,
        "##MouseDragCanvas",
        canvas_size,
        ButtonFlags::MOUSE_BUTTON_LEFT | ButtonFlags::MOUSE_BUTTON_RIGHT,
    );
    let canvas_hovered = ctx.is_item_hovered(HoveredFlags::NONE);

    let dl_idx = ctx.current_window().draw_list_idx;
    let bg_col = im_col32(28, 32, 40, 255);
    let border_col = if canvas_hovered {
        im_col32(100, 175, 255, 255)
    } else {
        ctx.get_color_u32(Col::Border)
    };
    ctx.draw_lists[dl_idx].add_rect_filled(canvas_bb.min, canvas_bb.max, bg_col);
    ctx.draw_lists[dl_idx].push_clip_rect(canvas_bb.min, canvas_bb.max, true);

    // Subtle reference grid inside canvas.
    let grid_col = im_col32(55, 62, 76, 120);
    let mut gx = canvas_bb.min.x + 24.0;
    while gx < canvas_bb.max.x {
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(gx, canvas_bb.min.y),
            Vec2::new(gx, canvas_bb.max.y),
            grid_col,
            1.0,
        );
        gx += 24.0;
    }
    let mut gy = canvas_bb.min.y + 24.0;
    while gy < canvas_bb.max.y {
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(canvas_bb.min.x, gy),
            Vec2::new(canvas_bb.max.x, gy),
            grid_col,
            1.0,
        );
        gy += 24.0;
    }

    if state.mouse_show_trail && state.mouse_pos_history_len >= 2 {
        let trail_col = im_col32(110, 195, 255, 190);
        let mut pts = [Vec2::ZERO; MOUSE_HISTORY_CAP];
        let count = state.mouse_pos_history_len;
        for (idx, slot) in pts.iter_mut().take(count).enumerate() {
            *slot = state.mouse_history_at(idx).unwrap_or(Vec2::ZERO);
        }
        ctx.draw_lists[dl_idx].add_polyline(&pts[..count], trail_col, DrawFlags::NONE, 1.5);
    }

    if state.mouse_show_drag_lines && ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) {
        let colors = [
            im_col32(255, 220, 80, 255),
            im_col32(255, 110, 110, 255),
            im_col32(110, 255, 145, 255),
            im_col32(180, 140, 255, 255),
            im_col32(120, 225, 255, 255),
        ];
        for (i, &line_col) in colors.iter().enumerate() {
            if let Some(btn) = MouseButton::from_index(i)
                && ctx.io.is_mouse_dragging(btn, 0.0)
            {
                let start = ctx.io.mouse_clicked_pos[i];
                let end = ctx.io.mouse_pos;
                ctx.draw_lists[dl_idx].add_circle_filled(start, 3.0, line_col);
                ctx.draw_lists[dl_idx].add_line(start, end, line_col, 2.0);
            }
        }
    }

    if ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) && canvas_bb.contains(ctx.io.mouse_pos) {
        ctx.draw_lists[dl_idx].add_circle_filled(
            ctx.io.mouse_pos,
            3.5,
            im_col32(255, 255, 255, 220),
        );
    }

    ctx.draw_lists[dl_idx].pop_clip_rect();
    ctx.draw_lists[dl_idx].add_rect(canvas_bb.min, canvas_bb.max, border_col);

    // Mouse cursor gallery (matching imgui_demo.cpp "Mouse Cursors").
    separator_text(ctx, "Mouse Cursors");
    checkbox(
        ctx,
        "Override cursor globally",
        &mut state.mouse_cursor_override_enabled,
    );
    ctx.same_line();
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Current: {}",
        mouse_cursor_name(ctx.mouse_cursor)
    );
    text_disabled(ctx, fmt.as_str());

    for (idx, &cursor) in ALL_MOUSE_CURSORS.iter().enumerate() {
        if idx > 0 && idx % 5 != 0 {
            ctx.same_line();
        }
        let selected = state.mouse_cursor_override == Some(cursor);
        fmt.clear();
        let _ = write!(&mut fmt, "{}", mouse_cursor_name(cursor));
        if selectable(ctx, fmt.as_str(), selected) {
            state.mouse_cursor_override = Some(cursor);
        }
        if ctx.is_item_hovered(HoveredFlags::NONE) {
            ctx.mouse_cursor = cursor;
        }
    }
    if state.mouse_cursor_override_enabled
        && let Some(cursor) = state.mouse_cursor_override
    {
        ctx.mouse_cursor = cursor;
    }
}

// ---------------------------------------------------------------------------
// 2. Keyboard Inputs Demo
// ---------------------------------------------------------------------------

/// Returns whether `key` passes the active category filters in `state`.
fn key_passes_filters(state: &InputsNavDemoState, key: Key) -> bool {
    match key_category(key) {
        KeyCategory::Navigation => state.filter_nav_keys,
        KeyCategory::Editing => state.filter_editing_keys,
        KeyCategory::Alpha => state.filter_alpha_keys,
        KeyCategory::Digit => state.filter_digit_keys,
        KeyCategory::Function => state.filter_function_keys,
        KeyCategory::Modifier => state.filter_modifier_keys,
    }
}

/// Renders the **Keyboard** subsection of `imgui_demo.cpp`'s *Inputs, Navigation & Focus* gallery.
pub fn show_inputs_keyboard_demo(ctx: &mut Context, state: &mut InputsNavDemoState) {
    state.sample_keyboard_frame(ctx);
    let mut fmt = StackFmt::<128>::new();

    separator_text(ctx, "Keyboard State & Modifiers");
    let mod_flags = [
        ("Ctrl", ctx.io.key_ctrl),
        ("Shift", ctx.io.key_shift),
        ("Alt", ctx.io.key_alt),
        ("Super", ctx.io.key_super),
    ];
    text(ctx, "Keys mods:");
    for (label, active) in mod_flags {
        ctx.same_line();
        let col = if active {
            im_col32(120, 245, 130, 255)
        } else {
            ctx.get_color_u32(Col::TextDisabled)
        };
        text_colored(ctx, col, label);
    }

    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Last pressed: {}  Last released: {}",
        key_display_name(state.last_key_pressed),
        key_display_name(state.last_key_released)
    );
    text(ctx, fmt.as_str());

    fmt.clear();
    let _ = write!(
        &mut fmt,
        "want_capture_keyboard: {}  want_text_input: {}",
        ctx.io.want_capture_keyboard, ctx.io.want_text_input
    );
    text_disabled(ctx, fmt.as_str());

    // Shortcut probe readout.
    separator_text(ctx, "Shortcut Probe");
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Last shortcut: {}  (count: {})",
        state.last_shortcut_name, state.shortcut_triggered_count
    );
    text(ctx, fmt.as_str());
    text_disabled(
        ctx,
        "Try: Ctrl+A, Ctrl+C, Ctrl+V, Ctrl+Z, Ctrl+Shift+Z, Ctrl+S, Enter, Escape",
    );

    // Repeat tuning controls.
    let mut rep_delay = ctx.io.key_repeat_delay;
    if slider_float(ctx, "Key repeat delay (s)", &mut rep_delay, 0.05, 1.0) {
        ctx.io.key_repeat_delay = rep_delay;
    }
    let mut rep_rate = ctx.io.key_repeat_rate;
    if slider_float(ctx, "Key repeat rate (s)", &mut rep_rate, 0.01, 0.25) {
        ctx.io.key_repeat_rate = rep_rate;
    }

    checkbox(ctx, "Enable repeat counting", &mut state.key_repeat_enabled);
    ctx.same_line();
    checkbox(ctx, "Only active keys", &mut state.show_only_active_keys);
    ctx.same_line();
    if small_button(ctx, "Clear Key Stats") {
        state.clear_keyboard_stats();
    }

    // Category filter bar.
    checkbox(ctx, "Nav", &mut state.filter_nav_keys);
    ctx.same_line();
    checkbox(ctx, "Edit", &mut state.filter_editing_keys);
    ctx.same_line();
    checkbox(ctx, "Alpha", &mut state.filter_alpha_keys);
    ctx.same_line();
    checkbox(ctx, "Digits", &mut state.filter_digit_keys);
    ctx.same_line();
    checkbox(ctx, "F1-F12", &mut state.filter_function_keys);
    ctx.same_line();
    checkbox(ctx, "Mods", &mut state.filter_modifier_keys);

    // Key matrix table.
    let mut visible_count = 0usize;
    let table_flags =
        TableFlags::BORDERS | TableFlags::ROW_BG | TableFlags::SCROLL_Y | TableFlags::SIZING_STRETCH_PROP;
    if begin_table_ex(
        ctx,
        "##KeyboardMatrix",
        4,
        table_flags,
        Vec2::new(0.0, 170.0),
        0.0,
    ) {
        table_setup_column_ex(ctx, "Key", TableColumnFlags::NONE, 1.4, Id::INVALID);
        table_setup_column_ex(ctx, "State", TableColumnFlags::NONE, 0.9, Id::INVALID);
        table_setup_column_ex(ctx, "Duration", TableColumnFlags::NONE, 0.9, Id::INVALID);
        table_setup_column_ex(ctx, "Presses", TableColumnFlags::NONE, 0.8, Id::INVALID);
        table_headers_row(ctx);

        for &key in &ALL_DEMO_KEYS {
            if !key_passes_filters(state, key) {
                continue;
            }
            let idx = key.index();
            let down = ctx.io.keys_down[idx];
            let count = state.key_press_counts[idx];
            let dur = ctx.io.keys_down_duration[idx];
            if state.show_only_active_keys && !down && count == 0 {
                continue;
            }
            visible_count += 1;

            table_next_row(ctx);
            if down {
                table_set_bg_color(
                    ctx,
                    TableBgTarget::RowBg1,
                    im_col32(95, 70, 170, 90),
                    -1,
                );
            }

            table_next_column(ctx);
            text(ctx, key_display_name(key));

            table_next_column(ctx);
            if down {
                text_colored(ctx, im_col32(120, 245, 130, 255), "DOWN");
            } else if ctx.io.keys_down_prev[idx] {
                text_colored(ctx, im_col32(255, 155, 110, 255), "UP");
            } else {
                text_disabled(ctx, "-");
            }

            table_next_column(ctx);
            fmt.clear();
            if dur >= 0.0 {
                let _ = write!(&mut fmt, "{dur:.2}s");
            } else {
                let _ = fmt.write_str("-");
            }
            text(ctx, fmt.as_str());

            table_next_column(ctx);
            fmt.clear();
            let _ = write!(&mut fmt, "{count}");
            text(ctx, fmt.as_str());
        }
        end_table(ctx);
    }

    if visible_count == 0 {
        text_disabled(ctx, "(No keys match current filter)");
    }

    // Recent character input history.
    separator_text(ctx, "Input Characters Queue");
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "This frame ({}): ",
        ctx.io.input_queue_characters.len()
    );
    for &ch in &ctx.io.input_queue_characters {
        if !fmt.push_char(ch) {
            break;
        }
    }
    text(ctx, fmt.as_str());

    fmt.clear();
    let _ = write!(&mut fmt, "Recent ({}): ", state.char_history_len);
    for i in 0..state.char_history_len {
        if let Some(ch) = state.char_history_at(i)
            && !fmt.push_char(ch)
        {
            break;
        }
    }
    text_disabled(ctx, fmt.as_str());
}

// ---------------------------------------------------------------------------
// 3. Input Event Log Demo
// ---------------------------------------------------------------------------

/// Returns whether an event category passes the event log filter checkboxes.
#[inline]
fn event_passes_filter(state: &InputsNavDemoState, kind: InputEventKind) -> bool {
    match kind {
        InputEventKind::MousePos => state.log_mouse_pos,
        InputEventKind::MouseButton => state.log_mouse_buttons,
        InputEventKind::MouseWheel => state.log_mouse_wheel,
        InputEventKind::Key => state.log_keys,
        InputEventKind::Text => state.log_text,
        InputEventKind::Focus => state.log_focus,
    }
}

/// Renders the **Input Event Log** subsection with ring-buffered transition capture
/// and per-category filtering.
pub fn show_inputs_event_log_demo(ctx: &mut Context, state: &mut InputsNavDemoState) {
    state.record_frame_events(ctx);
    let mut fmt = StackFmt::<128>::new();

    separator_text(ctx, "Input Event Log");
    checkbox(ctx, "Enabled", &mut state.log_enabled);
    ctx.same_line();
    checkbox(ctx, "Auto-scroll", &mut state.log_auto_scroll);
    ctx.same_line();
    if small_button(ctx, "Clear Log") {
        state.clear_event_log();
    }
    ctx.same_line();
    help_marker(
        ctx,
        "Captures frame-level transitions from Context::io into a fixed-capacity ring buffer with zero per-frame allocation.",
    );

    // Per-category filter toggles.
    checkbox(ctx, "MousePos", &mut state.log_mouse_pos);
    ctx.same_line();
    checkbox(ctx, "MouseBtn", &mut state.log_mouse_buttons);
    ctx.same_line();
    checkbox(ctx, "Wheel", &mut state.log_mouse_wheel);
    ctx.same_line();
    checkbox(ctx, "Keys", &mut state.log_keys);
    ctx.same_line();
    checkbox(ctx, "Text", &mut state.log_text);
    ctx.same_line();
    checkbox(ctx, "Focus", &mut state.log_focus);

    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Retained: {}/{}  Dropped: {}  Next seq: #{}",
        state.log_len, state.log_capacity, state.log_dropped_count, state.log_next_seq
    );
    text_disabled(ctx, fmt.as_str());

    if ctx.begin_child_ex(
        "##InputEventLogRegion",
        Vec2::new(0.0, 180.0),
        true,
        WindowFlags::HORIZONTAL_SCROLLBAR,
    ) {
        let table_flags =
            TableFlags::BORDERS_INNER_H | TableFlags::ROW_BG | TableFlags::SIZING_STRETCH_PROP;
        if begin_table_ex(ctx, "##InputEventLogTable", 5, table_flags, Vec2::ZERO, 0.0) {
            table_setup_column_ex(ctx, "Seq", TableColumnFlags::NONE, 0.6, Id::INVALID);
            table_setup_column_ex(ctx, "Frame", TableColumnFlags::NONE, 0.6, Id::INVALID);
            table_setup_column_ex(ctx, "Time", TableColumnFlags::NONE, 0.7, Id::INVALID);
            table_setup_column_ex(ctx, "Kind", TableColumnFlags::NONE, 0.9, Id::INVALID);
            table_setup_column_ex(ctx, "Detail", TableColumnFlags::NONE, 2.4, Id::INVALID);
            table_headers_row(ctx);

            for i in 0..state.log_len {
                let Some(ev) = state.event_at(i) else {
                    continue;
                };
                if !event_passes_filter(state, ev.kind) {
                    continue;
                }
                let ev_copy = *ev;
                table_next_row(ctx);

                table_next_column(ctx);
                fmt.clear();
                let _ = write!(&mut fmt, "#{}", ev_copy.seq);
                text_disabled(ctx, fmt.as_str());

                table_next_column(ctx);
                fmt.clear();
                let _ = write!(&mut fmt, "{}", ev_copy.frame);
                text(ctx, fmt.as_str());

                table_next_column(ctx);
                fmt.clear();
                let _ = write!(&mut fmt, "{:.2}s", ev_copy.time);
                text(ctx, fmt.as_str());

                table_next_column(ctx);
                text_colored(ctx, ev_copy.kind.badge_color(), ev_copy.kind.tag());

                table_next_column(ctx);
                format_event_detail(&ev_copy, &mut fmt);
                text_unformatted(ctx, fmt.as_str());
            }
            end_table(ctx);
        }

        if state.log_auto_scroll {
            let win = ctx.current_window_mut();
            win.scroll.y = win.scroll_max.y.max(0.0);
        }
    }
    ctx.end_child();
}

// ---------------------------------------------------------------------------
// 4. Tabbing & Focus Demo
// ---------------------------------------------------------------------------

/// Renders the **Tabbing & Focus** subsection mirroring `imgui_demo.cpp`'s
/// *Tabbing*, *Focus from code*, *Default Focus*, and *Item Status Flags* demos.
pub fn show_tabbing_focus_demo(ctx: &mut Context, state: &mut InputsNavDemoState) {
    state.ensure_focus_scope_frame(ctx.frame_count);
    let mut fmt = StackFmt::<128>::new();

    separator_text(ctx, "Tabbing (Tab / Shift+Tab)");
    text_wrapped(
        ctx,
        "Use Tab / Shift+Tab to cycle keyboard focus across input fields. Toggle 'Skip' to mark an entry with ItemFlags::NO_TAB_STOP.",
    );

    let scope_id = ctx.get_id_str("TabbingFocusScope");
    if state.focus_scope_active_enabled {
        push_focus_scope(ctx, &mut state.focus_scope, scope_id);
    }

    for i in 0..TAB_INPUT_COUNT {
        let skip = state.tab_skip_indices[i];
        let mut pushed_flag = false;
        if skip {
            let cur = ctx.item_flags_stack.last().copied().unwrap_or(ItemFlags::NONE);
            ctx.item_flags_stack.push(cur | ItemFlags::NO_TAB_STOP);
            pushed_flag = true;
        }

        fmt.clear();
        let _ = write!(&mut fmt, "Field {i}##TabInput{i}");
        let label = fmt.as_str();
        ctx.set_next_item_width(180.0);
        let _ = input_text(ctx, label, &mut state.tab_inputs[i], 64);
        let item_id = ctx.last_item_data.id;
        let item_flags = ctx.last_item_data.in_flags;
        let _ = notify_item_added(ctx, &mut state.focus_scope, item_id, item_flags);

        if ctx.is_item_focused() {
            state.last_focused_slot = Some(i);
        }

        if pushed_flag {
            ctx.item_flags_stack.pop();
        }

        ctx.same_line();
        fmt.clear();
        let _ = write!(&mut fmt, "Skip##TabSkip{i}");
        checkbox(ctx, fmt.as_str(), &mut state.tab_skip_indices[i]);
    }

    separator_text(ctx, "Focus from code");
    text_disabled(
        ctx,
        "Click a button to issue FocusScopeState::set_keyboard_focus_here on the target input below.",
    );

    for i in 0..FOCUS_TARGET_COUNT {
        if i > 0 {
            ctx.same_line();
        }
        fmt.clear();
        let _ = write!(&mut fmt, "Focus on {}", i + 1);
        if button(ctx, fmt.as_str()) {
            state.pending_focus_idx = Some(i);
        }
    }

    for i in 0..FOCUS_TARGET_COUNT {
        if state.pending_focus_idx == Some(i) {
            let _ = set_keyboard_focus_here(ctx, &mut state.focus_scope, 0);
            state.pending_focus_idx = None;
        }
        fmt.clear();
        let _ = write!(&mut fmt, "Target {}##FocusTarget{i}", i + 1);
        ctx.set_next_item_width(200.0);
        let _ = input_text_ex(
            ctx,
            fmt.as_str(),
            &mut state.focus_targets[i],
            64,
            InputTextFlags::NONE,
        );
        let id = ctx.last_item_data.id;
        let flags = ctx.last_item_data.in_flags;
        if notify_item_added(ctx, &mut state.focus_scope, id, flags) {
            state.last_focused_slot = Some(TAB_INPUT_COUNT + i);
            let win_idx = ctx.current_window_idx;
            ctx.set_active_id(id, win_idx);
            ctx.input_text_id = id;
            let end = state.focus_targets[i].len();
            ctx.input_text_cursor = end;
            ctx.input_text_select_start = end;
        }
    }

    if state.focus_scope_active_enabled {
        let _ = pop_focus_scope(&mut state.focus_scope);
    }

    separator_text(ctx, "Default Focus & Modal");
    if button(ctx, "Open Default-Focus Modal") {
        ctx.open_popup("FocusDefaultModal");
        state.focus_modal_open = true;
    }
    ctx.same_line();
    checkbox(
        ctx,
        "Push FocusScope",
        &mut state.focus_scope_active_enabled,
    );
    ctx.same_line();
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "OK: {}  Cancel: {}",
        state.modal_ok_count, state.modal_cancel_count
    );
    text_disabled(ctx, fmt.as_str());

    let mut modal_open = state.focus_modal_open;
    if ctx.begin_popup_modal(
        "FocusDefaultModal",
        Some(&mut modal_open),
        WindowFlags::ALWAYS_AUTO_RESIZE,
    ) {
        text(ctx, "This modal sets default focus on 'OK'.");
        separator(ctx);
        if button_ex(ctx, "OK", Vec2::new(100.0, 0.0)) {
            state.modal_ok_count = state.modal_ok_count.saturating_add(1);
            ctx.close_current_popup();
            modal_open = false;
        }
        let _ = set_item_default_focus(ctx, &mut state.focus_scope);
        ctx.same_line();
        if button_ex(ctx, "Cancel", Vec2::new(100.0, 0.0)) {
            state.modal_cancel_count = state.modal_cancel_count.saturating_add(1);
            ctx.close_current_popup();
            modal_open = false;
        }
        ctx.end_popup();
    }
    state.focus_modal_open = modal_open;

    // Live focus telemetry.
    separator_text(ctx, "Focus Telemetry");
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "nav_id: {:#010X}  nav_cursor_visible: {}  scope_id: {:#010X}",
        ctx.nav_id.raw(),
        ctx.nav_cursor_visible,
        get_current_focus_scope(&state.focus_scope).raw()
    );
    text(ctx, fmt.as_str());
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "focus_scope.focused_id: {:#010X}  last_slot: {:?}",
        state.focus_scope.focused_id().raw(),
        state.last_focused_slot
    );
    text_disabled(ctx, fmt.as_str());

    // Item status flags probe.
    separator_text(ctx, "Item Status Flags Probe");
    if button(ctx, "Interact With Me##FocusProbe") {
        state.probe_counter = state.probe_counter.saturating_add(1);
    }
    let hovered = ctx.is_item_hovered(HoveredFlags::NONE);
    let active = ctx.is_item_active();
    let focused = ctx.is_item_focused();
    let activated = ctx.is_item_activated();
    let deactivated = ctx.is_item_deactivated();
    let clicked_l = ctx.is_item_clicked(MouseButton::Left);
    let clicked_r = ctx.is_item_clicked(MouseButton::Right);

    ctx.same_line();
    checkbox(ctx, "Toggle Probe", &mut state.probe_toggle);
    let edited = ctx.is_item_edited();
    let deactivated_after_edit = ctx.is_item_deactivated_after_edit();

    fmt.clear();
    let _ = write!(
        &mut fmt,
        "hovered={hovered} active={active} focused={focused} activated={activated} deactivated={deactivated} clickL={clicked_l} clickR={clicked_r}"
    );
    text(ctx, fmt.as_str());
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "toggle_edited={edited} deactivated_after_edit={deactivated_after_edit} clicks={}",
        state.probe_counter
    );
    text_disabled(ctx, fmt.as_str());
}

// ---------------------------------------------------------------------------
// 5. Drag & Drop Demo
// ---------------------------------------------------------------------------

/// Renders the **Drag and Drop** subsection mirroring `imgui_demo.cpp`'s
/// *Drag and drop to copy/swap items*, color swatch transfer, drop slots, and
/// live payload inspector using [`crate::port::drag_drop`].
pub fn show_drag_drop_demo(ctx: &mut Context, state: &mut InputsNavDemoState) {
    state.ensure_drag_drop_frame(ctx);
    let mut fmt = StackFmt::<128>::new();

    separator_text(ctx, "Drag and Drop (Copy / Move / Swap)");

    // Mode radio buttons (1:1 Dear ImGui).
    if radio_button(ctx, "Copy", state.dnd_mode == DndMode::Copy) {
        state.dnd_mode = DndMode::Copy;
    }
    ctx.same_line();
    if radio_button(ctx, "Move", state.dnd_mode == DndMode::Move) {
        state.dnd_mode = DndMode::Move;
    }
    ctx.same_line();
    if radio_button(ctx, "Swap", state.dnd_mode == DndMode::Swap) {
        state.dnd_mode = DndMode::Swap;
    }
    ctx.same_line();
    if small_button(ctx, "Reset DnD") {
        state.reset_drag_drop_items();
    }

    // Behavior flag checkboxes.
    checkbox(
        ctx,
        "NoPreviewTooltip",
        &mut state.dnd_source_no_preview_tooltip,
    );
    ctx.same_line();
    checkbox(
        ctx,
        "NoDisableHover",
        &mut state.dnd_source_no_disable_hover,
    );
    ctx.same_line();
    checkbox(
        ctx,
        "NoHoldToOpen",
        &mut state.dnd_source_no_hold_to_open,
    );
    checkbox(
        ctx,
        "AcceptBeforeDelivery",
        &mut state.dnd_accept_before_delivery,
    );
    ctx.same_line();
    checkbox(
        ctx,
        "AcceptNoDefaultRect",
        &mut state.dnd_accept_no_default_rect,
    );

    let src_flags = state.current_source_flags();
    let accept_flags = state.current_accept_flags();

    // 3x3 reorderable grid.
    let mut pending_transfer: Option<(usize, usize)> = None;
    let mut pending_slot_assign: Option<(usize, usize)> = None;

    for n in 0..DND_GRID_COUNT {
        ctx.push_id_int(n as i32);
        if n % 3 != 0 {
            ctx.same_line();
        }
        let cell_label = if state.dnd_names[n].is_empty() {
            "##EmptyCell"
        } else {
            state.dnd_names[n]
        };
        let _ = button_ex(ctx, cell_label, Vec2::new(72.0, 48.0));

        // Drag source (matching imgui_demo.cpp: BeginDragDropSource -> SetDragDropPayload -> preview -> End).
        if begin_drag_drop_source_ex(&mut state.drag_drop, ctx, src_flags) {
            let payload_bytes = (n as u32).to_le_bytes();
            let _ = set_drag_drop_payload(
                &mut state.drag_drop,
                ctx,
                DND_PAYLOAD_CELL,
                &payload_bytes,
            );
            fmt.clear();
            let _ = write!(
                &mut fmt,
                "{} {}",
                state.dnd_mode.label(),
                state.dnd_names[n]
            );
            text(ctx, fmt.as_str());
            end_drag_drop_source(&mut state.drag_drop, ctx);
        }

        // Drop target.
        if begin_drag_drop_target(&mut state.drag_drop, ctx) {
            if let Some(payload) = accept_drag_drop_payload_ex(
                &mut state.drag_drop,
                ctx,
                Some(DND_PAYLOAD_CELL),
                accept_flags,
            ) && payload.is_delivery()
                && let Some(src_idx) = payload.read_u32_le()
            {
                pending_transfer = Some((src_idx as usize, n));
            }
            end_drag_drop_target(&mut state.drag_drop);
        }
        ctx.pop_id();
    }

    // Quick-access drop slots accepting cell payloads.
    separator_text(ctx, "Drop Slots (Accept DND_DEMO_CELL)");
    for s in 0..DND_SLOT_COUNT {
        if s > 0 {
            ctx.same_line();
        }
        ctx.push_id_int(100 + s as i32);
        fmt.clear();
        if let Some(cell_idx) = state.dnd_slots[s]
            && cell_idx < DND_GRID_COUNT
        {
            let _ = write!(&mut fmt, "Slot {s}: {}", state.dnd_names[cell_idx]);
        } else {
            let _ = write!(&mut fmt, "Slot {s}: <drop>");
        }
        let _ = button_ex(ctx, fmt.as_str(), Vec2::new(112.0, 28.0));
        if begin_drag_drop_target(&mut state.drag_drop, ctx) {
            if let Some(payload) = accept_drag_drop_payload_ex(
                &mut state.drag_drop,
                ctx,
                Some(DND_PAYLOAD_CELL),
                accept_flags,
            ) && payload.is_delivery()
                && let Some(src_idx) = payload.read_u32_le()
            {
                pending_slot_assign = Some((s, src_idx as usize));
            }
            end_drag_drop_target(&mut state.drag_drop);
        }
        ctx.pop_id();
    }

    if let Some((src, dst)) = pending_transfer {
        state.apply_dnd_transfer(src, dst);
    }
    if let Some((slot, cell_idx)) = pending_slot_assign
        && cell_idx < DND_GRID_COUNT
    {
        state.dnd_slots[slot] = Some(cell_idx);
        state.dnd_transfer_count = state.dnd_transfer_count.saturating_add(1);
        state.dnd_last_payload_desc.clear();
        let _ = write!(
            &mut state.dnd_last_payload_desc,
            "Slot {slot} <- {} ({cell_idx})",
            state.dnd_names[cell_idx]
        );
    }

    // Color swatch drag-and-drop transfer.
    separator_text(ctx, "Color Swatch Transfer (DND_DEMO_COLOR)");
    ctx.set_next_item_width(220.0);
    let _ = color_edit4(ctx, "Source Color", &mut state.dnd_color_source);
    let _ = color_button(ctx, "##ColorDragSrc", state.dnd_color_source, Vec2::new(40.0, 28.0));
    if begin_item_tooltip(ctx) {
        text(ctx, "Drag this swatch onto any target below");
        end_tooltip(ctx);
    }
    if begin_drag_drop_source_ex(&mut state.drag_drop, ctx, src_flags) {
        let mut bytes = [0u8; 16];
        for (i, &c) in state.dnd_color_source.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
        }
        let _ = set_drag_drop_payload(&mut state.drag_drop, ctx, DND_PAYLOAD_COLOR, &bytes);
        let _ = color_button(
            ctx,
            "##ColorDragPreview",
            state.dnd_color_source,
            Vec2::new(28.0, 20.0),
        );
        end_drag_drop_source(&mut state.drag_drop, ctx);
    }

    let mut pending_color_drop: Option<(usize, [f32; 4])> = None;
    for t in 0..DND_COLOR_TARGET_COUNT {
        ctx.same_line();
        ctx.push_id_int(200 + t as i32);
        let _ = color_button(
            ctx,
            "##ColorTarget",
            state.dnd_color_targets[t],
            Vec2::new(36.0, 28.0),
        );
        if begin_drag_drop_target(&mut state.drag_drop, ctx) {
            if let Some(payload) = accept_drag_drop_payload_ex(
                &mut state.drag_drop,
                ctx,
                Some(DND_PAYLOAD_COLOR),
                accept_flags,
            ) && payload.is_delivery()
                && payload.data_size() == 16
            {
                let data = payload.data();
                let mut col = [0.0f32; 4];
                for (i, dst_c) in col.iter_mut().enumerate() {
                    let b = [
                        data[i * 4],
                        data[i * 4 + 1],
                        data[i * 4 + 2],
                        data[i * 4 + 3],
                    ];
                    *dst_c = f32::from_le_bytes(b);
                }
                pending_color_drop = Some((t, col));
            }
            end_drag_drop_target(&mut state.drag_drop);
        }
        ctx.pop_id();
    }

    if let Some((target_idx, col)) = pending_color_drop {
        state.dnd_color_targets[target_idx] = col;
        state.dnd_transfer_count = state.dnd_transfer_count.saturating_add(1);
        state.dnd_last_payload_desc.clear();
        let _ = write!(
            &mut state.dnd_last_payload_desc,
            "Color -> target {target_idx} ({:.2},{:.2},{:.2},{:.2})",
            col[0], col[1], col[2], col[3]
        );
    }

    // Payload inspector.
    separator_text(ctx, "Drag & Drop Payload Inspector");
    let active = is_drag_drop_active(&state.drag_drop);
    let accepted = is_drag_drop_payload_being_accepted(&state.drag_drop, ctx);
    if let Some(payload) = state.drag_drop.get_payload() {
        fmt.clear();
        let _ = write!(
            &mut fmt,
            "active={active} accepted={accepted} type='{}' size={} inline={} preview={} delivery={}",
            payload.data_type(),
            payload.data_size(),
            payload.is_inline(),
            payload.is_preview(),
            payload.is_delivery()
        );
        text_colored(ctx, im_col32(255, 225, 110, 255), fmt.as_str());
    } else {
        fmt.clear();
        let _ = write!(&mut fmt, "active=false  accepted=false  transfers={}", state.dnd_transfer_count);
        text_disabled(ctx, fmt.as_str());
    }
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Last transfer: {}  (total: {})",
        state.dnd_last_payload_desc.as_str(),
        state.dnd_transfer_count
    );
    text(ctx, fmt.as_str());
}

// ---------------------------------------------------------------------------
// 6. Unified Gallery Entry Point
// ---------------------------------------------------------------------------

/// Renders the complete **Inputs, Navigation & Focus** gallery matching
/// `imgui_demo.cpp`'s top-level section.
///
/// Users can switch dynamically between stacked collapsing headers and a
/// horizontal tab bar layout using the header toggle.
pub fn show_inputs_nav_gallery_demo(ctx: &mut Context, state: &mut InputsNavDemoState) {
    inputs_nav_new_frame(ctx, state);
    let mut fmt = StackFmt::<128>::new();
    let mut mods = StackFmt::<64>::new();
    format_mods_summary(ctx, &mut mods);

    // Compact live telemetry strip at top of gallery.
    align_text_to_frame_padding(ctx);
    fmt.clear();
    let _ = write!(
        &mut fmt,
        "Frame: {}  Mods: {}  NavId: {:#X}  ActiveId: {:#X}  Events: {}  DnD: {}",
        ctx.frame_count,
        mods.as_str(),
        ctx.nav_id.raw(),
        ctx.active_id.raw(),
        state.event_count(),
        if is_drag_drop_active(&state.drag_drop) {
            "active"
        } else {
            "idle"
        }
    );
    text_disabled(ctx, fmt.as_str());

    checkbox(ctx, "Use Tab Bar Layout", &mut state.use_tab_layout);
    separator(ctx);

    if state.use_tab_layout {
        if begin_tab_bar(ctx, "##InputsNavGalleryTabs") {
            if begin_tab_item(ctx, "Mouse") {
                show_inputs_mouse_demo(ctx, state);
                end_tab_item(ctx);
            }
            if begin_tab_item(ctx, "Keyboard") {
                show_inputs_keyboard_demo(ctx, state);
                end_tab_item(ctx);
            }
            if begin_tab_item(ctx, "Event Log") {
                show_inputs_event_log_demo(ctx, state);
                end_tab_item(ctx);
            }
            if begin_tab_item(ctx, "Tabbing & Focus") {
                show_tabbing_focus_demo(ctx, state);
                end_tab_item(ctx);
            }
            if begin_tab_item(ctx, "Drag & Drop") {
                show_drag_drop_demo(ctx, state);
                end_tab_item(ctx);
            }
            end_tab_bar(ctx);
        }
    } else {
        if collapsing_header_ex(ctx, "Mouse Inputs", state.open_mouse) {
            show_inputs_mouse_demo(ctx, state);
        }
        if collapsing_header_ex(ctx, "Keyboard Inputs", state.open_keyboard) {
            show_inputs_keyboard_demo(ctx, state);
        }
        if collapsing_header_ex(ctx, "Input Event Log", state.open_event_log) {
            show_inputs_event_log_demo(ctx, state);
        }
        if collapsing_header_ex(ctx, "Tabbing & Focus", state.open_tabbing_focus) {
            show_tabbing_focus_demo(ctx, state);
        }
        if collapsing_header_ex(ctx, "Drag & Drop", state.open_drag_drop) {
            show_drag_drop_demo(ctx, state);
        }
    }

    // Small footer legend inside a tighter spacing scope to exercise StyleVar push/pop cleanly.
    let sp = ctx.style.item_spacing;
    ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(sp.x, 2.0));
    separator(ctx);
    bullet_text(
        ctx,
        "Mouse/Keyboard/Focus/DnD state is owned explicitly by InputsNavDemoState.",
    );
    ctx.push_style_color(Col::Text, Vec4::new(0.65, 0.72, 0.85, 1.0));
    text_disabled(ctx, "All per-frame formatting uses StackFmt with zero heap alloc.");
    ctx.pop_style_color(1);
    ctx.pop_style_var(1);
}

// ---------------------------------------------------------------------------
// Unit tests (multi-frame lifecycle & invariants)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.io.delta_time = 1.0 / 60.0;
        ctx
    }

    fn begin_demo_window(ctx: &mut Context) {
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(720.0, 640.0), Cond::ALWAYS);
        ctx.begin("InputsNavDemoTest");
    }

    fn run_frame(ctx: &mut Context, state: &mut InputsNavDemoState, f: impl FnOnce(&mut Context, &mut InputsNavDemoState)) {
        ctx.new_frame();
        begin_demo_window(ctx);
        f(ctx, state);
        ctx.end();
        let _dd = ctx.render();
    }

    #[test]
    fn key_tables_and_names_cover_all_enum_variants() {
        assert_eq!(ALL_DEMO_KEYS.len(), Key::COUNT - 1);
        for idx in 1..Key::COUNT {
            let key = Key::from_index(idx as u16).expect("valid key discriminant");
            assert_eq!(ALL_DEMO_KEYS[idx - 1], key);
            assert!(!key_display_name(key).is_empty());
            assert_ne!(key_display_name(key), "None");
        }
        assert_eq!(key_display_name(Key::None), "None");
        assert_eq!(key_category(Key::Tab), KeyCategory::Navigation);
        assert_eq!(key_category(Key::Enter), KeyCategory::Editing);
        assert_eq!(key_category(Key::A), KeyCategory::Alpha);
        assert_eq!(key_category(Key::Num5), KeyCategory::Digit);
        assert_eq!(key_category(Key::F12), KeyCategory::Function);
        assert_eq!(key_category(Key::LeftCtrl), KeyCategory::Modifier);
        assert_eq!(mouse_button_name(MouseButton::Left), "Left");
        assert_eq!(mouse_button_name(MouseButton::Button4), "Button4");
        for &c in &ALL_MOUSE_CURSORS {
            assert!(!mouse_cursor_name(c).is_empty());
        }
    }

    #[test]
    fn default_state_invariants_and_reset_helpers() {
        let mut state = InputsNavDemoState::new();
        assert_eq!(state.log_capacity, DEFAULT_EVENT_LOG_CAP);
        assert_eq!(state.event_count(), 0);
        assert_eq!(state.dnd_names, DEFAULT_DND_NAMES);
        assert_eq!(state.dnd_mode, DndMode::Copy);
        assert!(state.tab_skip_indices[2]);
        assert!(!state.tab_skip_indices[0]);

        state.total_wheel_y = 5.0;
        state.mouse_double_click_events[0] = 3;
        state.clear_mouse_history();
        assert_eq!(state.total_wheel_y, 0.0);
        assert_eq!(state.mouse_double_click_events[0], 0);
        assert_eq!(state.mouse_pos_history_len, 0);

        state.key_press_counts[Key::A.index()] = 7;
        state.last_key_pressed = Key::A;
        state.shortcut_triggered_count = 2;
        state.clear_keyboard_stats();
        assert_eq!(state.key_press_counts[Key::A.index()], 0);
        assert_eq!(state.last_key_pressed, Key::None);
        assert_eq!(state.shortcut_triggered_count, 0);
    }

    #[test]
    fn event_log_ring_buffer_wraps_and_counts_drops() {
        let mut state = InputsNavDemoState::with_event_log_capacity(3);
        for i in 0..5 {
            state.push_event(LoggedInputEvent {
                frame: i,
                kind: InputEventKind::Key,
                key: Key::A,
                flag: i % 2 == 0,
                ..LoggedInputEvent::default()
            });
        }
        assert_eq!(state.event_count(), 3);
        assert_eq!(state.log_dropped_count, 2);
        let frames: Vec<i32> = state.iter_events().map(|e| e.frame).collect();
        assert_eq!(frames, vec![2, 3, 4]);
        let seqs: Vec<u64> = state.iter_events().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![3, 4, 5]);

        state.clear_event_log();
        assert_eq!(state.event_count(), 0);
        assert_eq!(state.log_dropped_count, 0);
        assert_eq!(state.log_capacity, 3);
    }

    #[test]
    fn dnd_transfer_modes_copy_move_swap() {
        let mut state = InputsNavDemoState::new();

        // Copy
        state.dnd_mode = DndMode::Copy;
        assert!(state.apply_dnd_transfer(0, 1));
        assert_eq!(state.dnd_names[0], "Bobby");
        assert_eq!(state.dnd_names[1], "Bobby");
        assert_eq!(state.dnd_transfer_count, 1);

        // Move
        state.dnd_mode = DndMode::Move;
        assert!(state.apply_dnd_transfer(2, 3));
        assert_eq!(state.dnd_names[2], "");
        assert_eq!(state.dnd_names[3], "Betty");
        assert_eq!(state.dnd_transfer_count, 2);

        // Swap
        state.dnd_mode = DndMode::Swap;
        assert!(state.apply_dnd_transfer(4, 5));
        assert_eq!(state.dnd_names[4], "Bernard");
        assert_eq!(state.dnd_names[5], "Barry");
        assert_eq!(state.dnd_transfer_count, 3);

        // Self-transfer and out-of-bounds are rejected.
        assert!(!state.apply_dnd_transfer(1, 1));
        assert!(!state.apply_dnd_transfer(99, 0));
        assert!(!state.apply_dnd_transfer(0, 99));
        assert_eq!(state.dnd_transfer_count, 3);

        state.reset_drag_drop_items();
        assert_eq!(state.dnd_names, DEFAULT_DND_NAMES);
        assert_eq!(state.dnd_transfer_count, 0);
    }

    #[test]
    fn multi_frame_mouse_demo_tracks_history_wheel_clicks_and_cursor() {
        let mut ctx = make_ctx();
        // This test delivers conflicting events within a single frame on purpose.
        ctx.io.config_input_trickle_event_queue = false;
        let mut state = InputsNavDemoState::new();
        state.mouse_cursor_override = Some(MouseCursor::Hand);
        state.mouse_cursor_override_enabled = true;

        // Frame 1: invalid mouse pos must not panic or pollute history.
        run_frame(&mut ctx, &mut state, show_inputs_mouse_demo);
        assert_eq!(state.mouse_pos_history_len, 0);
        assert_eq!(ctx.mouse_cursor, MouseCursor::Hand);

        // Frame 2: click + wheel + valid move.
        ctx.add_mouse_pos_event(120.0, 140.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_mouse_wheel_event(0.5, 2.0);
        run_frame(&mut ctx, &mut state, show_inputs_mouse_demo);
        assert_eq!(state.mouse_pos_history_len, 1);
        assert_eq!(state.mouse_history_at(0), Some(Vec2::new(120.0, 140.0)));
        assert_eq!(state.total_wheel_x, 0.5);
        assert_eq!(state.total_wheel_y, 2.0);
        assert_eq!(state.mouse_last_click_count[0], 1);

        // Frame 3: release and move while dragging distance updates.
        ctx.add_mouse_pos_event(120.5, 140.5); // sub-1px move ignored by history filter
        ctx.add_mouse_button_event(MouseButton::Left, false);
        run_frame(&mut ctx, &mut state, show_inputs_mouse_demo);
        assert_eq!(state.mouse_pos_history_len, 1);

        // Frame 4: quick second click triggers double click counter.
        ctx.add_mouse_pos_event(121.0, 141.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_mouse_wheel_event(-0.5, 1.0);
        run_frame(&mut ctx, &mut state, show_inputs_mouse_demo);
        assert_eq!(state.mouse_pos_history_len, 2);
        assert_eq!(state.mouse_double_click_events[0], 1);
        assert_eq!(state.total_wheel_x, 0.0);
        assert_eq!(state.total_wheel_y, 3.0);
    }

    #[test]
    fn multi_frame_keyboard_demo_tracks_keys_chars_and_shortcuts() {
        let mut ctx = make_ctx();
        let mut state = InputsNavDemoState::new();

        // Frame 1: press Ctrl + A and submit text chars.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::A, true);
        ctx.add_input_character('H');
        ctx.add_input_character('i');
        run_frame(&mut ctx, &mut state, show_inputs_keyboard_demo);

        assert_eq!(state.key_press_counts[Key::LeftCtrl.index()], 1);
        assert_eq!(state.key_press_counts[Key::A.index()], 1);
        assert_eq!(state.last_shortcut_name, "Ctrl+A (Select All)");
        assert_eq!(state.shortcut_triggered_count, 1);
        assert_eq!(state.char_history_len, 2);
        assert_eq!(state.char_history_at(0), Some('H'));
        assert_eq!(state.char_history_at(1), Some('i'));

        // Frame 2: release A, press Shift + Z (Redo).
        ctx.add_key_event(Key::A, false);
        ctx.add_key_event(Key::LeftShift, true);
        ctx.add_key_event(Key::Z, true);
        run_frame(&mut ctx, &mut state, show_inputs_keyboard_demo);

        assert_eq!(state.last_key_released, Key::A);
        assert_eq!(state.last_shortcut_name, "Ctrl+Shift+Z (Redo)");
        assert_eq!(state.shortcut_triggered_count, 2);

        // Frame 3: only-active filter renders cleanly with no panic.
        state.show_only_active_keys = true;
        run_frame(&mut ctx, &mut state, show_inputs_keyboard_demo);
        assert!(ctx.frame_count == 3);
    }

    #[test]
    fn multi_frame_event_log_captures_all_categories_and_deduplicates_per_frame() {
        let mut ctx = make_ctx();
        // This test delivers conflicting events within a single frame on purpose.
        ctx.io.config_input_trickle_event_queue = false;
        let mut state = InputsNavDemoState::new();
        state.log_mouse_pos = true;

        // Frame 1: mouse pos + button down + wheel + key down + text.
        ctx.add_mouse_pos_event(50.0, 60.0);
        ctx.add_mouse_button_event(MouseButton::Right, true);
        ctx.add_mouse_wheel_event(0.0, -1.0);
        ctx.add_key_event(Key::Enter, true);
        ctx.add_input_character('!');
        run_frame(&mut ctx, &mut state, |ctx, st| {
            // Calling twice in the same frame must not duplicate events.
            st.record_frame_events(ctx);
            show_inputs_event_log_demo(ctx, st);
        });

        let kinds: Vec<InputEventKind> = state.iter_events().map(|e| e.kind).collect();
        assert!(kinds.contains(&InputEventKind::MousePos));
        assert!(kinds.contains(&InputEventKind::MouseButton));
        assert!(kinds.contains(&InputEventKind::MouseWheel));
        assert!(kinds.contains(&InputEventKind::Key));
        assert!(kinds.contains(&InputEventKind::Text));
        let count_after_f1 = state.event_count();
        assert_eq!(count_after_f1, 5);

        // Frame 2: losing focus also releases the held button and key.
        ctx.add_focus_event(false);
        run_frame(&mut ctx, &mut state, show_inputs_event_log_demo);
        assert_eq!(state.event_count(), 8);
        assert_eq!(
            state.event_at(7).map(|e| (e.kind, e.flag)),
            Some((InputEventKind::Focus, false))
        );

        // Formatting covers every variant cleanly.
        let mut fmt = StackFmt::<128>::new();
        for ev in state.iter_events() {
            format_event_detail(ev, &mut fmt);
            assert!(!fmt.is_empty());
        }
    }

    #[test]
    fn multi_frame_tabbing_focus_and_modal_default_focus() {
        let mut ctx = make_ctx();
        let mut state = InputsNavDemoState::new();

        // Frame 1: initial draw.
        run_frame(&mut ctx, &mut state, show_tabbing_focus_demo);

        // Frame 2: programmatic focus request targets input index 1.
        state.pending_focus_idx = Some(1);
        run_frame(&mut ctx, &mut state, show_tabbing_focus_demo);
        assert!(state.pending_focus_idx.is_none());
        assert_eq!(state.last_focused_slot, Some(TAB_INPUT_COUNT + 1));
        assert!(ctx.nav_id.is_valid());

        // Frame 3: Tab moves focus cursor visibility on.
        ctx.add_key_event(Key::Tab, true);
        run_frame(&mut ctx, &mut state, show_tabbing_focus_demo);
        assert!(ctx.nav_cursor_visible);

        // Frame 4: open default-focus modal and render it cleanly.
        ctx.add_key_event(Key::Tab, false);
        let mut popup_open_in_window = false;
        run_frame(&mut ctx, &mut state, |ctx, st| {
            ctx.open_popup("FocusDefaultModal");
            st.focus_modal_open = true;
            show_tabbing_focus_demo(ctx, st);
            popup_open_in_window = ctx.is_popup_open("FocusDefaultModal");
        });
        assert!(popup_open_in_window);
        assert!(state.focus_modal_open);
    }

    #[test]
    fn multi_frame_drag_drop_demo_and_lifecycle() {
        let mut ctx = make_ctx();
        let mut state = InputsNavDemoState::new();
        state.dnd_source_no_preview_tooltip = true;

        // Frame 1: idle render establishes window rects & button positions.
        run_frame(&mut ctx, &mut state, show_drag_drop_demo);
        assert!(!is_drag_drop_active(&state.drag_drop));

        // Frame 2: press on first cell (approx top area inside window after mode/flag controls).
        // Drive the real DragDropContext lifecycle explicitly through cell transfer verification.
        let src_bb = Rect::from_pos_size(Vec2::new(20.0, 20.0), Vec2::new(72.0, 48.0));
        let dst_bb = Rect::from_pos_size(Vec2::new(110.0, 20.0), Vec2::new(72.0, 48.0));
        let src_id = Id(501);
        let dst_id = Id(502);

        // Press on src.
        ctx.add_mouse_pos_event(40.0, 40.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        inputs_nav_new_frame(&ctx, &mut state);
        begin_demo_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        ctx.set_active_id(src_id, ctx.current_window_idx);
        ctx.active_id_mouse_button = Some(MouseButton::Left);
        ctx.end();
        ctx.end_frame();

        // Drag onto dst (arbitration frame).
        ctx.add_mouse_pos_event(140.0, 40.0);
        ctx.new_frame();
        inputs_nav_new_frame(&ctx, &mut state);
        begin_demo_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        let src_flags = state.current_source_flags();
        assert!(begin_drag_drop_source_ex(
            &mut state.drag_drop,
            &mut ctx,
            src_flags
        ));
        let _ = set_drag_drop_payload(&mut state.drag_drop, &ctx, DND_PAYLOAD_CELL, &0u32.to_le_bytes());
        end_drag_drop_source(&mut state.drag_drop, &mut ctx);
        ctx.item_add(dst_bb, dst_id);
        assert!(begin_drag_drop_target(&mut state.drag_drop, &ctx));
        let accept_flags = state.current_accept_flags();
        assert!(
            accept_drag_drop_payload_ex(
                &mut state.drag_drop,
                &mut ctx,
                Some(DND_PAYLOAD_CELL),
                accept_flags
            )
            .is_none()
        );
        end_drag_drop_target(&mut state.drag_drop);
        ctx.end();
        ctx.end_frame();

        // Release on dst (delivery frame).
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        inputs_nav_new_frame(&ctx, &mut state);
        begin_demo_window(&mut ctx);
        ctx.item_add(dst_bb, dst_id);
        assert!(begin_drag_drop_target(&mut state.drag_drop, &ctx));
        let accept_flags = state.current_accept_flags();
        let delivered_src = accept_drag_drop_payload_ex(
            &mut state.drag_drop,
            &mut ctx,
            Some(DND_PAYLOAD_CELL),
            accept_flags,
        )
        .and_then(|p| if p.is_delivery() { p.read_u32_le() } else { None });
        end_drag_drop_target(&mut state.drag_drop);
        ctx.end();
        ctx.end_frame();

        assert_eq!(delivered_src, Some(0));
        assert!(state.apply_dnd_transfer(0, 2));
        assert_eq!(state.dnd_names[2], "Bobby");

        // Next frame auto-clears the finished drag.
        ctx.new_frame();
        inputs_nav_new_frame(&ctx, &mut state);
        begin_demo_window(&mut ctx);
        show_drag_drop_demo(&mut ctx, &mut state);
        ctx.end();
        let _ = ctx.render();
        assert!(!is_drag_drop_active(&state.drag_drop));
    }

    #[test]
    fn full_gallery_renders_both_layouts_with_balanced_stacks_and_geometry() {
        let mut ctx = make_ctx();
        let mut state = InputsNavDemoState::new();

        // Collapsing headers layout (3 frames to warm up and verify stability).
        state.use_tab_layout = false;
        for f in 0..3 {
            ctx.add_mouse_pos_event(100.0 + f as f32 * 10.0, 120.0);
            ctx.new_frame();
            begin_demo_window(&mut ctx);
            show_inputs_nav_gallery_demo(&mut ctx, &mut state);
            ctx.end();
            let dd = ctx.render();
            assert!(!dd.vertices.is_empty());
            assert!(!dd.indices.is_empty());
            assert!(!dd.commands.is_empty());
        }

        // Tab bar layout (3 frames).
        state.use_tab_layout = true;
        for _ in 0..3 {
            ctx.new_frame();
            begin_demo_window(&mut ctx);
            show_inputs_nav_gallery_demo(&mut ctx, &mut state);
            ctx.end();
            let dd = ctx.render();
            assert!(!dd.vertices.is_empty());
            assert!(!dd.indices.is_empty());
        }
    }
}
