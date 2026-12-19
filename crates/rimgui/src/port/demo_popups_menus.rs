// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Faithful 1:1 Rust port of Dear ImGui's `imgui_demo.cpp` **Popups, Modal
//! Windows & Menus** gallery sections.
//!
//! All state is explicitly owned by [`PopupsMenusDemoState`] (no globals, no
//! `static mut`, no `Rc<RefCell<_>>`, no `unsafe`, zero external dependencies).
//! Render loops format transient labels into stack buffers ([`StackFmt`]) and
//! fixed-capacity records so steady-state frames avoid unnecessary heap churn.
//!
//! Reuses existing RimGui ported helpers where appropriate:
//! - [`crate::port::popup_stack`]: `PopupFlags`, `PopupPositionPolicy`,
//!   `PopupStackState`, `find_best_window_pos_for_popup_ex`, `popup_outer_rect`
//! - [`crate::port::menu_ext`]: `MenuItemFlags`, `MenuColumns`,
//!   `HoverDelayConfig`, `SubmenuHoverState`, `begin_main_menu_bar`,
//!   `begin_main_menu_bar_ex`, `end_main_menu_bar`, `calc_menu_item_layout`,
//!   `calc_menu_item_min_size`, `calc_menu_popup_rect`,
//!   `calc_submenu_arrow_triangle`, `menu_item_ex`, `menu_item_shortcut`
//! - [`crate::port::help_marker::help_marker`]
//! - [`crate::port::separator_text::separator_text`]
//!
//! Entry points:
//! - [`show_popups_demo`] — Basic popups, selection popups, toggle popups,
//!   nested popups, popup flags, and placement policy preview
//! - [`show_context_menus_demo`] — Item context menus, per-row context menus,
//!   configurable window context menu canvas, and clipboard actions
//! - [`show_modals_demo`] — Delete confirmation modal, stacked modals,
//!   keyword-validated confirmation modal, draft/apply settings modal, and
//!   modal styling/dimming controls
//! - [`show_nested_menus_demo`] — Multi-level cascading menus with viewport
//!   edge flipping, embedded widgets, `HoverDelayConfig`/`SubmenuHoverState`
//!   interactive lab, and `MenuColumns` alignment inspector
//! - [`show_menu_bar_demo`] — Viewport-top main menu bar and embedded window
//!   menu bar driving a live simulated document state
//! - [`show_popups_menus_gallery_demo`] — Combined showcase window pairing all
//!   five sections with a quick-action menu bar and live action log

use core::fmt::Write as _;

use crate::context::Context;
use crate::port::help_marker::help_marker;
use crate::port::menu_ext::{
    DEFAULT_MENU_ITEM_MIN_WIDTH, HoverDelayConfig, MenuColumns, MenuItemFlags, SubmenuHoverAction,
    SubmenuHoverState, begin_main_menu_bar, begin_main_menu_bar_ex, calc_menu_item_layout,
    calc_menu_item_min_size, calc_menu_popup_rect, calc_submenu_arrow_triangle, end_main_menu_bar,
    menu_item_ex, menu_item_shortcut,
};
use crate::port::popup_stack::{
    PopupFlags, PopupPositionPolicy, PopupStackState, find_best_window_pos_for_popup_ex,
    popup_outer_rect,
};
use crate::port::separator_text::separator_text;
use crate::tabs_menus::{begin_menu, begin_menu_bar, end_menu, end_menu_bar, menu_item};
use crate::types::{
    ButtonFlags, Col, Cond, Direction, HoveredFlags, MouseButton, Rect, StackFmt, Style, StyleVar,
    Vec2, Vec4, WindowFlags, find_rendered_text_end, im_col32,
};
use crate::widgets::{
    begin_combo, bullet_text, button, button_behavior, button_ex, checkbox, collapsing_header_ex,
    color_edit3, color_edit4, drag_float, drag_int, end_combo, input_text, input_text_hint,
    progress_bar_ex, radio_button_int, selectable, separator, set_tooltip, slider_float,
    slider_int, small_button, text, text_colored, text_disabled, text_wrapped,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Classic fish names used in Dear ImGui's `"Select.."` popup demo.
pub const POPUP_FISH_NAMES: [&str; 5] = ["Bream", "Haddock", "Mackerel", "Pollock", "Tilefish"];

/// Item names shown in stacked modal combo and popup pickers.
pub const POPUP_ITEM_NAMES: [&str; 4] = ["Alpha", "Beta", "Gamma", "Delta"];

/// Labels for configurable context menu mouse button selection.
pub const CONTEXT_MOUSE_BUTTON_LABELS: [&str; 3] = ["Left", "Right", "Middle"];

/// Simulated recent file entries displayed inside `"Open Recent"` submenus.
pub const RECENT_FILES: [&str; 5] = [
    "scene_main.rim",
    "materials.json",
    "ui_layout.ini",
    "audio_bank.cfg",
    "notes.md",
];

/// Theme names selectable from menu bar `"View -> Theme"` submenus.
pub const THEME_NAMES: [&str; 3] = ["Dark", "Light", "Classic"];

/// Text encoding labels used by the simulated menu bar document editor.
pub const ENCODING_NAMES: [&str; 4] = ["UTF-8", "UTF-16 LE", "ASCII", "ISO-8859-1"];

/// Line ending labels used by the simulated menu bar document editor.
pub const LINE_ENDING_NAMES: [&str; 2] = ["LF (\\n)", "CRLF (\\r\\n)"];

/// Blend modes displayed inside the nested menu `"Rendering -> Blend Mode"` branch.
pub const BLEND_MODE_NAMES: [&str; 3] = ["Normal", "Additive", "Multiply"];

/// Grid snap increments displayed inside the nested menu `"Transform -> Snap Grid"` branch.
pub const GRID_SNAP_VALUES: [i32; 5] = [1, 2, 4, 8, 16];

/// Zoom percentage presets shared between context menus and menu bars.
pub const ZOOM_PRESETS: [i32; 5] = [50, 75, 100, 150, 200];

/// Required keyword for the keyword-validated confirmation modal.
pub const CONFIRM_KEYWORD: &str = "CONFIRM";

/// Maximum number of entries retained in [`PopupsMenusDemoState::action_log`].
pub const ACTION_LOG_CAPACITY: usize = 32;

/// Maximum length of the fixed-size detail string stored per [`MenuActionEntry`].
const ACTION_DETAIL_MAX_BYTES: usize = 48;

/// Popup IDs used across the popups, context menus, modals, and nested menus sections.
pub const ID_SELECT_POPUP: &str = "my_select_popup";
pub const ID_TOGGLE_POPUP: &str = "my_toggle_popup";
pub const ID_FILE_POPUP: &str = "my_file_popup";
pub const ID_OUTER_INFO_POPUP: &str = "outer_info_popup";
pub const ID_INNER_INFO_POPUP: &str = "inner_info_popup";
pub const ID_CONTEXT_ITEM_POPUP: &str = "my_context_item";
pub const ID_CANVAS_CONTEXT_POPUP: &str = "canvas_context_menu";
pub const ID_DELETE_MODAL: &str = "Delete?##DemoModal";
pub const ID_STACKED_MODAL_1: &str = "Stacked 1##DemoModal";
pub const ID_STACKED_MODAL_2: &str = "Stacked 2##DemoModal";
pub const ID_CONFIRM_MODAL: &str = "Confirm Action##DemoModal";
pub const ID_SETTINGS_MODAL: &str = "Preferences##DemoModal";
pub const ID_CASCADING_ROOT_POPUP: &str = "cascading_root_popup";

/// Default modal backdrop dimming color alpha used by [`Style::dark`].
const DEFAULT_MODAL_DIM_RGB: [f32; 3] = [0.20, 0.20, 0.20];

// ---------------------------------------------------------------------------
// Supporting data models
// ---------------------------------------------------------------------------

/// Recorded popup, modal, or menu interaction event (zero-allocation fixed detail buffer).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MenuActionEntry {
    pub frame: i32,
    pub category: &'static str,
    pub action: &'static str,
    pub value: i32,
    detail_buf: [u8; ACTION_DETAIL_MAX_BYTES],
    detail_len: usize,
}

impl MenuActionEntry {
    /// Creates a new log entry, truncating `detail` on a UTF-8 char boundary if needed.
    pub fn new(
        frame: i32,
        category: &'static str,
        action: &'static str,
        value: i32,
        detail: &str,
    ) -> Self {
        let mut detail_buf = [0u8; ACTION_DETAIL_MAX_BYTES];
        let max_len = clamp_utf8_boundary(detail, ACTION_DETAIL_MAX_BYTES);
        detail_buf[..max_len].copy_from_slice(&detail.as_bytes()[..max_len]);
        Self {
            frame,
            category,
            action,
            value,
            detail_buf,
            detail_len: max_len,
        }
    }

    /// Returns the stored detail text slice.
    #[inline]
    pub fn detail(&self) -> &str {
        core::str::from_utf8(&self.detail_buf[..self.detail_len]).unwrap_or("")
    }
}

/// Per-row state for the interactive context menu item list.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextMenuItemState {
    pub name: String,
    pub enabled: bool,
    pub pinned: bool,
    pub counter: i32,
    pub color: [f32; 4],
}

impl ContextMenuItemState {
    pub fn new(name: &str, color: [f32; 4], pinned: bool) -> Self {
        Self {
            name: String::from(name),
            enabled: true,
            pinned,
            counter: 0,
            color,
        }
    }
}

/// Outcome recorded from the most recently closed modal dialog.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ModalDialogOutcome {
    #[default]
    None,
    Confirmed,
    Cancelled,
    Deleted,
    Applied,
    Bypassed,
    Dismissed,
}

impl ModalDialogOutcome {
    /// Human-readable label for diagnostics readouts.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Confirmed => "Confirmed",
            Self::Cancelled => "Cancelled",
            Self::Deleted => "Deleted",
            Self::Applied => "Applied",
            Self::Bypassed => "Bypassed (Don't ask again)",
            Self::Dismissed => "Dismissed",
        }
    }
}

/// Simulated document editor state driven by [`show_menu_bar_demo`].
#[derive(Clone, Debug, PartialEq)]
pub struct MenuBarDocumentState {
    pub doc_title: String,
    pub dirty: bool,
    pub word_wrap: bool,
    pub show_line_numbers: bool,
    pub show_minimap: bool,
    pub show_status_bar: bool,
    pub auto_save: bool,
    pub zoom_percent: i32,
    pub font_size: f32,
    pub encoding_idx: usize,
    pub line_ending_idx: usize,
    pub theme_idx: usize,
    pub undo_count: u32,
    pub redo_count: u32,
    pub new_count: u32,
    pub open_count: u32,
    pub save_count: u32,
    pub clipboard_op_count: u32,
    pub last_menu_command: &'static str,
}

impl Default for MenuBarDocumentState {
    fn default() -> Self {
        Self::new()
    }
}

impl MenuBarDocumentState {
    pub fn new() -> Self {
        Self {
            doc_title: String::from("untitled.rim"),
            dirty: false,
            word_wrap: true,
            show_line_numbers: true,
            show_minimap: false,
            show_status_bar: true,
            auto_save: false,
            zoom_percent: 100,
            font_size: 14.0,
            encoding_idx: 0,
            line_ending_idx: 0,
            theme_idx: 0,
            undo_count: 0,
            redo_count: 0,
            new_count: 0,
            open_count: 0,
            save_count: 0,
            clipboard_op_count: 0,
            last_menu_command: "Ready",
        }
    }
}

/// Configuration and interactive values for [`show_nested_menus_demo`].
#[derive(Clone, Debug, PartialEq)]
pub struct NestedMenuConfig {
    pub hover_config: HoverDelayConfig,
    pub flip_near_edge: bool,
    pub show_shortcuts: bool,
    pub show_disabled_items: bool,
    pub disable_submenu_branch: bool,
    pub selected_preset: usize,
    pub layer_toggles: [bool; 5],
    pub grid_snap: i32,
    pub opacity: f32,
    pub tint_rgb: [f32; 3],
    pub blend_mode: usize,
    pub file_enabled: bool,
    pub file_option_f: f32,
    pub file_option_n: i32,
    pub file_option_check: bool,
    pub last_command: &'static str,
    pub deep_leaf_clicks: u32,
}

impl Default for NestedMenuConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl NestedMenuConfig {
    pub fn new() -> Self {
        Self {
            hover_config: HoverDelayConfig::default(),
            flip_near_edge: true,
            show_shortcuts: true,
            show_disabled_items: true,
            disable_submenu_branch: false,
            selected_preset: 0,
            layer_toggles: [true, true, false, true, false],
            grid_snap: 4,
            opacity: 0.85,
            tint_rgb: [0.32, 0.65, 0.96],
            blend_mode: 0,
            file_enabled: true,
            file_option_f: 0.50,
            file_option_n: 3,
            file_option_check: true,
            last_command: "None",
            deep_leaf_clicks: 0,
        }
    }
}

/// Persistent interactive state for all **Popups, Modal Windows & Menus** demos.
///
/// Mirrors Dear ImGui's `static` locals inside `ShowDemoWindowPopups()` and
/// `ShowDemoWindowMenus()` without any global mutable state.
#[derive(Clone, Debug)]
pub struct PopupsMenusDemoState {
    // --- Popups section ---
    pub selected_fish: i32,
    pub toggle_popup_flag: bool,
    pub toggle_checkbox_a: bool,
    pub toggle_checkbox_b: bool,
    pub popup_option_count: i32,
    pub popup_slider_val: f32,
    pub popup_color: [f32; 4],
    pub popup_note: String,
    pub popup_no_reopen: bool,
    pub popup_no_open_over_existing: bool,
    pub popup_no_open_over_items: bool,
    pub popup_allow_escape: bool,
    pub popup_placement_policy: PopupPositionPolicy,
    pub popup_last_dir: Direction,
    pub popup_preview_anchor: [f32; 2],
    pub popup_preview_size: [f32; 2],
    pub popup_auto_close_count: u32,
    pub popup_keep_open_count: u32,
    pub popup_nested_inner_clicks: u32,
    pub popup_stack_mirror: PopupStackState,
    pub show_placement_preview: bool,
    pub button_label_idx: usize,

    // --- Context menus section ---
    pub context_name_buf: String,
    pub context_button_idx: usize,
    pub context_over_items: bool,
    pub context_items: [ContextMenuItemState; 4],
    pub selected_context_item: usize,
    pub context_bg_color: [f32; 4],
    pub context_grid_visible: bool,
    pub context_snap_enabled: bool,
    pub context_zoom: i32,
    pub context_window_triggers: u32,
    pub context_item_triggers: u32,
    pub context_last_target: &'static str,
    pub context_clipboard_preview: String,

    // --- Modals section ---
    pub dont_ask_me_next_time: bool,
    pub deleted_count: u32,
    pub cancelled_count: u32,
    pub stacked_depth_reached: usize,
    pub stacked_apply_count: u32,
    pub stacked_item_idx: usize,
    pub stacked_value: f32,
    pub stacked_toggle: bool,
    pub stacked_color: [f32; 4],
    pub settings_draft_name: String,
    pub settings_draft_volume: f32,
    pub settings_draft_vsync: bool,
    pub settings_draft_fps: i32,
    pub settings_applied_name: String,
    pub settings_applied_volume: f32,
    pub settings_applied_vsync: bool,
    pub settings_applied_fps: i32,
    pub modal_no_title_bar: bool,
    pub modal_no_resize: bool,
    pub modal_always_auto_resize: bool,
    pub modal_dim_alpha: f32,
    pub modal_custom_pos_enabled: bool,
    pub modal_custom_pos: [f32; 2],
    pub modal_last_outcome: ModalDialogOutcome,
    pub modal_confirm_text: String,
    pub modal_open_count: u32,
    pub modal_apply_count: u32,
    pub modal_pending_open: Option<&'static str>,

    // --- Nested menus section ---
    pub nested: NestedMenuConfig,
    pub submenu_hover_state: SubmenuHoverState,
    pub menu_columns: MenuColumns,
    pub nested_open_history: Vec<&'static str>,

    // --- Menu bar section ---
    pub show_main_menu_bar: bool,
    pub show_window_menu_bar_demo: bool,
    pub doc: MenuBarDocumentState,
    pub menu_bar_show_view_menu: bool,
    pub menu_bar_show_tools_menu: bool,
    pub menu_bar_show_bookmarks: bool,
    pub menu_bar_show_help_menu: bool,
    pub menu_bar_compact_spacing: bool,
    pub menu_bar_custom_height: f32,
    pub bookmark_flags: [bool; 4],
    pub recent_file_opens: [u32; 5],

    // --- Gallery UI & diagnostics ---
    pub show_action_log: bool,
    pub action_log: Vec<MenuActionEntry>,
    pub section_expand_popups: bool,
    pub section_expand_context: bool,
    pub section_expand_modals: bool,
    pub section_expand_nested: bool,
    pub section_expand_menu_bar: bool,
    pub total_frames_rendered: u64,
    pub active_modal_detected: bool,
}

impl Default for PopupsMenusDemoState {
    fn default() -> Self {
        Self::new()
    }
}

impl PopupsMenusDemoState {
    /// Creates a new state bundle initialized with Dear ImGui demo defaults.
    pub fn new() -> Self {
        Self {
            selected_fish: -1,
            toggle_popup_flag: true,
            toggle_checkbox_a: true,
            toggle_checkbox_b: false,
            popup_option_count: 1,
            popup_slider_val: 0.42,
            popup_color: [0.26, 0.59, 0.98, 1.0],
            popup_note: String::from("Editable inside popup"),
            popup_no_reopen: false,
            popup_no_open_over_existing: false,
            popup_no_open_over_items: false,
            popup_allow_escape: true,
            popup_placement_policy: PopupPositionPolicy::Default,
            popup_last_dir: Direction::None,
            popup_preview_anchor: [340.0, 210.0],
            popup_preview_size: [140.0, 96.0],
            popup_auto_close_count: 0,
            popup_keep_open_count: 0,
            popup_nested_inner_clicks: 0,
            popup_stack_mirror: PopupStackState::new(),
            show_placement_preview: true,
            button_label_idx: 0,

            context_name_buf: String::from("Edit name"),
            context_button_idx: 1, // Right-click default matching Dear ImGui
            context_over_items: true,
            context_items: [
                ContextMenuItemState::new("Transform Node", [0.35, 0.75, 0.95, 1.0], true),
                ContextMenuItemState::new("Mesh Renderer", [0.95, 0.62, 0.25, 1.0], false),
                ContextMenuItemState::new("Audio Emitter", [0.45, 0.85, 0.52, 1.0], false),
                ContextMenuItemState::new("Light Rig", [0.95, 0.85, 0.35, 1.0], true),
            ],
            selected_context_item: 0,
            context_bg_color: [0.12, 0.14, 0.18, 1.0],
            context_grid_visible: true,
            context_snap_enabled: false,
            context_zoom: 100,
            context_window_triggers: 0,
            context_item_triggers: 0,
            context_last_target: "None",
            context_clipboard_preview: String::new(),

            dont_ask_me_next_time: false,
            deleted_count: 0,
            cancelled_count: 0,
            stacked_depth_reached: 0,
            stacked_apply_count: 0,
            stacked_item_idx: 0,
            stacked_value: 1.5,
            stacked_toggle: false,
            stacked_color: [0.85, 0.35, 0.40, 1.0],
            settings_draft_name: String::from("RimGui Workspace"),
            settings_draft_volume: 0.75,
            settings_draft_vsync: true,
            settings_draft_fps: 60,
            settings_applied_name: String::from("RimGui Workspace"),
            settings_applied_volume: 0.75,
            settings_applied_vsync: true,
            settings_applied_fps: 60,
            modal_no_title_bar: false,
            modal_no_resize: false,
            modal_always_auto_resize: true,
            modal_dim_alpha: 0.55,
            modal_custom_pos_enabled: false,
            modal_custom_pos: [420.0, 220.0],
            modal_last_outcome: ModalDialogOutcome::None,
            modal_confirm_text: String::new(),
            modal_open_count: 0,
            modal_apply_count: 0,
            modal_pending_open: None,

            nested: NestedMenuConfig::new(),
            submenu_hover_state: SubmenuHoverState::new(),
            menu_columns: MenuColumns::new(),
            nested_open_history: Vec::with_capacity(16),

            show_main_menu_bar: false,
            show_window_menu_bar_demo: true,
            doc: MenuBarDocumentState::new(),
            menu_bar_show_view_menu: true,
            menu_bar_show_tools_menu: true,
            menu_bar_show_bookmarks: true,
            menu_bar_show_help_menu: true,
            menu_bar_compact_spacing: false,
            menu_bar_custom_height: 0.0,
            bookmark_flags: [true, false, true, false],
            recent_file_opens: [0; 5],

            show_action_log: true,
            action_log: Vec::with_capacity(ACTION_LOG_CAPACITY),
            section_expand_popups: true,
            section_expand_context: true,
            section_expand_modals: true,
            section_expand_nested: true,
            section_expand_menu_bar: true,
            total_frames_rendered: 0,
            active_modal_detected: false,
        }
    }

    /// Resets all interactive state back to defaults while preserving allocations.
    pub fn reset(&mut self) {
        let mut fresh = Self::new();
        fresh.action_log = core::mem::take(&mut self.action_log);
        fresh.action_log.clear();
        fresh.nested_open_history = core::mem::take(&mut self.nested_open_history);
        fresh.nested_open_history.clear();
        *self = fresh;
    }

    /// Computes the active [`PopupFlags`] bitfield from the popup option toggles.
    pub fn active_popup_flags(&self) -> PopupFlags {
        let btn = match self.context_button_idx {
            0 => MouseButton::Left,
            2 => MouseButton::Middle,
            _ => MouseButton::Right,
        };
        let mut bits = PopupFlags::NONE.with_mouse_button(btn).bits();
        if self.popup_no_reopen {
            bits |= PopupFlags::NO_REOPEN.bits();
        }
        if self.popup_no_open_over_existing {
            bits |= PopupFlags::NO_OPEN_OVER_EXISTING_POPUP.bits();
        }
        if self.popup_no_open_over_items {
            bits |= PopupFlags::NO_OPEN_OVER_ITEMS.bits();
        }
        PopupFlags::from_bits_retain(bits)
    }

    /// Returns the currently selected context menu mouse button.
    #[inline]
    pub const fn context_mouse_button(&self) -> MouseButton {
        match self.context_button_idx {
            0 => MouseButton::Left,
            2 => MouseButton::Middle,
            _ => MouseButton::Right,
        }
    }

    /// Returns the currently selected fish name, or `"<None>"` when unselected.
    #[inline]
    pub fn selected_fish_name(&self) -> &'static str {
        if self.selected_fish >= 0 {
            POPUP_FISH_NAMES
                .get(self.selected_fish as usize)
                .copied()
                .unwrap_or("<None>")
        } else {
            "<None>"
        }
    }

    /// Copies the currently applied settings into the modal draft buffer.
    pub fn begin_settings_draft(&mut self) {
        self.settings_draft_name.clear();
        self.settings_draft_name.push_str(&self.settings_applied_name);
        self.settings_draft_volume = self.settings_applied_volume;
        self.settings_draft_vsync = self.settings_applied_vsync;
        self.settings_draft_fps = self.settings_applied_fps;
    }

    /// Commits draft settings to the applied settings bundle.
    pub fn apply_settings_draft(&mut self) {
        self.settings_applied_name.clear();
        self.settings_applied_name.push_str(&self.settings_draft_name);
        self.settings_applied_volume = self.settings_draft_volume.clamp(0.0, 1.0);
        self.settings_applied_vsync = self.settings_draft_vsync;
        self.settings_applied_fps = self.settings_draft_fps.clamp(15, 360);
        self.modal_apply_count = self.modal_apply_count.saturating_add(1);
        self.modal_last_outcome = ModalDialogOutcome::Applied;
    }

    /// Returns `true` when the confirmation input matches [`CONFIRM_KEYWORD`] verbatim.
    #[inline]
    pub fn is_confirm_keyword_valid(&self) -> bool {
        self.modal_confirm_text == CONFIRM_KEYWORD
    }

    /// Appends a bounded event record to [`Self::action_log`].
    pub fn record_action(
        &mut self,
        frame: i32,
        category: &'static str,
        action: &'static str,
        value: i32,
        detail: &str,
    ) {
        if self.action_log.len() >= ACTION_LOG_CAPACITY {
            self.action_log.remove(0);
        }
        self.action_log
            .push(MenuActionEntry::new(frame, category, action, value, detail));
    }

    /// Appends a nested menu command label to the bounded breadcrumb history.
    pub fn record_nested_command(&mut self, command: &'static str) {
        self.nested.last_command = command;
        if self.nested_open_history.len() >= 12 {
            self.nested_open_history.remove(0);
        }
        self.nested_open_history.push(command);
    }

    /// Clears all entries in [`Self::action_log`].
    #[inline]
    pub fn clear_log(&mut self) {
        self.action_log.clear();
    }

    /// Number of recorded entries in [`Self::action_log`].
    #[inline]
    pub fn action_count(&self) -> usize {
        self.action_log.len()
    }

    /// Returns the most recently recorded action log entry, if any.
    #[inline]
    pub fn last_action(&self) -> Option<&MenuActionEntry> {
        self.action_log.last()
    }

    /// Computes window flags for modals based on the modal customization toggles.
    pub fn modal_window_flags(&self) -> WindowFlags {
        let mut bits = WindowFlags::NONE.bits();
        if self.modal_no_title_bar {
            bits |= WindowFlags::NO_TITLE_BAR.bits();
        }
        if self.modal_no_resize {
            bits |= WindowFlags::NO_RESIZE.bits();
        }
        if self.modal_always_auto_resize {
            bits |= WindowFlags::ALWAYS_AUTO_RESIZE.bits();
        }
        WindowFlags::from_bits_retain(bits)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn clamp_utf8_boundary(s: &str, mut max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    while max_bytes > 0 && !s.is_char_boundary(max_bytes) {
        max_bytes -= 1;
    }
    max_bytes
}

#[inline]
fn color_array_to_u32(col: [f32; 4]) -> u32 {
    let r = (col[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (col[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (col[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (col[3].clamp(0.0, 1.0) * 255.0).round() as u8;
    im_col32(r, g, b, a)
}

fn draw_inline_swatch(ctx: &mut Context, col: [f32; 4], size: f32) {
    let side = size.max(8.0);
    let pos = ctx.get_cursor_screen_pos();
    let max = Vec2::new(pos.x + side, pos.y + side);
    let dl_idx = ctx.current_window().draw_list_idx;
    let fill = color_array_to_u32(col);
    let border = ctx.get_color_u32(Col::Border);
    ctx.draw_lists[dl_idx].add_rect_filled(pos, max, fill);
    ctx.draw_lists[dl_idx].add_rect(pos, max, border);
    ctx.dummy(Vec2::new(side, side));
}

fn format_popup_flags_summary(flags: PopupFlags) -> StackFmt<96> {
    let mut out = StackFmt::<96>::new();
    let _ = write!(&mut out, "0x{:04X} [{}", flags.bits(), match flags.mouse_button() {
        MouseButton::Left => "LMB",
        MouseButton::Middle => "MMB",
        _ => "RMB",
    });
    if flags.no_reopen() {
        let _ = write!(&mut out, "|NoReopen");
    }
    if flags.no_open_over_existing_popup() {
        let _ = write!(&mut out, "|NoOverExist");
    }
    if flags.no_open_over_items() {
        let _ = write!(&mut out, "|NoOverItems");
    }
    let _ = write!(&mut out, "]");
    out
}

/// Renders a full-width cascading submenu row inside a popup menu, positioning
/// the child popup to the right (or flipping left near the viewport edge via
/// [`calc_menu_popup_rect`]).
///
/// Always pair a `true` return value with [`end_cascading_menu`].
fn begin_cascading_menu(
    ctx: &mut Context,
    label: &str,
    enabled: bool,
    flip_near_edge: bool,
    estimated_child_size: Vec2,
) -> bool {
    let visible = find_rendered_text_end(label);
    let (id, pos, avail_w, dl_idx, skipped) = {
        let win = ctx.current_window();
        (
            win.get_id_str(label),
            win.dc.cursor_pos,
            (win.work_rect.max.x - win.dc.cursor_pos.x).max(0.0),
            win.draw_list_idx,
            win.skip_items,
        )
    };
    if skipped {
        return false;
    }

    let fp = ctx.style.frame_padding;
    let spacing_x = ctx.style.item_spacing.x;
    let font_size = ctx.fonts.font_size;
    let label_sz = ctx.fonts.calc_text_size(visible);
    let mark_w = (font_size * 0.85).ceil();
    let min_sz = calc_menu_item_min_size(label_sz, Vec2::ZERO, mark_w, 0.0, spacing_x, fp);
    let row_h = ctx.get_frame_height().max(min_sz.y);
    let row_w = avail_w.max(min_sz.x).max(DEFAULT_MENU_ITEM_MIN_WIDTH);
    let layout = calc_menu_item_layout(
        pos,
        row_w,
        row_h,
        label_sz,
        Vec2::ZERO,
        mark_w,
        0.0,
        spacing_x,
        fp.x,
    );

    ctx.item_size(layout.row_rect.size(), fp.y);
    if !ctx.item_add(layout.row_rect, id) {
        return false;
    }

    if !enabled {
        ctx.begin_disabled(true);
    }
    let (pressed, hovered, _held) =
        button_behavior(ctx, layout.row_rect, id, ButtonFlags::PRESSED_ON_CLICK);
    if !enabled {
        ctx.end_disabled();
    }

    let is_open = ctx.is_popup_open_id(id);
    if enabled && pressed {
        if is_open {
            ctx.close_current_popup();
        } else {
            ctx.open_popup_id(id);
        }
    }

    let now_open = enabled && ctx.is_popup_open_id(id);
    if hovered || now_open {
        let bg = ctx.get_color_u32(if now_open {
            Col::HeaderActive
        } else {
            Col::HeaderHovered
        });
        ctx.draw_lists[dl_idx].add_rect_filled(layout.row_rect.min, layout.row_rect.max, bg);
    }

    let text_col = ctx.get_color_u32(if enabled {
        Col::Text
    } else {
        Col::TextDisabled
    });
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, layout.label_pos, text_col, visible);
    let tri = calc_submenu_arrow_triangle(layout.mark_center, font_size);
    ctx.draw_lists[dl_idx].add_triangle_filled(tri[0], tri[1], tri[2], text_col);

    if !now_open {
        return false;
    }

    let child_pos = if flip_near_edge {
        let vp = Rect::from_pos_size(Vec2::ZERO, ctx.io.display_size.max(Vec2::splat(64.0)));
        calc_menu_popup_rect(layout.row_rect, estimated_child_size, vp, true).min
    } else {
        layout.row_rect.tr()
    };
    ctx.set_next_window_pos(child_pos, Cond::ALWAYS);
    ctx.begin_popup_ex_id(id, label, WindowFlags::CHILD_MENU)
}

#[inline]
fn end_cascading_menu(ctx: &mut Context) {
    ctx.end_popup();
}

/// Faithful port of `ShowExampleMenuFile()` from `imgui_demo.cpp`.
///
/// Reused by both [`show_popups_demo`] (`"File Menu.."` button popup) and
/// [`show_menu_bar_demo`].
fn show_example_menu_file(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    let frame = ctx.frame_count;
    let sc = state.nested.show_shortcuts;
    text_disabled(ctx, "(demo menu)");
    if menu_item_shortcut(ctx, "New", sc.then_some("Ctrl+N"), false, true) {
        state.doc.doc_title.clear();
        let _ = write!(&mut state.doc.doc_title, "untitled_{}.rim", state.doc.new_count + 1);
        state.doc.new_count = state.doc.new_count.saturating_add(1);
        state.doc.dirty = false;
        state.doc.last_menu_command = "File::New";
        state.record_action(frame, "Menu", "File::New", state.doc.new_count as i32, "new doc");
    }
    if menu_item_shortcut(ctx, "Open", sc.then_some("Ctrl+O"), false, true) {
        state.doc.open_count = state.doc.open_count.saturating_add(1);
        state.doc.last_menu_command = "File::Open";
        state.record_action(frame, "Menu", "File::Open", state.doc.open_count as i32, "open");
    }
    if begin_cascading_menu(
        ctx,
        "Open Recent",
        true,
        state.nested.flip_near_edge,
        Vec2::new(190.0, 150.0),
    ) {
        for (idx, file_name) in RECENT_FILES.iter().enumerate() {
            let mut label_buf = StackFmt::<64>::new();
            let _ = write!(&mut label_buf, "{file_name} ({})", state.recent_file_opens[idx]);
            if menu_item(ctx, label_buf.as_str(), false) {
                state.recent_file_opens[idx] = state.recent_file_opens[idx].saturating_add(1);
                state.doc.doc_title.clear();
                state.doc.doc_title.push_str(file_name);
                state.doc.dirty = false;
                state.doc.open_count = state.doc.open_count.saturating_add(1);
                state.doc.last_menu_command = "File::OpenRecent";
                state.record_action(frame, "Menu", "OpenRecent", idx as i32, file_name);
            }
        }
        end_cascading_menu(ctx);
    }
    if menu_item_shortcut(ctx, "Save", sc.then_some("Ctrl+S"), false, true) {
        state.doc.save_count = state.doc.save_count.saturating_add(1);
        state.doc.dirty = false;
        state.doc.last_menu_command = "File::Save";
        state.record_action(frame, "Menu", "File::Save", state.doc.save_count as i32, "saved");
    }
    if menu_item_shortcut(ctx, "Save As..", sc.then_some("Ctrl+Shift+S"), false, true) {
        state.doc.save_count = state.doc.save_count.saturating_add(1);
        state.doc.dirty = false;
        state.doc.last_menu_command = "File::SaveAs";
        state.record_action(frame, "Menu", "File::SaveAs", state.doc.save_count as i32, "save as");
    }

    separator(ctx);
    if begin_cascading_menu(
        ctx,
        "Options",
        true,
        state.nested.flip_near_edge,
        Vec2::new(220.0, 180.0),
    ) {
        checkbox(ctx, "Enabled", &mut state.nested.file_enabled);
        let _ = ctx.begin_child_ex(
            "menu_options_child",
            Vec2::new(190.0, 56.0),
            true,
            WindowFlags::NONE,
        );
        text_disabled(ctx, "Child region inside menu");
        text(ctx, "Scrollable / framed content");
        ctx.end_child();
        slider_float(ctx, "Value##MenuOpt", &mut state.nested.file_option_f, 0.0, 1.0);
        drag_int(ctx, "Count##MenuOpt", &mut state.nested.file_option_n, 0.2, 0, 100);
        checkbox(ctx, "Check##MenuOpt", &mut state.nested.file_option_check);
        end_cascading_menu(ctx);
    }
    if begin_cascading_menu(
        ctx,
        "Disabled##MenuFile",
        false,
        state.nested.flip_near_edge,
        Vec2::new(150.0, 60.0),
    ) {
        end_cascading_menu(ctx);
    }
    if menu_item_ex(
        ctx,
        "Checked",
        None,
        state.doc.auto_save,
        true,
        MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
    ) {
        state.doc.auto_save = !state.doc.auto_save;
        state.record_action(
            frame,
            "Menu",
            "ToggleAutoSave",
            i32::from(state.doc.auto_save),
            if state.doc.auto_save { "on" } else { "off" },
        );
    }
    if menu_item_shortcut(ctx, "Quit", sc.then_some("Alt+F4"), false, true) {
        state.doc.last_menu_command = "File::Quit";
        state.record_action(frame, "Menu", "File::Quit", 0, "quit requested");
    }
}

/// Renders the shared application menu bar contents inside either
/// `begin_main_menu_bar()` or a window's `begin_menu_bar()`.
fn show_document_menu_bar_items(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    let frame = ctx.frame_count;
    let sc = state.nested.show_shortcuts;

    if begin_menu(ctx, "File") {
        show_example_menu_file(ctx, state);
        end_menu(ctx);
    }

    if begin_menu(ctx, "Edit") {
        if menu_item_shortcut(ctx, "Undo", sc.then_some("Ctrl+Z"), false, true) {
            state.doc.undo_count = state.doc.undo_count.saturating_add(1);
            state.doc.dirty = true;
            state.doc.last_menu_command = "Edit::Undo";
            state.record_action(frame, "MenuBar", "Edit::Undo", state.doc.undo_count as i32, "");
        }
        if menu_item_shortcut(
            ctx,
            "Redo",
            sc.then_some("Ctrl+Y"),
            false,
            state.doc.undo_count > 0,
        ) {
            state.doc.redo_count = state.doc.redo_count.saturating_add(1);
            state.doc.last_menu_command = "Edit::Redo";
            state.record_action(frame, "MenuBar", "Edit::Redo", state.doc.redo_count as i32, "");
        }
        separator(ctx);
        for (lbl, key) in [
            ("Cut", "Ctrl+X"),
            ("Copy", "Ctrl+C"),
            ("Paste", "Ctrl+V"),
            ("Select All", "Ctrl+A"),
        ] {
            if menu_item_shortcut(ctx, lbl, sc.then_some(key), false, true) {
                state.doc.clipboard_op_count = state.doc.clipboard_op_count.saturating_add(1);
                state.doc.last_menu_command = lbl;
                state.record_action(
                    frame,
                    "MenuBar",
                    lbl,
                    state.doc.clipboard_op_count as i32,
                    key,
                );
            }
        }
        separator(ctx);
        if menu_item(ctx, "Preferences..", false) {
            state.begin_settings_draft();
            state.modal_pending_open = Some(ID_SETTINGS_MODAL);
            state.record_action(frame, "MenuBar", "OpenPreferences", 0, "modal queued");
        }
        end_menu(ctx);
    }

    if state.menu_bar_show_view_menu && begin_menu(ctx, "View") {
        if menu_item_ex(
            ctx,
            "Word Wrap",
            None,
            state.doc.word_wrap,
            true,
            MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
        ) {
            state.doc.word_wrap = !state.doc.word_wrap;
            state.record_action(frame, "MenuBar", "WordWrap", i32::from(state.doc.word_wrap), "");
        }
        if menu_item_ex(
            ctx,
            "Line Numbers",
            None,
            state.doc.show_line_numbers,
            true,
            MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
        ) {
            state.doc.show_line_numbers = !state.doc.show_line_numbers;
        }
        if menu_item_ex(
            ctx,
            "Minimap",
            None,
            state.doc.show_minimap,
            true,
            MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
        ) {
            state.doc.show_minimap = !state.doc.show_minimap;
        }
        if menu_item_ex(
            ctx,
            "Status Bar",
            None,
            state.doc.show_status_bar,
            true,
            MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
        ) {
            state.doc.show_status_bar = !state.doc.show_status_bar;
        }
        separator(ctx);
        if begin_cascading_menu(
            ctx,
            "Zoom",
            true,
            state.nested.flip_near_edge,
            Vec2::new(150.0, 140.0),
        ) {
            for &pct in &ZOOM_PRESETS {
                let mut zbuf = StackFmt::<32>::new();
                let _ = write!(&mut zbuf, "{pct}%");
                if menu_item(ctx, zbuf.as_str(), state.doc.zoom_percent == pct) {
                    state.doc.zoom_percent = pct;
                    state.doc.last_menu_command = "View::Zoom";
                    state.record_action(frame, "MenuBar", "Zoom", pct, zbuf.as_str());
                }
            }
            separator(ctx);
            if menu_item_shortcut(ctx, "Reset Zoom", sc.then_some("Ctrl+0"), false, true) {
                state.doc.zoom_percent = 100;
            }
            end_cascading_menu(ctx);
        }
        if begin_cascading_menu(
            ctx,
            "Theme",
            true,
            state.nested.flip_near_edge,
            Vec2::new(150.0, 100.0),
        ) {
            for (idx, theme_name) in THEME_NAMES.iter().enumerate() {
                if menu_item(ctx, theme_name, state.doc.theme_idx == idx) {
                    state.doc.theme_idx = idx;
                    ctx.style = match idx {
                        1 => Style::light(),
                        2 => Style::classic(),
                        _ => Style::dark(),
                    };
                    state.doc.last_menu_command = theme_name;
                    state.record_action(frame, "MenuBar", "Theme", idx as i32, theme_name);
                }
            }
            end_cascading_menu(ctx);
        }
        end_menu(ctx);
    }

    if state.menu_bar_show_tools_menu && begin_menu(ctx, "Tools") {
        slider_float(ctx, "Font Size##MBTool", &mut state.doc.font_size, 10.0, 26.0);
        if begin_cascading_menu(
            ctx,
            "Encoding",
            true,
            state.nested.flip_near_edge,
            Vec2::new(160.0, 120.0),
        ) {
            for (idx, enc) in ENCODING_NAMES.iter().enumerate() {
                if menu_item(ctx, enc, state.doc.encoding_idx == idx) {
                    state.doc.encoding_idx = idx;
                    state.record_action(frame, "MenuBar", "Encoding", idx as i32, enc);
                }
            }
            end_cascading_menu(ctx);
        }
        if begin_cascading_menu(
            ctx,
            "Line Ending",
            true,
            state.nested.flip_near_edge,
            Vec2::new(160.0, 80.0),
        ) {
            for (idx, le) in LINE_ENDING_NAMES.iter().enumerate() {
                if menu_item(ctx, le, state.doc.line_ending_idx == idx) {
                    state.doc.line_ending_idx = idx;
                    state.record_action(frame, "MenuBar", "LineEnding", idx as i32, le);
                }
            }
            end_cascading_menu(ctx);
        }
        separator(ctx);
        if menu_item(ctx, "Clear Action Log", false) {
            state.clear_log();
        }
        end_menu(ctx);
    }

    if state.menu_bar_show_bookmarks && begin_menu(ctx, "Bookmarks") {
        const LABELS: [&str; 4] = [
            "Header Guard",
            "Main Render Loop",
            "Popup Stack",
            "Unit Tests",
        ];
        for (i, label) in LABELS.iter().enumerate() {
            if menu_item_ex(
                ctx,
                label,
                None,
                state.bookmark_flags[i],
                true,
                MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
            ) {
                state.bookmark_flags[i] = !state.bookmark_flags[i];
                state.record_action(
                    frame,
                    "MenuBar",
                    "Bookmark",
                    i as i32,
                    if state.bookmark_flags[i] { "pinned" } else { "cleared" },
                );
            }
        }
        end_menu(ctx);
    }

    if state.menu_bar_show_help_menu && begin_menu(ctx, "Help") {
        if menu_item(ctx, "Toggle Action Log", state.show_action_log) {
            state.show_action_log = !state.show_action_log;
        }
        if menu_item(ctx, "Main Menu Bar", state.show_main_menu_bar) {
            state.show_main_menu_bar = !state.show_main_menu_bar;
        }
        separator(ctx);
        text_disabled(ctx, "RimGui Popups & Menus 1:1 Demo");
        end_menu(ctx);
    }
}

/// Renders the compact scrollable event log panel shared by the gallery window.
fn show_action_log_panel(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    separator_text(ctx, "Action Log");
    let mut header_buf = StackFmt::<96>::new();
    let _ = write!(
        &mut header_buf,
        "Recorded events: {} / {} (open popups: {}, begin depth: {})",
        state.action_log.len(),
        ACTION_LOG_CAPACITY,
        ctx.open_popup_stack.len(),
        ctx.begin_popup_stack.len()
    );
    text_disabled(ctx, header_buf.as_str());
    ctx.same_line();
    if small_button(ctx, "Clear Log") {
        state.clear_log();
    }

    let avail_w = ctx.get_content_region_avail().x.max(240.0);
    let _ = ctx.begin_child_ex(
        "popups_action_log_child",
        Vec2::new(avail_w, 112.0),
        true,
        WindowFlags::NONE,
    );
    if state.action_log.is_empty() {
        text_disabled(ctx, "Interact with any popup, context menu, modal, or menu bar item...");
    } else {
        for entry in state.action_log.iter().rev() {
            let mut row = StackFmt::<128>::new();
            if entry.detail().is_empty() {
                let _ = write!(
                    &mut row,
                    "[f{:04}] [{}] {} ({})",
                    entry.frame, entry.category, entry.action, entry.value
                );
            } else {
                let _ = write!(
                    &mut row,
                    "[f{:04}] [{}] {} ({}) - {}",
                    entry.frame,
                    entry.category,
                    entry.action,
                    entry.value,
                    entry.detail()
                );
            }
            text(ctx, row.as_str());
        }
    }
    ctx.end_child();
}

// ---------------------------------------------------------------------------
// 1. Popups demo (imgui_demo.cpp -> Popups)
// ---------------------------------------------------------------------------

/// Renders the **Popups** section from `imgui_demo.cpp`:
/// - `"Select.."` fish selection popup
/// - `"Toggle.."` popup combining auto-closing & keep-open items plus widgets
/// - `"File Menu.."` reusable popup menu delegating to [`show_example_menu_file`]
/// - Nested popup inside popup demonstrating `close_current_popup()`
/// - Interactive `PopupFlags` inspector and `find_best_window_pos_for_popup_ex`
///   placement policy visualizer
pub fn show_popups_demo(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    let frame = ctx.frame_count;
    text_wrapped(
        ctx,
        "When a popup is active, it inhibits interacting with windows that are behind the popup. Clicking outside the popup closes it.",
    );

    // Simple selection popup (classic "Bream", "Haddock", "Mackerel", "Pollock", "Tilefish").
    if button(ctx, "Select..") {
        ctx.open_popup(ID_SELECT_POPUP);
        state.record_action(frame, "Popup", "Open", 0, ID_SELECT_POPUP);
    }
    ctx.same_line();
    text_unformatted_fish(ctx, state.selected_fish_name());
    ctx.same_line();
    help_marker(ctx, "Classic single-choice popup using ctx.open_popup / ctx.begin_popup.");

    if ctx.begin_popup(ID_SELECT_POPUP) {
        separator_text(ctx, "Aquarium");
        for (i, fish) in POPUP_FISH_NAMES.iter().enumerate() {
            if selectable(ctx, fish, state.selected_fish == i as i32) {
                state.selected_fish = i as i32;
                state.popup_auto_close_count = state.popup_auto_close_count.saturating_add(1);
                state.record_action(frame, "Popup", "SelectFish", i as i32, fish);
                ctx.close_current_popup();
            }
        }
        ctx.end_popup();
    }

    // Popup with toggle state, keep-open rows, and embedded controls.
    if button(ctx, "Toggle..") {
        ctx.open_popup(ID_TOGGLE_POPUP);
        state.record_action(frame, "Popup", "Open", 0, ID_TOGGLE_POPUP);
    }
    ctx.same_line();
    let mut toggle_summary = StackFmt::<96>::new();
    let _ = write!(
        &mut toggle_summary,
        "Toggle={} | auto={} | keep_open={}",
        state.toggle_popup_flag, state.popup_auto_close_count, state.popup_keep_open_count
    );
    text_disabled(ctx, toggle_summary.as_str());

    if ctx.begin_popup(ID_TOGGLE_POPUP) {
        if menu_item_ex(
            ctx,
            "Keep Open Toggle",
            None,
            state.toggle_popup_flag,
            true,
            MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
        ) {
            state.toggle_popup_flag = !state.toggle_popup_flag;
            state.popup_keep_open_count = state.popup_keep_open_count.saturating_add(1);
            state.record_action(
                frame,
                "Popup",
                "KeepOpenToggle",
                i32::from(state.toggle_popup_flag),
                "stay open",
            );
        }
        separator(ctx);
        checkbox(ctx, "Option A##PopupTog", &mut state.toggle_checkbox_a);
        checkbox(ctx, "Option B##PopupTog", &mut state.toggle_checkbox_b);
        slider_int(ctx, "Count##PopupTog", &mut state.popup_option_count, 0, 10);
        slider_float(ctx, "Weight##PopupTog", &mut state.popup_slider_val, 0.0, 1.0);
        color_edit4(ctx, "Tint##PopupTog", &mut state.popup_color);
        input_text(ctx, "Note##PopupTog", &mut state.popup_note, 64);
        separator(ctx);
        if button(ctx, "Apply & Close") {
            state.popup_auto_close_count = state.popup_auto_close_count.saturating_add(1);
            state.record_action(frame, "Popup", "ApplyClose", state.popup_option_count, "closed");
            ctx.close_current_popup();
        }
        ctx.same_line();
        if button(ctx, "Dismiss") {
            ctx.close_current_popup();
        }
        ctx.end_popup();
    }

    // Reusable file menu popup.
    if button(ctx, "File Menu..") {
        ctx.open_popup(ID_FILE_POPUP);
        state.record_action(frame, "Popup", "Open", 0, ID_FILE_POPUP);
    }
    ctx.same_line();
    if button(ctx, "Nested Popup..") {
        ctx.open_popup(ID_OUTER_INFO_POPUP);
        state.record_action(frame, "Popup", "Open", 0, ID_OUTER_INFO_POPUP);
    }
    ctx.same_line();
    if button(ctx, "Dynamic Label##DynPopupBtn") {
        state.button_label_idx = (state.button_label_idx + 1) % POPUP_ITEM_NAMES.len();
        state.record_action(
            frame,
            "Popup",
            "CycleLabel",
            state.button_label_idx as i32,
            POPUP_ITEM_NAMES[state.button_label_idx],
        );
    }
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "Click to cycle label while keeping popup ID stable via ##DynPopupBtn");
    }

    if ctx.begin_popup(ID_FILE_POPUP) {
        show_example_menu_file(ctx, state);
        ctx.end_popup();
    }

    // Nested popup inside popup.
    if ctx.begin_popup(ID_OUTER_INFO_POPUP) {
        text(ctx, "Outer popup (level 1)");
        text_disabled(ctx, "Opening the child popup preserves this parent on open_popup_stack.");
        if button(ctx, "Open Inner Popup") {
            ctx.open_popup(ID_INNER_INFO_POPUP);
            state.record_action(frame, "Popup", "OpenInner", 2, ID_INNER_INFO_POPUP);
        }
        ctx.same_line();
        if button(ctx, "Close Outer") {
            ctx.close_current_popup();
        }
        if ctx.begin_popup(ID_INNER_INFO_POPUP) {
            text(ctx, "Inner popup (level 2)");
            let mut clicks_buf = StackFmt::<48>::new();
            let _ = write!(&mut clicks_buf, "Inner clicks: {}", state.popup_nested_inner_clicks);
            text_disabled(ctx, clicks_buf.as_str());
            if button(ctx, "Increment Inner") {
                state.popup_nested_inner_clicks = state.popup_nested_inner_clicks.saturating_add(1);
                state.record_action(
                    frame,
                    "Popup",
                    "InnerClick",
                    state.popup_nested_inner_clicks as i32,
                    "level 2",
                );
            }
            ctx.same_line();
            if button(ctx, "Close Inner Only") {
                ctx.close_current_popup();
            }
            ctx.end_popup();
        }
        ctx.end_popup();
    }

    // Interactive PopupFlags inspector.
    ctx.spacing();
    separator_text(ctx, "Popup Flags & Placement Policy");
    checkbox(ctx, "NO_REOPEN", &mut state.popup_no_reopen);
    ctx.same_line();
    checkbox(ctx, "NO_OPEN_OVER_EXISTING_POPUP", &mut state.popup_no_open_over_existing);
    checkbox(ctx, "NO_OPEN_OVER_ITEMS", &mut state.popup_no_open_over_items);
    ctx.same_line();
    checkbox(ctx, "Allow Escape Close", &mut state.popup_allow_escape);

    let flags = state.active_popup_flags();
    let flags_summary = format_popup_flags_summary(flags);
    let mut flags_line = StackFmt::<128>::new();
    let _ = write!(&mut flags_line, "Computed PopupFlags: {}", flags_summary.as_str());
    text_disabled(ctx, flags_line.as_str());

    // Position policy radio selector.
    let mut policy_idx = match state.popup_placement_policy {
        PopupPositionPolicy::Default => 0,
        PopupPositionPolicy::ComboBox => 1,
        PopupPositionPolicy::Tooltip => 2,
    };
    radio_button_int(ctx, "Default Policy", &mut policy_idx, 0);
    ctx.same_line();
    radio_button_int(ctx, "ComboBox Policy", &mut policy_idx, 1);
    ctx.same_line();
    radio_button_int(ctx, "Tooltip Policy", &mut policy_idx, 2);
    state.popup_placement_policy = match policy_idx {
        1 => PopupPositionPolicy::ComboBox,
        2 => PopupPositionPolicy::Tooltip,
        _ => PopupPositionPolicy::Default,
    };

    checkbox(ctx, "Show Placement Visualizer", &mut state.show_placement_preview);
    if state.show_placement_preview {
        show_popup_placement_visualizer(ctx, state);
    }

    // Update mirror stack telemetry cleanly.
    state.popup_stack_mirror.new_frame(ctx.io.delta_time);
    let mut stack_buf = StackFmt::<128>::new();
    let _ = write!(
        &mut stack_buf,
        "Core open_popup_stack: {} | begin_popup_stack: {} | mirror dim: {:.2}",
        ctx.open_popup_stack.len(),
        ctx.begin_popup_stack.len(),
        state.popup_stack_mirror.modal_dim_ratio()
    );
    text_disabled(ctx, stack_buf.as_str());
}

fn text_unformatted_fish(ctx: &mut Context, name: &str) {
    let mut buf = StackFmt::<48>::new();
    let _ = write!(&mut buf, "{name}");
    text(ctx, buf.as_str());
}

/// Interactive miniature viewport demonstrating `find_best_window_pos_for_popup_ex`
/// clamping and flipping behavior for `Default`, `ComboBox`, and `Tooltip`.
fn show_popup_placement_visualizer(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    let outer = Rect::from_pos_size(Vec2::new(8.0, 8.0), Vec2::new(360.0, 160.0));
    let mut sim_dir = state.popup_last_dir;
    let ref_pos = Vec2::new(state.popup_preview_anchor[0], state.popup_preview_anchor[1]);
    let pop_size = Vec2::new(state.popup_preview_size[0], state.popup_preview_size[1]);
    let avoid = if state.popup_placement_policy == PopupPositionPolicy::Tooltip {
        Rect::from_pos_size(ref_pos - Vec2::new(10.0, 10.0), Vec2::new(24.0, 24.0))
    } else {
        Rect::ZERO
    };
    let placed = find_best_window_pos_for_popup_ex(
        ref_pos,
        pop_size,
        &mut sim_dir,
        outer,
        avoid,
        state.popup_placement_policy,
    );
    state.popup_last_dir = sim_dir;

    drag_float(ctx, "Anchor X##PopViz", &mut state.popup_preview_anchor[0], 2.0, 0.0, 380.0);
    ctx.same_line();
    drag_float(ctx, "Anchor Y##PopViz", &mut state.popup_preview_anchor[1], 2.0, 0.0, 180.0);

    let canvas_pos = ctx.get_cursor_screen_pos();
    let canvas_sz = Vec2::new(376.0, 176.0);
    let dl_idx = ctx.current_window().draw_list_idx;

    let bg_col = im_col32(22, 26, 34, 255);
    let outer_col = im_col32(80, 110, 150, 255);
    let popup_fill = im_col32(60, 130, 230, 160);
    let popup_border = im_col32(130, 190, 255, 255);
    let anchor_col = im_col32(255, 190, 60, 255);

    ctx.draw_lists[dl_idx].add_rect_filled(canvas_pos, canvas_pos + canvas_sz, bg_col);
    ctx.draw_lists[dl_idx].add_rect(canvas_pos + outer.min, canvas_pos + outer.max, outer_col);
    ctx.draw_lists[dl_idx].add_rect_filled(
        canvas_pos + placed,
        canvas_pos + placed + pop_size,
        popup_fill,
    );
    ctx.draw_lists[dl_idx].add_rect(
        canvas_pos + placed,
        canvas_pos + placed + pop_size,
        popup_border,
    );
    ctx.draw_lists[dl_idx].add_rect_filled(
        canvas_pos + ref_pos - Vec2::splat(3.0),
        canvas_pos + ref_pos + Vec2::splat(3.0),
        anchor_col,
    );
    ctx.dummy(canvas_sz);

    let vp_outer = popup_outer_rect(&ctx.io, &ctx.style);
    let mut readout = StackFmt::<128>::new();
    let _ = write!(
        &mut readout,
        "Placed: ({:.0}, {:.0}) | dir={:?} | screen_safe=({:.0}x{:.0})",
        placed.x,
        placed.y,
        sim_dir,
        vp_outer.width(),
        vp_outer.height()
    );
    text_disabled(ctx, readout.as_str());
}

// ---------------------------------------------------------------------------
// 2. Context menus demo (imgui_demo.cpp -> Context menus)
// ---------------------------------------------------------------------------

/// Renders the **Context menus** section from `imgui_demo.cpp`:
/// - Selectable item with inline `"Edit name"` context menu (`begin_popup_context_item`)
/// - Per-item context menu list with `push_id_int`, clipboard copy, enable/pin/color actions
/// - Configurable mouse button (`Left` / `Right` / `Middle`) and `over_items` flag
/// - Dedicated interactive canvas window calling `begin_popup_context_window_ex`
pub fn show_context_menus_demo(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    let frame = ctx.frame_count;
    text_wrapped(
        ctx,
        "Right-click (or use the configured mouse button below) on items or on empty canvas space to open context menus.",
    );

    // Classic imgui_demo.cpp selectable item with inline text editor inside popup.
    let mut val_buf = StackFmt::<96>::new();
    let _ = write!(&mut val_buf, "Value = {} (right-click me)", state.context_name_buf);
    let _ = selectable(ctx, val_buf.as_str(), false);
    if ctx.begin_popup_context_item(Some(ID_CONTEXT_ITEM_POPUP)) {
        state.context_last_target = "Value selectable";
        if selectable(ctx, "Set to zero", false) {
            state.context_name_buf.clear();
            state.context_name_buf.push_str("0.0");
            state.context_item_triggers = state.context_item_triggers.saturating_add(1);
            state.record_action(frame, "Context", "SetZero", 0, "0.0");
            ctx.close_current_popup();
        }
        if selectable(ctx, "Set to PI", false) {
            state.context_name_buf.clear();
            state.context_name_buf.push_str("3.14159");
            state.context_item_triggers = state.context_item_triggers.saturating_add(1);
            state.record_action(frame, "Context", "SetPI", 0, "3.14159");
            ctx.close_current_popup();
        }
        if selectable(ctx, "Reset label", false) {
            state.context_name_buf.clear();
            state.context_name_buf.push_str("Edit name");
            state.context_item_triggers = state.context_item_triggers.saturating_add(1);
            state.record_action(frame, "Context", "ResetLabel", 0, "Edit name");
            ctx.close_current_popup();
        }
        separator(ctx);
        text_disabled(ctx, "Edit inline:");
        input_text(ctx, "##CtxEditName", &mut state.context_name_buf, 64);
        if button(ctx, "Close##CtxClose") {
            ctx.close_current_popup();
        }
        ctx.end_popup();
    }
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "Right-click to open item context menu");
    }

    // Per-row context menu list demonstrating ID stack scoping.
    separator_text(ctx, "Per-Item Context Menus");
    let mut copy_payload: Option<String> = None;
    for i in 0..state.context_items.len() {
        ctx.push_id_int(i as i32);
        let row_color = state.context_items[i].color;
        draw_inline_swatch(ctx, row_color, 14.0);
        ctx.same_line();

        let mut row_label = StackFmt::<96>::new();
        let pin_mark = if state.context_items[i].pinned { "[*] " } else { "" };
        let en_mark = if state.context_items[i].enabled { "" } else { " (disabled)" };
        let _ = write!(
            &mut row_label,
            "{}{}  (count={}){}",
            pin_mark, state.context_items[i].name, state.context_items[i].counter, en_mark
        );
        if selectable(ctx, row_label.as_str(), state.selected_context_item == i) {
            state.selected_context_item = i;
        }
        if ctx.begin_popup_context_item(Some("##RowContextMenu")) {
            state.context_last_target = "Row item";
            let mut inc_event: Option<(i32, String)> = None;
            let mut reset_event: Option<String> = None;
            {
                let item = &mut state.context_items[i];
                if menu_item(ctx, "Increment Count", false) {
                    item.counter = item.counter.saturating_add(1);
                    inc_event = Some((item.counter, item.name.clone()));
                }
                if menu_item(ctx, "Reset Count", false) {
                    item.counter = 0;
                    reset_event = Some(item.name.clone());
                }
                if menu_item_ex(
                    ctx,
                    "Enabled",
                    None,
                    item.enabled,
                    true,
                    MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
                ) {
                    item.enabled = !item.enabled;
                }
                if menu_item_ex(
                    ctx,
                    "Pinned",
                    None,
                    item.pinned,
                    true,
                    MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
                ) {
                    item.pinned = !item.pinned;
                }
                if menu_item(ctx, "Copy Name", false) {
                    copy_payload = Some(item.name.clone());
                }
                separator(ctx);
                color_edit4(ctx, "Swatch##CtxRowColor", &mut item.color);
            }
            if let Some((cnt, name)) = inc_event {
                state.context_item_triggers = state.context_item_triggers.saturating_add(1);
                state.record_action(frame, "Context", "RowIncrement", cnt, &name);
            }
            if let Some(name) = reset_event {
                state.context_item_triggers = state.context_item_triggers.saturating_add(1);
                state.record_action(frame, "Context", "RowReset", 0, &name);
            }
            ctx.end_popup();
        }
        ctx.pop_id();
    }
    if let Some(text_to_copy) = copy_payload {
        ctx.set_clipboard_text(&text_to_copy);
        state.context_clipboard_preview.clear();
        state.context_clipboard_preview.push_str(&text_to_copy);
        state.context_item_triggers = state.context_item_triggers.saturating_add(1);
        state.record_action(frame, "Context", "CopyName", 0, &text_to_copy);
    }

    // Window context menu configuration & interactive canvas.
    ctx.spacing();
    separator_text(ctx, "Window Context Menu Canvas");
    let mut btn_idx = state.context_button_idx as i32;
    for (i, lbl) in CONTEXT_MOUSE_BUTTON_LABELS.iter().enumerate() {
        if i > 0 {
            ctx.same_line();
        }
        radio_button_int(ctx, lbl, &mut btn_idx, i as i32);
    }
    state.context_button_idx = (btn_idx.max(0) as usize).min(2);
    ctx.same_line();
    checkbox(ctx, "Allow over items", &mut state.context_over_items);

    let canvas_avail = Vec2::new(ctx.get_content_region_avail().x.max(260.0), 120.0);
    let _ = ctx.begin_child_ex(
        "context_canvas_child",
        canvas_avail,
        true,
        WindowFlags::NONE,
    );
    let canvas_origin = ctx.get_cursor_screen_pos();
    let inner_sz = ctx.get_content_region_avail().max(Vec2::new(120.0, 80.0));
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled(
        canvas_origin,
        canvas_origin + inner_sz,
        color_array_to_u32(state.context_bg_color),
    );
    if state.context_grid_visible {
        let step = (24.0 * (state.context_zoom as f32 / 100.0)).max(8.0);
        let grid_col = im_col32(255, 255, 255, 28);
        let mut x = canvas_origin.x;
        while x < canvas_origin.x + inner_sz.x {
            ctx.draw_lists[dl_idx].add_line(
                Vec2::new(x, canvas_origin.y),
                Vec2::new(x, canvas_origin.y + inner_sz.y),
                grid_col,
                1.0,
            );
            x += step;
        }
        let mut y = canvas_origin.y;
        while y < canvas_origin.y + inner_sz.y {
            ctx.draw_lists[dl_idx].add_line(
                Vec2::new(canvas_origin.x, y),
                Vec2::new(canvas_origin.x + inner_sz.x, y),
                grid_col,
                1.0,
            );
            y += step;
        }
    }

    let mut canvas_lbl = StackFmt::<96>::new();
    let _ = write!(
        &mut canvas_lbl,
        "{}-click canvas | grid={} | snap={} | zoom={}%",
        CONTEXT_MOUSE_BUTTON_LABELS[state.context_button_idx],
        state.context_grid_visible,
        state.context_snap_enabled,
        state.context_zoom
    );
    text(ctx, canvas_lbl.as_str());
    let _ = small_button(ctx, "Canvas Item (test over_items)");

    let mouse_btn = state.context_mouse_button();
    if ctx.begin_popup_context_window_ex(
        Some(ID_CANVAS_CONTEXT_POPUP),
        mouse_btn,
        state.context_over_items,
    ) {
        state.context_last_target = "Canvas window";
        if menu_item_ex(
            ctx,
            "Show Grid",
            None,
            state.context_grid_visible,
            true,
            MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
        ) {
            state.context_grid_visible = !state.context_grid_visible;
            state.context_window_triggers = state.context_window_triggers.saturating_add(1);
            state.record_action(
                frame,
                "Context",
                "ToggleGrid",
                i32::from(state.context_grid_visible),
                "",
            );
        }
        if menu_item_ex(
            ctx,
            "Snap to Grid",
            None,
            state.context_snap_enabled,
            true,
            MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
        ) {
            state.context_snap_enabled = !state.context_snap_enabled;
            state.context_window_triggers = state.context_window_triggers.saturating_add(1);
            state.record_action(
                frame,
                "Context",
                "ToggleSnap",
                i32::from(state.context_snap_enabled),
                "",
            );
        }
        if begin_cascading_menu(
            ctx,
            "Canvas Zoom",
            true,
            state.nested.flip_near_edge,
            Vec2::new(140.0, 140.0),
        ) {
            for &pct in &ZOOM_PRESETS {
                let mut zbuf = StackFmt::<24>::new();
                let _ = write!(&mut zbuf, "{pct}%");
                if menu_item(ctx, zbuf.as_str(), state.context_zoom == pct) {
                    state.context_zoom = pct;
                    state.context_window_triggers = state.context_window_triggers.saturating_add(1);
                    state.record_action(frame, "Context", "CanvasZoom", pct, zbuf.as_str());
                }
            }
            end_cascading_menu(ctx);
        }
        separator(ctx);
        color_edit4(ctx, "Background##CtxBg", &mut state.context_bg_color);
        if menu_item(ctx, "Reset View", false) {
            state.context_bg_color = [0.12, 0.14, 0.18, 1.0];
            state.context_grid_visible = true;
            state.context_snap_enabled = false;
            state.context_zoom = 100;
            state.context_window_triggers = state.context_window_triggers.saturating_add(1);
            state.record_action(frame, "Context", "ResetCanvas", 100, "defaults");
        }
        ctx.end_popup();
    }
    ctx.end_child();

    let mut stats = StackFmt::<128>::new();
    let _ = write!(
        &mut stats,
        "Last target: {} | item triggers: {} | window triggers: {} | clipboard: \"{}\"",
        state.context_last_target,
        state.context_item_triggers,
        state.context_window_triggers,
        state.context_clipboard_preview
    );
    text_disabled(ctx, stats.as_str());
}

// ---------------------------------------------------------------------------
// 3. Modals demo (imgui_demo.cpp -> Modals)
// ---------------------------------------------------------------------------

/// Renders the **Modals** section from `imgui_demo.cpp`:
/// - `"Delete?"` confirmation modal with `"Don't ask me next time"` bypass
/// - `"Stacked 1"` -> `"Stacked 2"` multi-level modal stack with embedded widgets
/// - Keyword-validated confirmation modal (`"CONFIRM"`)
/// - Settings editor modal with draft/apply/cancel isolation
/// - Live modal flags, backdrop dimming alpha, and custom positioning controls
pub fn show_modals_demo(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    let frame = ctx.frame_count;
    text_wrapped(
        ctx,
        "Modal windows are like popups but the user cannot close them by clicking outside. They dim the entire background viewport.",
    );

    // Handle any modal open request queued from a menu bar or external trigger.
    if let Some(pending_id) = state.modal_pending_open.take() {
        ctx.open_popup(pending_id);
        state.modal_open_count = state.modal_open_count.saturating_add(1);
        state.record_action(frame, "Modal", "OpenQueued", 0, pending_id);
    }

    // Trigger buttons row.
    if button(ctx, "Delete..") {
        if state.dont_ask_me_next_time {
            state.deleted_count = state.deleted_count.saturating_add(1);
            state.modal_last_outcome = ModalDialogOutcome::Bypassed;
            state.record_action(frame, "Modal", "DeleteBypassed", state.deleted_count as i32, "");
        } else {
            ctx.open_popup(ID_DELETE_MODAL);
            state.modal_open_count = state.modal_open_count.saturating_add(1);
            state.record_action(frame, "Modal", "Open", 0, ID_DELETE_MODAL);
        }
    }
    ctx.same_line();
    if button(ctx, "Stacked modals..") {
        ctx.open_popup(ID_STACKED_MODAL_1);
        state.modal_open_count = state.modal_open_count.saturating_add(1);
        state.stacked_depth_reached = state.stacked_depth_reached.max(1);
        state.record_action(frame, "Modal", "OpenStacked1", 1, ID_STACKED_MODAL_1);
    }
    ctx.same_line();
    if button(ctx, "Confirm Keyword..") {
        state.modal_confirm_text.clear();
        ctx.open_popup(ID_CONFIRM_MODAL);
        state.modal_open_count = state.modal_open_count.saturating_add(1);
        state.record_action(frame, "Modal", "OpenConfirm", 0, ID_CONFIRM_MODAL);
    }
    ctx.same_line();
    if button(ctx, "Preferences Modal..") {
        state.begin_settings_draft();
        ctx.open_popup(ID_SETTINGS_MODAL);
        state.modal_open_count = state.modal_open_count.saturating_add(1);
        state.record_action(frame, "Modal", "OpenSettings", 0, ID_SETTINGS_MODAL);
    }

    // Reset "Don't ask again" bypass checkbox directly inline when active.
    checkbox(ctx, "Don't ask me next time (Delete bypass)", &mut state.dont_ask_me_next_time);

    // Status summary line.
    let mut summary = StackFmt::<128>::new();
    let _ = write!(
        &mut summary,
        "Outcome: {} | deleted={} | cancelled={} | max_stack={} | applies={}",
        state.modal_last_outcome.label(),
        state.deleted_count,
        state.cancelled_count,
        state.stacked_depth_reached,
        state.modal_apply_count
    );
    text_disabled(ctx, summary.as_str());

    // Applied settings readout.
    let mut settings_buf = StackFmt::<128>::new();
    let _ = write!(
        &mut settings_buf,
        "Applied Settings: \"{}\" | vol={:.2} | vsync={} | cap={} FPS",
        state.settings_applied_name,
        state.settings_applied_volume,
        state.settings_applied_vsync,
        state.settings_applied_fps
    );
    text_disabled(ctx, settings_buf.as_str());

    // Customization options.
    ctx.spacing();
    separator_text(ctx, "Modal Styling & Dimming");
    checkbox(ctx, "NO_TITLE_BAR##ModalFlag", &mut state.modal_no_title_bar);
    ctx.same_line();
    checkbox(ctx, "NO_RESIZE##ModalFlag", &mut state.modal_no_resize);
    ctx.same_line();
    checkbox(ctx, "ALWAYS_AUTO_RESIZE##ModalFlag", &mut state.modal_always_auto_resize);

    slider_float(ctx, "Backdrop Dim Alpha", &mut state.modal_dim_alpha, 0.0, 0.95);
    checkbox(ctx, "Use Custom Modal Position", &mut state.modal_custom_pos_enabled);
    if state.modal_custom_pos_enabled {
        drag_float(ctx, "Modal X", &mut state.modal_custom_pos[0], 2.0, 0.0, 1200.0);
        ctx.same_line();
        drag_float(ctx, "Modal Y", &mut state.modal_custom_pos[1], 2.0, 0.0, 800.0);
    }

    // Visual preview of dimming ratio curve.
    progress_bar_ex(
        ctx,
        state.modal_dim_alpha,
        Vec2::new(220.0, 0.0),
        Some("Backdrop Dim"),
    );

    // Temporarily override ModalWindowDimBg alpha for all modals emitted below.
    let modal_flags = state.modal_window_flags();
    let dim_override = Vec4::new(
        DEFAULT_MODAL_DIM_RGB[0],
        DEFAULT_MODAL_DIM_RGB[1],
        DEFAULT_MODAL_DIM_RGB[2],
        state.modal_dim_alpha.clamp(0.0, 1.0),
    );
    ctx.push_style_color(Col::ModalWindowDimBg, dim_override);

    let mut any_modal_open = false;

    // 1) Classic "Delete?" modal.
    if state.modal_custom_pos_enabled {
        ctx.set_next_window_pos_ex(
            Vec2::new(state.modal_custom_pos[0], state.modal_custom_pos[1]),
            Cond::APPEARING,
            Vec2::splat(0.5),
        );
    }
    if ctx.begin_popup_modal(ID_DELETE_MODAL, None, modal_flags) {
        any_modal_open = true;
        text(ctx, "All those beautiful files will be deleted.");
        text(ctx, "This operation cannot be undone!");
        separator(ctx);

        ctx.push_style_var_vec2(StyleVar::FramePadding, Vec2::ZERO);
        checkbox(ctx, "Don't ask me next time", &mut state.dont_ask_me_next_time);
        ctx.pop_style_var(1);

        if button_ex(ctx, "OK", Vec2::new(120.0, 0.0)) {
            state.deleted_count = state.deleted_count.saturating_add(1);
            state.modal_last_outcome = ModalDialogOutcome::Deleted;
            state.record_action(frame, "Modal", "DeleteOK", state.deleted_count as i32, "deleted");
            ctx.close_current_popup();
        }
        ctx.same_line();
        if button_ex(ctx, "Cancel", Vec2::new(120.0, 0.0)) {
            state.cancelled_count = state.cancelled_count.saturating_add(1);
            state.modal_last_outcome = ModalDialogOutcome::Cancelled;
            state.record_action(frame, "Modal", "DeleteCancel", state.cancelled_count as i32, "");
            ctx.close_current_popup();
        }
        ctx.end_popup();
    }

    // 2) Stacked modals (level 1 -> level 2).
    if ctx.begin_popup_modal(ID_STACKED_MODAL_1, None, modal_flags) {
        any_modal_open = true;
        state.stacked_depth_reached = state.stacked_depth_reached.max(1);
        text(ctx, "Hello from Stacked The First");
        text_disabled(ctx, "Using a combo box or opening another modal pushes onto open_popup_stack.");

        let preview = POPUP_ITEM_NAMES[state.stacked_item_idx.min(POPUP_ITEM_NAMES.len() - 1)];
        if begin_combo(ctx, "combo##Stacked1", preview) {
            for (i, item) in POPUP_ITEM_NAMES.iter().enumerate() {
                if selectable(ctx, item, state.stacked_item_idx == i) {
                    state.stacked_item_idx = i;
                    ctx.close_current_popup();
                }
            }
            end_combo(ctx);
        }
        drag_float(ctx, "Amount##Stacked1", &mut state.stacked_value, 0.05, 0.0, 100.0);

        if button(ctx, "Add another modal..") {
            ctx.open_popup(ID_STACKED_MODAL_2);
            state.stacked_depth_reached = state.stacked_depth_reached.max(2);
            state.record_action(frame, "Modal", "OpenStacked2", 2, ID_STACKED_MODAL_2);
        }

        // Nested level-2 modal.
        if ctx.begin_popup_modal(ID_STACKED_MODAL_2, None, modal_flags) {
            state.stacked_depth_reached = state.stacked_depth_reached.max(2);
            text(ctx, "Hello from Stacked The Second!");
            color_edit4(ctx, "Highlight##Stacked2", &mut state.stacked_color);
            checkbox(ctx, "Keep option enabled", &mut state.stacked_toggle);
            if button(ctx, "Apply##Stacked2") {
                state.stacked_apply_count = state.stacked_apply_count.saturating_add(1);
                state.modal_last_outcome = ModalDialogOutcome::Applied;
                state.record_action(
                    frame,
                    "Modal",
                    "Stacked2Apply",
                    state.stacked_apply_count as i32,
                    "",
                );
            }
            ctx.same_line();
            if button(ctx, "Close##Stacked2") {
                ctx.close_current_popup();
            }
            ctx.end_popup();
        }

        separator(ctx);
        if button(ctx, "Close##Stacked1") {
            state.modal_last_outcome = ModalDialogOutcome::Dismissed;
            ctx.close_current_popup();
        }
        ctx.end_popup();
    }

    // 3) Keyword-validated confirmation modal.
    if ctx.begin_popup_modal(ID_CONFIRM_MODAL, None, modal_flags) {
        any_modal_open = true;
        text(ctx, "Type CONFIRM below to enable the Proceed button:");
        input_text_hint(
            ctx,
            "Keyword##ConfirmModal",
            CONFIRM_KEYWORD,
            &mut state.modal_confirm_text,
            32,
        );
        let valid = state.is_confirm_keyword_valid();
        if valid {
            text_colored(ctx, im_col32(90, 220, 120, 255), "Keyword matches — ready to proceed.");
        } else {
            text_disabled(ctx, "Waiting for exact match: CONFIRM");
        }
        separator(ctx);
        ctx.begin_disabled(!valid);
        if button_ex(ctx, "Proceed", Vec2::new(110.0, 0.0)) && valid {
            state.modal_last_outcome = ModalDialogOutcome::Confirmed;
            state.record_action(frame, "Modal", "ConfirmOK", 1, CONFIRM_KEYWORD);
            ctx.close_current_popup();
        }
        ctx.end_disabled();
        ctx.same_line();
        if button_ex(ctx, "Cancel##Confirm", Vec2::new(110.0, 0.0)) {
            state.cancelled_count = state.cancelled_count.saturating_add(1);
            state.modal_last_outcome = ModalDialogOutcome::Cancelled;
            ctx.close_current_popup();
        }
        ctx.end_popup();
    }

    // 4) Settings draft / apply / cancel modal.
    if ctx.begin_popup_modal(ID_SETTINGS_MODAL, None, modal_flags) {
        any_modal_open = true;
        text(ctx, "Edit draft settings. Cancel discards changes without affecting live state.");
        separator(ctx);
        input_text(ctx, "Workspace Name", &mut state.settings_draft_name, 64);
        slider_float(ctx, "Master Volume", &mut state.settings_draft_volume, 0.0, 1.0);
        checkbox(ctx, "Enable VSync", &mut state.settings_draft_vsync);
        slider_int(ctx, "Frame Rate Cap", &mut state.settings_draft_fps, 15, 360);
        separator(ctx);
        if button_ex(ctx, "Apply", Vec2::new(90.0, 0.0)) {
            state.apply_settings_draft();
            let applied_fps = state.settings_applied_fps;
            let applied_name = state.settings_applied_name.clone();
            state.record_action(frame, "Modal", "SettingsApply", applied_fps, &applied_name);
        }
        ctx.same_line();
        if button_ex(ctx, "OK##Settings", Vec2::new(90.0, 0.0)) {
            state.apply_settings_draft();
            state.record_action(frame, "Modal", "SettingsOK", state.settings_applied_fps, "closed");
            ctx.close_current_popup();
        }
        ctx.same_line();
        if button_ex(ctx, "Cancel##Settings", Vec2::new(90.0, 0.0)) {
            state.begin_settings_draft();
            state.cancelled_count = state.cancelled_count.saturating_add(1);
            state.modal_last_outcome = ModalDialogOutcome::Cancelled;
            state.record_action(frame, "Modal", "SettingsCancel", 0, "discarded");
            ctx.close_current_popup();
        }
        ctx.end_popup();
    }

    ctx.pop_style_color(1);
    state.active_modal_detected = any_modal_open;
}

// ---------------------------------------------------------------------------
// 4. Nested menus demo (imgui_demo.cpp -> Nested / Cascading Menus)
// ---------------------------------------------------------------------------

/// Renders the **Nested Menus** section showcasing:
/// - A 4-level cascading submenu hierarchy positioned with `calc_menu_popup_rect`
/// - Right-aligned shortcuts (`menu_item_shortcut`), checkable keep-open rows,
///   disabled branches, and embedded controls (sliders, colors, radio buttons)
/// - Live `HoverDelayConfig` & `SubmenuHoverState` tuning panel
/// - `MenuColumns` aligned 4-column width readout (`icon`, `label`, `shortcut`, `mark`)
pub fn show_nested_menus_demo(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    let frame = ctx.frame_count;
    text_wrapped(
        ctx,
        "Cascading submenus flip horizontally when approaching the right edge of the viewport and preserve parent popups on the stack.",
    );

    if button(ctx, "Open Cascading Menu..") {
        ctx.open_popup(ID_CASCADING_ROOT_POPUP);
        state.record_action(frame, "Nested", "OpenRoot", 1, ID_CASCADING_ROOT_POPUP);
    }
    ctx.same_line();
    let mut cmd_buf = StackFmt::<96>::new();
    let _ = write!(
        &mut cmd_buf,
        "Last command: {} | deep leaf clicks: {}",
        state.nested.last_command, state.nested.deep_leaf_clicks
    );
    text_disabled(ctx, cmd_buf.as_str());

    if ctx.begin_popup(ID_CASCADING_ROOT_POPUP) {
        let sc = state.nested.show_shortcuts;
        let flip = state.nested.flip_near_edge;

        if begin_cascading_menu(ctx, "File##Casc", true, flip, Vec2::new(200.0, 220.0)) {
            show_example_menu_file(ctx, state);
            end_cascading_menu(ctx);
        }

        if begin_cascading_menu(
            ctx,
            "Tools##Casc",
            !state.nested.disable_submenu_branch,
            flip,
            Vec2::new(190.0, 170.0),
        ) {
            if begin_cascading_menu(ctx, "Transform##Casc", true, flip, Vec2::new(180.0, 140.0)) {
                if begin_cascading_menu(ctx, "Snap Grid##Casc", true, flip, Vec2::new(140.0, 150.0))
                {
                    for &snap in &GRID_SNAP_VALUES {
                        let mut sbuf = StackFmt::<32>::new();
                        let _ = write!(&mut sbuf, "{snap} px");
                        if menu_item(ctx, sbuf.as_str(), state.nested.grid_snap == snap) {
                            state.nested.grid_snap = snap;
                            state.record_nested_command("Transform::SnapGrid");
                            state.record_action(frame, "Nested", "SnapGrid", snap, sbuf.as_str());
                        }
                    }
                    end_cascading_menu(ctx);
                }

                // Level 4 submenu!
                if begin_cascading_menu(ctx, "Alignment##Casc", true, flip, Vec2::new(180.0, 140.0))
                {
                    const ALIGNS: [(&str, &str); 4] = [
                        ("Align Left", "Alt+L"),
                        ("Align Center", "Alt+C"),
                        ("Align Right", "Alt+R"),
                        ("Distribute Evenly", "Alt+D"),
                    ];
                    for (idx, &(lbl, key)) in ALIGNS.iter().enumerate() {
                        if menu_item_shortcut(ctx, lbl, sc.then_some(key), false, true) {
                            state.nested.deep_leaf_clicks =
                                state.nested.deep_leaf_clicks.saturating_add(1);
                            state.record_nested_command(lbl);
                            state.record_action(frame, "Nested", lbl, idx as i32, "level 4");
                        }
                    }
                    end_cascading_menu(ctx);
                }
                end_cascading_menu(ctx);
            }

            if begin_cascading_menu(ctx, "Layers##Casc", true, flip, Vec2::new(190.0, 150.0)) {
                for i in 0..state.nested.layer_toggles.len() {
                    let mut lbuf = StackFmt::<32>::new();
                    let _ = write!(&mut lbuf, "Layer {i}##CascLayer{i}");
                    if menu_item_ex(
                        ctx,
                        lbuf.as_str(),
                        None,
                        state.nested.layer_toggles[i],
                        true,
                        MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
                    ) {
                        state.nested.layer_toggles[i] = !state.nested.layer_toggles[i];
                        state.record_nested_command("Layers::Toggle");
                        state.record_action(
                            frame,
                            "Nested",
                            "ToggleLayer",
                            i as i32,
                            if state.nested.layer_toggles[i] { "visible" } else { "hidden" },
                        );
                    }
                }
                end_cascading_menu(ctx);
            }

            if begin_cascading_menu(ctx, "Rendering##Casc", true, flip, Vec2::new(220.0, 180.0)) {
                text_disabled(ctx, "Blend Mode");
                let mut bm = state.nested.blend_mode as i32;
                for (idx, name) in BLEND_MODE_NAMES.iter().enumerate() {
                    radio_button_int(ctx, name, &mut bm, idx as i32);
                }
                state.nested.blend_mode = (bm.max(0) as usize).min(BLEND_MODE_NAMES.len() - 1);
                separator(ctx);
                slider_float(ctx, "Opacity##Casc", &mut state.nested.opacity, 0.0, 1.0);
                color_edit3(ctx, "Tint RGB##Casc", &mut state.nested.tint_rgb);
                end_cascading_menu(ctx);
            }

            end_cascading_menu(ctx);
        }

        if begin_cascading_menu(ctx, "Presets##Casc", true, flip, Vec2::new(160.0, 120.0)) {
            for (i, item) in POPUP_ITEM_NAMES.iter().enumerate() {
                if menu_item(ctx, item, state.nested.selected_preset == i) {
                    state.nested.selected_preset = i;
                    state.record_nested_command(item);
                    state.record_action(frame, "Nested", "Preset", i as i32, item);
                }
            }
            end_cascading_menu(ctx);
        }

        if state.nested.show_disabled_items {
            separator(ctx);
            let _ = menu_item_shortcut(ctx, "Disabled Action", sc.then_some("F9"), false, false);
        }
        ctx.end_popup();
    }

    // Recent nested menu command trail.
    if !state.nested_open_history.is_empty() {
        let mut trail = StackFmt::<160>::new();
        let _ = write!(&mut trail, "History: ");
        for (idx, entry) in state.nested_open_history.iter().enumerate() {
            if idx > 0 {
                let _ = write!(&mut trail, " > ");
            }
            let _ = write!(&mut trail, "{entry}");
        }
        text_disabled(ctx, trail.as_str());
    }

    // Controls for cascading submenu options.
    ctx.spacing();
    separator_text(ctx, "Submenu Options & Hover Timer Lab");
    checkbox(ctx, "Flip Near Edge", &mut state.nested.flip_near_edge);
    ctx.same_line();
    checkbox(ctx, "Show Shortcuts", &mut state.nested.show_shortcuts);
    ctx.same_line();
    checkbox(ctx, "Show Disabled Item", &mut state.nested.show_disabled_items);
    checkbox(ctx, "Disable Tools Submenu", &mut state.nested.disable_submenu_branch);

    slider_float(
        ctx,
        "Open Delay (s)",
        &mut state.nested.hover_config.open_delay,
        0.0,
        1.0,
    );
    slider_float(
        ctx,
        "Switch Delay (s)",
        &mut state.nested.hover_config.switch_delay,
        0.0,
        1.0,
    );
    slider_float(
        ctx,
        "Close Delay (s)",
        &mut state.nested.hover_config.close_delay,
        0.0,
        1.0,
    );
    checkbox(
        ctx,
        "Diagonal Safe Triangle",
        &mut state.nested.hover_config.safe_triangle_enabled,
    );
    ctx.same_line();
    checkbox(
        ctx,
        "Instant Switch w/ Sibling",
        &mut state.nested.hover_config.instant_open_when_sibling_open,
    );

    // Measure sample menu rows through MenuColumns to verify alignment math.
    state.menu_columns.update(ctx.style.item_spacing.x, false);
    let sample_rows = [
        ("New", "Ctrl+N", 0.0_f32),
        ("Save As..", "Ctrl+Shift+S", 0.0_f32),
        ("Open Recent", "", ctx.fonts.font_size * 0.85),
        ("Word Wrap", "Alt+Z", ctx.fonts.font_size * 0.85),
    ];
    for &(lbl, sc_str, mark_w) in &sample_rows {
        let lw = ctx.fonts.calc_text_size(lbl).x;
        let sw = if sc_str.is_empty() {
            0.0
        } else {
            ctx.fonts.calc_text_size(sc_str).x
        };
        let _ = state.menu_columns.decl_columns(16.0, lw, sw, mark_w);
    }
    state.menu_columns.calc_next_total_width(true);

    let mut col_info = StackFmt::<160>::new();
    let _ = write!(
        &mut col_info,
        "MenuColumns offsets: icon={} label={} shortcut={} mark={} | total={}px",
        state.menu_columns.offset_icon,
        state.menu_columns.offset_label,
        state.menu_columns.offset_shortcut,
        state.menu_columns.offset_mark,
        state.menu_columns.next_total_width
    );
    text_disabled(ctx, col_info.as_str());

    // Step SubmenuHoverState with zero hover trigger to keep timers sane in idle mode.
    let _action = state.submenu_hover_state.update(
        ctx.io.delta_time,
        crate::types::Id::INVALID,
        crate::types::Id::INVALID,
        false,
        ctx.io.mouse_pos,
        &state.nested.hover_config,
    );
    let _ = matches!(_action, SubmenuHoverAction::None);
}

// ---------------------------------------------------------------------------
// 5. Menu bar demo (imgui_demo.cpp -> Menu Bars)
// ---------------------------------------------------------------------------

/// Renders the **Menu Bars** section:
/// - Toggle for the viewport-top main menu bar (`begin_main_menu_bar` / `begin_main_menu_bar_ex`)
/// - Toggle for a standalone document window hosting `WindowFlags::MENU_BAR`
/// - Visibility toggles for `View`, `Tools`, `Bookmarks`, and `Help` menus
/// - Live document state summary reflecting every menu command executed
pub fn show_menu_bar_demo(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    text_wrapped(
        ctx,
        "Menu bars can be attached to the top of the viewport (Main Menu Bar) or to any window created with WindowFlags::MENU_BAR.",
    );

    checkbox(ctx, "Show Main Menu Bar (viewport top)", &mut state.show_main_menu_bar);
    ctx.same_line();
    checkbox(ctx, "Show Embedded Document Window", &mut state.show_window_menu_bar_demo);

    checkbox(ctx, "View Menu", &mut state.menu_bar_show_view_menu);
    ctx.same_line();
    checkbox(ctx, "Tools Menu", &mut state.menu_bar_show_tools_menu);
    ctx.same_line();
    checkbox(ctx, "Bookmarks Menu", &mut state.menu_bar_show_bookmarks);
    ctx.same_line();
    checkbox(ctx, "Help Menu", &mut state.menu_bar_show_help_menu);

    checkbox(ctx, "Compact Item Spacing", &mut state.menu_bar_compact_spacing);
    ctx.same_line();
    slider_float(ctx, "Main Bar Height Override", &mut state.menu_bar_custom_height, 0.0, 42.0);
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "0 = default frame height; >0 passes override to begin_main_menu_bar_ex");
    }

    separator_text(ctx, "Simulated Document Status");
    let dirty_mark = if state.doc.dirty { "*" } else { "" };
    let mut doc_line = StackFmt::<160>::new();
    let _ = write!(
        &mut doc_line,
        "Doc: {}{} | zoom={}% | font={:.1}px | {} | {} | Theme: {}",
        state.doc.doc_title,
        dirty_mark,
        state.doc.zoom_percent,
        state.doc.font_size,
        ENCODING_NAMES[state.doc.encoding_idx.min(ENCODING_NAMES.len() - 1)],
        LINE_ENDING_NAMES[state.doc.line_ending_idx.min(LINE_ENDING_NAMES.len() - 1)],
        THEME_NAMES[state.doc.theme_idx.min(THEME_NAMES.len() - 1)]
    );
    bullet_text(ctx, doc_line.as_str());

    let mut counts_line = StackFmt::<160>::new();
    let _ = write!(
        &mut counts_line,
        "New={} | Open={} | Save={} | Undo={} | Redo={} | ClipOps={} | Last=\"{}\"",
        state.doc.new_count,
        state.doc.open_count,
        state.doc.save_count,
        state.doc.undo_count,
        state.doc.redo_count,
        state.doc.clipboard_op_count,
        state.doc.last_menu_command
    );
    text_disabled(ctx, counts_line.as_str());

    if state.show_window_menu_bar_demo {
        ctx.set_next_window_pos(Vec2::new(660.0, 120.0), Cond::FIRST_USE_EVER);
        ctx.set_next_window_size(Vec2::new(420.0, 220.0), Cond::FIRST_USE_EVER);
        let expanded = ctx.begin_ex(
            "Example: Menu Bar Document",
            Some(&mut state.show_window_menu_bar_demo),
            WindowFlags::MENU_BAR,
        );
        if expanded {
            if state.menu_bar_compact_spacing {
                ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(4.0, 2.0));
            }
            if begin_menu_bar(ctx) {
                show_document_menu_bar_items(ctx, state);
                end_menu_bar(ctx);
            }
            if state.menu_bar_compact_spacing {
                ctx.pop_style_var(1);
            }

            text(ctx, "This standalone window hosts its own MENU_BAR.");
            separator(ctx);
            let mut body = StackFmt::<128>::new();
            let _ = write!(
                &mut body,
                "Active file: {}{} | wrap={} | line_nums={} | minimap={} | status={}",
                state.doc.doc_title,
                dirty_mark,
                state.doc.word_wrap,
                state.doc.show_line_numbers,
                state.doc.show_minimap,
                state.doc.show_status_bar
            );
            text_wrapped(ctx, body.as_str());
            if button(ctx, "Mark Dirty") {
                state.doc.dirty = true;
            }
            ctx.same_line();
            if button(ctx, "Simulate Save") {
                state.doc.dirty = false;
                state.doc.save_count = state.doc.save_count.saturating_add(1);
                let save_count = state.doc.save_count as i32;
                let doc_title = state.doc.doc_title.clone();
                state.record_action(ctx.frame_count, "MenuBar", "SimulateSave", save_count, &doc_title);
            }
        }
        ctx.end();
    }
}

/// Renders the optional viewport-top main menu bar when
/// [`PopupsMenusDemoState::show_main_menu_bar`] is enabled.
fn show_optional_main_menu_bar(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    if !state.show_main_menu_bar {
        return;
    }
    let bar_open = if state.menu_bar_custom_height > 0.0 {
        begin_main_menu_bar_ex(ctx, state.menu_bar_custom_height)
    } else {
        begin_main_menu_bar(ctx)
    };
    if bar_open {
        show_document_menu_bar_items(ctx, state);
        end_main_menu_bar(ctx);
    }
}

// ---------------------------------------------------------------------------
// 6. Combined gallery window
// ---------------------------------------------------------------------------

/// Renders the complete **Popups, Modal Windows & Menus Gallery** window,
/// unifying all five sections with a top menu bar, quick-action triggers,
/// status badges, and an optional action log panel.
pub fn show_popups_menus_gallery_demo(ctx: &mut Context, state: &mut PopupsMenusDemoState) {
    state.total_frames_rendered = state.total_frames_rendered.saturating_add(1);

    // Emit viewport-top main menu bar first when toggled on.
    show_optional_main_menu_bar(ctx, state);

    let top_offset = if state.show_main_menu_bar {
        ctx.get_frame_height().max(state.menu_bar_custom_height) + 12.0
    } else {
        28.0
    };
    ctx.set_next_window_pos(Vec2::new(32.0, top_offset), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(600.0, 660.0), Cond::FIRST_USE_EVER);

    let expanded = ctx.begin_ex(
        "Popups, Modal Windows & Menus Gallery",
        None,
        WindowFlags::MENU_BAR,
    );
    if !expanded {
        ctx.end();
        return;
    }

    if begin_menu_bar(ctx) {
        if begin_menu(ctx, "Quick Actions") {
            if menu_item(ctx, "Open Select Popup", false) {
                ctx.open_popup(ID_SELECT_POPUP);
            }
            if menu_item(ctx, "Open Delete Modal", false) {
                ctx.open_popup(ID_DELETE_MODAL);
            }
            if menu_item(ctx, "Open Stacked Modal", false) {
                ctx.open_popup(ID_STACKED_MODAL_1);
            }
            if menu_item(ctx, "Toggle Main Menu Bar", state.show_main_menu_bar) {
                state.show_main_menu_bar = !state.show_main_menu_bar;
            }
            separator(ctx);
            if menu_item(ctx, "Reset All State", false) {
                state.reset();
                state.record_action(ctx.frame_count, "Gallery", "Reset", 0, "defaults restored");
            }
            end_menu(ctx);
        }
        if begin_menu(ctx, "Sections") {
            if menu_item_ex(
                ctx,
                "Popups",
                None,
                state.section_expand_popups,
                true,
                MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
            ) {
                state.section_expand_popups = !state.section_expand_popups;
            }
            if menu_item_ex(
                ctx,
                "Context Menus",
                None,
                state.section_expand_context,
                true,
                MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
            ) {
                state.section_expand_context = !state.section_expand_context;
            }
            if menu_item_ex(
                ctx,
                "Modals",
                None,
                state.section_expand_modals,
                true,
                MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
            ) {
                state.section_expand_modals = !state.section_expand_modals;
            }
            if menu_item_ex(
                ctx,
                "Nested Menus",
                None,
                state.section_expand_nested,
                true,
                MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
            ) {
                state.section_expand_nested = !state.section_expand_nested;
            }
            if menu_item_ex(
                ctx,
                "Menu Bar",
                None,
                state.section_expand_menu_bar,
                true,
                MenuItemFlags::CHECKABLE | MenuItemFlags::DONT_CLOSE_POPUPS,
            ) {
                state.section_expand_menu_bar = !state.section_expand_menu_bar;
            }
            separator(ctx);
            if menu_item(ctx, "Show Action Log", state.show_action_log) {
                state.show_action_log = !state.show_action_log;
            }
            end_menu(ctx);
        }
        end_menu_bar(ctx);
    }

    // Header summary strip.
    let mut status_buf = StackFmt::<160>::new();
    let _ = write!(
        &mut status_buf,
        "Frames: {} | Open Popups: {} | Modal Active: {} | Events: {}",
        state.total_frames_rendered,
        ctx.open_popup_stack.len(),
        state.active_modal_detected,
        state.action_log.len()
    );
    text_disabled(ctx, status_buf.as_str());

    if collapsing_header_ex(ctx, "Popups", state.section_expand_popups) {
        show_popups_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Context Menus", state.section_expand_context) {
        show_context_menus_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Modals", state.section_expand_modals) {
        show_modals_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Nested Menus", state.section_expand_nested) {
        show_nested_menus_demo(ctx, state);
    }
    if collapsing_header_ex(ctx, "Menu Bars", state.section_expand_menu_bar) {
        show_menu_bar_demo(ctx, state);
    }

    if state.show_action_log {
        show_action_log_panel(ctx, state);
    }

    ctx.end();
}

// ---------------------------------------------------------------------------
// Multi-frame unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::DrawData;
    use crate::types::Key;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        ctx.io.delta_time = 1.0 / 60.0;
        ctx
    }

    fn assert_draw_data_valid(dd: &DrawData<'_>) {
        assert!(dd.valid, "DrawData must be valid");
        for cmd in dd.commands {
            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(end <= dd.indices.len(), "command index range out of bounds");
            for &idx in &dd.indices[start..end] {
                assert!(
                    (cmd.vtx_offset + idx) < dd.vertices.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    fn run_in_window<F>(ctx: &mut Context, win_name: &str, f: F)
    where
        F: FnOnce(&mut Context),
    {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(560.0, 620.0), Cond::ALWAYS);
        ctx.begin_ex(win_name, None, WindowFlags::MENU_BAR);
        f(ctx);
        ctx.end();
        let dd = ctx.render();
        assert_draw_data_valid(&dd);
        assert!(
            ctx.begin_popup_stack.is_empty(),
            "begin_popup_stack must be empty after end_frame"
        );
    }

    #[test]
    fn state_defaults_and_reset_restore_clean_values() {
        let mut state = PopupsMenusDemoState::new();
        assert_eq!(state.selected_fish, -1);
        assert_eq!(state.selected_fish_name(), "<None>");
        assert_eq!(state.context_mouse_button(), MouseButton::Right);
        assert_eq!(state.modal_last_outcome, ModalDialogOutcome::None);
        assert!(!state.is_confirm_keyword_valid());

        state.selected_fish = 2;
        assert_eq!(state.selected_fish_name(), "Mackerel");
        state.deleted_count = 7;
        state.context_button_idx = 2;
        assert_eq!(state.context_mouse_button(), MouseButton::Middle);
        state.show_main_menu_bar = true;
        state.record_action(1, "Test", "Mutate", 42, "hello");
        assert_eq!(state.action_count(), 1);

        state.reset();
        assert_eq!(state.selected_fish, -1);
        assert_eq!(state.deleted_count, 0);
        assert_eq!(state.context_mouse_button(), MouseButton::Right);
        assert!(!state.show_main_menu_bar);
        assert_eq!(state.action_count(), 0);
    }

    #[test]
    fn action_log_caps_at_capacity_and_truncates_utf8_safely() {
        let mut state = PopupsMenusDemoState::new();
        for i in 0..(ACTION_LOG_CAPACITY + 10) {
            state.record_action(i as i32, "Log", "Event", i as i32, "zażółć gęślą jaźń — detail payload exceeding 48 bytes!");
        }
        assert_eq!(state.action_count(), ACTION_LOG_CAPACITY);
        let last = state.last_action().expect("log non-empty");
        assert_eq!(last.value, (ACTION_LOG_CAPACITY + 9) as i32);
        assert!(last.detail().len() <= ACTION_DETAIL_MAX_BYTES);
        assert!(core::str::from_utf8(last.detail().as_bytes()).is_ok());

        state.clear_log();
        assert_eq!(state.action_count(), 0);
        assert!(state.last_action().is_none());
    }

    #[test]
    fn popups_demo_opens_select_popup_and_closes_with_escape() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        // Frame 1: closed baseline.
        run_in_window(&mut ctx, "PopWin", |c| {
            show_popups_demo(c, &mut state);
        });
        assert!(ctx.open_popup_stack.is_empty());

        // Frame 2: open select popup inside same window scope.
        run_in_window(&mut ctx, "PopWin", |c| {
            c.open_popup(ID_SELECT_POPUP);
            show_popups_demo(c, &mut state);
            assert!(c.is_popup_open(ID_SELECT_POPUP));
        });
        assert_eq!(ctx.open_popup_stack.len(), 1);

        // Frame 3: keep rendering open popup cleanly.
        run_in_window(&mut ctx, "PopWin", |c| {
            assert!(c.is_popup_open(ID_SELECT_POPUP));
            show_popups_demo(c, &mut state);
        });
        assert_eq!(ctx.open_popup_stack.len(), 1);

        // Frame 4: press Escape -> popup closes cleanly.
        ctx.add_key_event(Key::Escape, true);
        run_in_window(&mut ctx, "PopWin", |c| {
            show_popups_demo(c, &mut state);
        });
        assert!(ctx.open_popup_stack.is_empty());
    }

    #[test]
    fn popups_demo_nested_popup_escape_closes_innermost_only() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        // Frame 1: open outer popup.
        run_in_window(&mut ctx, "NestedPopWin", |c| {
            c.open_popup(ID_OUTER_INFO_POPUP);
            show_popups_demo(c, &mut state);
        });
        assert_eq!(ctx.open_popup_stack.len(), 1);

        // Frame 2: open inner popup inside outer popup context.
        ctx.new_frame();
        ctx.begin_ex("NestedPopWin", None, WindowFlags::NONE);
        let inner_id = {
            let outer_id = ctx.get_id_str(ID_OUTER_INFO_POPUP);
            let mut inner = crate::types::Id::INVALID;
            if ctx.begin_popup_ex_id(outer_id, ID_OUTER_INFO_POPUP, WindowFlags::NONE) {
                inner = ctx.get_id_str(ID_INNER_INFO_POPUP);
                ctx.open_popup_id(inner);
                ctx.end_popup();
            }
            inner
        };
        ctx.end();
        let dd = ctx.render();
        assert_draw_data_valid(&dd);
        assert!(inner_id.is_valid());
        assert_eq!(ctx.open_popup_stack.len(), 2);

        // Frame 3: press Escape -> pops inner popup only; outer stays open!
        ctx.add_key_event(Key::Escape, true);
        run_in_window(&mut ctx, "NestedPopWin", |c| {
            show_popups_demo(c, &mut state);
        });
        assert_eq!(ctx.open_popup_stack.len(), 1);
    }

    #[test]
    fn popups_demo_flags_and_all_placement_policies_render() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();
        state.popup_no_reopen = true;
        state.popup_no_open_over_existing = true;
        state.popup_no_open_over_items = true;
        state.context_button_idx = 0;

        let flags = state.active_popup_flags();
        assert_eq!(flags.mouse_button(), MouseButton::Left);
        assert!(flags.no_reopen());
        assert!(flags.no_open_over_existing_popup());
        assert!(flags.no_open_over_items());

        let summary = format_popup_flags_summary(flags);
        assert!(summary.as_str().contains("LMB"));
        assert!(summary.as_str().contains("NoReopen"));

        for policy in [
            PopupPositionPolicy::Default,
            PopupPositionPolicy::ComboBox,
            PopupPositionPolicy::Tooltip,
        ] {
            state.popup_placement_policy = policy;
            state.popup_preview_anchor = [350.0, 150.0];
            run_in_window(&mut ctx, "PolicyWin", |c| {
                show_popups_demo(c, &mut state);
            });
        }
    }

    #[test]
    fn popups_demo_toggle_and_file_popups_render_across_frames() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        for popup_id in [ID_TOGGLE_POPUP, ID_FILE_POPUP] {
            ctx.open_popup_stack.clear();
            run_in_window(&mut ctx, "FilePopWin", |c| {
                c.open_popup(popup_id);
                show_popups_demo(c, &mut state);
                assert!(c.is_popup_open(popup_id));
            });
            run_in_window(&mut ctx, "FilePopWin", |c| {
                show_popups_demo(c, &mut state);
            });
            assert_eq!(ctx.open_popup_stack.len(), 1);
        }
    }

    #[test]
    fn context_menus_demo_renders_and_handles_window_context_popup() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        // Frame 1: render closed baseline.
        run_in_window(&mut ctx, "CtxWin", |c| {
            show_context_menus_demo(c, &mut state);
        });
        assert!(ctx.open_popup_stack.is_empty());

        // Frame 2: move mouse into the canvas region and right-click.
        ctx.add_mouse_pos_event(160.0, 310.0);
        run_in_window(&mut ctx, "CtxWin", |c| {
            show_context_menus_demo(c, &mut state);
        });

        ctx.add_mouse_button_event(MouseButton::Right, true);
        run_in_window(&mut ctx, "CtxWin", |c| {
            show_context_menus_demo(c, &mut state);
        });
        ctx.add_mouse_button_event(MouseButton::Right, false);
        run_in_window(&mut ctx, "CtxWin", |c| {
            show_context_menus_demo(c, &mut state);
        });
        assert_eq!(state.context_items.len(), 4);
    }

    #[test]
    fn context_menus_demo_item_popup_renders_when_opened() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        run_in_window(&mut ctx, "CtxItemWin", |c| {
            c.open_popup(ID_CONTEXT_ITEM_POPUP);
            show_context_menus_demo(c, &mut state);
            assert!(c.is_popup_open(ID_CONTEXT_ITEM_POPUP));
        });
        assert_eq!(ctx.open_popup_stack.len(), 1);

        // Second frame stays open cleanly with inline InputText inside popup.
        run_in_window(&mut ctx, "CtxItemWin", |c| {
            show_context_menus_demo(c, &mut state);
        });
        assert_eq!(ctx.open_popup_stack.len(), 1);
    }

    #[test]
    fn modals_demo_delete_modal_emits_dim_backdrop_and_respects_flags() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        // Frame 1: no modal -> no dim rect in background_draw_list.
        run_in_window(&mut ctx, "ModalWin", |c| {
            show_modals_demo(c, &mut state);
        });
        let bg_vtx_closed = ctx.background_draw_list.vtx_buffer.len();
        assert!(!state.active_modal_detected);

        // Frame 2: open Delete modal -> background_draw_list gets fullscreen dim quad!
        state.modal_custom_pos_enabled = true;
        state.modal_custom_pos = [640.0, 360.0];
        state.modal_dim_alpha = 0.72;
        run_in_window(&mut ctx, "ModalWin", |c| {
            c.open_popup(ID_DELETE_MODAL);
            show_modals_demo(c, &mut state);
        });
        assert!(state.active_modal_detected);
        assert!(
            ctx.background_draw_list.vtx_buffer.len() > bg_vtx_closed,
            "open modal must emit dimmed backdrop quad on background_draw_list"
        );

        // Verify modal window flag helper.
        state.modal_no_title_bar = true;
        state.modal_no_resize = true;
        state.modal_always_auto_resize = false;
        let wf = state.modal_window_flags();
        assert!(wf.contains(WindowFlags::NO_TITLE_BAR));
        assert!(wf.contains(WindowFlags::NO_RESIZE));
        assert!(!wf.contains(WindowFlags::ALWAYS_AUTO_RESIZE));
    }

    #[test]
    fn modals_demo_stacked_modals_render_both_levels() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        // Frame 1: open Stacked 1 modal.
        run_in_window(&mut ctx, "StackModalWin", |c| {
            c.open_popup(ID_STACKED_MODAL_1);
            show_modals_demo(c, &mut state);
        });
        assert!(state.active_modal_detected);
        assert_eq!(state.stacked_depth_reached, 1);

        // Frame 2: open Stacked 2 inside Stacked 1 context and re-render.
        ctx.new_frame();
        ctx.begin_ex("StackModalWin", None, WindowFlags::NONE);
        let s1_id = ctx.get_id_str(ID_STACKED_MODAL_1);
        if ctx.begin_popup_modal(ID_STACKED_MODAL_1, None, WindowFlags::ALWAYS_AUTO_RESIZE) {
            ctx.open_popup(ID_STACKED_MODAL_2);
            ctx.end_popup();
        }
        assert!(s1_id.is_valid());
        ctx.end();
        let dd = ctx.render();
        assert_draw_data_valid(&dd);

        run_in_window(&mut ctx, "StackModalWin", |c| {
            show_modals_demo(c, &mut state);
        });
        assert_eq!(state.stacked_depth_reached, 2);
        assert_eq!(ctx.open_popup_stack.len(), 2);
    }

    #[test]
    fn modals_demo_settings_draft_apply_and_confirm_validation() {
        let mut state = PopupsMenusDemoState::new();
        assert_eq!(state.settings_applied_name, "RimGui Workspace");
        assert_eq!(state.settings_applied_fps, 60);

        // Mutate draft without applying -> applied remains untouched.
        state.settings_draft_name = String::from("Temp Name");
        state.settings_draft_fps = 144;
        state.settings_draft_volume = 1.5; // should clamp to 1.0 on apply
        assert_eq!(state.settings_applied_name, "RimGui Workspace");
        assert_eq!(state.settings_applied_fps, 60);

        // Discard draft.
        state.begin_settings_draft();
        assert_eq!(state.settings_draft_name, "RimGui Workspace");
        assert_eq!(state.settings_draft_fps, 60);

        // Apply new valid values.
        state.settings_draft_name = String::from("Studio Rig");
        state.settings_draft_fps = 240;
        state.settings_draft_volume = 0.4;
        state.settings_draft_vsync = false;
        state.apply_settings_draft();
        assert_eq!(state.settings_applied_name, "Studio Rig");
        assert_eq!(state.settings_applied_fps, 240);
        assert!(!state.settings_applied_vsync);
        assert_eq!(state.modal_last_outcome, ModalDialogOutcome::Applied);
        assert_eq!(state.modal_apply_count, 1);

        // Keyword validation.
        state.modal_confirm_text = String::from("confirm");
        assert!(!state.is_confirm_keyword_valid());
        state.modal_confirm_text = String::from(CONFIRM_KEYWORD);
        assert!(state.is_confirm_keyword_valid());

        // Render confirm & settings modals cleanly.
        let mut ctx = make_ctx();
        for modal_id in [ID_CONFIRM_MODAL, ID_SETTINGS_MODAL] {
            ctx.open_popup_stack.clear();
            run_in_window(&mut ctx, "DraftModalWin", |c| {
                c.open_popup(modal_id);
                show_modals_demo(c, &mut state);
            });
            assert!(state.active_modal_detected);
        }
    }

    #[test]
    fn nested_menus_demo_renders_root_popup_and_updates_menu_columns() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();

        run_in_window(&mut ctx, "NestedWin", |c| {
            c.open_popup(ID_CASCADING_ROOT_POPUP);
            show_nested_menus_demo(c, &mut state);
        });
        assert_eq!(ctx.open_popup_stack.len(), 1);
        assert!(state.menu_columns.next_total_width > 0);
        assert!(state.menu_columns.offset_label > state.menu_columns.offset_icon);
        assert!(state.menu_columns.offset_shortcut > state.menu_columns.offset_label);

        state.record_nested_command("Transform::Align Left");
        state.record_nested_command("Layers::Toggle");
        assert_eq!(state.nested_open_history.len(), 2);
        assert_eq!(state.nested.last_command, "Layers::Toggle");

        // Verify cascading popup edge-flip math via calc_menu_popup_rect.
        let vp = Rect::from_pos_size(Vec2::ZERO, Vec2::new(800.0, 600.0));
        let anchor_right = Rect::from_pos_size(Vec2::new(720.0, 100.0), Vec2::new(70.0, 22.0));
        let flipped = calc_menu_popup_rect(anchor_right, Vec2::new(160.0, 120.0), vp, true);
        assert!(flipped.max.x <= vp.max.x);
        assert!(flipped.min.x < anchor_right.min.x);
    }

    #[test]
    fn menu_bar_demo_renders_both_main_and_embedded_menu_bars() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();
        state.show_main_menu_bar = true;
        state.show_window_menu_bar_demo = true;
        state.menu_bar_compact_spacing = true;

        for frame in 0..4 {
            ctx.new_frame();
            show_optional_main_menu_bar(&mut ctx, &mut state);
            ctx.set_next_window_pos(Vec2::new(20.0, 40.0), Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(500.0, 320.0), Cond::ALWAYS);
            ctx.begin("MenuBarHost");
            show_menu_bar_demo(&mut ctx, &mut state);
            ctx.end();
            let dd = ctx.render();
            assert_draw_data_valid(&dd);
            if frame == 2 {
                state.menu_bar_custom_height = 28.0;
            }
        }
        assert!(ctx.find_window_by_name("##MainMenuBar").is_some());
        assert!(ctx.find_window_by_name("Example: Menu Bar Document").is_some());
    }

    #[test]
    fn gallery_demo_multi_frame_smoke_with_popups_modals_and_menu_bar() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();
        state.show_main_menu_bar = true;
        state.show_window_menu_bar_demo = true;

        for step in 0..8 {
            ctx.new_frame();
            if step == 3 {
                state.modal_pending_open = Some(ID_DELETE_MODAL);
            }
            if step == 5 {
                ctx.add_key_event(Key::Escape, true);
            }
            if step == 6 {
                state.show_action_log = false;
                state.section_expand_context = false;
            }
            if step == 7 {
                state.show_action_log = true;
                state.show_main_menu_bar = false;
            }
            show_popups_menus_gallery_demo(&mut ctx, &mut state);
            let dd = ctx.render();
            assert_draw_data_valid(&dd);
            assert!(ctx.begin_popup_stack.is_empty());
        }
        assert_eq!(state.total_frames_rendered, 8);
    }

    #[test]
    fn gallery_demo_queued_modal_opens_on_next_render() {
        let mut ctx = make_ctx();
        let mut state = PopupsMenusDemoState::new();
        state.modal_pending_open = Some(ID_SETTINGS_MODAL);

        ctx.new_frame();
        show_popups_menus_gallery_demo(&mut ctx, &mut state);
        let dd = ctx.render();
        assert_draw_data_valid(&dd);
        assert!(state.modal_pending_open.is_none());
        assert!(state.active_modal_detected);
        assert_eq!(state.modal_open_count, 1);
    }
}
