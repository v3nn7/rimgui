// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::collections::HashMap;

use crate::draw::{DrawCmd, DrawData, DrawList, DrawListFlags, FontAtlas, Vertex};
use crate::internal::{
    ActiveIdSource, ColorModBackup, GroupData, InputEvent, InputEventData, Io, LastItemData,
    NextItemData, NextWindowData, StyleVarBackup, Window,
};
use crate::tables::Table;
use crate::tabs_menus::{MenuBarBackup, TabBar};
use crate::types::{
    ButtonFlags, Col, Color, Cond, DrawFlags, FocusedFlags, HoveredFlags, Id, ItemFlags,
    ItemStatusFlags, Key, LayoutType, MouseButton, MouseCursor, NextWindowDataFlags, Rect, Style,
    StyleVar, Vec2, Vec4, WindowFlags, WindowIdx, find_rendered_text_end, hash_data, hash_str,
};

/// Central Dear ImGui-equivalent state container.
///
/// Owns all windows, draw lists, input state, style stacks, and merged draw
/// buffers. No global statics, `Rc<RefCell<_>>`, or raw pointers are used.
pub struct Context {
    pub io: Io,
    pub style: Style,
    pub fonts: FontAtlas,

    pub initialized: bool,
    pub frame_count: i32,
    pub frame_count_ended: i32,
    pub frame_count_rendered: i32,
    pub time: f64,
    pub within_frame_scope: bool,
    pub mouse_cursor: MouseCursor,

    // Flat arena of windows indexed by WindowIdx
    pub windows: Vec<Window>,
    pub windows_focus_order: Vec<WindowIdx>,
    pub windows_by_id: HashMap<Id, WindowIdx>,
    pub current_window_stack: Vec<WindowIdx>,
    pub current_window_idx: WindowIdx,

    // Hovered / focused / moving window indices
    pub hovered_window_idx: WindowIdx,
    pub hovered_window_under_moving_window_idx: WindowIdx,
    pub moving_window_idx: WindowIdx,
    pub nav_window_idx: WindowIdx,
    pub wheel_window_y_idx: WindowIdx,
    pub wheel_window_x_idx: WindowIdx,

    // Keyboard Tab/Shift+Tab focus navigation state
    pub nav_id: Id,
    pub nav_cursor_visible: bool,
    nav_tab_request: i8,
    nav_select_next: bool,
    nav_last_seen_id: Id,

    // ID interaction routing
    pub hovered_id: Id,
    pub hovered_id_previous_frame: Id,
    pub hovered_id_timer: f32,
    pub hovered_id_allow_overlap: bool,
    pub hovered_id_disabled: bool,

    pub active_id: Id,
    pub active_id_previous_frame: Id,
    pub active_id_is_alive: Id,
    pub active_id_is_just_activated: bool,
    pub active_id_allow_overlap: bool,
    pub active_id_window_idx: WindowIdx,
    pub active_id_mouse_button: Option<MouseButton>,
    pub active_id_click_offset: Vec2,
    pub active_id_source: ActiveIdSource,
    pub active_id_previous_frame_is_alive: bool,
    pub active_id_previous_frame_window_idx: WindowIdx,
    pub active_id_drag_start_value: f32,
    pub active_id_drag_start_mouse_pos: Vec2,
    pub active_id_has_been_edited_this_frame: bool,
    pub active_id_has_been_edited_before: bool,

    pub deactivated_item_data_id: Id,
    pub deactivated_item_data_has_been_edited: bool,
    /// Last frame on which the deactivation is still reported.
    pub(crate) deactivated_item_data_elapse_frame: i32,

    // InputText cursor, selection anchor & reusable clipboard buffer (zero heap alloc after warmup)
    pub input_text_id: Id,
    pub input_text_cursor: usize,
    pub input_text_select_start: usize,
    /// Horizontal scroll of the active single-line text input, in pixels.
    pub input_text_scroll_x: f32,
    pub clipboard_text: String,
    pub clipboard_dirty: bool,

    // Per-item & per-window next/last data
    pub last_item_data: LastItemData,
    pub next_window_data: NextWindowData,
    pub next_item_data: NextItemData,

    // Stacks
    pub item_flags_stack: Vec<ItemFlags>,
    pub color_stack: Vec<ColorModBackup>,
    pub style_var_stack: Vec<StyleVarBackup>,
    pub group_stack: Vec<GroupData>,

    // Flat arena of tables indexed by usize
    pub tables: Vec<Table>,
    pub tables_by_id: HashMap<Id, usize>,
    pub current_table_stack: Vec<usize>,
    pub current_table_idx: Option<usize>,

    // Popups & child windows
    pub open_popup_stack: Vec<Id>,
    pub begin_popup_stack: Vec<Id>,
    child_stack: Vec<(Id, Rect)>,

    // Tab bars & menu bars
    pub tab_bars: Vec<TabBar>,
    pub tab_bars_by_id: HashMap<Id, usize>,
    pub current_tab_bar_stack: Vec<usize>,
    pub menu_bar_stack: Vec<MenuBarBackup>,

    // BeginDisabled / EndDisabled nesting counter + saved alpha
    disabled_stack_size: usize,
    disabled_alpha_backup: f32,

    // Input event queue (drained during new_frame)
    pub input_events_queue: Vec<InputEvent>,
    next_event_id: u32,

    // Draw lists (reused across frames, zero alloc after warmup)
    pub draw_lists: Vec<DrawList>,
    pub background_draw_list: DrawList,
    pub foreground_draw_list: DrawList,
    /// Backdrop of the topmost modal, rendered right below `modal_dim_window_idx`.
    pub modal_dim_draw_list: DrawList,
    modal_dim_window_idx: WindowIdx,

    // Merged flat draw output buffers (reused across frames)
    merged_vertices: Vec<Vertex>,
    merged_indices: Vec<u32>,
    merged_commands: Vec<DrawCmd>,
    draw_data_valid: bool,
    windows_begin_count_this_frame: i32,
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

impl Context {
    pub fn new() -> Self {
        let mut item_flags_stack = Vec::with_capacity(8);
        item_flags_stack.push(ItemFlags::NONE);
        Self {
            io: Io::new(),
            style: Style::dark(),
            fonts: FontAtlas::new(),
            initialized: true,
            frame_count: 0,
            frame_count_ended: -1,
            frame_count_rendered: -1,
            time: 0.0,
            within_frame_scope: false,
            mouse_cursor: MouseCursor::Arrow,
            windows: Vec::new(),
            windows_focus_order: Vec::new(),
            windows_by_id: HashMap::new(),
            current_window_stack: Vec::new(),
            current_window_idx: WindowIdx::INVALID,
            hovered_window_idx: WindowIdx::INVALID,
            hovered_window_under_moving_window_idx: WindowIdx::INVALID,
            moving_window_idx: WindowIdx::INVALID,
            nav_window_idx: WindowIdx::INVALID,
            wheel_window_y_idx: WindowIdx::INVALID,
            wheel_window_x_idx: WindowIdx::INVALID,
            nav_id: Id::INVALID,
            nav_cursor_visible: false,
            nav_tab_request: 0,
            nav_select_next: false,
            nav_last_seen_id: Id::INVALID,
            hovered_id: Id::INVALID,
            hovered_id_previous_frame: Id::INVALID,
            hovered_id_timer: 0.0,
            hovered_id_allow_overlap: false,
            hovered_id_disabled: false,
            active_id: Id::INVALID,
            active_id_previous_frame: Id::INVALID,
            active_id_is_alive: Id::INVALID,
            active_id_is_just_activated: false,
            active_id_allow_overlap: false,
            active_id_window_idx: WindowIdx::INVALID,
            active_id_mouse_button: None,
            active_id_click_offset: Vec2::ZERO,
            active_id_source: ActiveIdSource::None,
            active_id_previous_frame_is_alive: false,
            active_id_previous_frame_window_idx: WindowIdx::INVALID,
            active_id_drag_start_value: 0.0,
            active_id_drag_start_mouse_pos: Vec2::ZERO,
            active_id_has_been_edited_this_frame: false,
            active_id_has_been_edited_before: false,
            deactivated_item_data_id: Id::INVALID,
            deactivated_item_data_has_been_edited: false,
            deactivated_item_data_elapse_frame: 0,
            input_text_id: Id::INVALID,
            input_text_cursor: 0,
            input_text_select_start: 0,
            input_text_scroll_x: 0.0,
            clipboard_text: String::new(),
            clipboard_dirty: false,
            last_item_data: LastItemData::default(),
            next_window_data: NextWindowData::default(),
            next_item_data: NextItemData::default(),
            item_flags_stack,
            color_stack: Vec::new(),
            style_var_stack: Vec::new(),
            group_stack: Vec::new(),
            tables: Vec::new(),
            tables_by_id: HashMap::new(),
            current_table_stack: Vec::new(),
            current_table_idx: None,
            open_popup_stack: Vec::new(),
            begin_popup_stack: Vec::new(),
            child_stack: Vec::new(),
            tab_bars: Vec::new(),
            tab_bars_by_id: HashMap::new(),
            current_tab_bar_stack: Vec::new(),
            menu_bar_stack: Vec::new(),
            disabled_stack_size: 0,
            disabled_alpha_backup: 1.0,
            input_events_queue: Vec::new(),
            next_event_id: 1,
            draw_lists: Vec::new(),
            background_draw_list: DrawList::new(),
            foreground_draw_list: DrawList::new(),
            modal_dim_draw_list: DrawList::new(),
            modal_dim_window_idx: WindowIdx::INVALID,
            merged_vertices: Vec::new(),
            merged_indices: Vec::new(),
            merged_commands: Vec::new(),
            draw_data_valid: false,
            windows_begin_count_this_frame: 0,
        }
    }

    // -----------------------------------------------------------------------
    // Input event submission
    // -----------------------------------------------------------------------

    fn push_input_event(&mut self, data: InputEventData) {
        let event_id = self.next_event_id;
        self.next_event_id = self.next_event_id.wrapping_add(1);
        self.input_events_queue.push(InputEvent { data, event_id });
    }

    #[inline]
    pub fn add_mouse_pos_event(&mut self, x: f32, y: f32) {
        self.push_input_event(InputEventData::MousePos {
            pos: Vec2::new(x, y),
        });
    }

    #[inline]
    pub fn add_mouse_button_event(&mut self, button: MouseButton, down: bool) {
        self.push_input_event(InputEventData::MouseButton { button, down });
    }

    #[inline]
    pub fn add_mouse_wheel_event(&mut self, wheel_x: f32, wheel_y: f32) {
        self.push_input_event(InputEventData::MouseWheel { wheel_x, wheel_y });
    }

    #[inline]
    pub fn add_key_event(&mut self, key: Key, down: bool) {
        self.push_input_event(InputEventData::Key { key, down });
    }

    /// Queues whatever key events are needed to reach an absolute modifier state.
    ///
    /// For platforms that report modifiers separately from keys. Use this instead
    /// of writing `io.key_*` directly, so that modifiers stay ordered relative to
    /// the key events queued around them.
    pub fn add_modifiers_event(&mut self, ctrl: bool, shift: bool, alt: bool, super_: bool) {
        for (left, right, down) in [
            (Key::LeftCtrl, Key::RightCtrl, ctrl),
            (Key::LeftShift, Key::RightShift, shift),
            (Key::LeftAlt, Key::RightAlt, alt),
            (Key::LeftSuper, Key::RightSuper, super_),
        ] {
            let left_down = self.key_down_after_queue(left);
            let right_down = self.key_down_after_queue(right);
            if down && !left_down && !right_down {
                self.add_key_event(left, true);
            } else if !down {
                if left_down {
                    self.add_key_event(left, false);
                }
                if right_down {
                    self.add_key_event(right, false);
                }
            }
        }
    }

    /// State `key` will have once every queued event has been applied.
    fn key_down_after_queue(&self, key: Key) -> bool {
        self.input_events_queue
            .iter()
            .rev()
            .find_map(|ev| match ev.data {
                InputEventData::Key { key: k, down } if k == key => Some(down),
                InputEventData::Focus { focused: false } => Some(false),
                _ => None,
            })
            .unwrap_or(self.io.keys_down[key.index()])
    }

    #[inline]
    pub fn add_input_character(&mut self, ch: char) {
        self.push_input_event(InputEventData::Text { ch });
    }

    #[inline]
    pub fn add_focus_event(&mut self, focused: bool) {
        self.push_input_event(InputEventData::Focus { focused });
    }

    /// Replaces the internal reusable clipboard buffer and marks it dirty so
    /// platform backends (`rimgui-winit`) can forward it to the OS clipboard.
    #[inline]
    pub fn set_clipboard_text(&mut self, text: &str) {
        self.clipboard_text.clear();
        self.clipboard_text.push_str(text);
        self.clipboard_dirty = true;
    }

    /// Returns the current internal clipboard buffer contents.
    #[inline]
    pub fn get_clipboard_text(&self) -> &str {
        self.clipboard_text.as_str()
    }

    /// Returns `true` while queued input is waiting for a later frame.
    ///
    /// Applications that only redraw on demand should request another frame
    /// while this is set, so that every trickled event gets processed.
    #[inline]
    pub fn has_pending_input_events(&self) -> bool {
        !self.input_events_queue.is_empty()
    }

    fn update_input_events(&mut self) {
        // Save previous states.
        let mut prev_mouse_down = self.io.mouse_down;
        self.io.keys_down_prev = self.io.keys_down;
        self.io.mouse_wheel = 0.0;
        self.io.mouse_wheel_h = 0.0;

        // Apply queued events (preserving capacity). With trickling enabled, stop
        // at the first event that would hide or misplace an earlier one. Unlike
        // Dear ImGui this only splits genuinely conflicting pairs, because hover
        // and wheel targets are resolved after the whole batch is applied.
        let trickle = self.io.config_input_trickle_event_queue;
        let mut mouse_wheeled = false;
        let mut buttons_changed = [false; MouseButton::COUNT];
        let mut keys_changed = [false; Key::COUNT];
        let mut edit_key_pressed = false;
        let mut text_inputted = false;
        let mut focus_lost = false;

        let mut events = core::mem::take(&mut self.input_events_queue);
        let mut processed = 0;
        for ev in &events {
            let any_button_changed = buttons_changed.contains(&true);
            match ev.data {
                InputEventData::MousePos { pos } => {
                    if pos != self.io.mouse_pos {
                        // Clicks and wheel steps belong to the position they
                        // happened at.
                        if trickle && (any_button_changed || mouse_wheeled) {
                            break;
                        }
                        self.io.mouse_pos = pos;
                    }
                }
                InputEventData::MouseWheel { wheel_x, wheel_y } => {
                    if trickle && any_button_changed {
                        break;
                    }
                    self.io.mouse_wheel_h += wheel_x;
                    self.io.mouse_wheel += wheel_y;
                    mouse_wheeled = true;
                }
                InputEventData::MouseButton { button, down } => {
                    let i = button.index();
                    if self.io.mouse_down[i] != down {
                        if trickle && (buttons_changed[i] || mouse_wheeled) {
                            break;
                        }
                        self.io.mouse_down[i] = down;
                        buttons_changed[i] = true;
                    }
                }
                InputEventData::Key { key, down } => {
                    let i = key.index();
                    if self.io.keys_down[i] != down {
                        let edits_text = down && is_text_editing_key(key);
                        if trickle
                            && (keys_changed[i]
                                // Click then Ctrl is not a Ctrl+click.
                                || (any_button_changed && is_modifier_key(key))
                                || (text_inputted && edits_text))
                        {
                            break;
                        }
                        self.io.keys_down[i] = down;
                        keys_changed[i] = true;
                        edit_key_pressed |= edits_text;
                    }
                    let held = |a: Key, b: Key| {
                        self.io.keys_down[a.index()] || self.io.keys_down[b.index()]
                    };
                    match key {
                        Key::LeftCtrl | Key::RightCtrl => {
                            self.io.key_ctrl = held(Key::LeftCtrl, Key::RightCtrl);
                        }
                        Key::LeftShift | Key::RightShift => {
                            self.io.key_shift = held(Key::LeftShift, Key::RightShift);
                        }
                        Key::LeftAlt | Key::RightAlt => {
                            self.io.key_alt = held(Key::LeftAlt, Key::RightAlt);
                        }
                        Key::LeftSuper | Key::RightSuper => {
                            self.io.key_super = held(Key::LeftSuper, Key::RightSuper);
                        }
                        _ => {}
                    }
                }
                InputEventData::Text { ch } => {
                    // Widgets apply editing keys before typed characters.
                    if trickle && edit_key_pressed {
                        break;
                    }
                    self.io.input_queue_characters.push(ch);
                    text_inputted = true;
                }
                InputEventData::Focus { focused } => {
                    self.io.app_focused = focused;
                    focus_lost = !focused;
                }
            }
            processed += 1;
        }
        events.drain(..processed);
        self.input_events_queue = events;

        // The release events of anything held during Alt+Tab go to another
        // application, so drop all held input when focus is lost.
        if focus_lost {
            self.io.keys_down = [false; Key::COUNT];
            self.io.key_ctrl = false;
            self.io.key_shift = false;
            self.io.key_alt = false;
            self.io.key_super = false;
            self.io.mouse_down = [false; MouseButton::COUNT];
            self.io.clear_input_characters();
            prev_mouse_down = [false; MouseButton::COUNT];
            // Cancel (rather than complete) a press in progress.
            if self.active_id.is_valid() && self.active_id_source == ActiveIdSource::Mouse {
                self.clear_active_id();
            }
        }

        // Compute mouse delta.
        if self.io.is_mouse_pos_valid(self.io.mouse_pos)
            && self.io.is_mouse_pos_valid(self.io.mouse_pos_prev)
        {
            self.io.mouse_delta = self.io.mouse_pos - self.io.mouse_pos_prev;
        } else {
            self.io.mouse_delta = Vec2::ZERO;
        }
        self.io.mouse_pos_prev = self.io.mouse_pos;

        // Update mouse button click/release/double-click/drag states.
        let dt = self.io.delta_time.max(0.0);
        let max_dc_dist_sq =
            self.io.mouse_double_click_max_dist * self.io.mouse_double_click_max_dist;
        for i in 0..MouseButton::COUNT {
            self.io.mouse_down_duration_prev[i] = self.io.mouse_down_duration[i];
            let down = self.io.mouse_down[i];
            let was_down = prev_mouse_down[i];
            self.io.mouse_clicked[i] = down && !was_down && self.io.mouse_down_duration[i] < 0.0;
            self.io.mouse_released[i] = !down && was_down;
            self.io.mouse_double_clicked[i] = false;

            if down {
                if self.io.mouse_down_duration[i] < 0.0 {
                    self.io.mouse_down_duration[i] = 0.0;
                    self.io.mouse_clicked[i] = true;
                } else {
                    self.io.mouse_down_duration[i] += dt;
                }
            } else {
                self.io.mouse_down_duration[i] = -1.0;
            }

            if self.io.mouse_clicked[i] {
                let dt_since_click = self.time - self.io.mouse_clicked_time[i];
                let dist_sq = if self.io.is_mouse_pos_valid(self.io.mouse_pos) {
                    (self.io.mouse_pos - self.io.mouse_clicked_pos[i]).length_sqr()
                } else {
                    f32::MAX
                };
                if dt_since_click < self.io.mouse_double_click_time as f64
                    && dist_sq < max_dc_dist_sq
                {
                    self.io.mouse_clicked_count[i] =
                        self.io.mouse_clicked_count[i].saturating_add(1);
                } else {
                    self.io.mouse_clicked_count[i] = 1;
                }
                self.io.mouse_clicked_last_count[i] = self.io.mouse_clicked_count[i];
                self.io.mouse_double_clicked[i] = self.io.mouse_clicked_count[i] == 2;
                self.io.mouse_clicked_time[i] = self.time;
                self.io.mouse_clicked_pos[i] = self.io.mouse_pos;
                self.io.mouse_drag_max_distance_sqr[i] = 0.0;
            } else if down {
                self.io.mouse_clicked_last_count[i] = 0;
                if self.io.is_mouse_pos_valid(self.io.mouse_pos) {
                    let dist_sq = (self.io.mouse_pos - self.io.mouse_clicked_pos[i]).length_sqr();
                    if dist_sq > self.io.mouse_drag_max_distance_sqr[i] {
                        self.io.mouse_drag_max_distance_sqr[i] = dist_sq;
                    }
                }
            } else {
                self.io.mouse_clicked_last_count[i] = 0;
                self.io.mouse_drag_max_distance_sqr[i] = 0.0;
            }
        }

        // Update key durations.
        for i in 0..Key::COUNT {
            if self.io.keys_down[i] {
                if self.io.keys_down_duration[i] < 0.0 {
                    self.io.keys_down_duration[i] = 0.0;
                } else {
                    self.io.keys_down_duration[i] += dt;
                }
            } else {
                self.io.keys_down_duration[i] = -1.0;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Frame lifecycle: new_frame / end_frame / render / get_draw_data
    // -----------------------------------------------------------------------

    /// Starts a new UI frame (`ImGui::NewFrame`).
    pub fn new_frame(&mut self) {
        self.frame_count += 1;
        if self.io.delta_time <= 0.0 {
            self.io.delta_time = 1.0 / 60.0;
        }
        self.time += self.io.delta_time as f64;
        self.within_frame_scope = true;
        self.draw_data_valid = false;
        self.mouse_cursor = MouseCursor::Arrow;
        self.windows_begin_count_this_frame = 0;

        self.update_input_events();

        // Update hovered / active ID lifecycle (matches Dear ImGui NewFrame).
        self.hovered_id_previous_frame = self.hovered_id;
        self.hovered_id = Id::INVALID;
        self.hovered_id_allow_overlap = false;
        self.hovered_id_disabled = false;
        if self.hovered_id_previous_frame.is_valid() {
            self.hovered_id_timer += self.io.delta_time;
        } else {
            self.hovered_id_timer = 0.0;
        }

        self.active_id_previous_frame = self.active_id;
        self.active_id_previous_frame_is_alive = self.active_id_is_alive == self.active_id;
        self.active_id_previous_frame_window_idx = self.active_id_window_idx;
        self.active_id_is_just_activated = false;
        self.active_id_has_been_edited_this_frame = false;
        if self.deactivated_item_data_elapse_frame < self.frame_count {
            self.deactivated_item_data_id = Id::INVALID;
            self.deactivated_item_data_has_been_edited = false;
        }

        if self.active_id.is_valid() && self.active_id_is_alive != self.active_id {
            self.clear_active_id();
        }
        self.active_id_is_alive = Id::INVALID;
        self.active_id_allow_overlap = false;

        // Keyboard Tab / Shift+Tab focus request (matches Dear ImGui NavCursorVisible).
        if self.io.is_key_pressed(Key::Tab, true) && !self.io.key_ctrl && !self.io.key_alt {
            self.nav_tab_request = if self.io.key_shift { -1 } else { 1 };
            self.nav_cursor_visible = true;
        } else {
            self.nav_tab_request = 0;
        }
        if self.io.mouse_clicked[MouseButton::Left.index()] {
            self.nav_cursor_visible = false;
        }
        self.nav_select_next = false;
        self.nav_last_seen_id = Id::INVALID;

        // Clear window active flags for new frame.
        for win in &mut self.windows {
            win.was_active = win.active;
            win.active = false;
            win.write_accessed = false;
            win.begin_order_within_parent = -1;
            win.begin_order_within_context = -1;
            win.begin_count = 0;
        }

        // Sync draw list flags & white pixel config and reset (preserving capacity).
        let dl_flags = self.default_draw_list_flags();
        let fs_rect = [0.0, 0.0, self.io.display_size.x, self.io.display_size.y];
        let wp_id = self.fonts.tex_id_white_pixel;
        let wp_uv = self.fonts.tex_uv_white_pixel;

        for dl in &mut self.draw_lists {
            dl.flags = dl_flags;
            dl.tex_id_white_pixel = wp_id;
            dl.tex_uv_white_pixel = wp_uv;
            dl.clip_rect_fullscreen = fs_rect;
            dl.reset_for_new_frame();
        }
        self.background_draw_list.flags = dl_flags;
        self.background_draw_list.tex_id_white_pixel = wp_id;
        self.background_draw_list.tex_uv_white_pixel = wp_uv;
        self.background_draw_list.clip_rect_fullscreen = fs_rect;
        self.background_draw_list.reset_for_new_frame();

        self.foreground_draw_list.flags = dl_flags;
        self.foreground_draw_list.tex_id_white_pixel = wp_id;
        self.foreground_draw_list.tex_uv_white_pixel = wp_uv;
        self.foreground_draw_list.clip_rect_fullscreen = fs_rect;
        self.foreground_draw_list.reset_for_new_frame();

        self.modal_dim_draw_list.flags = dl_flags;
        self.modal_dim_draw_list.tex_id_white_pixel = wp_id;
        self.modal_dim_draw_list.tex_uv_white_pixel = wp_uv;
        self.modal_dim_draw_list.clip_rect_fullscreen = fs_rect;
        self.modal_dim_draw_list.reset_for_new_frame();
        self.modal_dim_window_idx = WindowIdx::INVALID;

        // Update window hover & Z-order capture flags from last frame's rects.
        self.update_hovered_window_and_capture_flags();

        // Resolve mouse-wheel targets with child -> parent bubbling (1:1 Dear ImGui).
        let (wheel_x, wheel_y) = if self.io.key_shift && self.io.mouse_wheel_h == 0.0 {
            (self.io.mouse_wheel, 0.0)
        } else {
            (self.io.mouse_wheel_h, self.io.mouse_wheel)
        };
        self.wheel_window_y_idx = if wheel_y != 0.0 {
            self.resolve_wheel_window_idx(true)
        } else {
            WindowIdx::INVALID
        };
        self.wheel_window_x_idx = if wheel_x != 0.0 {
            self.resolve_wheel_window_idx(false)
        } else {
            WindowIdx::INVALID
        };

        // Handle active window moving before windows begin.
        self.update_mouse_moving_window();

        // Clear per-frame stacks.
        self.current_window_stack.clear();
        self.current_window_idx = WindowIdx::INVALID;
        self.last_item_data.clear();
        self.next_window_data.clear_flags();
        self.next_item_data.clear_flags();
        self.group_stack.clear();
        self.current_table_stack.clear();
        self.current_table_idx = None;
        self.begin_popup_stack.clear();
        self.child_stack.clear();
        self.current_tab_bar_stack.clear();
        self.menu_bar_stack.clear();
        self.disabled_stack_size = 0;
        self.item_flags_stack.clear();
        self.item_flags_stack.push(ItemFlags::NONE);
    }

    fn default_draw_list_flags(&self) -> DrawListFlags {
        let mut f = DrawListFlags::NONE;
        if self.style.anti_aliased_lines {
            f.insert(DrawListFlags::ANTI_ALIASED_LINES);
        }
        if self.style.anti_aliased_fill {
            f.insert(DrawListFlags::ANTI_ALIASED_FILL);
        }
        f
    }

    fn update_hovered_window_and_capture_flags(&mut self) {
        let mouse_pos = self.io.mouse_pos;
        let mouse_valid = self.io.is_mouse_pos_valid(mouse_pos);

        self.hovered_window_idx = WindowIdx::INVALID;
        self.hovered_window_under_moving_window_idx = WindowIdx::INVALID;

        if mouse_valid {
            let modal_idx = self.topmost_modal_window();
            // Iterate back-to-front reversed (frontmost first) for exact Z-order hit test.
            for &idx in self.windows_focus_order.iter().rev() {
                let win = &self.windows[idx.as_usize()];
                if win.was_active
                    && !win.hidden
                    && !win.flags.contains(WindowFlags::NO_MOUSE_INPUTS)
                    && win.outer_rect_clipped.contains(mouse_pos)
                {
                    if !self.hovered_window_idx.is_valid() {
                        self.hovered_window_idx = idx;
                    }
                    if self.moving_window_idx != idx {
                        self.hovered_window_under_moving_window_idx = idx;
                        break;
                    }
                }
                // Nothing behind an open modal can be hovered.
                if modal_idx == Some(idx) {
                    break;
                }
            }
        }

        // A press belongs to whatever was under the cursor when it started. While
        // the application owns it (e.g. a camera drag), windows ignore the mouse.
        let any_popup = self.any_popup_window_active();
        let mut any_down = false;
        let mut earliest: Option<usize> = None;
        for i in 0..MouseButton::COUNT {
            if self.io.mouse_clicked[i] {
                self.io.mouse_down_owned[i] = self.hovered_window_idx.is_valid() || any_popup;
            }
            any_down |= self.io.mouse_down[i];
            if (self.io.mouse_down[i] || self.io.mouse_released[i])
                && earliest
                    .is_none_or(|e| self.io.mouse_clicked_time[i] < self.io.mouse_clicked_time[e])
            {
                earliest = Some(i);
            }
        }
        // An active item means a widget already claimed the press.
        let mouse_avail =
            self.active_id.is_valid() || earliest.is_none_or(|i| self.io.mouse_down_owned[i]);
        if !mouse_avail {
            self.hovered_window_idx = WindowIdx::INVALID;
            self.hovered_window_under_moving_window_idx = WindowIdx::INVALID;
        }

        // Bring clicked window to front on left/right/middle click.
        let any_click = self.io.mouse_clicked[MouseButton::Left.index()]
            || self.io.mouse_clicked[MouseButton::Right.index()]
            || self.io.mouse_clicked[MouseButton::Middle.index()];
        if any_click && self.hovered_window_idx.is_valid() && !self.active_id.is_valid() {
            let hw = self.hovered_window_idx;
            let no_bring = self.windows[hw.as_usize()]
                .flags
                .contains(WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS);
            self.focus_window(hw, !no_bring);
        }

        // Update IO capture flags.
        self.io.want_capture_mouse = (mouse_avail
            && (self.hovered_window_idx.is_valid() || any_down))
            || any_popup
            || self.active_id.is_valid()
            || self.moving_window_idx.is_valid();
        self.io.want_capture_keyboard =
            self.active_id.is_valid() || self.topmost_modal_window().is_some();
        self.io.want_text_input =
            self.input_text_id.is_valid() && self.active_id == self.input_text_id;
    }

    /// Window of the topmost open popup that satisfies `pred` and was submitted
    /// last frame (popups whose owner stopped being submitted are ignored).
    fn find_open_popup_window(&self, pred: impl Fn(&Window) -> bool) -> Option<WindowIdx> {
        self.open_popup_stack.iter().rev().find_map(|id| {
            let idx = *self.windows_by_id.get(id)?;
            let win = &self.windows[idx.as_usize()];
            (win.was_active && pred(win)).then_some(idx)
        })
    }

    fn topmost_modal_window(&self) -> Option<WindowIdx> {
        self.find_open_popup_window(|w| w.flags.contains(WindowFlags::MODAL))
    }

    fn any_popup_window_active(&self) -> bool {
        self.find_open_popup_window(|_| true).is_some()
    }

    /// Walks up `parent_window_idx` from `hovered_window_idx` to find the nearest
    /// scrollable window on the requested axis (child -> parent wheel bubbling).
    fn resolve_wheel_window_idx(&self, axis_y: bool) -> WindowIdx {
        let mut idx = self.hovered_window_idx;
        while idx.is_valid() {
            let win = &self.windows[idx.as_usize()];
            if !win.collapsed && !win.flags.contains(WindowFlags::NO_SCROLL_WITH_MOUSE) {
                let max_scroll = if axis_y {
                    win.scroll_max.y
                } else {
                    win.scroll_max.x
                };
                if max_scroll > 0.0 {
                    return idx;
                }
            }
            if !win.flags.contains(WindowFlags::CHILD_WINDOW) {
                break;
            }
            idx = win.parent_window_idx;
        }
        WindowIdx::INVALID
    }

    fn update_mouse_moving_window(&mut self) {
        if !self.moving_window_idx.is_valid() {
            return;
        }
        if !self.io.mouse_down[MouseButton::Left.index()] {
            self.moving_window_idx = WindowIdx::INVALID;
            self.clear_active_id();
            return;
        }
        let idx = self.moving_window_idx;
        let move_id = self.windows[idx.as_usize()].get_id_str("#MOVE");
        self.keep_alive_id(move_id);
        let new_pos = self.io.mouse_pos - self.active_id_click_offset;
        self.windows[idx.as_usize()].pos = new_pos.floor();
    }

    /// Finalizes frame layout and validates stacks (`ImGui::EndFrame`).
    pub fn end_frame(&mut self) {
        assert!(self.within_frame_scope, "end_frame called outside frame");
        assert!(
            self.current_window_stack.is_empty(),
            "Missing end() call for one or more begin() windows"
        );
        assert!(
            self.group_stack.is_empty(),
            "Missing end_group() call for one or more begin_group() calls"
        );
        assert!(
            self.current_table_stack.is_empty(),
            "Missing end_table() call for one or more begin_table() calls"
        );
        assert!(
            self.begin_popup_stack.is_empty(),
            "Missing end_popup() call for one or more begin_popup() calls"
        );
        assert!(
            self.child_stack.is_empty(),
            "Missing end_child() call for one or more begin_child() calls"
        );
        assert!(
            self.current_tab_bar_stack.is_empty(),
            "Missing end_tab_bar() call for one or more begin_tab_bar() calls"
        );
        assert!(
            self.menu_bar_stack.is_empty(),
            "Missing end_menu_bar() call for one or more begin_menu_bar() calls"
        );
        assert!(
            self.disabled_stack_size == 0,
            "Missing end_disabled() call for one or more begin_disabled() calls"
        );
        assert!(
            self.color_stack.is_empty(),
            "Missing pop_style_color() call"
        );
        assert!(
            self.style_var_stack.is_empty(),
            "Missing pop_style_var() call"
        );

        // Clear mouse wheel / text input queue at frame end.
        self.io.clear_input_characters();

        if self.nav_tab_request == 1 && self.nav_select_next {
            // Wrap forward past the last item cleanly to the first item next frame.
            self.nav_id = Id::INVALID;
        }
        self.within_frame_scope = false;
        self.frame_count_ended = self.frame_count;
    }

    /// Finalizes rendering and flattens all active draw lists into one
    /// backend-agnostic [`DrawData`] view (`ImGui::Render`).
    ///
    /// Reuses internal flat buffers via `.clear()`, performing zero heap
    /// allocations per frame after warmup.
    pub fn render(&mut self) -> DrawData<'_> {
        if self.frame_count_ended != self.frame_count {
            self.end_frame();
        }
        self.frame_count_rendered = self.frame_count;

        self.merged_vertices.clear();
        self.merged_indices.clear();
        self.merged_commands.clear();

        Self::append_draw_list(
            &self.background_draw_list,
            &mut self.merged_vertices,
            &mut self.merged_indices,
            &mut self.merged_commands,
        );

        for &widx in &self.windows_focus_order {
            let win = &self.windows[widx.as_usize()];
            if !win.active || win.hidden {
                continue;
            }
            if widx == self.modal_dim_window_idx {
                Self::append_draw_list(
                    &self.modal_dim_draw_list,
                    &mut self.merged_vertices,
                    &mut self.merged_indices,
                    &mut self.merged_commands,
                );
            }
            let dl = &self.draw_lists[win.draw_list_idx];
            Self::append_draw_list(
                dl,
                &mut self.merged_vertices,
                &mut self.merged_indices,
                &mut self.merged_commands,
            );
        }

        Self::append_draw_list(
            &self.foreground_draw_list,
            &mut self.merged_vertices,
            &mut self.merged_indices,
            &mut self.merged_commands,
        );

        self.draw_data_valid = true;
        self.get_draw_data()
    }

    fn append_draw_list(
        src: &DrawList,
        dst_vtx: &mut Vec<Vertex>,
        dst_idx: &mut Vec<u32>,
        dst_cmd: &mut Vec<DrawCmd>,
    ) {
        if src.vtx_buffer.is_empty() || src.idx_buffer.is_empty() {
            return;
        }
        let base_vtx = dst_vtx.len() as u32;
        let base_idx = dst_idx.len() as u32;
        dst_vtx.extend_from_slice(&src.vtx_buffer);
        dst_idx.extend_from_slice(&src.idx_buffer);
        for &cmd in &src.cmd_buffer {
            if cmd.elem_count == 0 {
                continue;
            }
            let adjusted = DrawCmd {
                clip_rect: cmd.clip_rect,
                texture_id: cmd.texture_id,
                vtx_offset: base_vtx + cmd.vtx_offset,
                idx_offset: base_idx + cmd.idx_offset,
                elem_count: cmd.elem_count,
            };
            if let Some(prev) = dst_cmd.last_mut()
                && prev.clip_rect == adjusted.clip_rect
                && prev.texture_id == adjusted.texture_id
                && prev.vtx_offset == adjusted.vtx_offset
                && prev.idx_offset + prev.elem_count == adjusted.idx_offset
            {
                prev.elem_count += adjusted.elem_count;
                continue;
            }
            dst_cmd.push(adjusted);
        }
    }

    /// Returns the most recently built [`DrawData`] view (`ImGui::GetDrawData`).
    #[inline]
    pub fn get_draw_data(&self) -> DrawData<'_> {
        DrawData {
            valid: self.draw_data_valid,
            vertices: &self.merged_vertices,
            indices: &self.merged_indices,
            commands: &self.merged_commands,
            display_pos: [0.0, 0.0],
            display_size: self.io.display_size.to_array(),
            framebuffer_scale: self.io.display_framebuffer_scale.to_array(),
        }
    }

    // -----------------------------------------------------------------------
    // Z-order & Window focus helpers
    // -----------------------------------------------------------------------

    pub fn focus_window(&mut self, idx: WindowIdx, bring_to_front: bool) {
        if !idx.is_valid() {
            self.nav_window_idx = WindowIdx::INVALID;
            return;
        }
        self.nav_window_idx = idx;
        if bring_to_front {
            self.bring_window_to_display_front(idx);
        }
    }

    /// Moves the root window of `idx` and all of its children to the front,
    /// keeping their relative order.
    pub fn bring_window_to_display_front(&mut self, idx: WindowIdx) {
        let root = self.windows[idx.as_usize()].root_window_idx;
        let mut pos = 0;
        for _ in 0..self.windows_focus_order.len() {
            let w = self.windows_focus_order[pos];
            if self.windows[w.as_usize()].root_window_idx == root {
                self.windows_focus_order.remove(pos);
                self.windows_focus_order.push(w);
            } else {
                pos += 1;
            }
        }
    }

    pub fn find_window_by_name(&self, name: &str) -> Option<WindowIdx> {
        let id = hash_str(name.as_bytes(), 0);
        self.windows_by_id.get(&id).copied()
    }

    fn find_or_create_window_by_id(
        &mut self,
        id: Id,
        name: &str,
        _flags: WindowFlags,
    ) -> (WindowIdx, bool) {
        if let Some(&idx) = self.windows_by_id.get(&id) {
            return (idx, false);
        }
        let idx = WindowIdx(self.windows.len());
        let dl_idx = self.draw_lists.len();
        let mut dl = DrawList::new();
        dl.flags = self.default_draw_list_flags();
        dl.tex_id_white_pixel = self.fonts.tex_id_white_pixel;
        dl.tex_uv_white_pixel = self.fonts.tex_uv_white_pixel;
        dl.clip_rect_fullscreen = [0.0, 0.0, self.io.display_size.x, self.io.display_size.y];
        dl.reset_for_new_frame();
        self.draw_lists.push(dl);

        let win = Window::new(idx, id, name, dl_idx);
        self.windows.push(win);
        self.windows_focus_order.push(idx);
        self.windows_by_id.insert(id, idx);
        (idx, true)
    }

    // -----------------------------------------------------------------------
    // NextWindowData / NextItemData setters
    // -----------------------------------------------------------------------

    #[inline]
    pub fn set_next_window_pos(&mut self, pos: Vec2, cond: Cond) {
        self.set_next_window_pos_ex(pos, cond, Vec2::ZERO);
    }

    #[inline]
    pub fn set_next_window_pos_ex(&mut self, pos: Vec2, cond: Cond, pivot: Vec2) {
        self.next_window_data.flags.insert(NextWindowDataFlags::HAS_POS);
        self.next_window_data.pos_val = pos;
        self.next_window_data.pos_pivot_val = pivot;
        self.next_window_data.pos_cond = if cond.is_empty() { Cond::ALWAYS } else { cond };
    }

    #[inline]
    pub fn set_next_window_size(&mut self, size: Vec2, cond: Cond) {
        self.next_window_data
            .flags
            .insert(NextWindowDataFlags::HAS_SIZE);
        self.next_window_data.size_val = size;
        self.next_window_data.size_cond = if cond.is_empty() { Cond::ALWAYS } else { cond };
    }

    #[inline]
    pub fn set_next_window_content_size(&mut self, size: Vec2) {
        self.next_window_data
            .flags
            .insert(NextWindowDataFlags::HAS_CONTENT_SIZE);
        self.next_window_data.content_size_val = size;
    }

    #[inline]
    pub fn set_next_window_collapsed(&mut self, collapsed: bool, cond: Cond) {
        self.next_window_data
            .flags
            .insert(NextWindowDataFlags::HAS_COLLAPSED);
        self.next_window_data.collapsed_val = collapsed;
        self.next_window_data.collapsed_cond = if cond.is_empty() { Cond::ALWAYS } else { cond };
    }

    #[inline]
    pub fn set_next_window_bg_alpha(&mut self, alpha: f32) {
        self.next_window_data
            .flags
            .insert(NextWindowDataFlags::HAS_BG_ALPHA);
        self.next_window_data.bg_alpha_val = alpha;
    }

    #[inline]
    pub fn set_next_window_size_constraints(&mut self, size_min: Vec2, size_max: Vec2) {
        self.next_window_data
            .flags
            .insert(NextWindowDataFlags::HAS_SIZE_CONSTRAINT);
        self.next_window_data.size_constraint_rect = Rect::new(size_min, size_max);
    }

    #[inline]
    pub fn set_next_window_focus(&mut self) {
        self.next_window_data
            .flags
            .insert(NextWindowDataFlags::HAS_FOCUS);
    }

    #[inline]
    pub fn set_next_window_scroll(&mut self, scroll: Vec2) {
        self.next_window_data
            .flags
            .insert(NextWindowDataFlags::HAS_SCROLL);
        self.next_window_data.scroll_val = scroll;
    }

    #[inline]
    pub fn set_next_item_width(&mut self, item_width: f32) {
        self.next_item_data.has_width = true;
        self.next_item_data.width = item_width;
    }

    #[inline]
    pub fn set_next_item_open(&mut self, is_open: bool, cond: Cond) {
        self.next_item_data.has_open = true;
        self.next_item_data.open_val = is_open;
        self.next_item_data.open_cond = if cond.is_empty() { Cond::ALWAYS } else { cond };
    }

    // -----------------------------------------------------------------------
    // Begin / End (1:1 Dear ImGui window layout & chrome)
    // -----------------------------------------------------------------------

    /// Begins a window with default options (`ImGui::Begin`).
    #[inline]
    pub fn begin(&mut self, name: &str) -> bool {
        self.begin_ex(name, None, WindowFlags::NONE)
    }

    /// Begins a window with optional close button and flags (`ImGui::Begin`).
    ///
    /// Returns `true` if the window is expanded and visible (content should be
    /// submitted). Always pair every `begin` / `begin_ex` call with [`Self::end`].
    pub fn begin_ex(
        &mut self,
        name: &str,
        open: Option<&mut bool>,
        flags: WindowFlags,
    ) -> bool {
        let id = hash_str(name.as_bytes(), 0);
        self.begin_window_with_id(id, name, open, flags)
    }

    fn begin_window_with_id(
        &mut self,
        id: Id,
        name: &str,
        mut open: Option<&mut bool>,
        mut flags: WindowFlags,
    ) -> bool {
        assert!(self.within_frame_scope, "begin() called outside new_frame/end_frame");

        let (idx, just_created) = self.find_or_create_window_by_id(id, name, flags);
        let parent_idx = self.current_window_idx;
        let parent_root_idx = if parent_idx.is_valid() {
            self.windows[parent_idx.as_usize()].root_window_idx
        } else {
            WindowIdx::INVALID
        };

        let font_size = self.fonts.font_size;
        let frame_padding = self.style.frame_padding;
        let window_padding = self.style.window_padding;
        let window_rounding = if flags.contains(WindowFlags::CHILD_WINDOW) {
            self.style.child_rounding
        } else {
            self.style.window_rounding
        };
        let window_border_size = if flags.contains(WindowFlags::CHILD_WINDOW) {
            self.style.child_border_size
        } else {
            self.style.window_border_size
        };

        // Snapshot next_window_data and clear immediately (exact Dear ImGui rule).
        let nwd = core::mem::take(&mut self.next_window_data);

        // Apply appearing / first-use state.
        let win_appearing = {
            let win = &self.windows[idx.as_usize()];
            just_created || (!win.was_active && !flags.contains(WindowFlags::CHILD_WINDOW))
        };

        let first_begin_this_frame = self.windows[idx.as_usize()].last_frame_active != self.frame_count;
        if first_begin_this_frame {
            self.windows_begin_count_this_frame += 1;
            let win = &mut self.windows[idx.as_usize()];
            win.flags = flags;
            win.active = true;
            win.hidden = false;
            win.appearing = win_appearing;
            win.last_frame_active = self.frame_count;
            win.last_time_active = self.time;
            win.begin_order_within_context = self.windows_begin_count_this_frame - 1;
            win.parent_window_idx = parent_idx;
            win.root_window_idx = if flags.contains(WindowFlags::CHILD_WINDOW)
                && parent_idx.is_valid()
            {
                parent_root_idx
            } else {
                idx
            };
            win.root_window_for_title_bar_highlight_idx = win.root_window_idx;
            win.window_padding = window_padding;
            win.window_rounding = window_rounding;
            win.window_border_size = window_border_size;
            win.has_close_button = open.is_some();

            if just_created {
                win.pos = Vec2::new(60.0, 60.0);
                if flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE) {
                    win.size_full = Vec2::ZERO;
                } else {
                    win.size_full = Vec2::new(320.0, 240.0);
                }
            }

            // Apply NextWindowData conditions.
            if nwd.flags.contains(NextWindowDataFlags::HAS_POS)
                && win.set_window_pos_allow_flags.intersects(nwd.pos_cond)
            {
                let mut pos = nwd.pos_val;
                if nwd.pos_pivot_val.x != 0.0 || nwd.pos_pivot_val.y != 0.0 {
                    pos -= win.size_full * nwd.pos_pivot_val;
                }
                win.pos = pos.floor();
                win.set_window_pos_allow_flags
                    .remove(Cond::ONCE | Cond::FIRST_USE_EVER);
            }
            if nwd.flags.contains(NextWindowDataFlags::HAS_SIZE)
                && win.set_window_size_allow_flags.intersects(nwd.size_cond)
            {
                win.size_full = nwd.size_val.max(self.style.window_min_size);
                win.auto_fit_frames_x = 0;
                win.auto_fit_frames_y = 0;
                win.set_window_size_allow_flags
                    .remove(Cond::ONCE | Cond::FIRST_USE_EVER);
            }
            if nwd.flags.contains(NextWindowDataFlags::HAS_CONTENT_SIZE) {
                win.content_size_explicit = nwd.content_size_val;
            }
            if nwd.flags.contains(NextWindowDataFlags::HAS_COLLAPSED)
                && win
                    .set_window_collapsed_allow_flags
                    .intersects(nwd.collapsed_cond)
            {
                win.collapsed = nwd.collapsed_val;
                win.set_window_collapsed_allow_flags
                    .remove(Cond::ONCE | Cond::FIRST_USE_EVER);
            }
            if nwd.flags.contains(NextWindowDataFlags::HAS_SCROLL) {
                win.scroll = nwd.scroll_val.max(Vec2::ZERO);
            }
            if win_appearing {
                win.set_window_pos_allow_flags.remove(Cond::APPEARING);
                win.set_window_size_allow_flags.remove(Cond::APPEARING);
                win.set_window_collapsed_allow_flags.remove(Cond::APPEARING);
            }

            // Compute chrome dimensions.
            win.title_bar_height = if flags.contains(WindowFlags::NO_TITLE_BAR) {
                0.0
            } else {
                font_size + frame_padding.y * 2.0
            };
            win.menu_bar_height = if flags.contains(WindowFlags::MENU_BAR) {
                font_size + frame_padding.y * 2.0
            } else {
                0.0
            };

            // Scrollbar mouse wheel scrolling on the resolved target window.
            let (wheel_x, wheel_y) = if self.io.key_shift && self.io.mouse_wheel_h == 0.0 {
                (self.io.mouse_wheel, 0.0)
            } else {
                (self.io.mouse_wheel_h, self.io.mouse_wheel)
            };
            let scroll_step = font_size * 3.0;
            if self.wheel_window_y_idx == idx && wheel_y != 0.0 {
                win.scroll.y = (win.scroll.y - wheel_y * scroll_step)
                    .clamp(0.0, win.scroll_max.y.max(0.0));
            }
            if self.wheel_window_x_idx == idx && wheel_x != 0.0 {
                win.scroll.x = (win.scroll.x - wheel_x * scroll_step)
                    .clamp(0.0, win.scroll_max.x.max(0.0));
            }

            // Update scrollbar visibility from previous frame's content size with
            // consistent cross-axis subtraction matching end().
            let avail_h = (win.size_full.y - win.title_bar_height - win.menu_bar_height).max(0.0);
            let avail_w = win.size_full.x.max(0.0);
            let content_h = win.content_size.y + window_padding.y * 2.0;
            let content_w = win.content_size.x + window_padding.x * 2.0;
            let can_scroll = !flags.contains(WindowFlags::NO_SCROLLBAR) && !win.collapsed;
            let always_y = can_scroll && flags.contains(WindowFlags::ALWAYS_VERTICAL_SCROLLBAR);
            let always_x = can_scroll && flags.contains(WindowFlags::ALWAYS_HORIZONTAL_SCROLLBAR);
            let allow_x = can_scroll && flags.contains(WindowFlags::HORIZONTAL_SCROLLBAR);
            let mut need_y = always_y || (can_scroll && content_h > avail_h);
            let need_x = always_x
                || (allow_x
                    && content_w
                        > (avail_w
                            - if need_y {
                                self.style.scrollbar_size
                            } else {
                                0.0
                            }));
            if can_scroll && !need_y && need_x && content_h > (avail_h - self.style.scrollbar_size) {
                need_y = true;
            }
            win.scrollbar_y = need_y;
            win.scrollbar_x = need_x;
            win.scrollbar_sizes = Vec2::new(
                if win.scrollbar_y {
                    self.style.scrollbar_size
                } else {
                    0.0
                },
                if win.scrollbar_x {
                    self.style.scrollbar_size
                } else {
                    0.0
                },
            );

            // Auto-fit when ALWAYS_AUTO_RESIZE is set.
            if flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE) && win.content_size.x > 0.0 {
                let mut auto_size = win.content_size
                    + win.window_padding * 2.0
                    + Vec2::new(win.scrollbar_sizes.x, win.title_bar_height + win.menu_bar_height + win.scrollbar_sizes.y);
                auto_size = auto_size.max(self.style.window_min_size);
                if nwd.flags.contains(NextWindowDataFlags::HAS_SIZE_CONSTRAINT) {
                    auto_size = auto_size.clamp(
                        nwd.size_constraint_rect.min,
                        nwd.size_constraint_rect.max,
                    );
                }
                win.size_full = auto_size;
            } else if nwd.flags.contains(NextWindowDataFlags::HAS_SIZE_CONSTRAINT) {
                win.size_full = win.size_full.clamp(
                    nwd.size_constraint_rect.min,
                    nwd.size_constraint_rect.max,
                );
            }

            // Collapsed height override.
            win.size = if win.collapsed && !flags.contains(WindowFlags::NO_TITLE_BAR) {
                Vec2::new(win.size_full.x, win.title_bar_height)
            } else {
                win.size_full
            };

            win.deco_outer_size_x1 = 0.0;
            win.deco_outer_size_y1 = win.title_bar_height + win.menu_bar_height;
            win.deco_outer_size_x2 = win.scrollbar_sizes.x;
            win.deco_outer_size_y2 = win.scrollbar_sizes.y;

            let full_rect = win.rect();
            win.outer_rect_clipped = full_rect;
            win.inner_rect = Rect::from_coords(
                full_rect.min.x + win.deco_outer_size_x1,
                full_rect.min.y + win.deco_outer_size_y1,
                full_rect.max.x - win.deco_outer_size_x2,
                full_rect.max.y - win.deco_outer_size_y2,
            );
            win.inner_clip_rect = win.inner_rect;
            win.work_rect = Rect::from_coords(
                win.inner_rect.min.x + win.window_padding.x,
                win.inner_rect.min.y + win.window_padding.y,
                (win.inner_rect.max.x - win.window_padding.x).max(win.inner_rect.min.x),
                (win.inner_rect.max.y - win.window_padding.y).max(win.inner_rect.min.y),
            );
            win.parent_work_rect = win.work_rect;
            win.clip_rect = win.inner_clip_rect;
            win.content_region_rect = Rect::new(
                Vec2::ZERO,
                (win.work_rect.max - win.work_rect.min).max(Vec2::ZERO),
            );
            win.item_width_default = (win.size_full.x * 0.65).floor().max(1.0);

            // Reset layout cursor (DC).
            win.dc.reset_for_begin(win.item_width_default);
            let start_pos = win.work_rect.min - win.scroll;
            win.dc.cursor_start_pos = start_pos;
            win.dc.cursor_pos = start_pos;
            win.dc.cursor_pos_prev_line = start_pos;
            win.dc.cursor_max_pos = start_pos;
            win.dc.ideal_max_pos = start_pos;

            win.id_stack.clear();
            win.id_stack.push(win.id);
        } else {
            flags = self.windows[idx.as_usize()].flags;
        }

        // Push onto window stack.
        self.current_window_stack.push(idx);
        self.current_window_idx = idx;
        self.windows[idx.as_usize()].begin_count += 1;

        if nwd.flags.contains(NextWindowDataFlags::HAS_FOCUS)
            || (win_appearing
                && !self.nav_window_idx.is_valid()
                && !flags.contains(WindowFlags::NO_FOCUS_ON_APPEARING))
        {
            self.focus_window(idx, true);
        }

        // Handle title bar interactions (collapse, close, drag move) and resize grip.
        if first_begin_this_frame {
            let title_bar_rect = self.windows[idx.as_usize()].title_bar_rect();
            let dl_idx = self.windows[idx.as_usize()].draw_list_idx;
            let win_pos = self.windows[idx.as_usize()].pos;
            let win_size = self.windows[idx.as_usize()].size;
            let win_rect = self.windows[idx.as_usize()].rect();
            let title_h = self.windows[idx.as_usize()].title_bar_height;
            let is_collapsed = self.windows[idx.as_usize()].collapsed;
            let has_close = open.is_some();

            // Window background & border.
            let bg_alpha = if nwd.flags.contains(NextWindowDataFlags::HAS_BG_ALPHA) {
                nwd.bg_alpha_val
            } else {
                self.style.color(Col::WindowBg).w
            };
            let bg_col = {
                let mut c = self.style.color(Col::WindowBg);
                c.w = bg_alpha * self.style.alpha;
                Color::from_vec4(c).to_u32()
            };
            let border_col = self.style.color_u32(Col::Border);
            // Focusing a child region keeps its root title bar highlighted.
            let is_focused = self.nav_window_idx.is_valid()
                && self.windows[self.nav_window_idx.as_usize()].root_window_idx == idx;
            let title_bg_col = self.style.color_u32(if is_collapsed {
                Col::TitleBgCollapsed
            } else if is_focused {
                Col::TitleBgActive
            } else {
                Col::TitleBg
            });
            let text_col = self.style.color_u32(Col::Text);
            let rounding = self.windows[idx.as_usize()].window_rounding;
            let border_size = self.windows[idx.as_usize()].window_border_size;

            // Background rect
            if !flags.contains(WindowFlags::NO_BACKGROUND) && !is_collapsed {
                self.draw_lists[dl_idx].add_rect_filled_ex(
                    win_rect.min,
                    win_rect.max,
                    bg_col,
                    rounding,
                    if title_h > 0.0 {
                        DrawFlags::ROUND_CORNERS_BOTTOM
                    } else {
                        DrawFlags::ROUND_CORNERS_ALL
                    },
                );
            }

            // Title bar
            if title_h > 0.0 {
                let tb_flags = if is_collapsed {
                    DrawFlags::ROUND_CORNERS_ALL
                } else {
                    DrawFlags::ROUND_CORNERS_TOP
                };
                self.draw_lists[dl_idx].add_rect_filled_ex(
                    title_bar_rect.min,
                    title_bar_rect.max,
                    title_bg_col,
                    rounding,
                    tb_flags,
                );

                // Collapse button on left
                let mut title_text_x = title_bar_rect.min.x + frame_padding.x;
                if !flags.contains(WindowFlags::NO_COLLAPSE) {
                    let btn_sz = font_size;
                    let btn_min = Vec2::new(
                        title_bar_rect.min.x + frame_padding.x,
                        title_bar_rect.min.y + (title_h - btn_sz) * 0.5,
                    );
                    let btn_rect = Rect::from_pos_size(btn_min, Vec2::splat(btn_sz));
                    let collapse_id = self.windows[idx.as_usize()].get_id_str("#COLLAPSE");
                    if self.hovered_window_idx == idx
                        && btn_rect.contains(self.io.mouse_pos)
                        && self.io.mouse_clicked[MouseButton::Left.index()]
                    {
                        self.windows[idx.as_usize()].collapsed = !is_collapsed;
                        self.set_active_id(collapse_id, idx);
                    }
                    let hovered = self.hovered_window_idx == idx && btn_rect.contains(self.io.mouse_pos);
                    if hovered {
                        self.draw_lists[dl_idx].add_circle_filled(
                            btn_rect.center(),
                            btn_sz * 0.5,
                            self.style.color_u32(Col::ButtonHovered),
                        );
                    }
                    // Triangle arrow (down when expanded, right when collapsed).
                    let c = btn_rect.center();
                    let r = btn_sz * 0.25;
                    if is_collapsed {
                        self.draw_lists[dl_idx].add_triangle_filled(
                            Vec2::new(c.x - r * 0.6, c.y - r),
                            Vec2::new(c.x + r, c.y),
                            Vec2::new(c.x - r * 0.6, c.y + r),
                            text_col,
                        );
                    } else {
                        self.draw_lists[dl_idx].add_triangle_filled(
                            Vec2::new(c.x - r, c.y - r * 0.6),
                            Vec2::new(c.x + r, c.y - r * 0.6),
                            Vec2::new(c.x, c.y + r),
                            text_col,
                        );
                    }
                    title_text_x = btn_rect.max.x + self.style.item_inner_spacing.x;
                }

                // Close button on right
                if has_close {
                    let btn_sz = font_size;
                    let btn_min = Vec2::new(
                        title_bar_rect.max.x - frame_padding.x - btn_sz,
                        title_bar_rect.min.y + (title_h - btn_sz) * 0.5,
                    );
                    let btn_rect = Rect::from_pos_size(btn_min, Vec2::splat(btn_sz));
                    let hovered = self.hovered_window_idx == idx && btn_rect.contains(self.io.mouse_pos);
                    if hovered {
                        self.draw_lists[dl_idx].add_circle_filled(
                            btn_rect.center(),
                            btn_sz * 0.5,
                            self.style.color_u32(Col::ButtonHovered),
                        );
                        if self.io.mouse_clicked[MouseButton::Left.index()]
                            && let Some(open_flag) = open.as_mut()
                        {
                            **open_flag = false;
                        }
                    }
                    let pad = btn_sz * 0.28;
                    self.draw_lists[dl_idx].add_line(
                        btn_rect.min + Vec2::splat(pad),
                        btn_rect.max - Vec2::splat(pad),
                        text_col,
                        1.5,
                    );
                    self.draw_lists[dl_idx].add_line(
                        Vec2::new(btn_rect.max.x - pad, btn_rect.min.y + pad),
                        Vec2::new(btn_rect.min.x + pad, btn_rect.max.y - pad),
                        text_col,
                        1.5,
                    );
                }

                // Title text
                let visible_title = find_rendered_text_end(name);
                self.draw_lists[dl_idx].add_text_with_atlas(
                    &self.fonts,
                    Vec2::new(title_text_x, title_bar_rect.min.y + frame_padding.y),
                    text_col,
                    visible_title,
                );

                // Title bar drag-to-move & double-click collapse
                if self.hovered_window_idx == idx
                    && title_bar_rect.contains(self.io.mouse_pos)
                    && !self.active_id.is_valid()
                {
                    if self.io.mouse_double_clicked[MouseButton::Left.index()]
                        && !flags.contains(WindowFlags::NO_COLLAPSE)
                    {
                        self.windows[idx.as_usize()].collapsed = !is_collapsed;
                    } else if self.io.mouse_clicked[MouseButton::Left.index()]
                        && !flags.contains(WindowFlags::NO_MOVE)
                    {
                        let move_id = self.windows[idx.as_usize()].get_id_str("#MOVE");
                        self.set_active_id(move_id, idx);
                        self.active_id_click_offset = self.io.mouse_pos - win_pos;
                        self.moving_window_idx = idx;
                    }
                }
            }

            // Outer border
            if border_size > 0.0 {
                self.draw_lists[dl_idx].add_rect_ex(
                    win_rect.min,
                    win_rect.max,
                    border_col,
                    rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                    border_size,
                );
            }

            // Scrollbar chrome + interactive thumb dragging / track click-to-jump
            if !is_collapsed {
                let sb_size = self.style.scrollbar_size;
                let grip_reserve = if !flags.contains(WindowFlags::NO_RESIZE)
                    && !flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE)
                {
                    sb_size.max(12.0)
                } else {
                    0.0
                };
                let (has_y, has_x, menu_h, sb_sizes) = {
                    let win = &self.windows[idx.as_usize()];
                    (win.scrollbar_y, win.scrollbar_x, win.menu_bar_height, win.scrollbar_sizes)
                };
                if has_y {
                    let sb_min = Vec2::new(win_rect.max.x - sb_size, win_rect.min.y + title_h + menu_h);
                    let sb_max = Vec2::new(
                        win_rect.max.x,
                        (win_rect.max.y - sb_sizes.y - grip_reserve).max(sb_min.y),
                    );
                    if sb_max.y > sb_min.y {
                        self.render_scrollbar(idx, dl_idx, Rect::new(sb_min, sb_max), true);
                    }
                }
                if has_x {
                    let reserve_right = sb_sizes.x.max(grip_reserve);
                    let sb_min = Vec2::new(win_rect.min.x, win_rect.max.y - sb_size);
                    let sb_max = Vec2::new((win_rect.max.x - reserve_right).max(sb_min.x), win_rect.max.y);
                    if sb_max.x > sb_min.x {
                        self.render_scrollbar(idx, dl_idx, Rect::new(sb_min, sb_max), false);
                    }
                }
            }

            // Bottom-right resize grip
            if !is_collapsed
                && !flags.contains(WindowFlags::NO_RESIZE)
                && !flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE)
            {
                let grip_sz = (self.style.scrollbar_size).max(12.0);
                let br = win_pos + win_size;
                let grip_rect = Rect::new(br - Vec2::splat(grip_sz), br);
                let resize_id = self.windows[idx.as_usize()].get_id_str("#RESIZE");
                let hovered = self.hovered_window_idx == idx && grip_rect.contains(self.io.mouse_pos);
                let held = self.active_id == resize_id;
                if hovered && !self.active_id.is_valid() {
                    self.mouse_cursor = MouseCursor::ResizeNWSE;
                    if self.io.mouse_clicked[MouseButton::Left.index()] {
                        self.set_active_id(resize_id, idx);
                        self.active_id_click_offset = br - self.io.mouse_pos;
                    }
                }
                if held {
                    self.keep_alive_id(resize_id);
                    if self.io.mouse_down[MouseButton::Left.index()] {
                        let new_br = self.io.mouse_pos + self.active_id_click_offset;
                        let new_size = (new_br - win_pos).max(self.style.window_min_size);
                        self.windows[idx.as_usize()].size_full = new_size.floor();
                        self.windows[idx.as_usize()].size = new_size.floor();
                        self.mouse_cursor = MouseCursor::ResizeNWSE;
                    } else {
                        self.clear_active_id();
                    }
                }
                let grip_col = self.style.color_u32(if held {
                    Col::ResizeGripActive
                } else if hovered {
                    Col::ResizeGripHovered
                } else {
                    Col::ResizeGrip
                });
                self.draw_lists[dl_idx].add_triangle_filled(
                    Vec2::new(br.x - grip_sz, br.y),
                    Vec2::new(br.x, br.y - grip_sz),
                    br,
                    grip_col,
                );
            }

            // Push window content clip rect.
            let inner_clip = self.windows[idx.as_usize()].inner_clip_rect;
            self.draw_lists[dl_idx].push_clip_rect(inner_clip.min, inner_clip.max, true);
        }

        let is_open = !self.windows[idx.as_usize()].collapsed;
        self.windows[idx.as_usize()].skip_items = !is_open;
        is_open
    }

    /// Renders and updates one interactive scrollbar axis (`#SCROLLY` or `#SCROLLX`).
    fn render_scrollbar(&mut self, idx: WindowIdx, dl_idx: usize, sb_rect: Rect, vertical: bool) {
        let id_str = if vertical { "#SCROLLY" } else { "#SCROLLX" };
        let scroll_id = self.windows[idx.as_usize()].get_id_str(id_str);
        self.draw_lists[dl_idx].add_rect_filled(
            sb_rect.min,
            sb_rect.max,
            self.style.color_u32(Col::ScrollbarBg),
        );

        let (total_len, scroll_pos, scroll_max) = {
            let win = &self.windows[idx.as_usize()];
            if vertical {
                (
                    (win.content_size.y + win.window_padding.y * 2.0).max(1.0),
                    win.scroll.y,
                    win.scroll_max.y,
                )
            } else {
                (
                    (win.content_size.x + win.window_padding.x * 2.0).max(1.0),
                    win.scroll.x,
                    win.scroll_max.x,
                )
            }
        };

        let axis_min = if vertical { sb_rect.min.y } else { sb_rect.min.x };
        let axis_max = if vertical { sb_rect.max.y } else { sb_rect.max.x };
        let vis_len = (axis_max - axis_min).max(1.0);
        let grab_ratio = (vis_len / total_len).clamp(0.08, 1.0);
        let grab_len = (vis_len * grab_ratio).max(14.0).min(vis_len);
        let travel = (vis_len - grab_len).max(0.0);
        let scroll_ratio = if scroll_max > 0.0 {
            (scroll_pos / scroll_max).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let grab_start = axis_min + travel * scroll_ratio;
        let mut grab_rect = if vertical {
            Rect::from_coords(
                sb_rect.min.x + 2.0,
                grab_start + 2.0,
                sb_rect.max.x - 2.0,
                (grab_start + grab_len - 2.0).max(grab_start + 6.0),
            )
        } else {
            Rect::from_coords(
                grab_start + 2.0,
                sb_rect.min.y + 2.0,
                (grab_start + grab_len - 2.0).max(grab_start + 6.0),
                sb_rect.max.y - 2.0,
            )
        };

        let sb_hovered = self.hovered_window_idx == idx && sb_rect.contains(self.io.mouse_pos);
        let grab_hovered = sb_hovered && grab_rect.contains(self.io.mouse_pos);
        let mut held = self.active_id == scroll_id;
        let mouse_axis = if vertical {
            self.io.mouse_pos.y
        } else {
            self.io.mouse_pos.x
        };

        if sb_hovered
            && !self.active_id.is_valid()
            && self.io.mouse_clicked[MouseButton::Left.index()]
        {
            self.set_active_id(scroll_id, idx);
            held = true;
            let offset = if grab_hovered {
                mouse_axis - grab_start
            } else {
                grab_len * 0.5
            };
            self.active_id_click_offset = if vertical {
                Vec2::new(0.0, offset)
            } else {
                Vec2::new(offset, 0.0)
            };
        }

        if held {
            self.keep_alive_id(scroll_id);
            if self.io.mouse_down[MouseButton::Left.index()] {
                if travel > 0.0 {
                    let click_off = if vertical {
                        self.active_id_click_offset.y
                    } else {
                        self.active_id_click_offset.x
                    };
                    let t = (((mouse_axis - click_off) - axis_min) / travel).clamp(0.0, 1.0);
                    let win = &mut self.windows[idx.as_usize()];
                    if vertical {
                        win.scroll.y = t * scroll_max;
                    } else {
                        win.scroll.x = t * scroll_max;
                    }
                    // Recompute thumb geometry immediately to avoid 1-frame drag lag.
                    let updated_start = axis_min + travel * t;
                    grab_rect = if vertical {
                        Rect::from_coords(
                            sb_rect.min.x + 2.0,
                            updated_start + 2.0,
                            sb_rect.max.x - 2.0,
                            (updated_start + grab_len - 2.0).max(updated_start + 6.0),
                        )
                    } else {
                        Rect::from_coords(
                            updated_start + 2.0,
                            sb_rect.min.y + 2.0,
                            (updated_start + grab_len - 2.0).max(updated_start + 6.0),
                            sb_rect.max.y - 2.0,
                        )
                    };
                }
            } else {
                self.clear_active_id();
                held = false;
            }
        }

        let grab_col = self.style.color_u32(if held {
            Col::ScrollbarGrabActive
        } else if grab_hovered {
            Col::ScrollbarGrabHovered
        } else {
            Col::ScrollbarGrab
        });
        self.draw_lists[dl_idx].add_rect_filled_ex(
            grab_rect.min,
            grab_rect.max,
            grab_col,
            self.style.scrollbar_rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }

    /// Ends the current window (`ImGui::End`).
    pub fn end(&mut self) {
        let idx = self
            .current_window_stack
            .pop()
            .expect("end() called without matching begin()");

        let (dl_idx, content_end, start_pos, inner_h, inner_w, window_padding) = {
            let win = &mut self.windows[idx.as_usize()];
            let content_size = (win.dc.cursor_max_pos - win.dc.cursor_start_pos).max(Vec2::ZERO);
            win.content_size = if win.content_size_explicit.x > 0.0
                || win.content_size_explicit.y > 0.0
            {
                Vec2::new(
                    if win.content_size_explicit.x > 0.0 {
                        win.content_size_explicit.x
                    } else {
                        content_size.x
                    },
                    if win.content_size_explicit.y > 0.0 {
                        win.content_size_explicit.y
                    } else {
                        content_size.y
                    },
                )
            } else {
                content_size
            };
            win.content_size_ideal = (win.dc.ideal_max_pos - win.dc.cursor_start_pos).max(Vec2::ZERO);
            (
                win.draw_list_idx,
                win.content_size,
                win.dc.cursor_start_pos,
                win.inner_rect.height().max(0.0),
                win.inner_rect.width().max(0.0),
                win.window_padding,
            )
        };
        let _ = start_pos;

        // Compute scroll bounds and clamp scroll offset.
        {
            let win = &mut self.windows[idx.as_usize()];
            win.scroll_max.x = (content_end.x + window_padding.x * 2.0 - inner_w).max(0.0);
            win.scroll_max.y = (content_end.y + window_padding.y * 2.0 - inner_h).max(0.0);
            win.scroll.x = win.scroll.x.clamp(0.0, win.scroll_max.x);
            win.scroll.y = win.scroll.y.clamp(0.0, win.scroll_max.y);
        }

        self.draw_lists[dl_idx].pop_clip_rect();
        self.current_window_idx = self
            .current_window_stack
            .last()
            .copied()
            .unwrap_or(WindowIdx::INVALID);
    }

    // -----------------------------------------------------------------------
    // Child windows (BeginChild / EndChild)
    // -----------------------------------------------------------------------

    #[inline]
    pub fn begin_child(&mut self, str_id: &str, size_arg: Vec2) -> bool {
        self.begin_child_ex(str_id, size_arg, false, WindowFlags::NONE)
    }

    /// Begins a scrollable child region inside the current window (`ImGui::BeginChild`).
    pub fn begin_child_ex(
        &mut self,
        str_id: &str,
        size_arg: Vec2,
        border: bool,
        extra_flags: WindowFlags,
    ) -> bool {
        let parent_idx = self.current_window_idx;
        let child_id = self.get_id_str(str_id);
        let pos = self.windows[parent_idx.as_usize()].dc.cursor_pos;
        let avail = self.get_content_region_avail();
        let w = if size_arg.x == 0.0 {
            avail.x.max(1.0)
        } else if size_arg.x < 0.0 {
            (avail.x + size_arg.x).max(1.0)
        } else {
            size_arg.x
        };
        let h = if size_arg.y == 0.0 {
            avail.y.max(1.0)
        } else if size_arg.y < 0.0 {
            (avail.y + size_arg.y).max(1.0)
        } else {
            size_arg.y
        };
        let size = Vec2::new(w, h);
        let bb = Rect::from_pos_size(pos, size);

        let mut flags = extra_flags
            | WindowFlags::CHILD_WINDOW
            | WindowFlags::NO_TITLE_BAR
            | WindowFlags::NO_RESIZE
            | WindowFlags::NO_MOVE
            | WindowFlags::NO_COLLAPSE
            | WindowFlags::NO_SAVED_SETTINGS;
        if !border {
            flags.insert(WindowFlags::NO_BACKGROUND);
        }

        self.set_next_window_pos(pos, Cond::ALWAYS);
        self.set_next_window_size(size, Cond::ALWAYS);
        let open = self.begin_window_with_id(child_id, str_id, None, flags);
        if !border {
            // Ensure no outer border line is emitted on borderless child windows.
            self.windows[self.current_window_idx.as_usize()].window_border_size = 0.0;
        }
        self.keep_child_above_parent(parent_idx, self.current_window_idx);
        self.child_stack.push((child_id, bb));
        open
    }

    /// Keeps a child inside its root window's run of the Z-order: above its parent
    /// but below every window that is in front of the root.
    fn keep_child_above_parent(&mut self, parent_idx: WindowIdx, child_idx: WindowIdx) {
        let order = &mut self.windows_focus_order;
        let root = self.windows[parent_idx.as_usize()].root_window_idx;
        let (Some(ppos), Some(cpos)) = (
            order.iter().position(|&w| w == parent_idx),
            order.iter().position(|&w| w == child_idx),
        ) else {
            return;
        };
        let run_end = order[ppos..]
            .iter()
            .position(|w| self.windows[w.as_usize()].root_window_idx != root)
            .map_or(order.len(), |n| ppos + n);
        if cpos < ppos {
            order.remove(cpos);
            order.insert(run_end - 1, child_idx);
        } else if cpos >= run_end {
            order.remove(cpos);
            order.insert(run_end, child_idx);
        }
    }

    #[inline]
    pub fn child_stack_depth(&self) -> usize {
        self.child_stack.len()
    }

    /// Ends the current child region and advances the parent layout cursor (`ImGui::EndChild`).
    pub fn end_child(&mut self) {
        let (child_id, bb) = self
            .child_stack
            .pop()
            .expect("end_child() called without matching begin_child()");
        self.end();
        self.item_size(bb.size(), -1.0);
        self.item_add(bb, child_id);
    }

    // -----------------------------------------------------------------------
    // Popups (OpenPopup / BeginPopup / EndPopup / CloseCurrentPopup)
    // -----------------------------------------------------------------------

    #[inline]
    pub fn open_popup(&mut self, str_id: &str) {
        let id = self.get_id_str(str_id);
        self.open_popup_id(id);
    }

    pub fn open_popup_id(&mut self, id: Id) {
        if !self.open_popup_stack.contains(&id) {
            self.open_popup_stack.push(id);
        }
    }

    #[inline]
    pub fn is_popup_open(&self, str_id: &str) -> bool {
        let id = self.get_id_str(str_id);
        self.is_popup_open_id(id)
    }

    #[inline]
    pub fn is_popup_open_id(&self, id: Id) -> bool {
        self.open_popup_stack.contains(&id)
    }

    pub fn close_current_popup(&mut self) {
        if let Some(&popup_id) = self.begin_popup_stack.last()
            && let Some(pos) = self.open_popup_stack.iter().position(|&p| p == popup_id)
        {
            self.open_popup_stack.truncate(pos);
        } else {
            self.open_popup_stack.pop();
        }
    }

    #[inline]
    pub fn begin_popup(&mut self, str_id: &str) -> bool {
        self.begin_popup_ex(str_id, WindowFlags::NONE)
    }

    #[inline]
    pub fn begin_popup_ex(&mut self, str_id: &str, flags: WindowFlags) -> bool {
        let id = self.get_id_str(str_id);
        self.begin_popup_ex_id(id, str_id, flags)
    }

    /// Opens an already-triggered popup window keyed by `id` (`ImGui::BeginPopup`).
    pub fn begin_popup_ex_id(&mut self, id: Id, name: &str, extra_flags: WindowFlags) -> bool {
        if !self.open_popup_stack.contains(&id) {
            self.next_window_data.clear_flags();
            return false;
        }

        // Escape closes the topmost open popup.
        if self.io.is_key_pressed(Key::Escape, false)
            && self.open_popup_stack.last().copied() == Some(id)
        {
            self.open_popup_stack.pop();
            self.next_window_data.clear_flags();
            return false;
        }

        let popup_flags = extra_flags
            | WindowFlags::POPUP
            | WindowFlags::NO_TITLE_BAR
            | WindowFlags::NO_RESIZE
            | WindowFlags::NO_MOVE
            | WindowFlags::NO_COLLAPSE
            | WindowFlags::NO_SAVED_SETTINGS
            | WindowFlags::ALWAYS_AUTO_RESIZE;

        if !self.next_window_data.flags.contains(NextWindowDataFlags::HAS_POS) {
            let fallback = if self.io.is_mouse_pos_valid(self.io.mouse_pos) {
                self.io.mouse_pos
            } else {
                self.last_item_data.rect.bl()
            };
            self.set_next_window_pos(fallback, Cond::APPEARING);
        }

        let open = self.begin_window_with_id(id, name, None, popup_flags);
        let popup_idx = self.current_window_idx;
        self.focus_window(popup_idx, true);
        self.begin_popup_stack.push(id);

        // Clicking outside (left or right button) closes the topmost popup (matching Dear ImGui).
        let clicked_outside = self.io.mouse_clicked[MouseButton::Left.index()]
            || self.io.mouse_clicked[MouseButton::Right.index()];
        let popup_rect = self.windows[popup_idx.as_usize()].rect();
        if clicked_outside
            && !self.windows[popup_idx.as_usize()].appearing
            && !popup_rect.contains(self.io.mouse_pos)
            && self.open_popup_stack.last().copied() == Some(id)
        {
            self.open_popup_stack.pop();
        }

        open
    }

    /// Ends the current popup window (`ImGui::EndPopup`).
    pub fn end_popup(&mut self) {
        self.begin_popup_stack
            .pop()
            .expect("end_popup() called without matching begin_popup()");
        self.end();
    }

    /// Opens a centered modal popup with a dimmed fullscreen backdrop
    /// (`ImGui::BeginPopupModal`).
    ///
    /// While it is open, windows behind it receive no mouse input. Setting
    /// `open` to `false` (which the title bar close button does) closes it.
    pub fn begin_popup_modal(
        &mut self,
        name: &str,
        mut open: Option<&mut bool>,
        extra_flags: WindowFlags,
    ) -> bool {
        let id = self.get_id_str(name);
        if !self.open_popup_stack.contains(&id) {
            self.next_window_data.clear_flags();
            return false;
        }
        let disp = self.io.display_size;

        if !self.next_window_data.flags.contains(NextWindowDataFlags::HAS_POS) {
            self.set_next_window_pos_ex(disp * 0.5, Cond::APPEARING, Vec2::splat(0.5));
        }

        let modal_flags = extra_flags
            | WindowFlags::POPUP
            | WindowFlags::MODAL
            | WindowFlags::NO_COLLAPSE
            | WindowFlags::NO_SAVED_SETTINGS
            | WindowFlags::ALWAYS_AUTO_RESIZE;
        let is_open = self.begin_window_with_id(id, name, open.as_deref_mut(), modal_flags);
        let modal_idx = self.current_window_idx;
        self.focus_window(modal_idx, true);
        self.begin_popup_stack.push(id);

        // The title bar close button (or the caller) dismissed the modal.
        if open.is_some_and(|o| !*o) {
            self.close_current_popup();
            self.end_popup();
            self.windows[modal_idx.as_usize()].hidden = true;
            return false;
        }

        // Dim everything behind the topmost modal; drawn right below its window.
        let dim_col = self.get_color_u32(Col::ModalWindowDimBg);
        self.modal_dim_draw_list.reset_for_new_frame();
        self.modal_dim_draw_list
            .add_rect_filled(Vec2::ZERO, disp, dim_col);
        self.modal_dim_window_idx = modal_idx;
        is_open
    }

    /// Opens a popup when right-clicking the previously submitted item
    /// (`ImGui::BeginPopupContextItem`).
    #[inline]
    pub fn begin_popup_context_item(&mut self, str_id: Option<&str>) -> bool {
        self.begin_popup_context_item_ex(str_id, MouseButton::Right)
    }

    /// Opens a popup when clicking the previously submitted item with `mouse_button`.
    pub fn begin_popup_context_item_ex(
        &mut self,
        str_id: Option<&str>,
        mouse_button: MouseButton,
    ) -> bool {
        let id = match str_id {
            Some(s) => self.get_id_str(s),
            None => self.last_item_data.id,
        };
        if !id.is_valid() {
            return false;
        }
        if self.io.mouse_clicked[mouse_button.index()]
            && self.is_item_hovered(HoveredFlags::ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        {
            self.open_popup_id(id);
            self.set_next_window_pos(self.io.mouse_pos, Cond::ALWAYS);
        }
        let name = str_id.unwrap_or("##ContextItem");
        self.begin_popup_ex_id(id, name, WindowFlags::NONE)
    }

    /// Opens a popup when right-clicking empty space in the current window
    /// (`ImGui::BeginPopupContextWindow`).
    #[inline]
    pub fn begin_popup_context_window(&mut self, str_id: Option<&str>) -> bool {
        self.begin_popup_context_window_ex(str_id, MouseButton::Right, true)
    }

    /// Opens a popup when clicking empty space (or anywhere when `over_items` is `true`)
    /// in the current window.
    pub fn begin_popup_context_window_ex(
        &mut self,
        str_id: Option<&str>,
        mouse_button: MouseButton,
        over_items: bool,
    ) -> bool {
        let name = str_id.unwrap_or("##ContextWindow");
        let id = self.get_id_str(name);
        let hovered_win = self.hovered_window_idx == self.current_window_idx;
        let over_ok = over_items || !self.hovered_id.is_valid();
        if hovered_win && over_ok && self.io.mouse_clicked[mouse_button.index()] {
            self.open_popup_id(id);
            self.set_next_window_pos(self.io.mouse_pos, Cond::ALWAYS);
        }
        self.begin_popup_ex_id(id, name, WindowFlags::NONE)
    }

    // -----------------------------------------------------------------------
    // ID stack
    // -----------------------------------------------------------------------

    #[inline]
    pub fn push_id_str(&mut self, label: &str) {
        let id = self.get_id_str(label);
        self.windows[self.current_window_idx.as_usize()]
            .id_stack
            .push(id);
    }

    #[inline]
    pub fn push_id_bytes(&mut self, bytes: &[u8]) {
        let id = self.get_id_bytes(bytes);
        self.windows[self.current_window_idx.as_usize()]
            .id_stack
            .push(id);
    }

    #[inline]
    pub fn push_id_int(&mut self, n: i32) {
        let id = self.get_id_int(n);
        self.windows[self.current_window_idx.as_usize()]
            .id_stack
            .push(id);
    }

    #[inline]
    pub fn pop_id(&mut self) {
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        assert!(win.id_stack.len() > 1, "pop_id() underflowed window ID stack");
        win.id_stack.pop();
    }

    #[inline]
    pub fn get_id_str(&self, label: &str) -> Id {
        if self.current_window_idx.is_valid() {
            self.windows[self.current_window_idx.as_usize()].get_id_str(label)
        } else {
            hash_str(label.as_bytes(), 0)
        }
    }

    #[inline]
    pub fn get_id_bytes(&self, bytes: &[u8]) -> Id {
        if self.current_window_idx.is_valid() {
            self.windows[self.current_window_idx.as_usize()].get_id_bytes(bytes)
        } else {
            hash_data(bytes, 0)
        }
    }

    #[inline]
    pub fn get_id_int(&self, n: i32) -> Id {
        if self.current_window_idx.is_valid() {
            self.windows[self.current_window_idx.as_usize()].get_id_int(n)
        } else {
            hash_data(&n.to_le_bytes(), 0)
        }
    }

    // -----------------------------------------------------------------------
    // Style & Color stacks
    // -----------------------------------------------------------------------

    #[inline]
    pub fn get_color_u32(&self, col: Col) -> u32 {
        self.style.color_u32(col)
    }

    #[inline]
    pub fn push_style_color(&mut self, col: Col, val: Vec4) {
        let backup = self.style.colors[col.index()];
        self.color_stack.push(ColorModBackup {
            col,
            backup_value: backup,
        });
        self.style.colors[col.index()] = val;
    }

    #[inline]
    pub fn pop_style_color(&mut self, count: usize) {
        for _ in 0..count {
            let entry = self
                .color_stack
                .pop()
                .expect("pop_style_color() stack underflow");
            self.style.colors[entry.col.index()] = entry.backup_value;
        }
    }

    pub fn push_style_var_float(&mut self, var: StyleVar, val: f32) {
        let slot = match var {
            StyleVar::Alpha => &mut self.style.alpha,
            StyleVar::DisabledAlpha => &mut self.style.disabled_alpha,
            StyleVar::WindowRounding => &mut self.style.window_rounding,
            StyleVar::WindowBorderSize => &mut self.style.window_border_size,
            StyleVar::ChildRounding => &mut self.style.child_rounding,
            StyleVar::ChildBorderSize => &mut self.style.child_border_size,
            StyleVar::PopupRounding => &mut self.style.popup_rounding,
            StyleVar::PopupBorderSize => &mut self.style.popup_border_size,
            StyleVar::FrameRounding => &mut self.style.frame_rounding,
            StyleVar::FrameBorderSize => &mut self.style.frame_border_size,
            StyleVar::IndentSpacing => &mut self.style.indent_spacing,
            StyleVar::ScrollbarSize => &mut self.style.scrollbar_size,
            StyleVar::ScrollbarRounding => &mut self.style.scrollbar_rounding,
            StyleVar::GrabMinSize => &mut self.style.grab_min_size,
            StyleVar::GrabRounding => &mut self.style.grab_rounding,
            StyleVar::TabRounding => &mut self.style.tab_rounding,
            StyleVar::TabBorderSize => &mut self.style.tab_border_size,
            StyleVar::SeparatorTextBorderSize => &mut self.style.separator_text_border_size,
            _ => panic!("StyleVar::{var:?} is a Vec2, use push_style_var_vec2"),
        };
        self.style_var_stack.push(StyleVarBackup::Float(var, *slot));
        *slot = val;
    }

    pub fn push_style_var_vec2(&mut self, var: StyleVar, val: Vec2) {
        let slot = match var {
            StyleVar::WindowPadding => &mut self.style.window_padding,
            StyleVar::WindowMinSize => &mut self.style.window_min_size,
            StyleVar::WindowTitleAlign => &mut self.style.window_title_align,
            StyleVar::FramePadding => &mut self.style.frame_padding,
            StyleVar::ItemSpacing => &mut self.style.item_spacing,
            StyleVar::ItemInnerSpacing => &mut self.style.item_inner_spacing,
            StyleVar::CellPadding => &mut self.style.cell_padding,
            StyleVar::ButtonTextAlign => &mut self.style.button_text_align,
            StyleVar::SelectableTextAlign => &mut self.style.selectable_text_align,
            StyleVar::SeparatorTextAlign => &mut self.style.separator_text_align,
            StyleVar::SeparatorTextPadding => &mut self.style.separator_text_padding,
            _ => panic!("StyleVar::{var:?} is an f32, use push_style_var_float"),
        };
        self.style_var_stack.push(StyleVarBackup::Vec2(var, *slot));
        *slot = val;
    }

    pub fn pop_style_var(&mut self, count: usize) {
        for _ in 0..count {
            let entry = self
                .style_var_stack
                .pop()
                .expect("pop_style_var() stack underflow");
            match entry {
                StyleVarBackup::Float(var, prev) => match var {
                    StyleVar::Alpha => self.style.alpha = prev,
                    StyleVar::DisabledAlpha => self.style.disabled_alpha = prev,
                    StyleVar::WindowRounding => self.style.window_rounding = prev,
                    StyleVar::WindowBorderSize => self.style.window_border_size = prev,
                    StyleVar::ChildRounding => self.style.child_rounding = prev,
                    StyleVar::ChildBorderSize => self.style.child_border_size = prev,
                    StyleVar::PopupRounding => self.style.popup_rounding = prev,
                    StyleVar::PopupBorderSize => self.style.popup_border_size = prev,
                    StyleVar::FrameRounding => self.style.frame_rounding = prev,
                    StyleVar::FrameBorderSize => self.style.frame_border_size = prev,
                    StyleVar::IndentSpacing => self.style.indent_spacing = prev,
                    StyleVar::ScrollbarSize => self.style.scrollbar_size = prev,
                    StyleVar::ScrollbarRounding => self.style.scrollbar_rounding = prev,
                    StyleVar::GrabMinSize => self.style.grab_min_size = prev,
                    StyleVar::GrabRounding => self.style.grab_rounding = prev,
                    StyleVar::TabRounding => self.style.tab_rounding = prev,
                    StyleVar::TabBorderSize => self.style.tab_border_size = prev,
                    StyleVar::SeparatorTextBorderSize => {
                        self.style.separator_text_border_size = prev;
                    }
                    _ => unreachable!(),
                },
                StyleVarBackup::Vec2(var, prev) => match var {
                    StyleVar::WindowPadding => self.style.window_padding = prev,
                    StyleVar::WindowMinSize => self.style.window_min_size = prev,
                    StyleVar::WindowTitleAlign => self.style.window_title_align = prev,
                    StyleVar::FramePadding => self.style.frame_padding = prev,
                    StyleVar::ItemSpacing => self.style.item_spacing = prev,
                    StyleVar::ItemInnerSpacing => self.style.item_inner_spacing = prev,
                    StyleVar::CellPadding => self.style.cell_padding = prev,
                    StyleVar::ButtonTextAlign => self.style.button_text_align = prev,
                    StyleVar::SelectableTextAlign => self.style.selectable_text_align = prev,
                    StyleVar::SeparatorTextAlign => self.style.separator_text_align = prev,
                    StyleVar::SeparatorTextPadding => self.style.separator_text_padding = prev,
                    _ => unreachable!(),
                },
            }
        }
    }

    // -----------------------------------------------------------------------
    // Layout cursor, item sizing & grouping
    // -----------------------------------------------------------------------

    #[inline]
    pub fn current_window(&self) -> &Window {
        &self.windows[self.current_window_idx.as_usize()]
    }

    #[inline]
    pub fn current_window_mut(&mut self) -> &mut Window {
        &mut self.windows[self.current_window_idx.as_usize()]
    }

    #[inline]
    pub fn current_draw_list_mut(&mut self) -> &mut DrawList {
        let dl_idx = self.windows[self.current_window_idx.as_usize()].draw_list_idx;
        &mut self.draw_lists[dl_idx]
    }

    #[inline]
    pub fn calc_text_size(&self, text: &str, hide_text_after_double_hash: bool) -> Vec2 {
        let s = if hide_text_after_double_hash {
            find_rendered_text_end(text)
        } else {
            text
        };
        self.fonts.calc_text_size(s)
    }

    #[inline]
    pub fn get_frame_height(&self) -> f32 {
        self.fonts.font_size + self.style.frame_padding.y * 2.0
    }

    #[inline]
    pub fn get_frame_height_with_spacing(&self) -> f32 {
        self.get_frame_height() + self.style.item_spacing.y
    }

    #[inline]
    pub fn push_item_width(&mut self, item_width: f32) {
        let win = self.current_window_mut();
        win.dc.item_width_stack.push(win.dc.item_width);
        win.dc.item_width = if item_width == 0.0 {
            win.item_width_default
        } else {
            item_width
        };
    }

    #[inline]
    pub fn pop_item_width(&mut self) {
        let win = self.current_window_mut();
        win.dc.item_width = win
            .dc
            .item_width_stack
            .pop()
            .unwrap_or(win.item_width_default);
    }

    /// Computes effective width for the next widget (`ImGui::CalcItemWidth`).
    pub fn calc_item_width(&mut self) -> f32 {
        let win = &self.windows[self.current_window_idx.as_usize()];
        let mut w = if self.next_item_data.has_width {
            self.next_item_data.width
        } else {
            win.dc.item_width
        };
        if w < 0.0 {
            let region_max_x = win.work_rect.max.x;
            w = (region_max_x - win.dc.cursor_pos.x + w).max(1.0);
        }
        w.floor()
    }

    /// Advances the window layout cursor after emitting an item (`ImGui::ItemSize`).
    pub fn item_size(&mut self, size: Vec2, text_baseline_y: f32) {
        let item_spacing = self.style.item_spacing;
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        if win.skip_items {
            return;
        }
        let line_to_cursor_max_pos = win.dc.cursor_pos + size;
        let line_h = win.dc.curr_line_size.y.max(size.y);
        let offset_to_match_baseline_y = if text_baseline_y >= 0.0 {
            (win.dc.curr_line_text_base_offset - text_baseline_y).max(0.0)
        } else {
            0.0
        };
        let end_x = line_to_cursor_max_pos.x;
        let end_y = win.dc.cursor_pos.y + offset_to_match_baseline_y + size.y;
        win.dc.cursor_max_pos.x = win.dc.cursor_max_pos.x.max(end_x);
        win.dc.cursor_max_pos.y = win.dc.cursor_max_pos.y.max(end_y);
        win.dc.ideal_max_pos.x = win.dc.ideal_max_pos.x.max(end_x);
        win.dc.ideal_max_pos.y = win.dc.ideal_max_pos.y.max(end_y);

        if win.dc.layout_type == LayoutType::Horizontal {
            win.dc.cursor_pos_prev_line = Vec2::new(
                win.dc.cursor_pos.x + size.x,
                win.dc.cursor_pos.y,
            );
            win.dc.cursor_pos.x = (win.dc.cursor_pos.x + size.x + item_spacing.x).floor();
            win.dc.curr_line_size.y = line_h;
        } else {
            win.dc.cursor_pos_prev_line = Vec2::new(
                win.dc.cursor_pos.x + size.x,
                win.dc.cursor_pos.y,
            );
            win.dc.cursor_pos = Vec2::new(
                win.work_rect.min.x - win.scroll.x
                    + win.dc.indent
                    + win.dc.columns_offset
                    + win.dc.group_offset,
                (win.dc.cursor_pos.y + line_h + item_spacing.y).floor(),
            );
            win.dc.prev_line_size = Vec2::new(size.x, line_h);
            win.dc.curr_line_size = Vec2::ZERO;
            win.dc.prev_line_text_base_offset =
                win.dc.curr_line_text_base_offset.max(text_baseline_y.max(0.0));
            win.dc.curr_line_text_base_offset = 0.0;
        }
        win.dc.is_same_line = false;
        win.dc.is_set_pos = false;
    }

    /// Registers an item bounding box and checks clipping (`ImGui::ItemAdd`).
    pub fn item_add(&mut self, bb: Rect, id: Id) -> bool {
        let win = &self.windows[self.current_window_idx.as_usize()];
        let clip_rect = win.clip_rect;
        let visible = bb.overlaps(clip_rect) || (id.is_valid() && self.active_id == id);

        let mut status = ItemStatusFlags::NONE;
        if visible {
            status.insert(ItemStatusFlags::VISIBLE);
        }
        if bb.contains(self.io.mouse_pos)
            && clip_rect.contains(self.io.mouse_pos)
            && self.hovered_window_idx == self.current_window_idx {
            status.insert(ItemStatusFlags::HOVERED_RECT);
        }

        self.last_item_data = LastItemData {
            id,
            in_flags: self.item_flags_stack.last().copied().unwrap_or(ItemFlags::NONE)
                | self.next_item_data.item_flags,
            status_flags: status,
            rect: bb,
            nav_rect: bb,
            display_rect: bb,
        };
        self.next_item_data.clear_flags();

        if self.active_id == id && id.is_valid() {
            self.active_id_is_alive = id;
        }

        // Keyboard Tab / Shift+Tab focus navigation inside the focused window.
        if id.is_valid() && self.current_window_idx == self.nav_window_idx {
            if self.nav_tab_request == 1 {
                if !self.nav_id.is_valid() || self.nav_select_next {
                    self.nav_id = id;
                    self.nav_tab_request = 0;
                    self.nav_select_next = false;
                } else if id == self.nav_id {
                    self.nav_select_next = true;
                }
            } else if self.nav_tab_request == -1
                && id == self.nav_id
                && self.nav_last_seen_id.is_valid()
            {
                self.nav_id = self.nav_last_seen_id;
                self.nav_tab_request = 0;
            }
            self.nav_last_seen_id = id;

            if self.nav_cursor_visible && id == self.nav_id && visible {
                let dl_idx = self.windows[self.current_window_idx.as_usize()].draw_list_idx;
                let nav_col = self.style.color_u32(Col::NavCursor);
                let pad_bb = bb.expand(2.0);
                self.draw_lists[dl_idx].add_rect_ex(
                    pad_bb.min,
                    pad_bb.max,
                    nav_col,
                    self.style.frame_rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                    2.0,
                );
            }
        }
        visible && !win.skip_items
    }

    #[inline]
    pub fn same_line(&mut self) {
        self.same_line_ex(0.0, -1.0);
    }

    /// Moves cursor back onto the previous item's line (`ImGui::SameLine`).
    pub fn same_line_ex(&mut self, offset_from_start_x: f32, spacing_w: f32) {
        let default_spacing = self.style.item_spacing.x;
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        if win.skip_items {
            return;
        }
        let spacing = if spacing_w < 0.0 {
            default_spacing
        } else {
            spacing_w
        };
        if offset_from_start_x != 0.0 {
            win.dc.cursor_pos.x =
                (win.work_rect.min.x - win.scroll.x + offset_from_start_x + spacing).floor();
            win.dc.cursor_pos.y = win.dc.cursor_pos_prev_line.y;
        } else {
            win.dc.cursor_pos.x = (win.dc.cursor_pos_prev_line.x + spacing).floor();
            win.dc.cursor_pos.y = win.dc.cursor_pos_prev_line.y;
        }
        win.dc.curr_line_size = win.dc.prev_line_size;
        win.dc.curr_line_text_base_offset = win.dc.prev_line_text_base_offset;
        win.dc.is_same_line = true;
    }

    #[inline]
    pub fn new_line(&mut self) {
        let h = self.fonts.font_size;
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        if win.skip_items {
            return;
        }
        let size = if win.dc.curr_line_size.y > 0.0 {
            Vec2::ZERO
        } else {
            Vec2::new(0.0, h)
        };
        self.item_size(size, -1.0);
    }

    #[inline]
    pub fn spacing(&mut self) {
        self.item_size(Vec2::ZERO, -1.0);
    }

    #[inline]
    pub fn dummy(&mut self, size: Vec2) {
        let pos = self.windows[self.current_window_idx.as_usize()].dc.cursor_pos;
        let bb = Rect::from_pos_size(pos, size);
        self.item_size(size, -1.0);
        self.item_add(bb, Id::INVALID);
    }

    #[inline]
    pub fn indent(&mut self, indent_w: f32) {
        let w = if indent_w == 0.0 {
            self.style.indent_spacing
        } else {
            indent_w
        };
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        win.dc.indent += w;
        win.dc.cursor_pos.x = win.work_rect.min.x - win.scroll.x + win.dc.indent + win.dc.columns_offset;
    }

    #[inline]
    pub fn unindent(&mut self, indent_w: f32) {
        let w = if indent_w == 0.0 {
            self.style.indent_spacing
        } else {
            indent_w
        };
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        win.dc.indent -= w;
        win.dc.cursor_pos.x = win.work_rect.min.x - win.scroll.x + win.dc.indent + win.dc.columns_offset;
    }

    pub fn begin_group(&mut self) {
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        let gd = GroupData {
            window_id: win.id,
            backup_cursor_pos: win.dc.cursor_pos,
            backup_cursor_max_pos: win.dc.cursor_max_pos,
            backup_cursor_pos_prev_line: win.dc.cursor_pos_prev_line,
            backup_indent: win.dc.indent,
            backup_group_offset: win.dc.group_offset,
            backup_curr_line_size: win.dc.curr_line_size,
            backup_curr_line_text_base_offset: win.dc.curr_line_text_base_offset,
            backup_active_id_is_alive: self.active_id_is_alive,
            backup_hovered_id_is_alive: self.hovered_id.is_valid(),
            backup_is_same_line: win.dc.is_same_line,
            emit_item: true,
        };
        win.dc.group_offset = win.dc.cursor_pos.x - (win.work_rect.min.x - win.scroll.x);
        win.dc.indent = 0.0;
        win.dc.cursor_max_pos = win.dc.cursor_pos;
        win.dc.curr_line_size = Vec2::ZERO;
        self.group_stack.push(gd);
    }

    pub fn end_group(&mut self) {
        let gd = self
            .group_stack
            .pop()
            .expect("end_group() without matching begin_group()");
        let group_bb = {
            let win = &mut self.windows[self.current_window_idx.as_usize()];
            let bb = Rect::new(gd.backup_cursor_pos, win.dc.cursor_max_pos.max(gd.backup_cursor_pos));
            win.dc.cursor_pos = gd.backup_cursor_pos;
            win.dc.cursor_pos_prev_line = gd.backup_cursor_pos_prev_line;
            win.dc.cursor_max_pos = gd.backup_cursor_max_pos.max(bb.max);
            win.dc.indent = gd.backup_indent;
            win.dc.group_offset = gd.backup_group_offset;
            win.dc.curr_line_size = gd.backup_curr_line_size;
            win.dc.curr_line_text_base_offset = gd.backup_curr_line_text_base_offset;
            win.dc.is_same_line = gd.backup_is_same_line;
            bb
        };
        if gd.emit_item {
            self.item_size(group_bb.size(), -1.0);
            self.item_add(group_bb, Id::INVALID);
        }
    }

    #[inline]
    pub fn get_cursor_screen_pos(&self) -> Vec2 {
        self.windows[self.current_window_idx.as_usize()].dc.cursor_pos
    }

    #[inline]
    pub fn set_cursor_screen_pos(&mut self, pos: Vec2) {
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        win.dc.cursor_pos = pos;
        win.dc.is_set_pos = true;
    }

    #[inline]
    pub fn get_cursor_pos(&self) -> Vec2 {
        let win = &self.windows[self.current_window_idx.as_usize()];
        win.dc.cursor_pos - win.work_rect.min + win.scroll
    }

    #[inline]
    pub fn set_cursor_pos(&mut self, local_pos: Vec2) {
        let win = &mut self.windows[self.current_window_idx.as_usize()];
        win.dc.cursor_pos = win.work_rect.min - win.scroll + local_pos;
        win.dc.is_set_pos = true;
    }

    #[inline]
    pub fn get_content_region_avail(&self) -> Vec2 {
        let win = &self.windows[self.current_window_idx.as_usize()];
        (win.work_rect.max - win.dc.cursor_pos).max(Vec2::ZERO)
    }

    // -----------------------------------------------------------------------
    // Active / Hovered ID management & queries
    // -----------------------------------------------------------------------

    #[inline]
    pub fn set_active_id(&mut self, id: Id, window_idx: WindowIdx) {
        if self.active_id != id {
            self.record_deactivation();
            self.active_id_mouse_button = None;
        }
        self.active_id = id;
        self.active_id_window_idx = window_idx;
        self.active_id_is_alive = id;
        self.active_id_is_just_activated = true;
        self.active_id_has_been_edited_before = false;
        self.active_id_has_been_edited_this_frame = false;
        self.active_id_source = ActiveIdSource::Mouse;
    }

    /// Remembers the outgoing active item for [`Self::is_item_deactivated`].
    fn record_deactivation(&mut self) {
        if !self.active_id.is_valid() {
            return;
        }
        self.deactivated_item_data_id = self.active_id;
        self.deactivated_item_data_has_been_edited =
            self.active_id_has_been_edited_before || self.active_id_has_been_edited_this_frame;
        // When the item is being submitted right now it is queried this frame,
        // otherwise it gets its chance during the next one.
        let submitting = self.last_item_data.id == self.active_id;
        self.deactivated_item_data_elapse_frame = self.frame_count + i32::from(!submitting);
    }

    #[inline]
    pub fn clear_active_id(&mut self) {
        self.record_deactivation();
        self.active_id = Id::INVALID;
        self.active_id_window_idx = WindowIdx::INVALID;
        self.active_id_mouse_button = None;
        self.active_id_source = ActiveIdSource::None;
        self.active_id_has_been_edited_before = false;
        self.active_id_has_been_edited_this_frame = false;
    }

    #[inline]
    pub fn keep_alive_id(&mut self, id: Id) {
        if self.active_id == id {
            self.active_id_is_alive = id;
        }
    }

    #[inline]
    pub fn mark_item_edited(&mut self, id: Id) {
        if self.active_id == id {
            self.active_id_has_been_edited_this_frame = true;
            self.active_id_has_been_edited_before = true;
        } else if self.deactivated_item_data_id == id {
            // The item was edited and released within the same call.
            self.deactivated_item_data_has_been_edited = true;
        }
        self.last_item_data
            .status_flags
            .insert(ItemStatusFlags::EDITED);
    }

    #[inline]
    pub fn set_hovered_id(&mut self, id: Id) {
        self.hovered_id = id;
        self.hovered_id_allow_overlap = false;
    }

    /// Disables interaction and dims alpha for subsequent widgets
    /// (`ImGui::BeginDisabled`).
    pub fn begin_disabled(&mut self, disabled: bool) {
        let was_disabled = self.disabled_stack_size > 0;
        if disabled && !was_disabled {
            self.disabled_alpha_backup = self.style.alpha;
            self.style.alpha *= self.style.disabled_alpha;
        }
        if disabled || was_disabled {
            self.disabled_stack_size += 1;
        } else {
            // Keep nesting balanced even when disabled == false at outer level.
            self.item_flags_stack.push(ItemFlags::NONE);
            return;
        }
        self.item_flags_stack.push(ItemFlags::NO_NAV);
    }

    /// Ends a [`Self::begin_disabled`] scope (`ImGui::EndDisabled`).
    pub fn end_disabled(&mut self) {
        assert!(
            self.item_flags_stack.len() > 1,
            "end_disabled() called without matching begin_disabled()"
        );
        let popped = self.item_flags_stack.pop().unwrap_or(ItemFlags::NONE);
        if popped == ItemFlags::NO_NAV && self.disabled_stack_size > 0 {
            self.disabled_stack_size -= 1;
            if self.disabled_stack_size == 0 {
                self.style.alpha = self.disabled_alpha_backup;
            }
        }
    }

    #[inline]
    pub fn is_disabled(&self) -> bool {
        self.disabled_stack_size > 0
    }

    /// Tests whether `bb` is hoverable by the mouse (`ImGui::ItemHoverable`).
    pub fn item_hoverable(&mut self, bb: Rect, id: Id, flags: ItemFlags) -> bool {
        let _ = flags;
        if self.disabled_stack_size > 0 {
            return false;
        }
        if self.hovered_id.is_valid() && self.hovered_id != id && !self.hovered_id_allow_overlap {
            return false;
        }
        if self.hovered_window_idx != self.current_window_idx {
            return false;
        }
        if self.active_id.is_valid() && self.active_id != id && !self.active_id_allow_overlap {
            return false;
        }
        if !self.io.is_mouse_pos_valid(self.io.mouse_pos) {
            return false;
        }
        if !bb.contains(self.io.mouse_pos) {
            return false;
        }
        let clip_rect = self.windows[self.current_window_idx.as_usize()].clip_rect;
        if !clip_rect.contains(self.io.mouse_pos) {
            return false;
        }
        if id.is_valid() {
            self.set_hovered_id(id);
        }
        true
    }

    /// Convenience button-flag-aware hover check.
    #[inline]
    pub fn is_item_hovered(&self, flags: HoveredFlags) -> bool {
        if flags.contains(HoveredFlags::ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM) {
            return self.last_item_data.status_flags.contains(ItemStatusFlags::HOVERED_RECT);
        }
        if !self.last_item_data.id.is_valid() {
            // Items without an ID (plain text, images) never claim `hovered_id`.
            return self.last_item_data.status_flags.contains(ItemStatusFlags::HOVERED_RECT)
                && !self.active_id.is_valid()
                && !self.is_disabled();
        }
        self.hovered_id == self.last_item_data.id
    }

    #[inline]
    pub fn is_item_active(&self) -> bool {
        self.last_item_data.id.is_valid() && self.active_id == self.last_item_data.id
    }

    #[inline]
    pub fn is_item_clicked(&self, mouse_button: MouseButton) -> bool {
        self.io.mouse_clicked[mouse_button.index()] && self.is_item_hovered(HoveredFlags::NONE)
    }

    #[inline]
    pub fn is_item_edited(&self) -> bool {
        self.last_item_data.status_flags.contains(ItemStatusFlags::EDITED)
    }

    #[inline]
    pub fn is_item_deactivated(&self) -> bool {
        self.last_item_data.id.is_valid() && self.deactivated_item_data_id == self.last_item_data.id
    }

    #[inline]
    pub fn is_item_deactivated_after_edit(&self) -> bool {
        self.is_item_deactivated() && self.deactivated_item_data_has_been_edited
    }

    #[inline]
    pub fn is_item_activated(&self) -> bool {
        self.last_item_data.id.is_valid()
            && self.active_id == self.last_item_data.id
            && self.active_id_is_just_activated
    }

    #[inline]
    pub fn is_item_focused(&self) -> bool {
        self.last_item_data.id.is_valid() && self.nav_id == self.last_item_data.id
    }

    #[inline]
    pub fn is_item_toggled_open(&self) -> bool {
        self.last_item_data
            .status_flags
            .contains(ItemStatusFlags::TOGGLED_OPEN)
    }

    #[inline]
    pub fn is_item_toggled_selection(&self) -> bool {
        self.last_item_data
            .status_flags
            .contains(ItemStatusFlags::TOGGLED_SELECTION)
    }

    #[inline]
    pub fn get_item_rect_min(&self) -> Vec2 {
        self.last_item_data.rect.min
    }

    #[inline]
    pub fn get_item_rect_max(&self) -> Vec2 {
        self.last_item_data.rect.max
    }

    #[inline]
    pub fn get_item_rect_size(&self) -> Vec2 {
        self.last_item_data.rect.size()
    }

    #[inline]
    pub fn is_window_hovered(&self, flags: HoveredFlags) -> bool {
        if flags.contains(HoveredFlags::ANY_WINDOW) {
            return self.hovered_window_idx.is_valid();
        }
        self.hovered_window_idx == self.current_window_idx
    }

    #[inline]
    pub fn is_window_focused(&self, flags: FocusedFlags) -> bool {
        if flags.contains(FocusedFlags::ANY_WINDOW) {
            return self.nav_window_idx.is_valid();
        }
        self.nav_window_idx == self.current_window_idx
    }

    #[inline]
    pub fn is_rect_visible(&self, size: Vec2) -> bool {
        let win = &self.windows[self.current_window_idx.as_usize()];
        let r = Rect::from_pos_size(win.dc.cursor_pos, size);
        r.overlaps(win.clip_rect)
    }

    #[inline]
    pub fn button_flags_mouse_button(flags: ButtonFlags) -> MouseButton {
        if flags.contains(ButtonFlags::MOUSE_BUTTON_RIGHT) {
            MouseButton::Right
        } else if flags.contains(ButtonFlags::MOUSE_BUTTON_MIDDLE) {
            MouseButton::Middle
        } else {
            MouseButton::Left
        }
    }
}

fn is_modifier_key(key: Key) -> bool {
    matches!(
        key,
        Key::LeftCtrl
            | Key::RightCtrl
            | Key::LeftShift
            | Key::RightShift
            | Key::LeftAlt
            | Key::RightAlt
            | Key::LeftSuper
            | Key::RightSuper
    )
}

/// Keys that `input_text` handles before typed characters, and that therefore must
/// not share a frame with text queued around them.
fn is_text_editing_key(key: Key) -> bool {
    matches!(
        key,
        Key::Tab
            | Key::LeftArrow
            | Key::RightArrow
            | Key::UpArrow
            | Key::DownArrow
            | Key::PageUp
            | Key::PageDown
            | Key::Home
            | Key::End
            | Key::Insert
            | Key::Delete
            | Key::Backspace
            | Key::Enter
            | Key::KeyPadEnter
            | Key::Escape
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_frame_lifecycle_and_zero_realloc_render() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Warmup frame
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 30.0), Cond::FIRST_USE_EVER);
        ctx.set_next_window_size(Vec2::new(300.0, 200.0), Cond::FIRST_USE_EVER);
        assert!(ctx.begin("Test Window"));
        ctx.end();
        let data = ctx.render();
        assert!(data.valid);
        assert!(!data.vertices.is_empty());
        assert!(!data.indices.is_empty());
        assert!(!data.commands.is_empty());
        let vtx_cap = ctx.merged_vertices.capacity();
        let idx_cap = ctx.merged_indices.capacity();

        // Second frame reuses exact same capacities.
        ctx.new_frame();
        assert!(ctx.begin("Test Window"));
        ctx.end();
        let data2 = ctx.render();
        assert!(data2.valid);
        assert_eq!(ctx.merged_vertices.capacity(), vtx_cap);
        assert_eq!(ctx.merged_indices.capacity(), idx_cap);
    }

    #[test]
    fn window_z_order_brings_clicked_window_to_front() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);

        // Frame 1: create two overlapping windows (A behind B).
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("A");
        ctx.end();

        ctx.set_next_window_pos(Vec2::new(100.0, 100.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("B");
        ctx.end();
        ctx.render();

        let idx_a = ctx.find_window_by_name("A").unwrap();
        let idx_b = ctx.find_window_by_name("B").unwrap();
        assert_eq!(ctx.windows_focus_order.last().copied(), Some(idx_b));

        // Frame 2: click exposed region of A -> A comes to front.
        ctx.add_mouse_pos_event(20.0, 20.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        assert_eq!(ctx.hovered_window_idx, idx_a);
        assert_eq!(ctx.windows_focus_order.last().copied(), Some(idx_a));
        ctx.begin("A");
        ctx.end();
        ctx.begin("B");
        ctx.end();
        ctx.render();
    }

    #[test]
    fn id_stack_push_pop_and_triple_hash() {
        let mut ctx = Context::new();
        ctx.new_frame();
        ctx.begin("Win");
        let id_root = ctx.get_id_str("Item");
        let id_reset_a = ctx.get_id_str("Label A###Stable");
        let id_reset_b = ctx.get_id_str("Label B###Stable");
        assert_eq!(id_reset_a, id_reset_b);

        ctx.push_id_int(42);
        let id_nested = ctx.get_id_str("Item");
        assert_ne!(id_root, id_nested);
        ctx.pop_id();
        assert_eq!(ctx.get_id_str("Item"), id_root);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn modal_popup_dims_background_and_light_classic_styles_work() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx.style = Style::light();
        assert_eq!(ctx.style.color(Col::Text), Vec4::new(0.0, 0.0, 0.0, 1.0));
        ctx.style = Style::classic();
        assert!(ctx.style.color(Col::TitleBgActive).z > ctx.style.color(Col::TitleBgActive).x);

        ctx.new_frame();
        ctx.begin("Host");
        ctx.open_popup("ConfirmModal");
        assert!(ctx.begin_popup_modal("ConfirmModal", None, WindowFlags::NONE));
        ctx.end_popup();
        ctx.end();
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(!ctx.modal_dim_draw_list.vtx_buffer.is_empty());
    }

    #[test]
    fn begin_disabled_dims_alpha_and_blocks_hover() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        ctx.add_mouse_pos_event(30.0, 40.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        let base_alpha = ctx.style.alpha;
        ctx.begin_disabled(true);
        assert!(ctx.is_disabled());
        assert!(ctx.style.alpha < base_alpha);
        assert!(!ctx.item_hoverable(Rect::from_coords(0.0, 0.0, 100.0, 100.0), Id(77), ItemFlags::NONE));
        ctx.end_disabled();
        assert!(!ctx.is_disabled());
        assert_eq!(ctx.style.alpha, base_alpha);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn vertical_scrollbar_drag_and_track_jump() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let draw_tall = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(200.0, 120.0), Cond::ALWAYS);
            c.begin_ex("ScrollWin", None, WindowFlags::NO_RESIZE);
            for _ in 0..20 {
                c.dummy(Vec2::new(50.0, 20.0));
            }
            c.end();
            c.end_frame();
        };

        // Warm up two frames so content_size / scrollbar_y / scroll_max.y stabilize.
        draw_tall(&mut ctx);
        draw_tall(&mut ctx);
        let scroll_max = ctx.windows[0].scroll_max.y;
        assert!(scroll_max > 0.0);

        // Click near bottom of scrollbar track to jump scroll.y down.
        let sb_x = 200.0 - ctx.style.scrollbar_size * 0.5;
        ctx.add_mouse_pos_event(sb_x, 105.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        draw_tall(&mut ctx);
        assert!(ctx.windows[0].scroll.y > scroll_max * 0.5);

        // Drag thumb toward top of track.
        ctx.add_mouse_pos_event(sb_x, 30.0);
        draw_tall(&mut ctx);
        assert!(ctx.windows[0].scroll.y < scroll_max * 0.35);

        // Release mouse button clears active ID.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        draw_tall(&mut ctx);
        assert!(!ctx.active_id.is_valid());
    }

    #[test]
    fn horizontal_scrollbar_drag_and_track_jump() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let draw_wide = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(160.0, 100.0), Cond::ALWAYS);
            c.begin_ex(
                "ScrollXWin",
                None,
                WindowFlags::NO_RESIZE | WindowFlags::HORIZONTAL_SCROLLBAR,
            );
            c.dummy(Vec2::new(500.0, 20.0));
            c.end();
            c.end_frame();
        };

        // Warm up two frames so content_size / scrollbar_x / scroll_max.x stabilize.
        draw_wide(&mut ctx);
        draw_wide(&mut ctx);
        let scroll_max = ctx.windows[0].scroll_max.x;
        assert!(scroll_max > 0.0);

        // Click near right edge of horizontal scrollbar track.
        let sb_y = 100.0 - ctx.style.scrollbar_size * 0.5;
        ctx.add_mouse_pos_event(145.0, sb_y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        draw_wide(&mut ctx);
        assert!(ctx.windows[0].scroll.x > scroll_max * 0.5);

        // Drag thumb back toward left edge.
        ctx.add_mouse_pos_event(15.0, sb_y);
        draw_wide(&mut ctx);
        assert!(ctx.windows[0].scroll.x < scroll_max * 0.25);

        // Release clears active ID.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        draw_wide(&mut ctx);
        assert!(!ctx.active_id.is_valid());
    }

    #[test]
    fn item_query_helpers_track_rect_and_activation() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 120.0), Cond::ALWAYS);
        ctx.begin("Q");
        let bb = Rect::from_pos_size(Vec2::new(10.0, 20.0), Vec2::new(80.0, 24.0));
        ctx.item_add(bb, Id(999));
        ctx.set_active_id(Id(999), ctx.current_window_idx);
        assert_eq!(ctx.get_item_rect_min(), Vec2::new(10.0, 20.0));
        assert_eq!(ctx.get_item_rect_max(), Vec2::new(90.0, 44.0));
        assert_eq!(ctx.get_item_rect_size(), Vec2::new(80.0, 24.0));
        assert!(ctx.is_item_active());
        assert!(ctx.is_item_activated());
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn context_menu_popup_opens_on_right_click_item_and_window() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);

        // Warmup frame.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(260.0, 180.0), Cond::ALWAYS);
        ctx.begin("CtxHost");
        let item_bb = Rect::from_pos_size(Vec2::new(20.0, 40.0), Vec2::new(80.0, 24.0));
        ctx.item_add(item_bb, Id(4242));
        let _ = ctx.item_hoverable(item_bb, Id(4242), ItemFlags::NONE);
        assert!(!ctx.begin_popup_context_item(None));
        assert!(!ctx.begin_popup_context_window(Some("WinCtx")));
        ctx.end();
        ctx.end_frame();

        // Right-click item -> opens item context popup.
        ctx.add_mouse_pos_event(40.0, 50.0);
        ctx.add_mouse_button_event(MouseButton::Right, true);
        ctx.new_frame();
        ctx.begin("CtxHost");
        ctx.item_add(item_bb, Id(4242));
        let _ = ctx.item_hoverable(item_bb, Id(4242), ItemFlags::NONE);
        let opened_item = ctx.begin_popup_context_item(None);
        if opened_item {
            ctx.end_popup();
        }
        ctx.end();
        ctx.end_frame();
        assert!(opened_item);

        // Close popup via Escape, then right-click empty window space.
        ctx.add_mouse_button_event(MouseButton::Right, false);
        ctx.add_key_event(Key::Escape, true);
        ctx.new_frame();
        ctx.begin("CtxHost");
        let _ = ctx.begin_popup_context_item(None);
        ctx.end();
        ctx.end_frame();

        ctx.add_key_event(Key::Escape, false);
        ctx.add_mouse_pos_event(200.0, 150.0);
        ctx.add_mouse_button_event(MouseButton::Right, true);
        ctx.new_frame();
        ctx.begin("CtxHost");
        let opened_win = ctx.begin_popup_context_window_ex(Some("WinCtx"), MouseButton::Right, false);
        if opened_win {
            ctx.end_popup();
        }
        ctx.end();
        ctx.end_frame();
        assert!(opened_win);
    }

    #[test]
    fn tab_navigation_cycles_focus_forward_and_backward() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let run_frame = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(260.0, 180.0), Cond::ALWAYS);
            c.begin("NavWin");
            c.item_add(Rect::from_pos_size(Vec2::new(10.0, 30.0), Vec2::new(60.0, 20.0)), Id(1));
            c.item_add(Rect::from_pos_size(Vec2::new(10.0, 60.0), Vec2::new(60.0, 20.0)), Id(2));
            c.item_add(Rect::from_pos_size(Vec2::new(10.0, 90.0), Vec2::new(60.0, 20.0)), Id(3));
            let focused_3 = c.is_item_focused();
            c.end();
            c.end_frame();
            focused_3
        };

        // Warm up window focus.
        run_frame(&mut ctx);

        // Tab -> focuses Id(1).
        ctx.add_key_event(Key::Tab, true);
        run_frame(&mut ctx);
        assert_eq!(ctx.nav_id, Id(1));
        assert!(ctx.nav_cursor_visible);

        // Release & Tab -> focuses Id(2).
        ctx.add_key_event(Key::Tab, false);
        run_frame(&mut ctx);
        ctx.add_key_event(Key::Tab, true);
        run_frame(&mut ctx);
        assert_eq!(ctx.nav_id, Id(2));

        // Release & Tab -> focuses Id(3).
        ctx.add_key_event(Key::Tab, false);
        run_frame(&mut ctx);
        ctx.add_key_event(Key::Tab, true);
        assert!(run_frame(&mut ctx));
        assert_eq!(ctx.nav_id, Id(3));

        // Shift+Tab -> moves back to Id(2).
        ctx.add_key_event(Key::Tab, false);
        run_frame(&mut ctx);
        ctx.add_key_event(Key::LeftShift, true);
        ctx.add_key_event(Key::Tab, true);
        run_frame(&mut ctx);
        assert_eq!(ctx.nav_id, Id(2));
    }

    #[test]
    fn mouse_wheel_bubbles_from_non_scrollable_child_to_parent() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);

        let run_frame = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(300.0, 180.0), Cond::ALWAYS);
            c.begin("ScrollParent");
            if c.begin_child_ex("NonScrollChild", Vec2::new(200.0, 60.0), true, WindowFlags::NONE) {
                c.dummy(Vec2::new(80.0, 20.0));
            }
            c.end_child();
            // Make parent comfortably taller than its viewport.
            c.dummy(Vec2::new(100.0, 400.0));
            c.end();
            c.end_frame();
        };

        // Hover directly over the non-scrollable child.
        ctx.add_mouse_pos_event(40.0, 45.0);
        run_frame(&mut ctx);
        run_frame(&mut ctx);

        let parent_idx = ctx
            .windows
            .iter()
            .position(|w| w.name == "ScrollParent")
            .expect("parent exists");
        let child_idx = ctx
            .windows
            .iter()
            .position(|w| w.name == "NonScrollChild")
            .expect("child exists");
        assert_eq!(ctx.windows[child_idx].scroll_max.y, 0.0);
        assert!(ctx.windows[parent_idx].scroll_max.y > 0.0);
        assert_eq!(ctx.hovered_window_idx.as_usize(), child_idx);

        // Scroll down while hovering the non-scrollable child: wheel must bubble to parent.
        ctx.add_mouse_wheel_event(0.0, -2.0);
        run_frame(&mut ctx);
        assert!(
            ctx.windows[parent_idx].scroll.y > 0.0,
            "expected parent scroll.y > 0 after wheel bubbling, got {}",
            ctx.windows[parent_idx].scroll.y
        );
    }

    #[test]
    fn scrollbar_thumb_drag_updates_geometry_same_frame() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let grab_active_col = ctx.style.color_u32(Col::ScrollbarGrabActive);

        let run_frame = |c: &mut Context| {
            c.new_frame();
            c.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(220.0, 160.0), Cond::ALWAYS);
            c.begin("DragScrollWin");
            c.dummy(Vec2::new(100.0, 600.0));
            c.end();
            c.end_frame();
            c.render();
        };

        // Warm up so scrollbar appears and scroll_max is computed.
        run_frame(&mut ctx);
        run_frame(&mut ctx);
        let sb_x = 220.0 - ctx.style.scrollbar_size * 0.5;
        // Click near the bottom of the vertical scrollbar track.
        ctx.add_mouse_pos_event(sb_x, 120.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run_frame(&mut ctx);

        assert!(ctx.windows[0].scroll.y > 0.0);
        let dd = ctx.render();
        let active_max_y = dd
            .vertices
            .iter()
            .filter(|v| v.col == grab_active_col)
            .map(|v| v.pos[1])
            .fold(0.0f32, f32::max);
        assert!(
            active_max_y > 100.0,
            "expected active scrollbar thumb drawn near drag position same frame, got max_y={active_max_y}"
        );
    }
}
