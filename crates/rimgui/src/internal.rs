// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use crate::types::{
    Col, Cond, Id, ItemFlags, ItemStatusFlags, Key, LayoutType, MouseButton, NextWindowDataFlags,
    Rect, StyleVar, Vec2, Vec4, WindowFlags, WindowIdx,
};

// ---------------------------------------------------------------------------
// Storage (ImGuiStorage) - sorted flat Vec with binary search
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StoragePair {
    pub key: Id,
    pub val: u32,
}

/// Key/value store matching Dear ImGui's `ImGuiStorage`.
///
/// Stores 32-bit integers, booleans, and floats in a sorted flat `Vec`
/// looked up via binary search (`O(log n)`).
#[derive(Clone, Debug, Default)]
pub struct Storage {
    pub data: Vec<StoragePair>,
}

impl Storage {
    #[inline]
    pub const fn new() -> Self {
        Self { data: Vec::new() }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.data.clear();
    }

    #[inline]
    pub fn build_sort_by_key(&mut self) {
        self.data.sort_by_key(|p| p.key);
    }

    #[inline]
    fn lower_bound(&self, key: Id) -> Result<usize, usize> {
        self.data.binary_search_by_key(&key, |p| p.key)
    }

    #[inline]
    pub fn get_int(&self, key: Id, default_val: i32) -> i32 {
        match self.lower_bound(key) {
            Ok(idx) => self.data[idx].val as i32,
            Err(_) => default_val,
        }
    }

    #[inline]
    pub fn set_int(&mut self, key: Id, val: i32) {
        match self.lower_bound(key) {
            Ok(idx) => self.data[idx].val = val as u32,
            Err(idx) => self.data.insert(
                idx,
                StoragePair {
                    key,
                    val: val as u32,
                },
            ),
        }
    }

    #[inline]
    pub fn get_bool(&self, key: Id, default_val: bool) -> bool {
        self.get_int(key, i32::from(default_val)) != 0
    }

    #[inline]
    pub fn set_bool(&mut self, key: Id, val: bool) {
        self.set_int(key, i32::from(val));
    }

    #[inline]
    pub fn get_float(&self, key: Id, default_val: f32) -> f32 {
        match self.lower_bound(key) {
            Ok(idx) => f32::from_bits(self.data[idx].val),
            Err(_) => default_val,
        }
    }

    #[inline]
    pub fn set_float(&mut self, key: Id, val: f32) {
        let bits = val.to_bits();
        match self.lower_bound(key) {
            Ok(idx) => self.data[idx].val = bits,
            Err(idx) => self.data.insert(idx, StoragePair { key, val: bits }),
        }
    }

    /// Safe Rust equivalent of `ImGuiStorage::GetIntRef` using an update closure.
    #[inline]
    pub fn get_or_insert_int_with<R>(
        &mut self,
        key: Id,
        default_val: i32,
        f: impl FnOnce(&mut u32) -> R,
    ) -> R {
        let idx = match self.lower_bound(key) {
            Ok(i) => i,
            Err(i) => {
                self.data.insert(
                    i,
                    StoragePair {
                        key,
                        val: default_val as u32,
                    },
                );
                i
            }
        };
        f(&mut self.data[idx].val)
    }
}

// ---------------------------------------------------------------------------
// InputEvent (ImGuiInputEvent) & Io (ImGuiIO)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum InputEventData {
    MousePos { pos: Vec2 },
    MouseWheel { wheel_x: f32, wheel_y: f32 },
    MouseButton { button: MouseButton, down: bool },
    Key { key: Key, down: bool },
    Text { ch: char },
    Focus { focused: bool },
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct InputEvent {
    pub data: InputEventData,
    pub event_id: u32,
}

/// Core input/output state matching Dear ImGui's `ImGuiIO`.
#[derive(Clone, Debug)]
pub struct Io {
    pub display_size: Vec2,
    pub display_framebuffer_scale: Vec2,
    pub delta_time: f32,

    pub mouse_pos: Vec2,
    pub mouse_pos_prev: Vec2,
    pub mouse_delta: Vec2,
    pub mouse_down: [bool; MouseButton::COUNT],
    pub mouse_down_duration: [f32; MouseButton::COUNT],
    pub mouse_down_duration_prev: [f32; MouseButton::COUNT],
    pub mouse_clicked: [bool; MouseButton::COUNT],
    pub mouse_clicked_pos: [Vec2; MouseButton::COUNT],
    pub mouse_clicked_time: [f64; MouseButton::COUNT],
    pub mouse_clicked_count: [u16; MouseButton::COUNT],
    pub mouse_clicked_last_count: [u16; MouseButton::COUNT],
    pub mouse_released: [bool; MouseButton::COUNT],
    pub mouse_double_clicked: [bool; MouseButton::COUNT],
    pub mouse_drag_max_distance_sqr: [f32; MouseButton::COUNT],
    /// Whether the click that started the current press landed on a RimGui window
    /// or popup. Presses started over empty space stay owned by the application.
    pub mouse_down_owned: [bool; MouseButton::COUNT],
    pub mouse_wheel: f32,
    pub mouse_wheel_h: f32,

    pub mouse_double_click_time: f32,
    pub mouse_double_click_max_dist: f32,
    pub mouse_drag_threshold: f32,
    pub key_repeat_delay: f32,
    pub key_repeat_rate: f32,

    pub key_ctrl: bool,
    pub key_shift: bool,
    pub key_alt: bool,
    pub key_super: bool,
    pub keys_down: [bool; Key::COUNT],
    pub keys_down_prev: [bool; Key::COUNT],
    pub keys_down_duration: [f32; Key::COUNT],
    pub input_queue_characters: Vec<char>,

    /// Spreads conflicting events queued between two frames (such as a press and
    /// release of the same button) over several frames so none are lost
    /// (`io.ConfigInputTrickleEventQueue`).
    pub config_input_trickle_event_queue: bool,

    pub app_focused: bool,
    pub want_capture_mouse: bool,
    pub want_capture_keyboard: bool,
    pub want_text_input: bool,
}

impl Default for Io {
    fn default() -> Self {
        Self::new()
    }
}

impl Io {
    pub const INVALID_MOUSE_POS: Vec2 = Vec2::new(-f32::MAX, -f32::MAX);

    pub fn new() -> Self {
        Self {
            display_size: Vec2::new(1280.0, 720.0),
            display_framebuffer_scale: Vec2::ONE,
            delta_time: 1.0 / 60.0,
            mouse_pos: Self::INVALID_MOUSE_POS,
            mouse_pos_prev: Self::INVALID_MOUSE_POS,
            mouse_delta: Vec2::ZERO,
            mouse_down: [false; MouseButton::COUNT],
            mouse_down_duration: [-1.0; MouseButton::COUNT],
            mouse_down_duration_prev: [-1.0; MouseButton::COUNT],
            mouse_clicked: [false; MouseButton::COUNT],
            mouse_clicked_pos: [Vec2::ZERO; MouseButton::COUNT],
            mouse_clicked_time: [-1.0; MouseButton::COUNT],
            mouse_clicked_count: [0; MouseButton::COUNT],
            mouse_clicked_last_count: [0; MouseButton::COUNT],
            mouse_released: [false; MouseButton::COUNT],
            mouse_double_clicked: [false; MouseButton::COUNT],
            mouse_drag_max_distance_sqr: [0.0; MouseButton::COUNT],
            mouse_down_owned: [false; MouseButton::COUNT],
            mouse_wheel: 0.0,
            mouse_wheel_h: 0.0,
            mouse_double_click_time: 0.30,
            mouse_double_click_max_dist: 6.0,
            mouse_drag_threshold: 6.0,
            key_repeat_delay: 0.275,
            key_repeat_rate: 0.050,
            key_ctrl: false,
            key_shift: false,
            key_alt: false,
            key_super: false,
            keys_down: [false; Key::COUNT],
            keys_down_prev: [false; Key::COUNT],
            keys_down_duration: [-1.0; Key::COUNT],
            input_queue_characters: Vec::new(),
            config_input_trickle_event_queue: true,
            app_focused: true,
            want_capture_mouse: false,
            want_capture_keyboard: false,
            want_text_input: false,
        }
    }

    #[inline]
    pub fn is_mouse_pos_valid(&self, pos: Vec2) -> bool {
        pos.x > -f32::MAX * 0.5 && pos.y > -f32::MAX * 0.5
    }

    #[inline]
    pub fn is_key_down(&self, key: Key) -> bool {
        self.keys_down[key.index()]
    }

    #[inline]
    pub fn is_key_pressed(&self, key: Key, repeat: bool) -> bool {
        let idx = key.index();
        let t = self.keys_down_duration[idx];
        if t < 0.0 {
            return false;
        }
        if t == 0.0 {
            return true;
        }
        if !repeat {
            return false;
        }
        let prev = (t - self.delta_time).max(0.0);
        if t > self.key_repeat_delay {
            let n0 = ((prev - self.key_repeat_delay) / self.key_repeat_rate).floor();
            let n1 = ((t - self.key_repeat_delay) / self.key_repeat_rate).floor();
            return n1 > n0;
        }
        false
    }

    #[inline]
    pub fn is_mouse_dragging(&self, button: MouseButton, lock_threshold: f32) -> bool {
        let idx = button.index();
        if !self.mouse_down[idx] {
            return false;
        }
        let thresh = if lock_threshold < 0.0 {
            self.mouse_drag_threshold
        } else {
            lock_threshold
        };
        self.mouse_drag_max_distance_sqr[idx] >= thresh * thresh
    }

    #[inline]
    pub fn clear_input_characters(&mut self) {
        self.input_queue_characters.clear();
    }
}

// ---------------------------------------------------------------------------
// ActiveIdSource, NextWindowData, NextItemData, LastItemData, StyleVarBackup
// ---------------------------------------------------------------------------

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ActiveIdSource {
    #[default]
    None = 0,
    Mouse,
    Keyboard,
    Nav,
}

#[derive(Clone, Debug, Default)]
pub struct NextWindowData {
    pub flags: NextWindowDataFlags,
    pub pos_val: Vec2,
    pub pos_cond: Cond,
    pub pos_pivot_val: Vec2,
    pub size_val: Vec2,
    pub size_cond: Cond,
    pub content_size_val: Vec2,
    pub scroll_val: Vec2,
    pub collapsed_val: bool,
    pub collapsed_cond: Cond,
    pub size_constraint_rect: Rect,
    pub bg_alpha_val: f32,
}

impl NextWindowData {
    #[inline]
    pub fn clear_flags(&mut self) {
        self.flags = NextWindowDataFlags::NONE;
    }
}

#[derive(Clone, Debug, Default)]
pub struct NextItemData {
    pub has_width: bool,
    pub width: f32,
    pub has_open: bool,
    pub open_val: bool,
    pub open_cond: Cond,
    pub item_flags: ItemFlags,
}

impl NextItemData {
    #[inline]
    pub fn clear_flags(&mut self) {
        self.has_width = false;
        self.has_open = false;
        self.item_flags = ItemFlags::NONE;
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct LastItemData {
    pub id: Id,
    pub in_flags: ItemFlags,
    pub status_flags: ItemStatusFlags,
    pub rect: Rect,
    pub nav_rect: Rect,
    pub display_rect: Rect,
}

impl LastItemData {
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Copy, Clone, Debug)]
pub enum StyleVarBackup {
    Float(StyleVar, f32),
    Vec2(StyleVar, Vec2),
}

#[derive(Copy, Clone, Debug)]
pub struct ColorModBackup {
    pub col: Col,
    pub backup_value: Vec4,
}

// ---------------------------------------------------------------------------
// GroupData (ImGuiGroupData)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default)]
pub struct GroupData {
    pub window_id: Id,
    pub backup_cursor_pos: Vec2,
    pub backup_cursor_max_pos: Vec2,
    pub backup_cursor_pos_prev_line: Vec2,
    pub backup_indent: f32,
    pub backup_group_offset: f32,
    pub backup_curr_line_size: Vec2,
    pub backup_curr_line_text_base_offset: f32,
    pub backup_active_id_is_alive: Id,
    pub backup_hovered_id_is_alive: bool,
    pub backup_is_same_line: bool,
    pub emit_item: bool,
}

// ---------------------------------------------------------------------------
// WindowTempData (ImGuiWindowTempData / DC)
// ---------------------------------------------------------------------------

/// Per-frame layout cursor and temporary submission state (`ImGuiWindowTempData`).
#[derive(Clone, Debug, Default)]
pub struct WindowTempData {
    pub cursor_pos: Vec2,
    pub cursor_pos_prev_line: Vec2,
    pub cursor_start_pos: Vec2,
    pub cursor_max_pos: Vec2,
    pub ideal_max_pos: Vec2,
    pub curr_line_size: Vec2,
    pub prev_line_size: Vec2,
    pub curr_line_text_base_offset: f32,
    pub prev_line_text_base_offset: f32,

    pub indent: f32,
    pub columns_offset: f32,
    pub group_offset: f32,

    pub item_width: f32,
    pub item_width_stack: Vec<f32>,
    pub text_wrap_pos: f32,
    pub text_wrap_pos_stack: Vec<f32>,

    pub is_same_line: bool,
    pub is_set_pos: bool,
    pub menu_bar_appending: bool,
    pub menu_bar_offset: Vec2,
    pub tree_depth: u32,
    pub layout_type: LayoutType,
    pub parent_layout_type: LayoutType,

    pub child_windows: Vec<WindowIdx>,
    pub current_table_idx: Option<usize>,
}

impl WindowTempData {
    pub fn reset_for_begin(&mut self, item_width_default: f32) {
        self.cursor_pos = Vec2::ZERO;
        self.cursor_pos_prev_line = Vec2::ZERO;
        self.cursor_start_pos = Vec2::ZERO;
        self.cursor_max_pos = Vec2::ZERO;
        self.ideal_max_pos = Vec2::ZERO;
        self.curr_line_size = Vec2::ZERO;
        self.prev_line_size = Vec2::ZERO;
        self.curr_line_text_base_offset = 0.0;
        self.prev_line_text_base_offset = 0.0;
        self.indent = 0.0;
        self.columns_offset = 0.0;
        self.group_offset = 0.0;
        self.item_width = item_width_default;
        self.item_width_stack.clear();
        self.text_wrap_pos = -1.0;
        self.text_wrap_pos_stack.clear();
        self.is_same_line = false;
        self.is_set_pos = false;
        self.menu_bar_appending = false;
        self.menu_bar_offset = Vec2::ZERO;
        self.tree_depth = 0;
        self.layout_type = LayoutType::Vertical;
        self.parent_layout_type = LayoutType::Vertical;
        self.child_windows.clear();
        self.current_table_idx = None;
    }
}

// ---------------------------------------------------------------------------
// Window (ImGuiWindow)
// ---------------------------------------------------------------------------

/// Persistent window state stored in a flat arena indexed by [`WindowIdx`].
#[derive(Clone, Debug)]
pub struct Window {
    pub idx: WindowIdx,
    pub parent_window_idx: WindowIdx,
    pub root_window_idx: WindowIdx,
    pub root_window_for_title_bar_highlight_idx: WindowIdx,

    pub name: String,
    pub id: Id,
    pub flags: WindowFlags,

    pub pos: Vec2,
    pub size: Vec2,
    pub size_full: Vec2,
    pub content_size: Vec2,
    pub content_size_ideal: Vec2,
    pub content_size_explicit: Vec2,
    pub window_padding: Vec2,
    pub window_rounding: f32,
    pub window_border_size: f32,

    pub scroll: Vec2,
    pub scroll_max: Vec2,
    pub scroll_target: Vec2,
    pub scroll_target_center_ratio: Vec2,
    pub scrollbar_x: bool,
    pub scrollbar_y: bool,
    pub scrollbar_sizes: Vec2,

    pub collapsed: bool,
    pub active: bool,
    pub was_active: bool,
    pub hidden: bool,
    pub skip_items: bool,
    pub appearing: bool,
    pub write_accessed: bool,
    pub has_close_button: bool,

    pub auto_fit_frames_x: i8,
    pub auto_fit_frames_y: i8,
    pub auto_fit_only_grows: bool,
    pub set_window_pos_allow_flags: Cond,
    pub set_window_size_allow_flags: Cond,
    pub set_window_collapsed_allow_flags: Cond,
    pub set_window_pos_val: Vec2,
    pub set_window_pos_pivot: Vec2,

    pub begin_count: i32,
    pub begin_order_within_parent: i32,
    pub begin_order_within_context: i32,
    pub last_frame_active: i32,
    pub last_time_active: f64,
    pub item_width_default: f32,

    pub id_stack: Vec<Id>,
    pub dc: WindowTempData,
    pub state_storage: Storage,

    pub outer_rect_clipped: Rect,
    pub inner_rect: Rect,
    pub inner_clip_rect: Rect,
    pub work_rect: Rect,
    pub parent_work_rect: Rect,
    pub clip_rect: Rect,
    pub content_region_rect: Rect,

    pub deco_outer_size_x1: f32,
    pub deco_outer_size_y1: f32,
    pub deco_outer_size_x2: f32,
    pub deco_outer_size_y2: f32,

    pub title_bar_height: f32,
    pub menu_bar_height: f32,
    pub resize_border_held: Option<usize>,
    pub draw_list_idx: usize,
}

impl Window {
    pub fn new(idx: WindowIdx, id: Id, name: &str, draw_list_idx: usize) -> Self {
        let mut id_stack = Vec::with_capacity(16);
        id_stack.push(id);
        Self {
            idx,
            parent_window_idx: WindowIdx::INVALID,
            root_window_idx: idx,
            root_window_for_title_bar_highlight_idx: idx,
            name: name.to_owned(),
            id,
            flags: WindowFlags::NONE,
            pos: Vec2::new(60.0, 60.0),
            size: Vec2::ZERO,
            size_full: Vec2::ZERO,
            content_size: Vec2::ZERO,
            content_size_ideal: Vec2::ZERO,
            content_size_explicit: Vec2::ZERO,
            window_padding: Vec2::new(8.0, 8.0),
            window_rounding: 0.0,
            window_border_size: 1.0,
            scroll: Vec2::ZERO,
            scroll_max: Vec2::ZERO,
            scroll_target: Vec2::new(f32::MAX, f32::MAX),
            scroll_target_center_ratio: Vec2::new(0.5, 0.5),
            scrollbar_x: false,
            scrollbar_y: false,
            scrollbar_sizes: Vec2::ZERO,
            collapsed: false,
            active: false,
            was_active: false,
            hidden: false,
            skip_items: false,
            appearing: true,
            write_accessed: false,
            has_close_button: false,
            auto_fit_frames_x: 2,
            auto_fit_frames_y: 2,
            auto_fit_only_grows: false,
            set_window_pos_allow_flags: Cond::ALWAYS
                | Cond::ONCE
                | Cond::FIRST_USE_EVER
                | Cond::APPEARING,
            set_window_size_allow_flags: Cond::ALWAYS
                | Cond::ONCE
                | Cond::FIRST_USE_EVER
                | Cond::APPEARING,
            set_window_collapsed_allow_flags: Cond::ALWAYS
                | Cond::ONCE
                | Cond::FIRST_USE_EVER
                | Cond::APPEARING,
            set_window_pos_val: Vec2::new(f32::MAX, f32::MAX),
            set_window_pos_pivot: Vec2::ZERO,
            begin_count: 0,
            begin_order_within_parent: -1,
            begin_order_within_context: -1,
            last_frame_active: -1,
            last_time_active: -1.0,
            item_width_default: 0.0,
            id_stack,
            dc: WindowTempData::default(),
            state_storage: Storage::new(),
            outer_rect_clipped: Rect::ZERO,
            inner_rect: Rect::ZERO,
            inner_clip_rect: Rect::ZERO,
            work_rect: Rect::ZERO,
            parent_work_rect: Rect::ZERO,
            clip_rect: Rect::ZERO,
            content_region_rect: Rect::ZERO,
            deco_outer_size_x1: 0.0,
            deco_outer_size_y1: 0.0,
            deco_outer_size_x2: 0.0,
            deco_outer_size_y2: 0.0,
            title_bar_height: 0.0,
            menu_bar_height: 0.0,
            resize_border_held: None,
            draw_list_idx,
        }
    }

    #[inline]
    pub fn rect(&self) -> Rect {
        Rect::from_pos_size(self.pos, self.size)
    }

    #[inline]
    pub fn title_bar_rect(&self) -> Rect {
        Rect::from_pos_size(self.pos, Vec2::new(self.size_full.x, self.title_bar_height))
    }

    #[inline]
    pub fn menu_bar_rect(&self) -> Rect {
        Rect::from_pos_size(
            Vec2::new(self.pos.x, self.pos.y + self.title_bar_height),
            Vec2::new(self.size_full.x, self.menu_bar_height),
        )
    }

    #[inline]
    pub fn calc_font_size(&self, base_font_size: f32) -> f32 {
        base_font_size
    }

    #[inline]
    pub fn get_id_str(&self, label: &str) -> Id {
        let seed = self.id_stack.last().copied().unwrap_or(self.id);
        crate::types::hash_str(label.as_bytes(), seed.raw())
    }

    #[inline]
    pub fn get_id_bytes(&self, bytes: &[u8]) -> Id {
        let seed = self.id_stack.last().copied().unwrap_or(self.id);
        crate::types::hash_data(bytes, seed.raw())
    }

    #[inline]
    pub fn get_id_int(&self, n: i32) -> Id {
        let seed = self.id_stack.last().copied().unwrap_or(self.id);
        crate::types::hash_data(&n.to_le_bytes(), seed.raw())
    }

    #[inline]
    pub fn get_id_from_str_id(&self, id: Id) -> Id {
        let seed = self.id_stack.last().copied().unwrap_or(self.id);
        crate::types::hash_data(&id.raw().to_le_bytes(), seed.raw())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_sorted_binary_search_roundtrip() {
        let mut s = Storage::new();
        let k1 = Id(30);
        let k2 = Id(10);
        let k3 = Id(20);
        s.set_int(k1, 100);
        s.set_bool(k2, true);
        s.set_float(k3, 3.5);

        assert_eq!(s.get_int(k1, -1), 100);
        assert!(s.get_bool(k2, false));
        assert_eq!(s.get_float(k3, 0.0), 3.5);
        assert_eq!(s.get_int(Id(99), -42), -42);

        // Overwrite existing entry.
        s.set_int(k1, -7);
        assert_eq!(s.get_int(k1, 0), -7);
        assert_eq!(s.data.len(), 3);
        assert!(s.data[0].key < s.data[1].key && s.data[1].key < s.data[2].key);
    }
}
