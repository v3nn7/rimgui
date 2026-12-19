// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! C-ABI bindings for RimGui.
//!
//! # Safety Contract
//! All `extern "C"` entry points accept nullable `ctx` handles created by
//! [`rimgui_create_context`]. Non-null C string pointers must point to valid
//! NUL-terminated UTF-8 strings for the duration of the call, and non-null
//! output pointers (`bool*`, `i32*`, `f32*`) must be properly aligned and
//! writable.
#![allow(clippy::missing_safety_doc)]

pub mod extended;

use core::ffi::{CStr, c_char};
use core::ptr;

use rimgui::{
    Col, Cond, Context, DrawCmd, DrawData, MouseButton, TableColumnFlags, TableFlags, Vec2, Vec4,
    Vertex, WindowFlags, begin_table_ex, build_builtin_font_atlas, button, button_ex, checkbox,
    collapsing_header, drag_float, drag_int, end_table, progress_bar, radio_button,
    radio_button_int, selectable, separator, slider_float, slider_int, small_button,
    table_headers_row, table_next_column, table_next_row, table_set_column_index,
    table_setup_column_ex, text, text_colored, text_disabled, tree_node, tree_pop,
};

/// Opaque handle representing a RimGui [`Context`].
pub struct RimGuiContext(Context);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RimGuiVec2 {
    pub x: f32,
    pub y: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RimGuiVec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RimGuiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub col: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RimGuiDrawCmd {
    pub clip_rect: [f32; 4],
    pub texture_id: u64,
    pub vtx_offset: u32,
    pub idx_offset: u32,
    pub elem_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RimGuiDrawData {
    pub valid: bool,
    pub vertices: *const RimGuiVertex,
    pub vertices_len: usize,
    pub indices: *const u32,
    pub indices_len: usize,
    pub commands: *const RimGuiDrawCmd,
    pub commands_len: usize,
    pub display_pos: [f32; 2],
    pub display_size: [f32; 2],
    pub framebuffer_scale: [f32; 2],
}

impl RimGuiDrawData {
    const fn empty() -> Self {
        Self {
            valid: false,
            vertices: ptr::null(),
            vertices_len: 0,
            indices: ptr::null(),
            indices_len: 0,
            commands: ptr::null(),
            commands_len: 0,
            display_pos: [0.0, 0.0],
            display_size: [0.0, 0.0],
            framebuffer_scale: [1.0, 1.0],
        }
    }

    fn from_rimgui(dd: DrawData<'_>) -> Self {
        const {
            assert!(core::mem::size_of::<RimGuiVertex>() == core::mem::size_of::<Vertex>());
            assert!(core::mem::align_of::<RimGuiVertex>() == core::mem::align_of::<Vertex>());
            assert!(core::mem::size_of::<RimGuiDrawCmd>() == core::mem::size_of::<DrawCmd>());
            assert!(core::mem::align_of::<RimGuiDrawCmd>() == core::mem::align_of::<DrawCmd>());
        }
        Self {
            valid: dd.valid,
            vertices: dd.vertices.as_ptr().cast::<RimGuiVertex>(),
            vertices_len: dd.vertices.len(),
            indices: dd.indices.as_ptr(),
            indices_len: dd.indices.len(),
            commands: dd.commands.as_ptr().cast::<RimGuiDrawCmd>(),
            commands_len: dd.commands.len(),
            display_pos: dd.display_pos,
            display_size: dd.display_size,
            framebuffer_scale: dd.framebuffer_scale,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct RimGuiFontTexture {
    pub width: u32,
    pub height: u32,
    pub rgba8: *mut u8,
    pub len: usize,
}

#[inline]
unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> &'a str {
    if ptr.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
    }
}

#[inline]
fn col_from_u32(idx: u32) -> Option<Col> {
    if (idx as usize) < Col::COUNT {
        // Safe enum mapping via explicit match avoids transmute UB.
        Some(match idx {
            0 => Col::Text,
            1 => Col::TextDisabled,
            2 => Col::WindowBg,
            3 => Col::ChildBg,
            4 => Col::PopupBg,
            5 => Col::Border,
            6 => Col::BorderShadow,
            7 => Col::FrameBg,
            8 => Col::FrameBgHovered,
            9 => Col::FrameBgActive,
            10 => Col::TitleBg,
            11 => Col::TitleBgActive,
            12 => Col::TitleBgCollapsed,
            13 => Col::MenuBarBg,
            14 => Col::ScrollbarBg,
            15 => Col::ScrollbarGrab,
            16 => Col::ScrollbarGrabHovered,
            17 => Col::ScrollbarGrabActive,
            18 => Col::CheckMark,
            19 => Col::SliderGrab,
            20 => Col::SliderGrabActive,
            21 => Col::Button,
            22 => Col::ButtonHovered,
            23 => Col::ButtonActive,
            24 => Col::Header,
            25 => Col::HeaderHovered,
            26 => Col::HeaderActive,
            27 => Col::Separator,
            28 => Col::SeparatorHovered,
            29 => Col::SeparatorActive,
            30 => Col::ResizeGrip,
            31 => Col::ResizeGripHovered,
            32 => Col::ResizeGripActive,
            33 => Col::InputTextCursor,
            34 => Col::TabHovered,
            35 => Col::Tab,
            36 => Col::TabSelected,
            37 => Col::TabSelectedOverline,
            38 => Col::TabDimmed,
            39 => Col::TabDimmedSelected,
            40 => Col::TabDimmedSelectedOverline,
            41 => Col::PlotLines,
            42 => Col::PlotLinesHovered,
            43 => Col::PlotHistogram,
            44 => Col::PlotHistogramHovered,
            45 => Col::TableHeaderBg,
            46 => Col::TableBorderStrong,
            47 => Col::TableBorderLight,
            48 => Col::TableRowBg,
            49 => Col::TableRowBgAlt,
            50 => Col::TextLink,
            51 => Col::TextSelectedBg,
            52 => Col::TreeLines,
            53 => Col::DragDropTarget,
            54 => Col::NavCursor,
            55 => Col::NavWindowingHighlight,
            56 => Col::NavWindowingDimBg,
            _ => Col::ModalWindowDimBg,
        })
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Context & Font Atlas
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_create_context() -> *mut RimGuiContext {
    Box::into_raw(Box::new(RimGuiContext(Context::new())))
}

/// # Safety
/// `ctx` must be null or a pointer returned by [`rimgui_create_context`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_destroy_context(ctx: *mut RimGuiContext) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// # Safety
/// `ctx` must be a valid pointer returned by [`rimgui_create_context`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_build_builtin_font_atlas(
    ctx: *mut RimGuiContext,
    tex_id: u64,
) -> RimGuiFontTexture {
    let Some(c) = (unsafe { ctx.as_mut() }) else {
        return RimGuiFontTexture {
            width: 0,
            height: 0,
            rgba8: ptr::null_mut(),
            len: 0,
        };
    };
    let tex = build_builtin_font_atlas(&mut c.0.fonts, tex_id);
    let mut boxed = tex.rgba8.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    core::mem::forget(boxed);
    RimGuiFontTexture {
        width: tex.width,
        height: tex.height,
        rgba8: ptr,
        len,
    }
}

/// # Safety
/// `tex` must have been returned by [`rimgui_build_builtin_font_atlas`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_free_font_texture(tex: RimGuiFontTexture) {
    if !tex.rgba8.is_null() && tex.len > 0 {
        let slice = core::ptr::slice_from_raw_parts_mut(tex.rgba8, tex.len);
        drop(unsafe { Box::from_raw(slice) });
    }
}

// ---------------------------------------------------------------------------
// Frame Lifecycle
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_new_frame(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.new_frame();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_frame(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.end_frame();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_render(ctx: *mut RimGuiContext) -> RimGuiDrawData {
    match unsafe { ctx.as_mut() } {
        Some(c) => RimGuiDrawData::from_rimgui(c.0.render()),
        None => RimGuiDrawData::empty(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_get_draw_data(ctx: *const RimGuiContext) -> RimGuiDrawData {
    match unsafe { ctx.as_ref() } {
        Some(c) => RimGuiDrawData::from_rimgui(c.0.get_draw_data()),
        None => RimGuiDrawData::empty(),
    }
}

// ---------------------------------------------------------------------------
// Input / IO
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_set_display_size(ctx: *mut RimGuiContext, width: f32, height: f32) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.io.display_size = Vec2::new(width, height);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_set_delta_time(ctx: *mut RimGuiContext, dt: f32) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.io.delta_time = dt;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_add_mouse_pos_event(ctx: *mut RimGuiContext, x: f32, y: f32) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.add_mouse_pos_event(x, y);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_add_mouse_button_event(
    ctx: *mut RimGuiContext,
    button: u8,
    down: bool,
) {
    if let Some(c) = unsafe { ctx.as_mut() }
        && let Some(btn) = MouseButton::from_index(button as usize)
    {
        c.0.add_mouse_button_event(btn, down);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_add_mouse_wheel_event(
    ctx: *mut RimGuiContext,
    wheel_x: f32,
    wheel_y: f32,
) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.add_mouse_wheel_event(wheel_x, wheel_y);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_add_key_event(ctx: *mut RimGuiContext, key: u16, down: bool) {
    if let Some(c) = unsafe { ctx.as_mut() }
        && let Some(k) = rimgui::Key::from_index(key)
        && k != rimgui::Key::None
    {
        c.0.add_key_event(k, down);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_add_input_character(ctx: *mut RimGuiContext, codepoint: u32) {
    if let Some(c) = unsafe { ctx.as_mut() }
        && let Some(ch) = char::from_u32(codepoint)
    {
        c.0.add_input_character(ch);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_want_capture_mouse(ctx: *const RimGuiContext) -> bool {
    unsafe { ctx.as_ref() }.is_some_and(|c| c.0.io.want_capture_mouse)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_want_capture_keyboard(ctx: *const RimGuiContext) -> bool {
    unsafe { ctx.as_ref() }.is_some_and(|c| c.0.io.want_capture_keyboard)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_want_text_input(ctx: *const RimGuiContext) -> bool {
    unsafe { ctx.as_ref() }.is_some_and(|c| c.0.io.want_text_input)
}

// ---------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_set_next_window_pos(
    ctx: *mut RimGuiContext,
    pos: RimGuiVec2,
    cond: u32,
) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.set_next_window_pos(Vec2::new(pos.x, pos.y), Cond::from_bits_retain(cond));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_set_next_window_size(
    ctx: *mut RimGuiContext,
    size: RimGuiVec2,
    cond: u32,
) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.set_next_window_size(Vec2::new(size.x, size.y), Cond::from_bits_retain(cond));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_set_next_window_collapsed(
    ctx: *mut RimGuiContext,
    collapsed: bool,
    cond: u32,
) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.set_next_window_collapsed(collapsed, Cond::from_bits_retain(cond));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin(ctx: *mut RimGuiContext, name: *const c_char) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => c.0.begin(unsafe { cstr_to_str(name) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_ex(
    ctx: *mut RimGuiContext,
    name: *const c_char,
    open: *mut bool,
    flags: u32,
) -> bool {
    let Some(c) = (unsafe { ctx.as_mut() }) else {
        return false;
    };
    let open_opt = unsafe { open.as_mut() };
    c.0.begin_ex(
        unsafe { cstr_to_str(name) },
        open_opt,
        WindowFlags::from_bits_retain(flags),
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.end();
    }
}

// ---------------------------------------------------------------------------
// Layout & ID Stack
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_same_line(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.same_line();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_new_line(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.new_line();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_spacing(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.spacing();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_separator(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        separator(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_dummy(ctx: *mut RimGuiContext, size: RimGuiVec2) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.dummy(Vec2::new(size.x, size.y));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_indent(ctx: *mut RimGuiContext, indent_w: f32) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.indent(indent_w);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_unindent(ctx: *mut RimGuiContext, indent_w: f32) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.unindent(indent_w);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_push_id_str(ctx: *mut RimGuiContext, label: *const c_char) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.push_id_str(unsafe { cstr_to_str(label) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_push_id_int(ctx: *mut RimGuiContext, n: i32) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.push_id_int(n);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_pop_id(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.pop_id();
    }
}

// ---------------------------------------------------------------------------
// Widgets
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_text(ctx: *mut RimGuiContext, label: *const c_char) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        text(&mut c.0, unsafe { cstr_to_str(label) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_text_colored(
    ctx: *mut RimGuiContext,
    col: u32,
    label: *const c_char,
) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        text_colored(&mut c.0, col, unsafe { cstr_to_str(label) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_text_disabled(ctx: *mut RimGuiContext, label: *const c_char) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        text_disabled(&mut c.0, unsafe { cstr_to_str(label) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_button(ctx: *mut RimGuiContext, label: *const c_char) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => button(&mut c.0, unsafe { cstr_to_str(label) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_button_ex(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    size: RimGuiVec2,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => button_ex(&mut c.0, unsafe { cstr_to_str(label) }, Vec2::new(size.x, size.y)),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_small_button(ctx: *mut RimGuiContext, label: *const c_char) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => small_button(&mut c.0, unsafe { cstr_to_str(label) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_checkbox(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut bool,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => checkbox(&mut c.0, unsafe { cstr_to_str(label) }, val),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_radio_button(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    active: bool,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => radio_button(&mut c.0, unsafe { cstr_to_str(label) }, active),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_radio_button_int(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut i32,
    v_button: i32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => radio_button_int(&mut c.0, unsafe { cstr_to_str(label) }, val, v_button),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_slider_float(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => slider_float(&mut c.0, unsafe { cstr_to_str(label) }, val, v_min, v_max),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_slider_int(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut i32,
    v_min: i32,
    v_max: i32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => slider_int(&mut c.0, unsafe { cstr_to_str(label) }, val, v_min, v_max),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_drag_float(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut f32,
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => {
            drag_float(&mut c.0, unsafe { cstr_to_str(label) }, val, v_speed, v_min, v_max)
        }
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_drag_int(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut i32,
    v_speed: f32,
    v_min: i32,
    v_max: i32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => {
            drag_int(&mut c.0, unsafe { cstr_to_str(label) }, val, v_speed, v_min, v_max)
        }
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_progress_bar(ctx: *mut RimGuiContext, fraction: f32) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        progress_bar(&mut c.0, fraction);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_selectable(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    selected: bool,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => selectable(&mut c.0, unsafe { cstr_to_str(label) }, selected),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_collapsing_header(
    ctx: *mut RimGuiContext,
    label: *const c_char,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => collapsing_header(&mut c.0, unsafe { cstr_to_str(label) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_tree_node(ctx: *mut RimGuiContext, label: *const c_char) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => tree_node(&mut c.0, unsafe { cstr_to_str(label) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_tree_pop(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        tree_pop(&mut c.0);
    }
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_table(
    ctx: *mut RimGuiContext,
    str_id: *const c_char,
    columns: usize,
    flags: u32,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_table_ex(
            &mut c.0,
            unsafe { cstr_to_str(str_id) },
            columns,
            TableFlags::from_bits_retain(flags),
            Vec2::ZERO,
            0.0,
        ),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_table_setup_column(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    flags: u32,
    init_width_or_weight: f32,
) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        table_setup_column_ex(
            &mut c.0,
            unsafe { cstr_to_str(label) },
            TableColumnFlags::from_bits_retain(flags),
            init_width_or_weight,
            rimgui::Id::INVALID,
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_table_headers_row(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        table_headers_row(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_table_next_row(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        table_next_row(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_table_next_column(ctx: *mut RimGuiContext) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => table_next_column(&mut c.0),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_table_set_column_index(
    ctx: *mut RimGuiContext,
    column_n: i32,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => table_set_column_index(&mut c.0, column_n),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_table(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_table(&mut c.0);
    }
}

// ---------------------------------------------------------------------------
// Style
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_push_style_color(
    ctx: *mut RimGuiContext,
    col_idx: u32,
    val: RimGuiVec4,
) {
    if let Some(c) = unsafe { ctx.as_mut() }
        && let Some(col) = col_from_u32(col_idx)
    {
        c.0.push_style_color(col, Vec4::new(val.x, val.y, val.z, val.w));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_pop_style_color(ctx: *mut RimGuiContext, count: usize) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.pop_style_color(count);
    }
}

// ---------------------------------------------------------------------------
// Disabled Scopes & Clipboard
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_disabled(ctx: *mut RimGuiContext, disabled: bool) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.begin_disabled(disabled);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_disabled(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.end_disabled();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_set_clipboard_text(ctx: *mut RimGuiContext, text: *const c_char) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.set_clipboard_text(unsafe { cstr_to_str(text) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_get_clipboard_text(
    ctx: *const RimGuiContext,
    out_len: *mut usize,
) -> *const c_char {
    match unsafe { ctx.as_ref() } {
        Some(c) => {
            let s = c.0.get_clipboard_text();
            if let Some(len) = unsafe { out_len.as_mut() } {
                *len = s.len();
            }
            s.as_ptr().cast::<c_char>()
        }
        None => {
            if let Some(len) = unsafe { out_len.as_mut() } {
                *len = 0;
            }
            ptr::null()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_clipboard_dirty(ctx: *const RimGuiContext) -> bool {
    unsafe { ctx.as_ref() }.is_some_and(|c| c.0.clipboard_dirty)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_clear_clipboard_dirty(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        c.0.clipboard_dirty = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_frame_lifecycle_and_null_safety() {
        unsafe {
            // Null guards never crash.
            rimgui_new_frame(ptr::null_mut());
            assert!(!rimgui_begin(ptr::null_mut(), c"X".as_ptr()));
            assert!(!rimgui_render(ptr::null_mut()).valid);
            rimgui_destroy_context(ptr::null_mut());

            let ctx = rimgui_create_context();
            assert!(!ctx.is_null());
            let tex = rimgui_build_builtin_font_atlas(ctx, 1);
            assert!(!tex.rgba8.is_null());
            assert_eq!(tex.len, (tex.width * tex.height * 4) as usize);

            rimgui_set_display_size(ctx, 800.0, 600.0);
            rimgui_new_frame(ctx);
            rimgui_set_next_window_pos(ctx, RimGuiVec2 { x: 10.0, y: 10.0 }, 0);
            rimgui_set_next_window_size(ctx, RimGuiVec2 { x: 320.0, y: 240.0 }, 0);
            assert!(rimgui_begin(ctx, c"C-ABI Window".as_ptr()));
            rimgui_text(ctx, c"Hello from C!".as_ptr());
            let mut flag = false;
            rimgui_checkbox(ctx, c"Check".as_ptr(), &mut flag);
            rimgui_button(ctx, c"Click".as_ptr());
            if rimgui_begin_table(ctx, c"Tbl".as_ptr(), 2, TableFlags::BORDERS.bits()) {
                rimgui_table_setup_column(ctx, c"K".as_ptr(), 0, 80.0);
                rimgui_table_setup_column(ctx, c"V".as_ptr(), 0, 120.0);
                rimgui_table_headers_row(ctx);
                rimgui_table_next_row(ctx);
                rimgui_table_next_column(ctx);
                rimgui_text(ctx, c"Key".as_ptr());
                rimgui_table_next_column(ctx);
                rimgui_text(ctx, c"Val".as_ptr());
                rimgui_end_table(ctx);
            }
            rimgui_end(ctx);

            rimgui_set_clipboard_text(ctx, c"hello_c".as_ptr());
            assert!(rimgui_clipboard_dirty(ctx));
            let mut clip_len = 0usize;
            let clip_ptr = rimgui_get_clipboard_text(ctx, &mut clip_len);
            assert!(!clip_ptr.is_null());
            assert_eq!(clip_len, 7);
            let bytes = core::slice::from_raw_parts(clip_ptr.cast::<u8>(), clip_len);
            assert_eq!(bytes, b"hello_c");
            rimgui_clear_clipboard_dirty(ctx);
            assert!(!rimgui_clipboard_dirty(ctx));

            let dd = rimgui_render(ctx);
            assert!(dd.valid);
            assert!(dd.vertices_len > 0);
            assert!(dd.indices_len > 0);
            assert!(dd.commands_len > 0);

            rimgui_free_font_texture(tex);
            rimgui_destroy_context(ctx);
        }
    }

    #[test]
    fn header_declares_all_exported_symbols() {
        let src = include_str!("lib.rs");
        let hdr = include_str!("../include/rimgui.h");
        for line in src.lines() {
            if let Some(rest) = line.trim().strip_prefix("pub extern \"C\" fn ")
                .or_else(|| line.trim().strip_prefix("pub unsafe extern \"C\" fn "))
            {
                let name = rest.split('(').next().unwrap().trim();
                assert!(
                    hdr.contains(name),
                    "Exported C symbol `{name}` is missing from include/rimgui.h"
                );
            }
        }
    }
}
