// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::cell::UnsafeCell;

use rimgui::{
    BuiltinFontTexture, Context, DemoWindowState, DrawCmd, Key, MetricsWindowState, MouseButton,
    Vec2, Vertex, build_builtin_font_atlas, show_demo_window, show_metrics_window,
};

struct State {
    ctx: Context,
    font: BuiltinFontTexture,
    demo_open: bool,
    demo_state: DemoWindowState,
    metrics_open: bool,
    metrics_state: MetricsWindowState,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    commands: Vec<DrawCmd>,
}

struct SyncCell(UnsafeCell<Option<State>>);
unsafe impl Sync for SyncCell {}

static APP: SyncCell = SyncCell(UnsafeCell::new(None));

#[inline]
unsafe fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    // Safety: wasm32-unknown-unknown executes on a single thread.
    let slot = unsafe { &mut *APP.0.get() };
    slot.as_mut().map(f)
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_init(width: f32, height: f32) {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(width.max(1.0), height.max(1.0));
    ctx.io.delta_time = 1.0 / 60.0;
    let font = build_builtin_font_atlas(&mut ctx.fonts, 1);

    let mut demo_state = DemoWindowState::new();
    demo_state.show_another_window = false;
    let metrics_state = MetricsWindowState::default();

    // Safety: wasm32-unknown-unknown executes on a single thread.
    unsafe {
        *APP.0.get() = Some(State {
            ctx,
            font,
            demo_open: true,
            demo_state,
            metrics_open: false,
            metrics_state,
            vertices: Vec::with_capacity(8192),
            indices: Vec::with_capacity(16384),
            commands: Vec::with_capacity(64),
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_resize(width: f32, height: f32) {
    unsafe {
        with_state(|s| {
            s.ctx.io.display_size = Vec2::new(width.max(1.0), height.max(1.0));
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_mouse_move(x: f32, y: f32) {
    unsafe {
        with_state(|s| s.ctx.add_mouse_pos_event(x, y));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_mouse_button(button: u32, down: u32) {
    let btn = match button {
        0 => MouseButton::Left,
        1 => MouseButton::Middle,
        2 => MouseButton::Right,
        _ => return,
    };
    unsafe {
        with_state(|s| s.ctx.add_mouse_button_event(btn, down != 0));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_mouse_wheel(dx: f32, dy: f32) {
    unsafe {
        with_state(|s| s.ctx.add_mouse_wheel_event(dx, dy));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_add_char(codepoint: u32) {
    if let Some(ch) = char::from_u32(codepoint) {
        unsafe {
            with_state(|s| s.ctx.add_input_character(ch));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_key_event(code: u32, down: u32) {
    let key = match code {
        1 => Key::Backspace,
        2 => Key::Delete,
        3 => Key::Enter,
        4 => Key::Tab,
        5 => Key::Escape,
        6 => Key::LeftArrow,
        7 => Key::RightArrow,
        8 => Key::UpArrow,
        9 => Key::DownArrow,
        10 => Key::Home,
        11 => Key::End,
        _ => return,
    };
    unsafe {
        with_state(|s| s.ctx.add_key_event(key, down != 0));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_set_metrics_open(open: u32) {
    unsafe {
        with_state(|s| s.metrics_open = open != 0);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_frame(dt: f32) {
    unsafe {
        with_state(|s| {
            s.ctx.io.delta_time = dt.clamp(1e-4, 0.1);
            s.ctx.new_frame();
            show_demo_window(&mut s.ctx, &mut s.demo_open, &mut s.demo_state);
            if s.metrics_open {
                show_metrics_window(&mut s.ctx, &mut s.metrics_open, &mut s.metrics_state);
            }
            if !s.demo_open {
                s.demo_open = true;
            }
            let dd = s.ctx.render();
            s.vertices.clear();
            s.indices.clear();
            s.commands.clear();
            s.vertices.extend_from_slice(dd.vertices);
            s.indices.extend_from_slice(dd.indices);
            s.commands.extend_from_slice(dd.commands);
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_font_ptr() -> *const u8 {
    unsafe { with_state(|s| s.font.rgba8.as_ptr()).unwrap_or(core::ptr::null()) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_font_width() -> u32 {
    unsafe { with_state(|s| s.font.width).unwrap_or(0) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_font_height() -> u32 {
    unsafe { with_state(|s| s.font.height).unwrap_or(0) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_vertices_ptr() -> *const Vertex {
    unsafe { with_state(|s| s.vertices.as_ptr()).unwrap_or(core::ptr::null()) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_vertices_len() -> u32 {
    unsafe { with_state(|s| s.vertices.len() as u32).unwrap_or(0) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_indices_ptr() -> *const u32 {
    unsafe { with_state(|s| s.indices.as_ptr()).unwrap_or(core::ptr::null()) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_indices_len() -> u32 {
    unsafe { with_state(|s| s.indices.len() as u32).unwrap_or(0) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_commands_ptr() -> *const DrawCmd {
    unsafe { with_state(|s| s.commands.as_ptr()).unwrap_or(core::ptr::null()) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rimgui_commands_len() -> u32 {
    unsafe { with_state(|s| s.commands.len() as u32).unwrap_or(0) }
}
