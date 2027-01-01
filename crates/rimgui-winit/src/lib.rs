// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::time::Instant;

use rimgui::{Context, Key, MouseButton, MouseCursor, Vec2};
use winit::event::{ElementState, MouseButton as WinitMouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorIcon, Window};

pub mod dpi_scaler;
pub mod ini_file;
pub mod nav_ime_bridge;
pub mod viewport_bridge;

/// Lightweight clipboard interface so applications can plug in any OS backend
/// (e.g. `arboard`, `copypasta`, or Wayland/X11 native hooks).
pub trait Clipboard {
    fn get_text(&mut self) -> Option<String>;
    fn set_text(&mut self, text: &str);
}

/// Default no-op clipboard implementation.
#[derive(Copy, Clone, Debug, Default)]
pub struct NullClipboard;

impl Clipboard for NullClipboard {
    fn get_text(&mut self) -> Option<String> {
        None
    }

    fn set_text(&mut self, _text: &str) {}
}

/// Platform integration state bridging `winit` events and DPI scaling to [`Context`].
pub struct WinitPlatform {
    last_frame: Instant,
    scale_factor: f64,
    last_cursor: Option<MouseCursor>,
    pub line_scroll_scale: f32,
}

impl Default for WinitPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl WinitPlatform {
    pub fn new() -> Self {
        Self {
            last_frame: Instant::now(),
            scale_factor: 1.0,
            last_cursor: None,
            line_scroll_scale: 1.0,
        }
    }

    /// Initializes `scale_factor` and `display_size` from `window`.
    pub fn attach_window(&mut self, ctx: &mut Context, window: &Window) {
        self.scale_factor = window.scale_factor();
        let logical = window.inner_size().to_logical::<f32>(self.scale_factor);
        ctx.io.display_size = Vec2::new(logical.width, logical.height);
        ctx.io.display_framebuffer_scale = Vec2::splat(self.scale_factor as f32);
    }

    #[inline]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    /// Updates `delta_time`, `display_size`, and `display_framebuffer_scale`
    /// right before calling `ctx.new_frame()`.
    pub fn prepare_frame(&mut self, ctx: &mut Context, window: &Window) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        ctx.io.delta_time = dt.clamp(1e-5, 0.25);

        self.scale_factor = window.scale_factor();
        let logical = window.inner_size().to_logical::<f32>(self.scale_factor);
        ctx.io.display_size = Vec2::new(logical.width.max(1.0), logical.height.max(1.0));
        ctx.io.display_framebuffer_scale = Vec2::splat(self.scale_factor as f32);
    }

    /// Applies the active [`MouseCursor`] requested by RimGui to `window`.
    pub fn prepare_render(&mut self, ctx: &Context, window: &Window) {
        let cursor = ctx.mouse_cursor;
        if self.last_cursor == Some(cursor) {
            return;
        }
        self.last_cursor = Some(cursor);
        match map_cursor(cursor) {
            Some(icon) => {
                window.set_cursor_visible(true);
                window.set_cursor(icon);
            }
            None => {
                window.set_cursor_visible(false);
            }
        }
    }

    /// Synchronizes RimGui's internal clipboard buffer with an OS [`Clipboard`]
    /// implementation: pushes newly copied text when `ctx.clipboard_dirty` is
    /// set, and pulls external text into `ctx` when `clipboard` returns `Some`.
    pub fn sync_clipboard(&self, ctx: &mut Context, clipboard: &mut dyn Clipboard) {
        if ctx.clipboard_dirty {
            clipboard.set_text(ctx.get_clipboard_text());
            ctx.clipboard_dirty = false;
        } else if let Some(external) = clipboard.get_text()
            && external != ctx.get_clipboard_text()
        {
            ctx.clipboard_text.clear();
            ctx.clipboard_text.push_str(&external);
        }
    }

    /// Forwards a `winit::event::WindowEvent` into RimGui's input event queue.
    pub fn handle_window_event(&mut self, ctx: &mut Context, event: &WindowEvent) {
        match event {
            WindowEvent::Resized(physical) => {
                let logical = physical.to_logical::<f32>(self.scale_factor);
                ctx.io.display_size = Vec2::new(logical.width.max(1.0), logical.height.max(1.0));
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale_factor = *scale_factor;
                ctx.io.display_framebuffer_scale = Vec2::splat(*scale_factor as f32);
            }
            WindowEvent::Focused(focused) => {
                ctx.add_focus_event(*focused);
            }
            WindowEvent::CursorMoved { position, .. } => {
                let logical = position.to_logical::<f32>(self.scale_factor);
                ctx.add_mouse_pos_event(logical.x, logical.y);
            }
            WindowEvent::CursorLeft { .. } => {
                ctx.add_mouse_pos_event(-f32::MAX, -f32::MAX);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(btn) = map_mouse_button(*button) {
                    ctx.add_mouse_button_event(btn, *state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => match delta {
                MouseScrollDelta::LineDelta(x, y) => {
                    ctx.add_mouse_wheel_event(
                        *x * self.line_scroll_scale,
                        *y * self.line_scroll_scale,
                    );
                }
                MouseScrollDelta::PixelDelta(pos) => {
                    let logical = pos.to_logical::<f32>(self.scale_factor);
                    ctx.add_mouse_wheel_event(logical.x / 32.0, logical.y / 32.0);
                }
            },
            WindowEvent::KeyboardInput { event, .. } => {
                let down = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key
                    && let Some(key) = map_key_code(code)
                {
                    ctx.add_key_event(key, down);
                }
                if down && let Some(text) = &event.text {
                    for ch in text.chars() {
                        if !ch.is_control() {
                            ctx.add_input_character(ch);
                        }
                    }
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                let s = mods.state();
                ctx.add_modifiers_event(
                    s.control_key(),
                    s.shift_key(),
                    s.alt_key(),
                    s.super_key(),
                );
            }
            _ => {}
        }
    }
}

/// Maps a `winit` mouse button to [`rimgui::MouseButton`].
#[inline]
pub fn map_mouse_button(button: WinitMouseButton) -> Option<MouseButton> {
    match button {
        WinitMouseButton::Left => Some(MouseButton::Left),
        WinitMouseButton::Right => Some(MouseButton::Right),
        WinitMouseButton::Middle => Some(MouseButton::Middle),
        WinitMouseButton::Back => Some(MouseButton::Button3),
        WinitMouseButton::Forward => Some(MouseButton::Button4),
        WinitMouseButton::Other(_) => None,
    }
}

/// Maps a [`rimgui::MouseCursor`] to a `winit` [`CursorIcon`].
#[inline]
pub fn map_cursor(cursor: MouseCursor) -> Option<CursorIcon> {
    match cursor {
        MouseCursor::None => None,
        MouseCursor::Arrow => Some(CursorIcon::Default),
        MouseCursor::TextInput => Some(CursorIcon::Text),
        MouseCursor::ResizeAll => Some(CursorIcon::Move),
        MouseCursor::ResizeNS => Some(CursorIcon::NsResize),
        MouseCursor::ResizeEW => Some(CursorIcon::EwResize),
        MouseCursor::ResizeNESW => Some(CursorIcon::NeswResize),
        MouseCursor::ResizeNWSE => Some(CursorIcon::NwseResize),
        MouseCursor::Hand => Some(CursorIcon::Pointer),
        MouseCursor::NotAllowed => Some(CursorIcon::NotAllowed),
    }
}

/// Maps a `winit` physical [`KeyCode`] to [`rimgui::Key`].
#[inline]
pub fn map_key_code(code: KeyCode) -> Option<Key> {
    Some(match code {
        KeyCode::Tab => Key::Tab,
        KeyCode::ArrowLeft => Key::LeftArrow,
        KeyCode::ArrowRight => Key::RightArrow,
        KeyCode::ArrowUp => Key::UpArrow,
        KeyCode::ArrowDown => Key::DownArrow,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::Insert => Key::Insert,
        KeyCode::Delete => Key::Delete,
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Space => Key::Space,
        KeyCode::Enter => Key::Enter,
        KeyCode::Escape => Key::Escape,
        KeyCode::NumpadEnter => Key::KeyPadEnter,
        KeyCode::KeyA => Key::A,
        KeyCode::KeyB => Key::B,
        KeyCode::KeyC => Key::C,
        KeyCode::KeyD => Key::D,
        KeyCode::KeyE => Key::E,
        KeyCode::KeyF => Key::F,
        KeyCode::KeyG => Key::G,
        KeyCode::KeyH => Key::H,
        KeyCode::KeyI => Key::I,
        KeyCode::KeyJ => Key::J,
        KeyCode::KeyK => Key::K,
        KeyCode::KeyL => Key::L,
        KeyCode::KeyM => Key::M,
        KeyCode::KeyN => Key::N,
        KeyCode::KeyO => Key::O,
        KeyCode::KeyP => Key::P,
        KeyCode::KeyQ => Key::Q,
        KeyCode::KeyR => Key::R,
        KeyCode::KeyS => Key::S,
        KeyCode::KeyT => Key::T,
        KeyCode::KeyU => Key::U,
        KeyCode::KeyV => Key::V,
        KeyCode::KeyW => Key::W,
        KeyCode::KeyX => Key::X,
        KeyCode::KeyY => Key::Y,
        KeyCode::KeyZ => Key::Z,
        KeyCode::Digit0 => Key::Num0,
        KeyCode::Digit1 => Key::Num1,
        KeyCode::Digit2 => Key::Num2,
        KeyCode::Digit3 => Key::Num3,
        KeyCode::Digit4 => Key::Num4,
        KeyCode::Digit5 => Key::Num5,
        KeyCode::Digit6 => Key::Num6,
        KeyCode::Digit7 => Key::Num7,
        KeyCode::Digit8 => Key::Num8,
        KeyCode::Digit9 => Key::Num9,
        KeyCode::F1 => Key::F1,
        KeyCode::F2 => Key::F2,
        KeyCode::F3 => Key::F3,
        KeyCode::F4 => Key::F4,
        KeyCode::F5 => Key::F5,
        KeyCode::F6 => Key::F6,
        KeyCode::F7 => Key::F7,
        KeyCode::F8 => Key::F8,
        KeyCode::F9 => Key::F9,
        KeyCode::F10 => Key::F10,
        KeyCode::F11 => Key::F11,
        KeyCode::F12 => Key::F12,
        KeyCode::ControlLeft => Key::LeftCtrl,
        KeyCode::ShiftLeft => Key::LeftShift,
        KeyCode::AltLeft => Key::LeftAlt,
        KeyCode::SuperLeft => Key::LeftSuper,
        KeyCode::ControlRight => Key::RightCtrl,
        KeyCode::ShiftRight => Key::RightShift,
        KeyCode::AltRight => Key::RightAlt,
        KeyCode::SuperRight => Key::RightSuper,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_mouse_buttons_keys_and_cursors() {
        assert_eq!(map_mouse_button(WinitMouseButton::Left), Some(MouseButton::Left));
        assert_eq!(map_mouse_button(WinitMouseButton::Right), Some(MouseButton::Right));
        assert_eq!(map_mouse_button(WinitMouseButton::Middle), Some(MouseButton::Middle));
        assert_eq!(map_key_code(KeyCode::Escape), Some(Key::Escape));
        assert_eq!(map_key_code(KeyCode::KeyA), Some(Key::A));
        assert_eq!(map_key_code(KeyCode::F12), Some(Key::F12));
        assert_eq!(map_cursor(MouseCursor::Arrow), Some(CursorIcon::Default));
        assert_eq!(map_cursor(MouseCursor::TextInput), Some(CursorIcon::Text));
        assert_eq!(map_cursor(MouseCursor::None), None);
    }

    #[test]
    fn dpi_scaling_converts_wheel_and_resize() {
        let mut platform = WinitPlatform::new();
        platform.scale_factor = 2.0;
        let mut ctx = Context::new();

        platform.handle_window_event(
            &mut ctx,
            &WindowEvent::Resized(winit::dpi::PhysicalSize::new(1600, 1200)),
        );
        assert_eq!(ctx.io.display_size, Vec2::new(800.0, 600.0));

        platform.handle_window_event(
            &mut ctx,
            &WindowEvent::MouseWheel {
                device_id: winit::event::DeviceId::dummy(),
                delta: MouseScrollDelta::LineDelta(0.0, 3.0),
                phase: winit::event::TouchPhase::Moved,
            },
        );
        ctx.new_frame();
        assert_eq!(ctx.io.mouse_wheel, 3.0);
        ctx.end_frame();
    }

    #[test]
    fn sync_clipboard_pushes_dirty_and_pulls_external() {
        struct MemClipboard(Option<String>);
        impl Clipboard for MemClipboard {
            fn get_text(&mut self) -> Option<String> {
                self.0.clone()
            }
            fn set_text(&mut self, text: &str) {
                self.0 = Some(text.to_owned());
            }
        }

        let platform = WinitPlatform::new();
        let mut ctx = Context::new();
        let mut clip = MemClipboard(Some(String::from("external")));

        platform.sync_clipboard(&mut ctx, &mut clip);
        assert_eq!(ctx.get_clipboard_text(), "external");

        ctx.set_clipboard_text("from_rimgui");
        platform.sync_clipboard(&mut ctx, &mut clip);
        assert_eq!(clip.0.as_deref(), Some("from_rimgui"));
        assert!(!ctx.clipboard_dirty);
    }
}
