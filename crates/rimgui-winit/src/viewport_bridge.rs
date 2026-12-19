// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Helpers bridging detached RimGui secondary viewport windows to `winit`.
//!
//! Provides window attribute construction, a bidirectional registry mapping
//! [`WindowId`] <-> `host_id: u32`, and event translation for cursor, wheel,
//! mouse button, and close events targeting secondary OS windows.

use std::collections::HashMap;

use rimgui::{Context, MouseButton, Vec2};
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::map_mouse_button;

const DEFAULT_FALLBACK_WIDTH: f64 = 320.0;
const DEFAULT_FALLBACK_HEIGHT: f64 = 240.0;
const PIXEL_SCROLL_DIVISOR: f32 = 32.0;

/// Creation parameters for a detached secondary OS window backing a RimGui panel.
#[derive(Clone, Debug, PartialEq)]
pub struct SecondaryWindowDesc {
    /// Stable host viewport identifier assigned by the application/viewport manager.
    pub host_id: u32,
    /// Internal RimGui window name (also used as fallback title when `title` is empty).
    pub window_name: String,
    /// User-visible OS window title.
    pub title: String,
    /// Initial outer/window position in logical desktop coordinates.
    pub logical_pos: Vec2,
    /// Initial inner content size in logical pixels.
    pub logical_size: Vec2,
}

/// Builds `winit` [`WindowAttributes`] from a [`SecondaryWindowDesc`].
///
/// Non-finite or sub-pixel dimensions are sanitized so window creation never
/// receives invalid sizes. If `desc.title` is empty, `desc.window_name` is used
/// as the window title. Non-finite coordinates omit the explicit position so
/// the OS window manager places the window automatically.
pub fn build_secondary_window_attributes(desc: &SecondaryWindowDesc) -> WindowAttributes {
    let title = if desc.title.is_empty() {
        desc.window_name.as_str()
    } else {
        desc.title.as_str()
    };

    let width = if desc.logical_size.x.is_finite() {
        f64::from(desc.logical_size.x).max(1.0)
    } else {
        DEFAULT_FALLBACK_WIDTH
    };
    let height = if desc.logical_size.y.is_finite() {
        f64::from(desc.logical_size.y).max(1.0)
    } else {
        DEFAULT_FALLBACK_HEIGHT
    };

    let mut attrs = Window::default_attributes()
        .with_title(title)
        .with_inner_size(LogicalSize::new(width, height))
        .with_resizable(true)
        .with_visible(true);

    if desc.logical_pos.x.is_finite() && desc.logical_pos.y.is_finite() {
        attrs = attrs.with_position(LogicalPosition::new(
            f64::from(desc.logical_pos.x),
            f64::from(desc.logical_pos.y),
        ));
    }

    attrs
}

/// Bidirectional registry mapping `winit` [`WindowId`] values to RimGui
/// secondary viewport `host_id`s (`u32`) and back.
///
/// Enforces a strict 1:1 mapping: inserting a pair that collides with an
/// existing `window_id` or `host_id` automatically evicts the stale counterpart
/// entry from both maps.
#[derive(Clone, Debug, Default)]
pub struct SecondaryWindowRegistry {
    by_window_id: HashMap<WindowId, u32>,
    by_host_id: HashMap<u32, WindowId>,
}

impl SecondaryWindowRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a `window_id` <-> `host_id` association, replacing any prior
    /// mapping involving either identifier.
    pub fn insert(&mut self, window_id: WindowId, host_id: u32) {
        if let Some(old_host_id) = self.by_window_id.insert(window_id, host_id)
            && old_host_id != host_id
        {
            self.by_host_id.remove(&old_host_id);
        }
        if let Some(old_window_id) = self.by_host_id.insert(host_id, window_id)
            && old_window_id != window_id
        {
            self.by_window_id.remove(&old_window_id);
        }
    }

    /// Removes a mapping by [`WindowId`], returning the associated `host_id` if present.
    pub fn remove_by_window_id(&mut self, window_id: WindowId) -> Option<u32> {
        let host_id = self.by_window_id.remove(&window_id)?;
        self.by_host_id.remove(&host_id);
        Some(host_id)
    }

    /// Removes a mapping by `host_id`, returning the associated [`WindowId`] if present.
    pub fn remove_by_host_id(&mut self, host_id: u32) -> Option<WindowId> {
        let window_id = self.by_host_id.remove(&host_id)?;
        self.by_window_id.remove(&window_id);
        Some(window_id)
    }

    /// Looks up the `host_id` associated with `window_id`.
    #[inline]
    pub fn host_id_for_window(&self, window_id: WindowId) -> Option<u32> {
        self.by_window_id.get(&window_id).copied()
    }

    /// Looks up the [`WindowId`] associated with `host_id`.
    #[inline]
    pub fn window_id_for_host(&self, host_id: u32) -> Option<WindowId> {
        self.by_host_id.get(&host_id).copied()
    }

    /// Returns `true` if `window_id` is registered.
    #[inline]
    pub fn contains_window(&self, window_id: WindowId) -> bool {
        self.by_window_id.contains_key(&window_id)
    }

    /// Returns `true` if `host_id` is registered.
    #[inline]
    pub fn contains_host(&self, host_id: u32) -> bool {
        self.by_host_id.contains_key(&host_id)
    }

    /// Returns the number of registered secondary windows.
    #[inline]
    pub fn len(&self) -> usize {
        self.by_window_id.len()
    }

    /// Returns `true` when no secondary windows are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.by_window_id.is_empty()
    }

    /// Clears all registered window mappings.
    pub fn clear(&mut self) {
        self.by_window_id.clear();
        self.by_host_id.clear();
    }

    /// Iterates over all `(WindowId, host_id)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (WindowId, u32)> + '_ {
        self.by_window_id.iter().map(|(&wid, &hid)| (wid, hid))
    }
}

/// Translated pointer/close event originating from a detached secondary OS window.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum SecondaryWindowEvent {
    CursorMoved {
        host_id: u32,
        pos: Vec2,
    },
    CursorLeft {
        host_id: u32,
    },
    MouseButton {
        host_id: u32,
        button: MouseButton,
        down: bool,
    },
    MouseWheel {
        host_id: u32,
        delta_x: f32,
        delta_y: f32,
    },
    CloseRequested {
        host_id: u32,
    },
}

#[inline]
fn sanitize_scale_factor(scale_factor: f64) -> f64 {
    if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    }
}

/// Translates a `winit` [`WindowEvent`] for a registered secondary window into
/// a [`SecondaryWindowEvent`].
///
/// Returns `None` if `window_id` is not registered, if the mouse button is
/// unmapped, or if the event variant is not one of cursor/wheel/button/close.
pub fn route_secondary_event(
    registry: &SecondaryWindowRegistry,
    window_id: WindowId,
    event: &WindowEvent,
    scale_factor: f64,
    line_scroll_scale: f32,
) -> Option<SecondaryWindowEvent> {
    let host_id = registry.host_id_for_window(window_id)?;
    let scale = sanitize_scale_factor(scale_factor);

    match event {
        WindowEvent::CursorMoved { position, .. } => {
            let logical = position.to_logical::<f32>(scale);
            Some(SecondaryWindowEvent::CursorMoved {
                host_id,
                pos: Vec2::new(logical.x, logical.y),
            })
        }
        WindowEvent::CursorLeft { .. } => Some(SecondaryWindowEvent::CursorLeft { host_id }),
        WindowEvent::MouseInput { state, button, .. } => {
            let mapped = map_mouse_button(*button)?;
            Some(SecondaryWindowEvent::MouseButton {
                host_id,
                button: mapped,
                down: *state == ElementState::Pressed,
            })
        }
        WindowEvent::MouseWheel { delta, .. } => match delta {
            MouseScrollDelta::LineDelta(x, y) => Some(SecondaryWindowEvent::MouseWheel {
                host_id,
                delta_x: *x * line_scroll_scale,
                delta_y: *y * line_scroll_scale,
            }),
            MouseScrollDelta::PixelDelta(pos) => {
                let logical = pos.to_logical::<f32>(scale);
                Some(SecondaryWindowEvent::MouseWheel {
                    host_id,
                    delta_x: logical.x / PIXEL_SCROLL_DIVISOR,
                    delta_y: logical.y / PIXEL_SCROLL_DIVISOR,
                })
            }
        },
        WindowEvent::CloseRequested => Some(SecondaryWindowEvent::CloseRequested { host_id }),
        _ => None,
    }
}

/// Applies a translated [`SecondaryWindowEvent`] to `ctx`.
///
/// Returns `true` when the event is [`SecondaryWindowEvent::CloseRequested`]
/// so the caller can close or reattach the detached window.
pub fn apply_secondary_event(ctx: &mut Context, event: SecondaryWindowEvent) -> bool {
    match event {
        SecondaryWindowEvent::CursorMoved { pos, .. } => {
            ctx.add_mouse_pos_event(pos.x, pos.y);
            false
        }
        SecondaryWindowEvent::CursorLeft { .. } => {
            ctx.add_mouse_pos_event(-f32::MAX, -f32::MAX);
            false
        }
        SecondaryWindowEvent::MouseButton { button, down, .. } => {
            ctx.add_mouse_button_event(button, down);
            false
        }
        SecondaryWindowEvent::MouseWheel {
            delta_x, delta_y, ..
        } => {
            ctx.add_mouse_wheel_event(delta_x, delta_y);
            false
        }
        SecondaryWindowEvent::CloseRequested { .. } => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::dpi::{PhysicalPosition, Position, Size};
    use winit::event::{DeviceId, MouseButton as WinitMouseButton, TouchPhase};

    #[test]
    fn registry_add_lookup_and_remove() {
        let mut reg = SecondaryWindowRegistry::new();
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);

        let w1 = WindowId::from(101_u64);
        let w2 = WindowId::from(202_u64);

        reg.insert(w1, 1);
        reg.insert(w2, 2);

        assert_eq!(reg.len(), 2);
        assert!(reg.contains_window(w1));
        assert!(reg.contains_host(2));
        assert_eq!(reg.host_id_for_window(w1), Some(1));
        assert_eq!(reg.host_id_for_window(w2), Some(2));
        assert_eq!(reg.window_id_for_host(1), Some(w1));
        assert_eq!(reg.window_id_for_host(2), Some(w2));

        assert_eq!(reg.remove_by_window_id(w1), Some(1));
        assert_eq!(reg.host_id_for_window(w1), None);
        assert_eq!(reg.window_id_for_host(1), None);
        assert_eq!(reg.len(), 1);

        assert_eq!(reg.remove_by_host_id(2), Some(w2));
        assert!(reg.is_empty());
        assert_eq!(reg.remove_by_window_id(w1), None);
        assert_eq!(reg.remove_by_host_id(2), None);
    }

    #[test]
    fn registry_insert_maintains_bijection_on_collision() {
        let mut reg = SecondaryWindowRegistry::new();
        let w1 = WindowId::from(1_u64);
        let w2 = WindowId::from(2_u64);

        reg.insert(w1, 10);
        // Rebind w1 to a new host_id 20.
        reg.insert(w1, 20);
        assert_eq!(reg.len(), 1);
        assert_eq!(reg.window_id_for_host(10), None);
        assert_eq!(reg.window_id_for_host(20), Some(w1));
        assert_eq!(reg.host_id_for_window(w1), Some(20));

        // Rebind host_id 20 to a new window w2.
        reg.insert(w2, 20);
        assert_eq!(reg.len(), 1);
        assert_eq!(reg.host_id_for_window(w1), None);
        assert_eq!(reg.host_id_for_window(w2), Some(20));
        assert_eq!(reg.window_id_for_host(20), Some(w2));

        reg.clear();
        assert!(reg.is_empty());
    }

    #[test]
    fn build_attributes_applies_title_pos_and_sanitizes_size() {
        let desc = SecondaryWindowDesc {
            host_id: 7,
            window_name: String::from("Inspector"),
            title: String::from("Entity Inspector"),
            logical_pos: Vec2::new(120.0, 80.0),
            logical_size: Vec2::new(420.0, 640.0),
        };
        let attrs = build_secondary_window_attributes(&desc);
        assert_eq!(attrs.title, "Entity Inspector");
        assert_eq!(attrs.inner_size, Some(Size::Logical(LogicalSize::new(420.0, 640.0))));
        assert_eq!(
            attrs.position,
            Some(Position::Logical(LogicalPosition::new(120.0, 80.0)))
        );
        assert!(attrs.resizable);
        assert!(attrs.visible);

        // Empty title falls back to window_name; invalid size & position sanitize cleanly.
        let fallback_desc = SecondaryWindowDesc {
            host_id: 8,
            window_name: String::from("Console"),
            title: String::new(),
            logical_pos: Vec2::new(f32::NAN, 10.0),
            logical_size: Vec2::new(0.0, f32::INFINITY),
        };
        let fallback_attrs = build_secondary_window_attributes(&fallback_desc);
        assert_eq!(fallback_attrs.title, "Console");
        assert_eq!(
            fallback_attrs.inner_size,
            Some(Size::Logical(LogicalSize::new(1.0, DEFAULT_FALLBACK_HEIGHT)))
        );
        assert_eq!(fallback_attrs.position, None);
    }

    #[test]
    fn route_secondary_events_translates_and_filters() {
        let mut reg = SecondaryWindowRegistry::new();
        let wid = WindowId::from(42_u64);
        let unknown = WindowId::from(99_u64);
        reg.insert(wid, 3);

        // Unregistered windows are ignored.
        assert_eq!(
            route_secondary_event(&reg, unknown, &WindowEvent::CloseRequested, 2.0, 1.0),
            None
        );

        // CursorMoved scales by DPI factor.
        assert_eq!(
            route_secondary_event(
                &reg,
                wid,
                &WindowEvent::CursorMoved {
                    device_id: DeviceId::dummy(),
                    position: PhysicalPosition::new(200.0, 100.0),
                },
                2.0,
                1.0,
            ),
            Some(SecondaryWindowEvent::CursorMoved {
                host_id: 3,
                pos: Vec2::new(100.0, 50.0),
            })
        );

        // CursorLeft.
        assert_eq!(
            route_secondary_event(
                &reg,
                wid,
                &WindowEvent::CursorLeft {
                    device_id: DeviceId::dummy(),
                },
                1.0,
                1.0,
            ),
            Some(SecondaryWindowEvent::CursorLeft { host_id: 3 })
        );

        // MouseInput maps button and state; unmapped Other returns None.
        assert_eq!(
            route_secondary_event(
                &reg,
                wid,
                &WindowEvent::MouseInput {
                    device_id: DeviceId::dummy(),
                    state: ElementState::Pressed,
                    button: WinitMouseButton::Right,
                },
                1.0,
                1.0,
            ),
            Some(SecondaryWindowEvent::MouseButton {
                host_id: 3,
                button: MouseButton::Right,
                down: true,
            })
        );
        assert_eq!(
            route_secondary_event(
                &reg,
                wid,
                &WindowEvent::MouseInput {
                    device_id: DeviceId::dummy(),
                    state: ElementState::Pressed,
                    button: WinitMouseButton::Other(7),
                },
                1.0,
                1.0,
            ),
            None
        );

        // MouseWheel line and pixel deltas.
        assert_eq!(
            route_secondary_event(
                &reg,
                wid,
                &WindowEvent::MouseWheel {
                    device_id: DeviceId::dummy(),
                    delta: MouseScrollDelta::LineDelta(1.0, -2.0),
                    phase: TouchPhase::Moved,
                },
                1.0,
                1.5,
            ),
            Some(SecondaryWindowEvent::MouseWheel {
                host_id: 3,
                delta_x: 1.5,
                delta_y: -3.0,
            })
        );
        assert_eq!(
            route_secondary_event(
                &reg,
                wid,
                &WindowEvent::MouseWheel {
                    device_id: DeviceId::dummy(),
                    delta: MouseScrollDelta::PixelDelta(PhysicalPosition::new(128.0, 64.0)),
                    phase: TouchPhase::Moved,
                },
                2.0,
                1.0,
            ),
            Some(SecondaryWindowEvent::MouseWheel {
                host_id: 3,
                delta_x: 2.0,
                delta_y: 1.0,
            })
        );

        // CloseRequested.
        assert_eq!(
            route_secondary_event(&reg, wid, &WindowEvent::CloseRequested, 1.0, 1.0),
            Some(SecondaryWindowEvent::CloseRequested { host_id: 3 })
        );

        // Unrelated event returns None.
        assert_eq!(
            route_secondary_event(&reg, wid, &WindowEvent::Focused(true), 1.0, 1.0),
            None
        );
    }

    #[test]
    fn apply_secondary_event_forwards_input_and_flags_close() {
        let mut ctx = Context::new();
        assert!(!apply_secondary_event(
            &mut ctx,
            SecondaryWindowEvent::CursorMoved {
                host_id: 5,
                pos: Vec2::new(64.0, 32.0),
            }
        ));
        assert!(!apply_secondary_event(
            &mut ctx,
            SecondaryWindowEvent::MouseWheel {
                host_id: 5,
                delta_x: 0.5,
                delta_y: 2.0,
            }
        ));
        assert!(apply_secondary_event(
            &mut ctx,
            SecondaryWindowEvent::CloseRequested { host_id: 5 }
        ));

        ctx.new_frame();
        assert_eq!(ctx.io.mouse_pos, Vec2::new(64.0, 32.0));
        assert_eq!(ctx.io.mouse_wheel_h, 0.5);
        assert_eq!(ctx.io.mouse_wheel, 2.0);
        ctx.end_frame();
    }
}
