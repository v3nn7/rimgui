// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1.91+ clickable hyperlink widgets (`ImGui::TextLink`,
//! `ImGui::TextLinkOpenURL`).
//!
//! Renders text in [`Col::TextLink`] with a crisp baseline underline whose
//! color and optional thickness react to hover, press, and keyboard navigation
//! focus states, switching [`Context::mouse_cursor`] to [`MouseCursor::Hand`]
//! when hovered.
//!
//! Core `rimgui` has zero external dependencies and never spawns OS processes;
//! [`text_link_open_url`] and [`text_link_open_url_ex`] return `true` when
//! activated so host applications can forward the URL to their platform shell
//! opener (or use [`text_link_open_url_with`] with an inline closure).

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::types::{
    ButtonFlags, Col, Color, ItemStatusFlags, MouseCursor, Rect, Vec2, find_rendered_text_end,
};
use crate::widgets::{begin_item_tooltip, button_behavior, end_tooltip, text_unformatted};

const IDLE_UNDERLINE_ALPHA_FACTOR: f32 = 0.65;
const HOVER_BRIGHTEN_FACTOR: f32 = 1.2;

// ---------------------------------------------------------------------------
// Flags & Style
// ---------------------------------------------------------------------------

define_flags! {
    /// Behavior flags controlling hyperlink rendering and URL tooltip display.
    pub struct TextLinkFlags(u32) {
        /// Default hyperlink behavior: always underlined, hand cursor on hover,
        /// and URL tooltip in `text_link_open_url*`.
        const NONE = 0;
        /// Draw the underline only while hovered, held, or keyboard-focused.
        const UNDERLINE_ON_HOVER_ONLY = 1 << 0;
        /// Never draw an underline beneath the link text.
        const NO_UNDERLINE = 1 << 1;
        /// Do not switch `ctx.mouse_cursor` to `MouseCursor::Hand` on hover.
        const NO_HAND_CURSOR = 1 << 2;
        /// Suppress the automatic hover tooltip showing the target URL in
        /// `text_link_open_url*`.
        const NO_URL_TOOLTIP = 1 << 3;
    }
}

/// Optional visual overrides for [`text_link_styled`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TextLinkStyle {
    /// Override idle text color (defaults to `Col::TextLink`).
    pub text_col: Option<u32>,
    /// Override idle underline color (defaults to `Col::TextLink` at 65% alpha).
    pub underline_col: Option<u32>,
    /// Override hovered / keyboard-focused underline color (defaults to
    /// brightened `Col::TextLink`).
    pub hover_underline_col: Option<u32>,
    /// Override text and underline color while pressed and hovered (defaults to
    /// `Col::ButtonActive`).
    pub active_col: Option<u32>,
    /// Underline stroke thickness in pixels when idle.
    pub underline_thickness: f32,
    /// Underline stroke thickness in pixels when hovered, held, or focused.
    pub hover_underline_thickness: f32,
    /// Vertical offset in pixels from each line's top edge.
    /// Negative values automatically use `font_size - 1.0`.
    pub underline_offset_y: f32,
}

impl Default for TextLinkStyle {
    #[inline]
    fn default() -> Self {
        Self {
            text_col: None,
            underline_col: None,
            hover_underline_col: None,
            active_col: None,
            underline_thickness: 1.0,
            hover_underline_thickness: 1.0,
            underline_offset_y: -1.0,
        }
    }
}

impl TextLinkStyle {
    /// Resolves `(text_col, underline_col, underline_thickness)` for the given
    /// interaction state, respecting `ctx.style.alpha` (including disabled dimming).
    pub fn resolve_colors(
        &self,
        ctx: &Context,
        hovered: bool,
        held: bool,
        focused: bool,
    ) -> (u32, u32, f32) {
        let base_col = self
            .text_col
            .unwrap_or_else(|| ctx.get_color_u32(Col::TextLink));
        let is_active = held && hovered;
        let is_highlighted = hovered || held || focused;

        let text_col = if is_active {
            self.active_col
                .unwrap_or_else(|| ctx.get_color_u32(Col::ButtonActive))
        } else if is_highlighted {
            self.text_col
                .unwrap_or_else(|| brighten_rgb(base_col, HOVER_BRIGHTEN_FACTOR))
        } else {
            base_col
        };

        let underline_col = if is_active {
            self.active_col
                .unwrap_or_else(|| ctx.get_color_u32(Col::ButtonActive))
        } else if is_highlighted {
            self.hover_underline_col
                .unwrap_or_else(|| brighten_rgb(base_col, HOVER_BRIGHTEN_FACTOR))
        } else {
            self.underline_col
                .unwrap_or_else(|| scale_alpha(base_col, IDLE_UNDERLINE_ALPHA_FACTOR))
        };

        let thickness = if is_highlighted {
            self.hover_underline_thickness
        } else {
            self.underline_thickness
        };

        (text_col, underline_col, thickness)
    }
}

// ---------------------------------------------------------------------------
// Public hyperlink widgets
// ---------------------------------------------------------------------------

/// Renders a clickable underlined hyperlink widget (`ImGui::TextLink`).
///
/// Returns `true` when clicked (or activated via Enter/Space while focused via
/// keyboard navigation). Supports standard `##` hidden ID suffixes and `###`
/// ID resets.
#[inline]
pub fn text_link(ctx: &mut Context, label: &str) -> bool {
    text_link_ex(ctx, label, TextLinkFlags::NONE, ButtonFlags::NONE)
}

/// Renders a clickable underlined hyperlink with explicit [`TextLinkFlags`]
/// and [`ButtonFlags`].
#[inline]
pub fn text_link_ex(
    ctx: &mut Context,
    label: &str,
    flags: TextLinkFlags,
    button_flags: ButtonFlags,
) -> bool {
    text_link_styled(ctx, label, flags, button_flags, &TextLinkStyle::default())
}

/// Renders a clickable underlined hyperlink with custom color and underline
/// styling overrides.
pub fn text_link_styled(
    ctx: &mut Context,
    label: &str,
    flags: TextLinkFlags,
    button_flags: ButtonFlags,
    style: &TextLinkStyle,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }

    let id = win.get_id_str(label);
    let visible = find_rendered_text_end(label);
    let text_size = ctx.fonts.calc_text_size(visible);
    let pos = win.dc.cursor_pos;
    let bb = Rect::from_pos_size(pos, text_size);

    ctx.item_size(text_size, 0.0);
    if !ctx.item_add(bb, id) {
        return false;
    }

    let (pressed, hovered, held) = button_behavior(ctx, bb, id, button_flags);
    let focused = !ctx.is_disabled()
        && ctx.nav_cursor_visible
        && ctx.nav_id == id
        && ctx.current_window_idx == ctx.nav_window_idx;

    if (hovered || held) && !flags.contains(TextLinkFlags::NO_HAND_CURSOR) {
        ctx.mouse_cursor = MouseCursor::Hand;
    }

    let (text_col, underline_col, underline_thickness) =
        style.resolve_colors(ctx, hovered, held, focused);
    let font_size = ctx.fonts.font_size;
    let dl_idx = ctx.current_window().draw_list_idx;

    // Emit hyperlink text.
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, pos, text_col, visible);

    // Emit per-line underline segment(s) with zero heap allocation.
    let draw_underline = !flags.contains(TextLinkFlags::NO_UNDERLINE)
        && (!flags.contains(TextLinkFlags::UNDERLINE_ON_HOVER_ONLY)
            || hovered
            || held
            || focused)
        && underline_thickness > 0.0;

    if draw_underline && !visible.is_empty() {
        let auto_offset = style.underline_offset_y < 0.0;
        let y_off = if auto_offset {
            (font_size - 1.0).max(0.0)
        } else {
            style.underline_offset_y
        };

        if !visible.contains('\n') {
            if text_size.x > 0.0 {
                let raw_y = pos.y + y_off;
                let line_y = if auto_offset {
                    raw_y.clamp(pos.y, pos.y + font_size)
                } else {
                    raw_y
                }
                .floor();
                ctx.draw_lists[dl_idx].add_line(
                    Vec2::new(pos.x, line_y),
                    Vec2::new(pos.x + text_size.x, line_y),
                    underline_col,
                    underline_thickness,
                );
            }
        } else {
            for (line_idx, line) in visible.split('\n').enumerate() {
                let line = line.strip_suffix('\r').unwrap_or(line);
                if line.is_empty() {
                    continue;
                }
                let line_w = ctx.fonts.calc_text_size(line).x;
                if line_w <= 0.0 {
                    continue;
                }
                let line_top = pos.y + line_idx as f32 * font_size;
                let raw_y = line_top + y_off;
                let line_y = if auto_offset {
                    raw_y.clamp(line_top, line_top + font_size)
                } else {
                    raw_y
                }
                .floor();
                ctx.draw_lists[dl_idx].add_line(
                    Vec2::new(pos.x, line_y),
                    Vec2::new(pos.x + line_w, line_y),
                    underline_col,
                    underline_thickness,
                );
            }
        }
    }

    pressed
}

/// Renders a clickable hyperlink that displays `url` in a hover tooltip
/// (`ImGui::TextLinkOpenURL`).
///
/// When `url` is `None`, the visible portion of `label` (before any `##` suffix)
/// is used as the URL. Returns `true` when activated so the caller can open the
/// URL using its platform backend.
#[inline]
pub fn text_link_open_url(ctx: &mut Context, label: &str, url: Option<&str>) -> bool {
    text_link_open_url_ex(ctx, label, url, TextLinkFlags::NONE)
}

/// Renders a clickable URL hyperlink with explicit [`TextLinkFlags`].
///
/// Preserves `ctx.last_item_data` for the link even when the hover URL tooltip
/// is displayed so callers can chain `ctx.is_item_hovered(...)` or context
/// menus immediately afterward.
pub fn text_link_open_url_ex(
    ctx: &mut Context,
    label: &str,
    url: Option<&str>,
    flags: TextLinkFlags,
) -> bool {
    if ctx.current_window().skip_items {
        return false;
    }

    let id = ctx.get_id_str(label);
    let pressed = text_link_ex(ctx, label, flags, ButtonFlags::NONE);
    let resolved_url = url.unwrap_or_else(|| find_rendered_text_end(label));

    if ctx.last_item_data.id == id
        && ctx.last_item_data.status_flags.contains(ItemStatusFlags::VISIBLE)
        && !flags.contains(TextLinkFlags::NO_URL_TOOLTIP)
        && !resolved_url.is_empty()
    {
        let saved_item = ctx.last_item_data;
        if begin_item_tooltip(ctx) {
            text_unformatted(ctx, resolved_url);
            end_tooltip(ctx);
        }
        ctx.last_item_data = saved_item;
    }

    pressed
}

/// Convenience wrapper around [`text_link_open_url_ex`] that invokes `on_open`
/// with the resolved URL when activated.
#[inline]
pub fn text_link_open_url_with(
    ctx: &mut Context,
    label: &str,
    url: Option<&str>,
    flags: TextLinkFlags,
    on_open: impl FnOnce(&str),
) -> bool {
    let pressed = text_link_open_url_ex(ctx, label, url, flags);
    if pressed {
        let resolved_url = url.unwrap_or_else(|| find_rendered_text_end(label));
        on_open(resolved_url);
    }
    pressed
}

// ---------------------------------------------------------------------------
// Internal color helpers
// ---------------------------------------------------------------------------

#[inline]
fn scale_alpha(col: u32, factor: f32) -> u32 {
    let c = Color::from_u32(col);
    let a = (c.a() as f32 * factor).round().clamp(0.0, 255.0) as u8;
    c.with_alpha(a).to_u32()
}

#[inline]
fn brighten_rgb(col: u32, factor: f32) -> u32 {
    let c = Color::from_u32(col);
    let r = (c.r() as f32 * factor).round().clamp(0.0, 255.0) as u8;
    let g = (c.g() as f32 * factor).round().clamp(0.0, 255.0) as u8;
    let b = (c.b() as f32 * factor).round().clamp(0.0, 255.0) as u8;
    Color::from_rgba(r, g, b, c.a()).to_u32()
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, HoveredFlags, Key, MouseButton, Vec4};

    fn setup_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx
    }

    fn begin_test_win(ctx: &mut Context) {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 240.0), Cond::ALWAYS);
        ctx.begin("LinkWin");
    }

    #[test]
    fn text_link_hover_changes_cursor_and_underline_color() {
        let mut ctx = setup_ctx();
        let base_col = ctx.get_color_u32(Col::TextLink);
        let expected_idle = scale_alpha(base_col, IDLE_UNDERLINE_ALPHA_FACTOR);
        let expected_hover = brighten_rgb(base_col, HOVER_BRIGHTEN_FACTOR);
        assert_ne!(expected_idle, expected_hover);

        // Frame 1: idle state.
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "RimGui Docs"));
        let rect = ctx.last_item_data.rect;
        let dl_idx = ctx.current_window().draw_list_idx;
        let has_idle_col = ctx.draw_lists[dl_idx]
            .vtx_buffer
            .iter()
            .any(|v| v.col == expected_idle);
        assert!(has_idle_col, "expected idle underline color vertices");
        assert_eq!(ctx.mouse_cursor, MouseCursor::Arrow);
        ctx.end();
        ctx.render();

        // Frame 2: hover over the link.
        let center = rect.center();
        ctx.add_mouse_pos_event(center.x, center.y);
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "RimGui Docs"));
        assert!(ctx.is_item_hovered(HoveredFlags::NONE));
        assert_eq!(ctx.mouse_cursor, MouseCursor::Hand);
        let has_hover_col = ctx.draw_lists[dl_idx]
            .vtx_buffer
            .iter()
            .any(|v| v.col == expected_hover);
        assert!(has_hover_col, "expected hover underline color vertices");
        ctx.end();
        ctx.render();
    }

    #[test]
    fn text_link_click_release_and_active_color() {
        let mut ctx = setup_ctx();
        let active_col = ctx.get_color_u32(Col::ButtonActive);

        // Frame 1: establish bounds.
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "Click Me"));
        let center = ctx.last_item_data.rect.center();
        let dl_idx = ctx.current_window().draw_list_idx;
        ctx.end();
        ctx.render();

        // Frame 2: mouse down -> held, active color, not yet pressed.
        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "Click Me"));
        assert!(ctx.is_item_active());
        assert!(
            ctx.draw_lists[dl_idx]
                .vtx_buffer
                .iter()
                .any(|v| v.col == active_col)
        );
        ctx.end();
        ctx.render();

        // Frame 3: mouse up while hovered -> fires pressed == true once.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        begin_test_win(&mut ctx);
        assert!(text_link(&mut ctx, "Click Me"));
        ctx.end();
        ctx.render();

        // Frame 4: stays false without another click.
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "Click Me"));
        ctx.end();
        ctx.render();
    }

    #[test]
    fn text_link_release_outside_does_not_fire() {
        let mut ctx = setup_ctx();

        begin_test_win(&mut ctx);
        text_link(&mut ctx, "Cancel Link");
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "Cancel Link"));
        ctx.end();
        ctx.render();

        // Move off item before releasing.
        ctx.add_mouse_pos_event(center.x + 200.0, center.y + 100.0);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "Cancel Link"));
        ctx.end();
        ctx.render();
    }

    #[test]
    fn text_link_flags_control_underline_and_cursor() {
        let mut ctx = setup_ctx();
        let base_col = ctx.get_color_u32(Col::TextLink);
        let idle_col = scale_alpha(base_col, IDLE_UNDERLINE_ALPHA_FACTOR);
        let hover_col = brighten_rgb(base_col, HOVER_BRIGHTEN_FACTOR);

        // Idle with UNDERLINE_ON_HOVER_ONLY emits no underline vertices.
        begin_test_win(&mut ctx);
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        text_link_ex(
            &mut ctx,
            "Hover Only",
            TextLinkFlags::UNDERLINE_ON_HOVER_ONLY | TextLinkFlags::NO_HAND_CURSOR,
            ButtonFlags::NONE,
        );
        let rect = ctx.last_item_data.rect;
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer.len(), vtx_before);
        ctx.end();
        ctx.render();

        // Hovered with UNDERLINE_ON_HOVER_ONLY | NO_HAND_CURSOR draws underline, keeps Arrow cursor.
        let center = rect.center();
        ctx.add_mouse_pos_event(center.x, center.y);
        begin_test_win(&mut ctx);
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        text_link_ex(
            &mut ctx,
            "Hover Only",
            TextLinkFlags::UNDERLINE_ON_HOVER_ONLY | TextLinkFlags::NO_HAND_CURSOR,
            ButtonFlags::NONE,
        );
        assert!(ctx.draw_lists[dl_idx].vtx_buffer.len() > vtx_before);
        assert!(
            ctx.draw_lists[dl_idx]
                .vtx_buffer
                .iter()
                .any(|v| v.col == hover_col)
        );
        assert!(
            !ctx.draw_lists[dl_idx]
                .vtx_buffer
                .iter()
                .any(|v| v.col == idle_col)
        );
        assert_eq!(ctx.mouse_cursor, MouseCursor::Arrow);
        ctx.end();
        ctx.render();

        // NO_UNDERLINE suppresses underline even when hovered.
        begin_test_win(&mut ctx);
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        text_link_ex(
            &mut ctx,
            "Hover Only",
            TextLinkFlags::NO_UNDERLINE,
            ButtonFlags::NONE,
        );
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer.len(), vtx_before);
        ctx.end();
        ctx.render();
    }

    #[test]
    fn text_link_multiline_and_empty_label_edges() {
        let mut ctx = setup_ctx();

        // Empty / ID-only label emits no underline vertices.
        begin_test_win(&mut ctx);
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        assert!(!text_link(&mut ctx, "##OnlyId"));
        assert_eq!(ctx.draw_lists[dl_idx].vtx_buffer.len(), vtx_before);

        // Two non-empty lines with an empty CRLF line in between emit two separate underlines.
        let vtx_before_ml = ctx.draw_lists[dl_idx].vtx_buffer.len();
        assert!(!text_link(&mut ctx, "Line One\r\n\r\nLine Three"));
        let added = ctx.draw_lists[dl_idx].vtx_buffer.len() - vtx_before_ml;
        // One AA 1px horizontal line = 2 points * 3 vertices = 6 vertices; two lines = 12.
        assert_eq!(added, 12);
        assert_eq!(ctx.last_item_data.rect.height(), ctx.fonts.font_size * 3.0);
        ctx.end();
        ctx.render();
    }

    #[test]
    fn text_link_id_hiding_and_triple_hash_reset() {
        let mut ctx = setup_ctx();
        begin_test_win(&mut ctx);

        text_link(&mut ctx, "Docs##first");
        let id_a = ctx.last_item_data.id;
        let w_a = ctx.last_item_data.rect.width();

        text_link(&mut ctx, "Docs##second");
        let id_b = ctx.last_item_data.id;
        let w_b = ctx.last_item_data.rect.width();
        assert_ne!(id_a, id_b);
        assert_eq!(w_a, w_b);
        assert!((w_a - ctx.fonts.calc_text_size("Docs").x).abs() < 1e-4);

        text_link(&mut ctx, "Label A###Shared");
        let id_c = ctx.last_item_data.id;
        text_link(&mut ctx, "Label B###Shared");
        let id_d = ctx.last_item_data.id;
        assert_eq!(id_c, id_d);

        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn text_link_open_url_tooltip_and_callback_preserve_last_item() {
        let mut ctx = setup_ctx();
        let mut opened: Option<String> = None;

        // Frame 1: layout.
        begin_test_win(&mut ctx);
        let fired = text_link_open_url_with(
            &mut ctx,
            "Project##repo",
            Some("https://example.org/rimgui"),
            TextLinkFlags::NONE,
            |u| opened = Some(u.to_owned()),
        );
        assert!(!fired);
        let link_id = ctx.last_item_data.id;
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 2: hover shows tooltip window while keeping last_item_data == link_id.
        ctx.add_mouse_pos_event(center.x, center.y);
        begin_test_win(&mut ctx);
        text_link_open_url(&mut ctx, "Project##repo", Some("https://example.org/rimgui"));
        assert_eq!(ctx.last_item_data.id, link_id);
        assert!(ctx.is_item_hovered(HoveredFlags::NONE));
        assert!(ctx.find_window_by_name("##Tooltip_00").is_some());
        ctx.end();
        ctx.render();

        // Frame 3: layout fallback URL link (where url == None uses visible label).
        begin_test_win(&mut ctx);
        assert!(!text_link_open_url_with(
            &mut ctx,
            "https://example.org",
            None,
            TextLinkFlags::NO_URL_TOOLTIP,
            |u| opened = Some(u.to_owned()),
        ));
        let fb_center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 4: press on fallback URL link.
        ctx.add_mouse_pos_event(fb_center.x, fb_center.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_test_win(&mut ctx);
        assert!(!text_link_open_url_with(
            &mut ctx,
            "https://example.org",
            None,
            TextLinkFlags::NO_URL_TOOLTIP,
            |u| opened = Some(u.to_owned()),
        ));
        ctx.end();
        ctx.render();

        // Frame 5: release invokes callback with resolved fallback URL.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        begin_test_win(&mut ctx);
        assert!(text_link_open_url_with(
            &mut ctx,
            "https://example.org",
            None,
            TextLinkFlags::NO_URL_TOOLTIP,
            |u| opened = Some(u.to_owned()),
        ));
        ctx.end();
        ctx.render();
        assert_eq!(opened.as_deref(), Some("https://example.org"));
    }

    #[test]
    fn text_link_keyboard_nav_and_disabled_behavior() {
        let mut ctx = setup_ctx();

        // Warm up focus.
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "Nav Link"));
        ctx.end();
        ctx.end_frame();

        // Tab focuses the link.
        ctx.add_key_event(Key::Tab, true);
        begin_test_win(&mut ctx);
        assert!(!text_link(&mut ctx, "Nav Link"));
        assert!(ctx.is_item_focused());
        ctx.end();
        ctx.end_frame();

        // Enter activates the focused link.
        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::Enter, true);
        begin_test_win(&mut ctx);
        assert!(text_link(&mut ctx, "Nav Link"));
        ctx.end();
        ctx.end_frame();

        // Disabled scope blocks interaction, cursor change, and dims color.
        ctx.add_key_event(Key::Enter, false);
        let full_alpha_col = ctx.get_color_u32(Col::TextLink);
        ctx.add_mouse_pos_event(25.0, 40.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_test_win(&mut ctx);
        ctx.begin_disabled(true);
        assert!(!text_link(&mut ctx, "Disabled Link"));
        assert!(!ctx.is_item_hovered(HoveredFlags::NONE));
        assert_eq!(ctx.mouse_cursor, MouseCursor::Arrow);
        let (dim_text, dim_ul, _) =
            TextLinkStyle::default().resolve_colors(&ctx, false, false, false);
        assert!(Color::from_u32(dim_text).a() < Color::from_u32(full_alpha_col).a());
        assert!(Color::from_u32(dim_ul).a() < Color::from_u32(dim_text).a());
        ctx.end_disabled();
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn text_link_styled_overrides_and_push_style_color() {
        let mut ctx = setup_ctx();
        let custom_idle = Color::from_rgba(10, 200, 120, 255).to_u32();
        let custom_hover = Color::from_rgba(255, 220, 0, 255).to_u32();
        let custom_active = Color::from_rgba(255, 40, 40, 255).to_u32();
        let style = TextLinkStyle {
            text_col: Some(custom_idle),
            underline_col: Some(custom_idle),
            hover_underline_col: Some(custom_hover),
            active_col: Some(custom_active),
            underline_thickness: 1.0,
            hover_underline_thickness: 2.0,
            underline_offset_y: 12.0,
        };

        assert_eq!(
            style.resolve_colors(&ctx, false, false, false),
            (custom_idle, custom_idle, 1.0)
        );
        assert_eq!(
            style.resolve_colors(&ctx, true, false, false),
            (custom_idle, custom_hover, 2.0)
        );
        assert_eq!(
            style.resolve_colors(&ctx, true, true, false),
            (custom_active, custom_active, 2.0)
        );

        // PushStyleColor(Col::TextLink, ...) flows through default TextLinkStyle.
        let green = Vec4::new(0.0, 1.0, 0.0, 1.0);
        ctx.push_style_color(Col::TextLink, green);
        let (tc, _, _) = TextLinkStyle::default().resolve_colors(&ctx, false, false, false);
        assert_eq!(tc, Color::from_vec4(green).to_u32());
        ctx.pop_style_color(1);
    }

    #[test]
    fn text_link_open_url_respects_skip_items() {
        let mut ctx = setup_ctx();
        begin_test_win(&mut ctx);
        ctx.current_window_mut().skip_items = true;
        assert!(!text_link(&mut ctx, "Skipped"));
        assert!(!text_link_open_url(&mut ctx, "Skipped", Some("https://example.com")));
        ctx.end();
        ctx.end_frame();
    }
}
