// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Game-engine editor toolbar with transport controls, gizmo mode toggles,
//! coordinate space / snap controls, time scale, viewport overlays, and UI scale.
//!
//! Uses only `rimgui::widgets` and `DrawList` accent indicators with zero heap
//! allocations per frame and no `unsafe`, global statics, or `Rc<RefCell<_>>`.

use crate::context::Context;
use crate::types::{
    Col, Color, Cond, DrawFlags, HoveredFlags, StyleVar, Vec2, Vec4, WindowFlags, im_col32,
};
use crate::widgets::{button_ex, drag_float, set_tooltip, text_disabled};

/// Minimum allowed snap increment.
pub const MIN_SNAP_VALUE: f32 = 0.05;
/// Maximum allowed snap increment.
pub const MAX_SNAP_VALUE: f32 = 100.0;
/// Minimum allowed simulation time scale.
pub const MIN_TIME_SCALE: f32 = 0.0;
/// Maximum allowed simulation time scale.
pub const MAX_TIME_SCALE: f32 = 4.0;
/// Minimum allowed editor UI scale multiplier.
pub const MIN_UI_SCALE: f32 = 0.75;
/// Maximum allowed editor UI scale multiplier.
pub const MAX_UI_SCALE: f32 = 2.0;
/// Recommended height in logical pixels for a docked top editor toolbar.
pub const DEFAULT_TOOLBAR_HEIGHT: f32 = 38.0;

// Accent palette for DrawList indicators.
const ACCENT_EDIT: u32 = im_col32(140, 152, 168, 255);
const ACCENT_PLAY: u32 = im_col32(72, 199, 116, 255);
const ACCENT_PAUSE: u32 = im_col32(240, 180, 64, 255);
const ACCENT_STOP: u32 = im_col32(224, 92, 92, 255);
const ACCENT_TRANSLATE: u32 = im_col32(78, 168, 240, 255);
const ACCENT_ROTATE: u32 = im_col32(240, 152, 72, 255);
const ACCENT_SCALE: u32 = im_col32(168, 128, 240, 255);
const ACCENT_TOGGLE: u32 = im_col32(86, 182, 194, 255);
const ICON_DIM: u32 = im_col32(130, 138, 148, 180);
const ICON_BRIGHT: u32 = im_col32(236, 240, 244, 255);

/// Simulation play mode displayed and controlled by the editor toolbar.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PlayState {
    #[default]
    Edit,
    Playing,
    Paused,
}

impl PlayState {
    #[inline]
    pub const fn is_edit(self) -> bool {
        matches!(self, Self::Edit)
    }

    #[inline]
    pub const fn is_playing(self) -> bool {
        matches!(self, Self::Playing)
    }

    #[inline]
    pub const fn is_paused(self) -> bool {
        matches!(self, Self::Paused)
    }

    /// Returns `true` when in simulation mode (`Playing` or `Paused`).
    #[inline]
    pub const fn is_active(self) -> bool {
        !self.is_edit()
    }

    /// Short uppercase status badge text.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Edit => "EDIT",
            Self::Playing => "PLAYING",
            Self::Paused => "PAUSED",
        }
    }

    /// Packed RGBA8 accent color representing this state.
    #[inline]
    pub const fn accent_color(self) -> u32 {
        match self {
            Self::Edit => ACCENT_EDIT,
            Self::Playing => ACCENT_PLAY,
            Self::Paused => ACCENT_PAUSE,
        }
    }
}

/// Active viewport transform gizmo tool.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GizmoMode {
    #[default]
    Translate,
    Rotate,
    Scale,
}

impl GizmoMode {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Translate => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }

    #[inline]
    pub const fn accent_color(self) -> u32 {
        match self {
            Self::Translate => ACCENT_TRANSLATE,
            Self::Rotate => ACCENT_ROTATE,
            Self::Scale => ACCENT_SCALE,
        }
    }
}

/// Persistent state for [`draw_editor_toolbar`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EditorToolbarState {
    pub play_state: PlayState,
    pub gizmo_mode: GizmoMode,
    pub local_space: bool,
    pub snap_enabled: bool,
    pub snap_value: f32,
    pub time_scale: f32,
    pub show_grid: bool,
    pub show_stats: bool,
    pub ui_scale: f32,
}

impl Default for EditorToolbarState {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorToolbarState {
    /// Creates a new toolbar state with editor defaults.
    #[inline]
    pub const fn new() -> Self {
        Self {
            play_state: PlayState::Edit,
            gizmo_mode: GizmoMode::Translate,
            local_space: false,
            snap_enabled: false,
            snap_value: 0.5,
            time_scale: 1.0,
            show_grid: true,
            show_stats: false,
            ui_scale: 1.0,
        }
    }

    /// Transitions `Edit` or `Paused` into `Playing`. Returns `true` if state changed.
    #[inline]
    pub fn play(&mut self) -> bool {
        if self.play_state == PlayState::Playing {
            return false;
        }
        self.play_state = PlayState::Playing;
        true
    }

    /// Toggles between `Playing` and `Paused`. Ignored while in `Edit`.
    /// Returns `true` if state changed.
    #[inline]
    pub fn toggle_pause(&mut self) -> bool {
        match self.play_state {
            PlayState::Edit => false,
            PlayState::Playing => {
                self.play_state = PlayState::Paused;
                true
            }
            PlayState::Paused => {
                self.play_state = PlayState::Playing;
                true
            }
        }
    }

    /// Stops simulation and returns to `Edit`. Returns `true` if state changed.
    #[inline]
    pub fn stop(&mut self) -> bool {
        if self.play_state == PlayState::Edit {
            return false;
        }
        self.play_state = PlayState::Edit;
        true
    }

    /// Requests a single simulation frame step. Transitions `Playing` to `Paused`,
    /// stays `Paused` if already paused, and is ignored in `Edit`.
    /// Returns `true` if a step should execute.
    #[inline]
    pub fn step_frame(&mut self) -> bool {
        match self.play_state {
            PlayState::Edit => false,
            PlayState::Playing => {
                self.play_state = PlayState::Paused;
                true
            }
            PlayState::Paused => true,
        }
    }

    /// Applies a [`ToolbarAction`] to this state with range clamping.
    /// Returns `true` if the action mutated state or requested a step.
    pub fn apply_action(&mut self, action: ToolbarAction) -> bool {
        match action {
            ToolbarAction::Play => self.play(),
            ToolbarAction::Pause => self.toggle_pause(),
            ToolbarAction::Stop => self.stop(),
            ToolbarAction::StepFrame => self.step_frame(),
            ToolbarAction::SetGizmoMode(mode) => {
                if self.gizmo_mode == mode {
                    return false;
                }
                self.gizmo_mode = mode;
                true
            }
            ToolbarAction::ToggleSpace => {
                self.local_space = !self.local_space;
                true
            }
            ToolbarAction::ToggleSnap => {
                self.snap_enabled = !self.snap_enabled;
                true
            }
            ToolbarAction::SetSnapValue(v) => {
                let clamped = v.clamp(MIN_SNAP_VALUE, MAX_SNAP_VALUE);
                if (self.snap_value - clamped).abs() <= f32::EPSILON {
                    return false;
                }
                self.snap_value = clamped;
                true
            }
            ToolbarAction::SetTimeScale(v) => {
                let clamped = v.clamp(MIN_TIME_SCALE, MAX_TIME_SCALE);
                if (self.time_scale - clamped).abs() <= f32::EPSILON {
                    return false;
                }
                self.time_scale = clamped;
                true
            }
            ToolbarAction::ToggleGrid => {
                self.show_grid = !self.show_grid;
                true
            }
            ToolbarAction::ToggleStats => {
                self.show_stats = !self.show_stats;
                true
            }
            ToolbarAction::SetUiScale(v) => {
                let clamped = v.clamp(MIN_UI_SCALE, MAX_UI_SCALE);
                if (self.ui_scale - clamped).abs() <= f32::EPSILON {
                    return false;
                }
                self.ui_scale = clamped;
                true
            }
        }
    }
}

/// High-level action emitted when the user interacts with [`draw_editor_toolbar`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ToolbarAction {
    Play,
    Pause,
    Stop,
    StepFrame,
    SetGizmoMode(GizmoMode),
    ToggleSpace,
    ToggleSnap,
    SetSnapValue(f32),
    SetTimeScale(f32),
    ToggleGrid,
    ToggleStats,
    SetUiScale(f32),
}

/// Renders the game-engine editor toolbar and applies any triggered action to `state`.
///
/// If called outside any open window (`ctx.current_window_stack.is_empty()`), this
/// function opens a docked full-width top window (`DEFAULT_TOOLBAR_HEIGHT` tall)
/// and closes it automatically. If called inside an existing window, it renders
/// inline into the current window.
///
/// Returns the first [`ToolbarAction`] emitted this frame, if any.
pub fn draw_editor_toolbar(
    ctx: &mut Context,
    state: &mut EditorToolbarState,
) -> Option<ToolbarAction> {
    let owns_window = ctx.current_window_stack.is_empty();
    let mut visible = true;

    if owns_window {
        let bar_w = ctx.io.display_size.x.max(320.0);
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(bar_w, DEFAULT_TOOLBAR_HEIGHT), Cond::ALWAYS);
        ctx.push_style_var_vec2(StyleVar::WindowPadding, Vec2::new(10.0, 6.0));
        ctx.push_style_var_float(StyleVar::WindowRounding, 0.0);
        let flags = WindowFlags::NO_TITLE_BAR
            | WindowFlags::NO_RESIZE
            | WindowFlags::NO_MOVE
            | WindowFlags::NO_SCROLLBAR
            | WindowFlags::NO_COLLAPSE
            | WindowFlags::NO_SAVED_SETTINGS
            | WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS;
        visible = ctx.begin_ex("##editor_toolbar", None, flags);
        ctx.pop_style_var(2);
    }

    let action = if visible {
        draw_toolbar_contents(ctx, state)
    } else {
        None
    };

    if owns_window {
        if visible {
            draw_toolbar_bottom_accent(ctx, state.play_state.accent_color());
        }
        ctx.end();
    }

    action
}

fn draw_toolbar_contents(
    ctx: &mut Context,
    state: &mut EditorToolbarState,
) -> Option<ToolbarAction> {
    if ctx.current_window().skip_items {
        return None;
    }

    let mut action: Option<ToolbarAction> = None;
    let btn_h = ctx.get_frame_height().max(22.0);
    let item_spacing_y = 0.0;

    ctx.push_style_var_vec2(StyleVar::ItemSpacing, Vec2::new(4.0, item_spacing_y));

    // --- Play state badge ---
    draw_status_badge(ctx, state.play_state, btn_h);
    ctx.same_line_ex(0.0, 8.0);
    draw_vertical_divider(ctx, btn_h);
    ctx.same_line_ex(0.0, 8.0);

    // --- Transport controls (Play / Pause / Stop / Step) ---
    let play_active = state.play_state == PlayState::Playing;
    let pause_active = state.play_state == PlayState::Paused;
    let is_edit = state.play_state == PlayState::Edit;

    let play_tip = match state.play_state {
        PlayState::Edit => "Play simulation",
        PlayState::Playing => "Playing",
        PlayState::Paused => "Resume simulation",
    };
    if draw_transport_button(ctx, "##tb_play", Vec2::new(28.0, btn_h), play_active, ACCENT_PLAY, TransportIcon::Play, play_tip)
        && state.play()
        && action.is_none()
    {
        action = Some(ToolbarAction::Play);
    }
    ctx.same_line();

    ctx.begin_disabled(is_edit);
    let pause_tip = if pause_active {
        "Resume simulation"
    } else {
        "Pause simulation"
    };
    if draw_transport_button(ctx, "##tb_pause", Vec2::new(28.0, btn_h), pause_active, ACCENT_PAUSE, TransportIcon::Pause, pause_tip)
        && state.toggle_pause()
        && action.is_none()
    {
        action = Some(ToolbarAction::Pause);
    }
    ctx.same_line();

    if draw_transport_button(ctx, "##tb_stop", Vec2::new(28.0, btn_h), false, ACCENT_STOP, TransportIcon::Stop, "Stop simulation")
        && state.stop()
        && action.is_none()
    {
        action = Some(ToolbarAction::Stop);
    }
    ctx.same_line();

    if draw_transport_button(ctx, "##tb_step", Vec2::new(28.0, btn_h), false, ACCENT_PLAY, TransportIcon::Step, "Step one frame")
        && state.step_frame()
        && action.is_none()
    {
        action = Some(ToolbarAction::StepFrame);
    }
    ctx.end_disabled();

    ctx.same_line_ex(0.0, 8.0);
    draw_vertical_divider(ctx, btn_h);
    ctx.same_line_ex(0.0, 8.0);

    // --- Gizmo mode toggles (Translate / Rotate / Scale) ---
    for (idx, mode) in [GizmoMode::Translate, GizmoMode::Rotate, GizmoMode::Scale]
        .into_iter()
        .enumerate()
    {
        if idx > 0 {
            ctx.same_line();
        }
        let active = state.gizmo_mode == mode;
        let id = match mode {
            GizmoMode::Translate => "Move##tb_gizmo_t",
            GizmoMode::Rotate => "Rotate##tb_gizmo_r",
            GizmoMode::Scale => "Scale##tb_gizmo_s",
        };
        if draw_toggle_button(ctx, id, Vec2::new(0.0, btn_h), active, mode.accent_color())
            && !active
        {
            state.gizmo_mode = mode;
            if action.is_none() {
                action = Some(ToolbarAction::SetGizmoMode(mode));
            }
        }
    }

    ctx.same_line_ex(0.0, 8.0);
    draw_vertical_divider(ctx, btn_h);
    ctx.same_line_ex(0.0, 8.0);

    // --- Coordinate space toggle ---
    let space_label = if state.local_space {
        "Local##tb_space"
    } else {
        "World##tb_space"
    };
    if draw_toggle_button(ctx, space_label, Vec2::new(54.0, btn_h), state.local_space, ACCENT_TOGGLE) {
        state.local_space = !state.local_space;
        if action.is_none() {
            action = Some(ToolbarAction::ToggleSpace);
        }
    }
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "Toggle gizmo coordinate space (World / Local)");
    }

    ctx.same_line_ex(0.0, 8.0);

    // --- Snap toggle + value ---
    if draw_toggle_button(ctx, "Snap##tb_snap", Vec2::new(0.0, btn_h), state.snap_enabled, ACCENT_TOGGLE) {
        state.snap_enabled = !state.snap_enabled;
        if action.is_none() {
            action = Some(ToolbarAction::ToggleSnap);
        }
    }
    ctx.same_line();
    ctx.set_next_item_width(54.0);
    let mut snap_val = state.snap_value;
    if drag_float(ctx, "##tb_snap_val", &mut snap_val, 0.05, MIN_SNAP_VALUE, MAX_SNAP_VALUE) {
        let clamped = snap_val.clamp(MIN_SNAP_VALUE, MAX_SNAP_VALUE);
        if (state.snap_value - clamped).abs() > f32::EPSILON {
            state.snap_value = clamped;
            if action.is_none() {
                action = Some(ToolbarAction::SetSnapValue(clamped));
            }
        }
    }
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "Grid snap increment");
    }

    ctx.same_line_ex(0.0, 8.0);
    draw_vertical_divider(ctx, btn_h);
    ctx.same_line_ex(0.0, 8.0);

    // --- Time scale ---
    text_disabled(ctx, "Speed");
    ctx.same_line_ex(0.0, 4.0);
    ctx.set_next_item_width(54.0);
    let mut time_scale = state.time_scale;
    if drag_float(ctx, "##tb_time_scale", &mut time_scale, 0.02, MIN_TIME_SCALE, MAX_TIME_SCALE) {
        let clamped = time_scale.clamp(MIN_TIME_SCALE, MAX_TIME_SCALE);
        if (state.time_scale - clamped).abs() > f32::EPSILON {
            state.time_scale = clamped;
            if action.is_none() {
                action = Some(ToolbarAction::SetTimeScale(clamped));
            }
        }
    }
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "Simulation time scale multiplier");
    }

    ctx.same_line_ex(0.0, 8.0);
    draw_vertical_divider(ctx, btn_h);
    ctx.same_line_ex(0.0, 8.0);

    // --- Viewport toggles (Grid / Stats) ---
    if draw_toggle_button(ctx, "Grid##tb_grid", Vec2::new(0.0, btn_h), state.show_grid, ACCENT_TOGGLE) {
        state.show_grid = !state.show_grid;
        if action.is_none() {
            action = Some(ToolbarAction::ToggleGrid);
        }
    }
    ctx.same_line();
    if draw_toggle_button(ctx, "Stats##tb_stats", Vec2::new(0.0, btn_h), state.show_stats, ACCENT_TOGGLE) {
        state.show_stats = !state.show_stats;
        if action.is_none() {
            action = Some(ToolbarAction::ToggleStats);
        }
    }

    ctx.same_line_ex(0.0, 8.0);
    draw_vertical_divider(ctx, btn_h);
    ctx.same_line_ex(0.0, 8.0);

    // --- UI scale ---
    text_disabled(ctx, "UI");
    ctx.same_line_ex(0.0, 4.0);
    ctx.set_next_item_width(54.0);
    let mut ui_scale = state.ui_scale;
    if drag_float(ctx, "##tb_ui_scale", &mut ui_scale, 0.01, MIN_UI_SCALE, MAX_UI_SCALE) {
        let clamped = ui_scale.clamp(MIN_UI_SCALE, MAX_UI_SCALE);
        if (state.ui_scale - clamped).abs() > f32::EPSILON {
            state.ui_scale = clamped;
            if action.is_none() {
                action = Some(ToolbarAction::SetUiScale(clamped));
            }
        }
    }
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "Editor UI scale multiplier");
    }

    ctx.pop_style_var(1);
    action
}

#[derive(Copy, Clone)]
enum TransportIcon {
    Play,
    Pause,
    Stop,
    Step,
}

fn draw_status_badge(ctx: &mut Context, play_state: PlayState, height: f32) {
    let start = ctx.get_cursor_screen_pos();
    let dot_r = 4.0;
    let gap = 5.0;
    let label = play_state.label();
    let text_w = ctx.fonts.calc_text_size(label).x;
    let badge_w = dot_r * 2.0 + 4.0 + gap + text_w.max(54.0);
    let accent = play_state.accent_color();
    let center = Vec2::new(start.x + dot_r + 2.0, start.y + height * 0.5);
    let text_pos = Vec2::new(
        start.x + dot_r * 2.0 + 4.0 + gap,
        (start.y + (height - ctx.fonts.font_size) * 0.5).floor(),
    );
    let dl_idx = ctx.current_window().draw_list_idx;
    ctx.draw_lists[dl_idx].add_circle_filled(center, dot_r, accent);
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, text_pos, accent, label);
    ctx.dummy(Vec2::new(badge_w, height));
}

fn draw_vertical_divider(ctx: &mut Context, height: f32) {
    let pos = ctx.get_cursor_screen_pos();
    let x = (pos.x + 1.0).floor();
    let pad = 3.0;
    let col = ctx.get_color_u32(Col::Separator);
    ctx.current_draw_list_mut().add_line(
        Vec2::new(x, pos.y + pad),
        Vec2::new(x, pos.y + (height - pad).max(pad)),
        col,
        1.0,
    );
    ctx.dummy(Vec2::new(2.0, height));
}

fn draw_toolbar_bottom_accent(ctx: &mut Context, accent_col: u32) {
    let win = ctx.current_window();
    let min_x = win.pos.x;
    let max_x = win.pos.x + win.size.x;
    let max_y = win.pos.y + win.size.y;
    let border_col = ctx.get_color_u32(Col::Border);
    let dl = ctx.current_draw_list_mut();
    dl.add_line(
        Vec2::new(min_x, max_y - 1.0),
        Vec2::new(max_x, max_y - 1.0),
        border_col,
        1.0,
    );
    let bar_col = Color::from_u32(accent_col).to_vec4();
    let bar_u32 = Color::from_vec4(Vec4::new(bar_col.x, bar_col.y, bar_col.z, 0.85)).to_u32();
    dl.add_rect_filled(Vec2::new(min_x, max_y - 2.0), Vec2::new(max_x, max_y), bar_u32);
}

fn push_active_button_colors(ctx: &mut Context, active: bool, accent_col: u32) {
    if !active {
        return;
    }
    let a = Color::from_u32(accent_col).to_vec4();
    let base = ctx.style.color(Col::Button);
    let blend = |t: f32| {
        Vec4::new(
            base.x + (a.x - base.x) * t,
            base.y + (a.y - base.y) * t,
            base.z + (a.z - base.z) * t,
            1.0,
        )
    };
    ctx.push_style_color(Col::Button, blend(0.32));
    ctx.push_style_color(Col::ButtonHovered, blend(0.46));
    ctx.push_style_color(Col::ButtonActive, blend(0.60));
}

fn draw_button_accent_bar(ctx: &mut Context, accent_col: u32) {
    let bb_min = ctx.get_item_rect_min();
    let bb_max = ctx.get_item_rect_max();
    let inset = 3.0;
    ctx.current_draw_list_mut().add_rect_filled_ex(
        Vec2::new(bb_min.x + inset, bb_max.y - 2.5),
        Vec2::new(bb_max.x - inset, bb_max.y),
        accent_col,
        1.0,
        DrawFlags::ROUND_CORNERS_TOP,
    );
}

fn draw_toggle_button(
    ctx: &mut Context,
    label: &str,
    size: Vec2,
    active: bool,
    accent_col: u32,
) -> bool {
    push_active_button_colors(ctx, active, accent_col);
    let pressed = button_ex(ctx, label, size);
    if active {
        ctx.pop_style_color(3);
        draw_button_accent_bar(ctx, accent_col);
    }
    pressed
}

fn draw_transport_button(
    ctx: &mut Context,
    id: &str,
    size: Vec2,
    active: bool,
    accent_col: u32,
    icon: TransportIcon,
    tooltip: &str,
) -> bool {
    let disabled = ctx.is_disabled();
    push_active_button_colors(ctx, active && !disabled, accent_col);
    let pressed = button_ex(ctx, id, size);
    if active && !disabled {
        ctx.pop_style_color(3);
        draw_button_accent_bar(ctx, accent_col);
    }

    let bb_min = ctx.get_item_rect_min();
    let bb_max = ctx.get_item_rect_max();
    let center = Vec2::new((bb_min.x + bb_max.x) * 0.5, (bb_min.y + bb_max.y) * 0.5);
    let icon_col = if disabled {
        ICON_DIM
    } else if active {
        accent_col
    } else {
        ICON_BRIGHT
    };

    let dl = ctx.current_draw_list_mut();
    match icon {
        TransportIcon::Play => {
            let p1 = Vec2::new(center.x - 4.0, center.y - 5.5);
            let p2 = Vec2::new(center.x - 4.0, center.y + 5.5);
            let p3 = Vec2::new(center.x + 5.5, center.y);
            dl.add_triangle_filled(p1, p2, p3, icon_col);
        }
        TransportIcon::Pause => {
            dl.add_rect_filled(
                Vec2::new(center.x - 4.5, center.y - 5.0),
                Vec2::new(center.x - 1.5, center.y + 5.0),
                icon_col,
            );
            dl.add_rect_filled(
                Vec2::new(center.x + 1.5, center.y - 5.0),
                Vec2::new(center.x + 4.5, center.y + 5.0),
                icon_col,
            );
        }
        TransportIcon::Stop => {
            let stop_col = if disabled { ICON_DIM } else { accent_col };
            dl.add_rect_filled(
                Vec2::new(center.x - 4.5, center.y - 4.5),
                Vec2::new(center.x + 4.5, center.y + 4.5),
                stop_col,
            );
        }
        TransportIcon::Step => {
            let p1 = Vec2::new(center.x - 5.5, center.y - 5.0);
            let p2 = Vec2::new(center.x - 5.5, center.y + 5.0);
            let p3 = Vec2::new(center.x + 2.0, center.y);
            dl.add_triangle_filled(p1, p2, p3, icon_col);
            dl.add_rect_filled(
                Vec2::new(center.x + 3.0, center.y - 5.0),
                Vec2::new(center.x + 5.5, center.y + 5.0),
                icon_col,
            );
        }
    }

    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, tooltip);
    }

    !disabled && pressed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_state_values() {
        let state = EditorToolbarState::default();
        assert_eq!(state.play_state, PlayState::Edit);
        assert_eq!(state.gizmo_mode, GizmoMode::Translate);
        assert!(!state.local_space);
        assert!(!state.snap_enabled);
        assert!((state.snap_value - 0.5).abs() < 1e-6);
        assert!((state.time_scale - 1.0).abs() < 1e-6);
        assert!(state.show_grid);
        assert!(!state.show_stats);
        assert!((state.ui_scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn play_pause_stop_transitions() {
        let mut s = EditorToolbarState::default();

        // Pause and Stop are no-ops in Edit mode.
        assert!(!s.toggle_pause());
        assert_eq!(s.play_state, PlayState::Edit);
        assert!(!s.stop());
        assert_eq!(s.play_state, PlayState::Edit);
        assert!(!s.step_frame());
        assert_eq!(s.play_state, PlayState::Edit);

        // Edit -> Playing.
        assert!(s.play());
        assert_eq!(s.play_state, PlayState::Playing);
        assert!(s.play_state.is_playing());
        assert!(s.play_state.is_active());
        assert!(!s.play_state.is_edit());

        // Redundant Play is a no-op.
        assert!(!s.play());
        assert_eq!(s.play_state, PlayState::Playing);

        // Playing -> Paused.
        assert!(s.toggle_pause());
        assert_eq!(s.play_state, PlayState::Paused);
        assert!(s.play_state.is_paused());
        assert!(s.play_state.is_active());

        // Step while Paused stays Paused and reports true.
        assert!(s.step_frame());
        assert_eq!(s.play_state, PlayState::Paused);

        // Paused -> Playing via toggle_pause.
        assert!(s.toggle_pause());
        assert_eq!(s.play_state, PlayState::Playing);

        // Step while Playing pauses and reports true.
        assert!(s.step_frame());
        assert_eq!(s.play_state, PlayState::Paused);

        // Paused -> Playing via play (resume).
        assert!(s.play());
        assert_eq!(s.play_state, PlayState::Playing);

        // Playing -> Edit via stop.
        assert!(s.stop());
        assert_eq!(s.play_state, PlayState::Edit);
        assert!(s.play_state.is_edit());
        assert!(!s.play_state.is_active());

        // Paused -> Edit via stop.
        assert!(s.play());
        assert!(s.toggle_pause());
        assert!(s.stop());
        assert_eq!(s.play_state, PlayState::Edit);
    }

    #[test]
    fn apply_action_updates_and_clamps_fields() {
        let mut s = EditorToolbarState::default();

        assert!(s.apply_action(ToolbarAction::Play));
        assert_eq!(s.play_state, PlayState::Playing);
        assert!(!s.apply_action(ToolbarAction::Play));
        assert!(s.apply_action(ToolbarAction::Pause));
        assert_eq!(s.play_state, PlayState::Paused);
        assert!(s.apply_action(ToolbarAction::StepFrame));
        assert_eq!(s.play_state, PlayState::Paused);
        assert!(s.apply_action(ToolbarAction::Stop));
        assert_eq!(s.play_state, PlayState::Edit);

        assert!(!s.apply_action(ToolbarAction::SetGizmoMode(GizmoMode::Translate)));
        assert!(s.apply_action(ToolbarAction::SetGizmoMode(GizmoMode::Rotate)));
        assert_eq!(s.gizmo_mode, GizmoMode::Rotate);
        assert!(s.apply_action(ToolbarAction::SetGizmoMode(GizmoMode::Scale)));
        assert_eq!(s.gizmo_mode, GizmoMode::Scale);

        assert!(s.apply_action(ToolbarAction::ToggleSpace));
        assert!(s.local_space);
        assert!(s.apply_action(ToolbarAction::ToggleSnap));
        assert!(s.snap_enabled);
        assert!(s.apply_action(ToolbarAction::ToggleGrid));
        assert!(!s.show_grid);
        assert!(s.apply_action(ToolbarAction::ToggleStats));
        assert!(s.show_stats);

        assert!(s.apply_action(ToolbarAction::SetSnapValue(-1.0)));
        assert!((s.snap_value - MIN_SNAP_VALUE).abs() < 1e-6);
        assert!(s.apply_action(ToolbarAction::SetSnapValue(999.0)));
        assert!((s.snap_value - MAX_SNAP_VALUE).abs() < 1e-6);

        assert!(s.apply_action(ToolbarAction::SetTimeScale(-2.0)));
        assert!((s.time_scale - MIN_TIME_SCALE).abs() < 1e-6);
        assert!(s.apply_action(ToolbarAction::SetTimeScale(12.0)));
        assert!((s.time_scale - MAX_TIME_SCALE).abs() < 1e-6);

        assert!(s.apply_action(ToolbarAction::SetUiScale(0.1)));
        assert!((s.ui_scale - MIN_UI_SCALE).abs() < 1e-6);
        assert!(s.apply_action(ToolbarAction::SetUiScale(5.0)));
        assert!((s.ui_scale - MAX_UI_SCALE).abs() < 1e-6);
    }

    #[test]
    fn draw_editor_toolbar_standalone_and_inline_emit_geometry() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        let mut state = EditorToolbarState::default();

        // Standalone frame: opens and closes its own docked top toolbar window.
        ctx.new_frame();
        let action = draw_editor_toolbar(&mut ctx, &mut state);
        assert_eq!(action, None);
        assert!(ctx.current_window_stack.is_empty());
        ctx.end_frame();
        let draw_data = ctx.render();
        assert!(draw_data.valid);
        assert!(!draw_data.vertices.is_empty());
        assert!(!draw_data.commands.is_empty());

        // Inline frame: draws into caller-owned window without closing it.
        ctx.new_frame();
        assert!(ctx.begin("Custom Toolbar"));
        let inline_action = draw_editor_toolbar(&mut ctx, &mut state);
        assert_eq!(inline_action, None);
        assert_eq!(ctx.current_window_stack.len(), 1);
        ctx.end();
        ctx.end_frame();
        let inline_data = ctx.render();
        assert!(inline_data.valid);
        assert!(!inline_data.vertices.is_empty());
    }

    #[test]
    fn state_labels_and_distinct_accent_colors() {
        assert_eq!(PlayState::Edit.label(), "EDIT");
        assert_eq!(PlayState::Playing.label(), "PLAYING");
        assert_eq!(PlayState::Paused.label(), "PAUSED");
        assert_ne!(PlayState::Edit.accent_color(), PlayState::Playing.accent_color());
        assert_ne!(PlayState::Playing.accent_color(), PlayState::Paused.accent_color());

        assert_eq!(GizmoMode::Translate.label(), "Move");
        assert_eq!(GizmoMode::Rotate.label(), "Rotate");
        assert_eq!(GizmoMode::Scale.label(), "Scale");
        assert_ne!(GizmoMode::Translate.accent_color(), GizmoMode::Rotate.accent_color());
        assert_ne!(GizmoMode::Rotate.accent_color(), GizmoMode::Scale.accent_color());
    }
}
