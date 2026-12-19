// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 port of the Ctrl+Tab / Alt+Tab windowing switcher state
//! machine (`NavUpdateWindowing`, `NavUpdateWindowingOverlay`,
//! `NavWindowingHighlightWindow`, and `IsWindowNavFocusable`).
//!
//! Pure safe Rust with zero external dependencies, zero global mutable state,
//! zero `Rc<RefCell<_>>`, and zero raw pointers. All per-frame MRU and overlay
//! geometry buffers are stored inside [`NavWindowingState`] and reused in
//! place across frames (zero heap allocations after warmup).

use crate::context::Context;
use crate::draw::{DrawList, FontAtlas};
use crate::internal::Window;
use crate::types::{
    Col, DrawFlags, Id, Key, Rect, Style, Vec2, WindowFlags, WindowIdx, find_rendered_text_end,
    hash_str,
};

// ---------------------------------------------------------------------------
// Constants (matching Dear ImGui imgui.cpp)
// ---------------------------------------------------------------------------

/// Default delay (seconds) before showing the dim background and switcher list.
/// Matches Dear ImGui's `NAV_WINDOWING_HIGHLIGHT_DELAY = 0.20f`.
pub const NAV_WINDOWING_HIGHLIGHT_DELAY: f32 = 0.20;

/// Default fade-in duration (seconds) after [`NAV_WINDOWING_HIGHLIGHT_DELAY`].
pub const NAV_WINDOWING_FADE_IN_DURATION: f32 = 0.10;

/// Default fade speed (alpha units per second) for highlight and overlay fade-in/out.
pub const NAV_WINDOWING_HIGHLIGHT_FADE_SPEED: f32 = 1.0 / NAV_WINDOWING_FADE_IN_DURATION;

/// Default expansion margin (pixels) around the highlighted target window rect.
pub const NAV_WINDOWING_HIGHLIGHT_PADDING: f32 = 2.0;

/// Default stroke thickness (pixels) for the target window highlight outline.
pub const NAV_WINDOWING_HIGHLIGHT_THICKNESS: f32 = 2.0;

/// Canonical overlay list window identifier (`"###NavWindowingList"`).
pub const NAV_WINDOWING_LIST_TITLE: &str = "###NavWindowingList";

/// Returns the stable [`Id`] for the windowing switcher overlay panel.
#[inline]
pub fn nav_windowing_list_id() -> Id {
    hash_str(NAV_WINDOWING_LIST_TITLE.as_bytes(), 0)
}

// ---------------------------------------------------------------------------
// Configuration & state enums
// ---------------------------------------------------------------------------

/// Which modifier+Tab chord activates the windowing switcher.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavWindowingTrigger {
    /// Dear ImGui default desktop shortcut: `Ctrl+Tab` / `Ctrl+Shift+Tab`.
    #[default]
    CtrlTab = 0,
    /// OS-style shortcut: `Alt+Tab` / `Alt+Shift+Tab`.
    AltTab,
    /// Accepts whichever of `Ctrl` or `Alt` initiated the session and commits
    /// when that specific initiating modifier is released.
    CtrlOrAltTab,
}

/// Modifier key that owns an active windowing session (`NavWindowingToggleKey`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NavWindowingModifier {
    Ctrl = 0,
    Alt,
}

impl NavWindowingModifier {
    /// Returns whether this modifier is currently held down in `ctx.io`.
    #[inline]
    pub fn is_down(self, ctx: &Context) -> bool {
        match self {
            Self::Ctrl => ctx.io.key_ctrl,
            Self::Alt => ctx.io.key_alt,
        }
    }

    /// Returns whether either physical key corresponding to this modifier was
    /// pressed this frame (without key repeat).
    #[inline]
    pub fn is_pressed(self, ctx: &Context) -> bool {
        match self {
            Self::Ctrl => {
                ctx.io.is_key_pressed(Key::LeftCtrl, false)
                    || ctx.io.is_key_pressed(Key::RightCtrl, false)
            }
            Self::Alt => {
                ctx.io.is_key_pressed(Key::LeftAlt, false)
                    || ctx.io.is_key_pressed(Key::RightAlt, false)
            }
        }
    }
}

/// Event produced by a single tick of the windowing switcher state machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavWindowingAction {
    #[default]
    None,
    /// Switcher opened and initially selected this window.
    Started(WindowIdx),
    /// Selection moved forward/backward to this window.
    Cycled(WindowIdx),
    /// Session ended normally; this window was focused and brought to front.
    Committed(WindowIdx),
    /// Session was aborted (e.g. `Escape` or no focusable windows remaining).
    Cancelled,
    /// Dear ImGui `NavWindowingToggleLayer` state flipped (`true` = move/resize layer).
    ToggledLayer(bool),
}

/// Tunable parameters for windowing switcher input, animation, and overlay geometry.
#[derive(Clone, Debug)]
pub struct NavWindowingConfig {
    /// Shortcut trigger mode (`Ctrl+Tab`, `Alt+Tab`, or either).
    pub trigger: NavWindowingTrigger,
    /// Seconds to hold the modifier before the overlay list and dim backdrop appear.
    pub list_appear_delay: f32,
    /// Alpha units per second for fading in/out the highlight and overlay.
    pub highlight_fade_speed: f32,
    /// Maximum alpha multiplier applied on top of `Col::NavWindowingDimBg`.
    pub dim_bg_alpha: f32,
    /// Inner padding around each row label in the overlay list.
    pub list_item_padding: Vec2,
    /// Outer padding between the overlay panel border and its item list.
    pub panel_padding: Vec2,
    /// Vertical gap in pixels between consecutive overlay rows.
    pub list_item_gap: f32,
    /// Minimum inner width of the overlay list in pixels.
    pub list_min_width: f32,
    /// Maximum inner width of the overlay list in pixels.
    pub list_max_width: f32,
    /// Expansion outside the target window rect for the highlight outline.
    pub highlight_padding: f32,
    /// Stroke thickness for the target window highlight outline.
    pub highlight_thickness: f32,
    /// Corner rounding for the target window highlight outline (when < 0 uses window rounding).
    pub highlight_rounding: f32,
    /// Corner rounding for the overlay panel background.
    pub overlay_rounding: f32,
    /// Allow `UpArrow` / `DownArrow` to cycle while the switcher is open.
    pub enable_arrow_keys: bool,
    /// Draw the fullscreen dimming backdrop while the overlay is visible.
    pub enable_dim_bg: bool,
    /// Allow `Escape` to cancel without changing window focus.
    pub allow_escape_cancel: bool,
    /// Allow `Enter` / `KeyPadEnter` to commit the selected window immediately.
    pub allow_enter_commit: bool,
}

impl Default for NavWindowingConfig {
    fn default() -> Self {
        Self {
            trigger: NavWindowingTrigger::CtrlTab,
            list_appear_delay: NAV_WINDOWING_HIGHLIGHT_DELAY,
            highlight_fade_speed: NAV_WINDOWING_HIGHLIGHT_FADE_SPEED,
            dim_bg_alpha: 1.0,
            list_item_padding: Vec2::new(8.0, 4.0),
            panel_padding: Vec2::new(8.0, 8.0),
            list_item_gap: 2.0,
            list_min_width: 180.0,
            list_max_width: 480.0,
            highlight_padding: NAV_WINDOWING_HIGHLIGHT_PADDING,
            highlight_thickness: NAV_WINDOWING_HIGHLIGHT_THICKNESS,
            highlight_rounding: -1.0,
            overlay_rounding: 4.0,
            enable_arrow_keys: true,
            enable_dim_bg: true,
            allow_escape_cancel: true,
            allow_enter_commit: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Overlay geometry (zero-copy rows, reused across frames)
// ---------------------------------------------------------------------------

/// Precomputed layout for a single row in the windowing switcher overlay.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct NavWindowingOverlayItem {
    pub window_idx: WindowIdx,
    pub rect: Rect,
    pub selected: bool,
}

/// Complete precomputed geometry for rendering the windowing switcher overlay.
///
/// The `items` vector is cleared and repopulated in place every frame so no
/// heap allocations occur after warmup.
#[derive(Clone, Debug, Default)]
pub struct NavWindowingOverlayLayout {
    pub visible: bool,
    pub dim_rect: Rect,
    pub dim_alpha: f32,
    pub highlight_rect: Rect,
    pub highlight_alpha: f32,
    pub highlight_thickness: f32,
    pub highlight_rounding: f32,
    pub panel_rect: Rect,
    pub panel_padding: Vec2,
    pub panel_rounding: f32,
    pub items: Vec<NavWindowingOverlayItem>,
}

impl NavWindowingOverlayLayout {
    #[inline]
    pub const fn new() -> Self {
        Self {
            visible: false,
            dim_rect: Rect::ZERO,
            dim_alpha: 0.0,
            highlight_rect: Rect::ZERO,
            highlight_alpha: 0.0,
            highlight_thickness: NAV_WINDOWING_HIGHLIGHT_THICKNESS,
            highlight_rounding: 0.0,
            panel_rect: Rect::ZERO,
            panel_padding: Vec2::ZERO,
            panel_rounding: 0.0,
            items: Vec::new(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.visible = false;
        self.dim_alpha = 0.0;
        self.highlight_alpha = 0.0;
        self.panel_rect = Rect::ZERO;
        self.highlight_rect = Rect::ZERO;
        self.items.clear();
    }

    /// Returns the row matching `target_idx`, if present in the overlay.
    #[inline]
    pub fn selected_item(&self) -> Option<&NavWindowingOverlayItem> {
        self.items.iter().find(|it| it.selected)
    }
}

// ---------------------------------------------------------------------------
// Core Dear ImGui nav-focusable & focus-order helpers
// ---------------------------------------------------------------------------

/// Matches Dear ImGui's `ImGui::IsWindowNavFocusable`.
///
/// Returns `true` for active (last-frame active), visible, root-level windows
/// that do not opt out of keyboard focus navigation and are not tooltips,
/// child windows, or child menus.
#[inline]
pub fn is_window_nav_focusable(win: &Window) -> bool {
    is_window_nav_focusable_ex(win, false)
}

/// Extended variant of [`is_window_nav_focusable`].
///
/// When `include_current_frame_active` is `true`, windows with `win.active`
/// set during the current frame are considered even before `new_frame()`
/// rotates `active` into `was_active`.
#[inline]
pub fn is_window_nav_focusable_ex(win: &Window, include_current_frame_active: bool) -> bool {
    let is_active = if include_current_frame_active {
        win.was_active || win.active
    } else {
        win.was_active
    };
    is_active
        && !win.hidden
        && win.root_window_idx == win.idx
        && !win.flags.contains(WindowFlags::NO_NAV_FOCUS)
        && !win.flags.contains(WindowFlags::TOOLTIP)
        && !win.flags.contains(WindowFlags::CHILD_WINDOW)
        && !win.flags.contains(WindowFlags::CHILD_MENU)
}

/// Resolves `idx` to its root window index if valid and within `ctx.windows`.
#[inline]
fn resolve_root_window(ctx: &Context, idx: WindowIdx) -> Option<WindowIdx> {
    if !idx.is_valid() {
        return None;
    }
    let win = ctx.windows.get(idx.as_usize())?;
    let root = win.root_window_idx;
    if root.is_valid() && root.as_usize() < ctx.windows.len() {
        Some(root)
    } else {
        Some(idx)
    }
}

/// Returns the index of `target_idx` inside `ctx.windows_focus_order`
/// (back-to-front Z-order, where the last element is frontmost / MRU).
#[inline]
pub fn find_window_focus_index(ctx: &Context, target_idx: WindowIdx) -> Option<usize> {
    if !target_idx.is_valid() {
        return None;
    }
    ctx.windows_focus_order
        .iter()
        .position(|&w| w == target_idx)
}

/// Scans `ctx.windows_focus_order` from `i_start` toward `i_stop` (exclusive)
/// stepping by `dir` (`+1` or `-1`), returning the first nav-focusable entry.
///
/// Mirrors Dear ImGui's `FindWindowNavFocusable(i_start, i_stop, dir)`.
pub fn find_window_nav_focusable(
    ctx: &Context,
    i_start: isize,
    i_stop: isize,
    dir: isize,
) -> Option<usize> {
    if dir != 1 && dir != -1 {
        return None;
    }
    let len = ctx.windows_focus_order.len() as isize;
    if len == 0 {
        return None;
    }
    let mut i = i_start;
    while i != i_stop {
        if i < 0 || i >= len {
            break;
        }
        let widx = ctx.windows_focus_order[i as usize];
        if let Some(win) = ctx.windows.get(widx.as_usize())
            && is_window_nav_focusable(win)
        {
            return Some(i as usize);
        }
        i += dir;
    }
    None
}

/// Steps from `current_pos` in `ctx.windows_focus_order` along `order_dir`
/// (`-1` = older / next MRU, `+1` = newer / previous MRU) with modular
/// wraparound, skipping non-nav-focusable windows.
fn find_window_nav_focusable_wrap(
    ctx: &Context,
    current_pos: usize,
    order_dir: isize,
) -> Option<usize> {
    let len = ctx.windows_focus_order.len() as isize;
    if len == 0 || (order_dir != 1 && order_dir != -1) {
        return None;
    }
    let cur = current_pos as isize;
    if order_dir == -1 {
        if let Some(found) = find_window_nav_focusable(ctx, cur - 1, -1, -1) {
            return Some(found);
        }
        if let Some(found) = find_window_nav_focusable(ctx, len - 1, cur, -1) {
            return Some(found);
        }
    } else {
        if let Some(found) = find_window_nav_focusable(ctx, cur + 1, len, 1) {
            return Some(found);
        }
        if let Some(found) = find_window_nav_focusable(ctx, 0, cur, 1) {
            return Some(found);
        }
    }
    // Single focusable window fallback: keep current if it is focusable.
    let cur_widx = ctx.windows_focus_order[current_pos];
    if let Some(win) = ctx.windows.get(cur_widx.as_usize())
        && is_window_nav_focusable(win)
    {
        return Some(current_pos);
    }
    None
}

/// Computes the centered, display-clamped overlay panel rectangle matching
/// Dear ImGui's `NavUpdateWindowingOverlay` positioning rules.
pub fn nav_windowing_list_compute_rect(
    display_size: Vec2,
    content_size: Vec2,
    panel_padding: Vec2,
    safe_area_padding: Vec2,
    min_width: f32,
    max_width: f32,
) -> Rect {
    let safe_min_w = min_width.max(0.0);
    let safe_max_w = max_width.max(safe_min_w);
    let avail_w = (display_size.x - (panel_padding.x + safe_area_padding.x) * 2.0).max(0.0);
    let inner_w = content_size
        .x
        .max(safe_min_w)
        .min(safe_max_w)
        .min(avail_w.max(0.0));

    let max_panel_h = (display_size.y - safe_area_padding.y * 2.0).max(0.0);
    let panel_w = inner_w + panel_padding.x * 2.0;
    let panel_h = (content_size.y + panel_padding.y * 2.0).min(max_panel_h);
    let panel_size = Vec2::new(panel_w, panel_h);

    let mut pos = ((display_size - panel_size) * 0.5).floor();
    let max_x = (display_size.x - safe_area_padding.x - panel_size.x).max(safe_area_padding.x);
    let max_y = (display_size.y - safe_area_padding.y - panel_size.y).max(safe_area_padding.y);
    pos.x = pos.x.min(max_x).max(safe_area_padding.x);
    pos.y = pos.y.min(max_y).max(safe_area_padding.y);

    Rect::from_pos_size(pos, panel_size)
}

// ---------------------------------------------------------------------------
// NavWindowingState
// ---------------------------------------------------------------------------

/// Self-contained state machine for Dear ImGui's Ctrl+Tab / Alt+Tab window
/// switcher (`NavWindowing*` fields on `ImGuiContext`).
#[derive(Clone, Debug)]
pub struct NavWindowingState {
    pub config: NavWindowingConfig,
    /// Currently highlighted target window (`NavWindowingTarget`).
    pub target_idx: WindowIdx,
    /// Window animated for highlight fade-out after release (`NavWindowingTargetAnim`).
    pub target_anim_idx: WindowIdx,
    /// Last window committed via release/Enter (`NavWindowingTargetApplyFocus`).
    pub target_apply_focus_idx: WindowIdx,
    /// Modifier key that owns the current session (`NavWindowingToggleKey`).
    pub toggle_mod: Option<NavWindowingModifier>,
    /// Elapsed time (seconds) since the current switching session started.
    pub timer: f32,
    /// Current highlight outline opacity `[0.0, 1.0]`.
    pub highlight_alpha: f32,
    /// Current overlay list / backdrop opacity `[0.0, 1.0]`.
    pub list_alpha: f32,
    /// Dear ImGui layer toggle (`false` = cycle windows, `true` = move/resize layer).
    pub toggle_layer: bool,
    /// Reusable MRU cache (index `0` is most recently used / frontmost).
    pub mru_order: Vec<WindowIdx>,
    /// Reusable precomputed overlay geometry for the current frame.
    pub overlay: NavWindowingOverlayLayout,
    /// Most recent action emitted by [`Self::update`] / [`Self::update_ex`].
    pub last_action: NavWindowingAction,
}

impl Default for NavWindowingState {
    fn default() -> Self {
        Self::new()
    }
}

impl NavWindowingState {
    /// Creates a new idle windowing switcher with Dear ImGui defaults (`Ctrl+Tab`).
    pub fn new() -> Self {
        Self::with_config(NavWindowingConfig::default())
    }

    /// Creates a new idle windowing switcher with a custom configuration.
    pub fn with_config(config: NavWindowingConfig) -> Self {
        Self {
            config,
            target_idx: WindowIdx::INVALID,
            target_anim_idx: WindowIdx::INVALID,
            target_apply_focus_idx: WindowIdx::INVALID,
            toggle_mod: None,
            timer: 0.0,
            highlight_alpha: 0.0,
            list_alpha: 0.0,
            toggle_layer: false,
            mru_order: Vec::new(),
            overlay: NavWindowingOverlayLayout::new(),
            last_action: NavWindowingAction::None,
        }
    }

    /// Creates a switcher preconfigured for `Alt+Tab` / `Alt+Shift+Tab`.
    pub fn alt_tab() -> Self {
        let config = NavWindowingConfig {
            trigger: NavWindowingTrigger::AltTab,
            ..NavWindowingConfig::default()
        };
        Self::with_config(config)
    }

    /// Returns `true` while a windowing switcher session is active.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.target_idx.is_valid()
    }

    /// Returns the currently selected target window, if a session is active.
    #[inline]
    pub const fn active_target(&self) -> Option<WindowIdx> {
        if self.target_idx.is_valid() {
            Some(self.target_idx)
        } else {
            None
        }
    }

    /// Resets all active and animated state without releasing buffer capacities.
    pub fn reset(&mut self) {
        self.target_idx = WindowIdx::INVALID;
        self.target_anim_idx = WindowIdx::INVALID;
        self.target_apply_focus_idx = WindowIdx::INVALID;
        self.toggle_mod = None;
        self.timer = 0.0;
        self.highlight_alpha = 0.0;
        self.list_alpha = 0.0;
        self.toggle_layer = false;
        self.mru_order.clear();
        self.overlay.clear();
        self.last_action = NavWindowingAction::None;
    }

    /// Rebuilds [`Self::mru_order`] in place from `ctx.windows_focus_order`
    /// (frontmost / most recently focused first, index `0`).
    ///
    /// Performs zero heap allocations once capacity has warmed up.
    pub fn update_mru_list(&mut self, ctx: &Context) {
        self.mru_order.clear();
        for &widx in ctx.windows_focus_order.iter().rev() {
            if let Some(win) = ctx.windows.get(widx.as_usize())
                && is_window_nav_focusable(win)
            {
                self.mru_order.push(widx);
            }
        }
    }

    /// Returns the matching initiating modifier if `ctx.io` matches the
    /// configured trigger right now (ignoring `Tab`).
    #[inline]
    fn detect_trigger_modifier(&self, ctx: &Context) -> Option<NavWindowingModifier> {
        let ctrl = ctx.io.key_ctrl;
        let alt = ctx.io.key_alt;
        match self.config.trigger {
            NavWindowingTrigger::CtrlTab => (ctrl && !alt).then_some(NavWindowingModifier::Ctrl),
            NavWindowingTrigger::AltTab => (alt && !ctrl).then_some(NavWindowingModifier::Alt),
            NavWindowingTrigger::CtrlOrAltTab => {
                if ctrl && !alt {
                    Some(NavWindowingModifier::Ctrl)
                } else if alt && !ctrl {
                    Some(NavWindowingModifier::Alt)
                } else {
                    None
                }
            }
        }
    }

    /// Begins a windowing switcher session manually.
    ///
    /// `dir > 0` selects the next MRU window (forward, like `Ctrl+Tab`);
    /// `dir < 0` selects the oldest/previous MRU window (backward, like `Ctrl+Shift+Tab`);
    /// `dir == 0` selects the starting window without advancing.
    pub fn start(
        &mut self,
        ctx: &Context,
        modifier: NavWindowingModifier,
        dir: i32,
    ) -> NavWindowingAction {
        self.update_mru_list(ctx);
        if self.mru_order.is_empty() {
            self.last_action = NavWindowingAction::None;
            return NavWindowingAction::None;
        }

        // Prefer the currently focused window's root if nav-focusable; otherwise
        // start on the frontmost focusable window (without skipping it on dir != 0).
        let focused_root = resolve_root_window(ctx, ctx.nav_window_idx).filter(|&r| {
            ctx.windows
                .get(r.as_usize())
                .is_some_and(is_window_nav_focusable)
        });

        let (start_idx, should_step) = if let Some(root) = focused_root {
            (root, dir != 0)
        } else {
            (self.mru_order[0], false)
        };

        self.target_idx = start_idx;
        self.target_anim_idx = start_idx;
        self.toggle_mod = Some(modifier);
        self.timer = 0.0;
        self.highlight_alpha = 0.0;
        self.list_alpha = 0.0;
        self.toggle_layer = false;

        if should_step {
            let _ = self.cycle(ctx, dir);
        }

        self.update_overlay_layout(ctx);
        let action = NavWindowingAction::Started(self.target_idx);
        self.last_action = action;
        action
    }

    /// Cycles the active target forward (`dir > 0`, next MRU) or backward
    /// (`dir < 0`, previous MRU) with wraparound, matching
    /// `ImGui::NavWindowingHighlightWindow`.
    pub fn cycle(&mut self, ctx: &Context, dir: i32) -> Option<WindowIdx> {
        nav_windowing_highlight_window(self, ctx, dir)
    }

    /// Flips [`Self::toggle_layer`] (Dear ImGui's window move/resize layer toggle).
    pub fn toggle_layer(&mut self) -> NavWindowingAction {
        if !self.is_active() {
            return NavWindowingAction::None;
        }
        self.toggle_layer = !self.toggle_layer;
        let action = NavWindowingAction::ToggledLayer(self.toggle_layer);
        self.last_action = action;
        action
    }

    /// Cancels the active session without modifying focus or Z-order.
    pub fn cancel(&mut self) -> NavWindowingAction {
        if !self.is_active() {
            return NavWindowingAction::None;
        }
        self.target_idx = WindowIdx::INVALID;
        self.toggle_mod = None;
        self.timer = 0.0;
        self.list_alpha = 0.0;
        self.toggle_layer = false;
        self.overlay.visible = false;
        self.overlay.dim_alpha = 0.0;
        self.overlay.items.clear();
        self.last_action = NavWindowingAction::Cancelled;
        NavWindowingAction::Cancelled
    }

    /// Commits the currently selected window, focusing it and bringing it to
    /// front (unless it carries [`WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS`]).
    pub fn commit(&mut self, ctx: &mut Context) -> NavWindowingAction {
        let target = self.target_idx;
        if !target.is_valid() {
            return NavWindowingAction::None;
        }
        self.target_idx = WindowIdx::INVALID;
        self.toggle_mod = None;
        self.timer = 0.0;
        self.list_alpha = 0.0;
        self.toggle_layer = false;

        let valid_target = ctx
            .windows
            .get(target.as_usize())
            .is_some_and(is_window_nav_focusable);
        if !valid_target {
            self.overlay.clear();
            self.target_anim_idx = WindowIdx::INVALID;
            self.last_action = NavWindowingAction::Cancelled;
            return NavWindowingAction::Cancelled;
        }

        let no_bring = ctx.windows[target.as_usize()]
            .flags
            .contains(WindowFlags::NO_BRING_TO_FRONT_ON_FOCUS);
        ctx.focus_window(target, !no_bring);
        self.target_anim_idx = target;
        self.target_apply_focus_idx = target;

        self.update_mru_list(ctx);
        self.update_overlay_layout(ctx);

        let action = NavWindowingAction::Committed(target);
        self.last_action = action;
        action
    }

    /// Advances the windowing switcher state machine for the current frame.
    #[inline]
    pub fn update(&mut self, ctx: &mut Context) -> NavWindowingAction {
        nav_update_windowing(self, ctx)
    }

    /// Extended per-frame update allowing callers to suppress keyboard activation
    /// (for example while an active `InputText` or modal owns input).
    #[inline]
    pub fn update_ex(&mut self, ctx: &mut Context, allow_nav_input: bool) -> NavWindowingAction {
        nav_update_windowing_ex(self, ctx, allow_nav_input)
    }

    /// Recomputes [`Self::overlay`] geometry from the current MRU list and
    /// display size, reusing the existing `items` allocation.
    #[inline]
    pub fn update_overlay_layout(&mut self, ctx: &Context) {
        nav_update_windowing_overlay(self, ctx);
    }

    /// Draws the dimming backdrop, target window highlight outline, and
    /// centered MRU switcher panel into `draw_list`.
    pub fn render_overlay(&self, ctx: &Context, draw_list: &mut DrawList) {
        render_overlay_with_refs(self, &ctx.style, &ctx.fonts, &ctx.windows, draw_list);
    }

    /// Convenience helper that draws the overlay directly onto
    /// `ctx.foreground_draw_list` using disjoint field borrows.
    pub fn render_overlay_to_foreground(&self, ctx: &mut Context) {
        let Context {
            style,
            fonts,
            windows,
            foreground_draw_list,
            ..
        } = ctx;
        render_overlay_with_refs(self, style, fonts, windows, foreground_draw_list);
    }
}

// ---------------------------------------------------------------------------
// Standalone Dear ImGui-style free functions
// ---------------------------------------------------------------------------

/// Moves the active windowing highlight forward (`focus_change_dir > 0`, next
/// MRU) or backward (`focus_change_dir < 0`, previous MRU) with wraparound.
///
/// Mirrors Dear ImGui's `NavWindowingHighlightWindow(int focus_change_dir)`.
pub fn nav_windowing_highlight_window(
    state: &mut NavWindowingState,
    ctx: &Context,
    focus_change_dir: i32,
) -> Option<WindowIdx> {
    if !state.target_idx.is_valid() {
        return None;
    }
    if focus_change_dir == 0 {
        return Some(state.target_idx);
    }
    let current_pos = find_window_focus_index(ctx, state.target_idx)?;
    // `ctx.windows_focus_order` stores back-to-front (last == MRU), so cycling
    // forward through MRU order (+1) walks toward index 0 (order_dir = -1).
    let order_dir: isize = if focus_change_dir > 0 { -1 } else { 1 };
    let next_pos = find_window_nav_focusable_wrap(ctx, current_pos, order_dir)?;
    let next_idx = ctx.windows_focus_order[next_pos];
    state.target_idx = next_idx;
    state.target_anim_idx = next_idx;
    Some(next_idx)
}

/// Runs one frame of the windowing switcher state machine (`ImGui::NavUpdateWindowing`).
#[inline]
pub fn nav_update_windowing(state: &mut NavWindowingState, ctx: &mut Context) -> NavWindowingAction {
    nav_update_windowing_ex(state, ctx, true)
}

/// Extended variant of [`nav_update_windowing`] allowing keyboard initiation
/// to be disabled while text input or another exclusive widget is active.
pub fn nav_update_windowing_ex(
    state: &mut NavWindowingState,
    ctx: &mut Context,
    allow_nav_input: bool,
) -> NavWindowingAction {
    let dt = ctx.io.delta_time.max(0.0);
    let fade_speed = state.config.highlight_fade_speed.max(0.001);

    // Clear one-shot focus confirmation from previous frame.
    state.target_apply_focus_idx = WindowIdx::INVALID;

    // ------------------------------------------------------------------
    // Idle state: fade out any lingering highlight and watch for trigger.
    // ------------------------------------------------------------------
    if !state.target_idx.is_valid() {
        state.highlight_alpha = (state.highlight_alpha - dt * fade_speed).max(0.0);
        state.list_alpha = (state.list_alpha - dt * fade_speed).max(0.0);
        if state.highlight_alpha <= 0.0 {
            state.target_anim_idx = WindowIdx::INVALID;
        }

        if allow_nav_input
            && ctx.io.is_key_pressed(Key::Tab, true)
            && let Some(modifier) = state.detect_trigger_modifier(ctx)
        {
            let dir = if ctx.io.key_shift { -1 } else { 1 };
            let action = state.start(ctx, modifier, dir);
            if state.is_active() {
                ctx.io.want_capture_keyboard = true;
            }
            return action;
        }

        state.update_overlay_layout(ctx);
        state.last_action = NavWindowingAction::None;
        return NavWindowingAction::None;
    }

    // ------------------------------------------------------------------
    // Active state: maintain MRU, handle cancel / commit / cycle.
    // ------------------------------------------------------------------
    state.timer += dt;
    state.update_mru_list(ctx);

    if state.mru_order.is_empty() {
        return state.cancel();
    }

    // If the currently targeted window vanished or became non-focusable, snap to MRU[0].
    if !state.mru_order.contains(&state.target_idx) {
        let fallback = state.mru_order[0];
        state.target_idx = fallback;
        state.target_anim_idx = fallback;
    }

    // Capture keyboard input for the duration of the switching session.
    ctx.io.want_capture_keyboard = true;

    // Cancel on Escape without altering focus or Z-order.
    if state.config.allow_escape_cancel && ctx.io.is_key_pressed(Key::Escape, false) {
        return state.cancel();
    }

    // Commit on modifier release or optional Enter press.
    let mod_held = state.toggle_mod.is_some_and(|m| m.is_down(ctx));
    let enter_commit = state.config.allow_enter_commit
        && (ctx.io.is_key_pressed(Key::Enter, false)
            || ctx.io.is_key_pressed(Key::KeyPadEnter, false));
    if !mod_held || enter_commit {
        return state.commit(ctx);
    }

    // Cycle on Tab / Shift+Tab (or Up / Down arrows when enabled).
    let tab_pressed = ctx.io.is_key_pressed(Key::Tab, true);
    let down_pressed =
        state.config.enable_arrow_keys && ctx.io.is_key_pressed(Key::DownArrow, true);
    let up_pressed = state.config.enable_arrow_keys && ctx.io.is_key_pressed(Key::UpArrow, true);

    let cycle_dir = if tab_pressed {
        if ctx.io.key_shift { -1 } else { 1 }
    } else if down_pressed {
        1
    } else if up_pressed {
        -1
    } else {
        0
    };

    let mut action = NavWindowingAction::None;
    if cycle_dir != 0
        && let Some(new_target) = state.cycle(ctx, cycle_dir)
    {
        action = NavWindowingAction::Cycled(new_target);
    }

    // Dear ImGui delay curve: avoid flashing the overlay on rapid Ctrl+Tab flicks.
    let delay = state.config.list_appear_delay.max(0.0);
    if state.timer >= delay {
        let ramp = ((state.timer - delay) * fade_speed).clamp(0.0, 1.0);
        state.highlight_alpha = state.highlight_alpha.max(ramp);
        state.list_alpha = state.list_alpha.max(ramp);
    }

    state.update_overlay_layout(ctx);
    state.last_action = action;
    action
}

/// Recomputes the windowing switcher overlay geometry (dim backdrop, target
/// highlight rect, centered MRU panel, and per-row rects) matching Dear
/// ImGui's `NavUpdateWindowingOverlay`.
pub fn nav_update_windowing_overlay(state: &mut NavWindowingState, ctx: &Context) {
    let overlay = &mut state.overlay;
    overlay.items.clear();

    overlay.dim_rect = Rect::from_pos_size(Vec2::ZERO, ctx.io.display_size);
    overlay.highlight_alpha = state.highlight_alpha.clamp(0.0, 1.0);
    overlay.highlight_thickness = state.config.highlight_thickness;

    // Target highlight geometry tracks `target_anim_idx` so fade-out remains anchored.
    if state.target_anim_idx.is_valid()
        && let Some(win) = ctx.windows.get(state.target_anim_idx.as_usize())
    {
        let base_rect = win.rect();
        overlay.highlight_rect = if base_rect.is_empty() {
            win.outer_rect_clipped
        } else {
            base_rect
        }
        .expand(state.config.highlight_padding);
        overlay.highlight_rounding = if state.config.highlight_rounding >= 0.0 {
            state.config.highlight_rounding
        } else {
            win.window_rounding
        };
    } else {
        overlay.highlight_rect = Rect::ZERO;
        overlay.highlight_rounding = 0.0;
    }

    // List panel appears only while active and past `list_appear_delay`.
    let show_list = state.target_idx.is_valid()
        && state.timer >= state.config.list_appear_delay
        && !state.mru_order.is_empty();

    if !show_list {
        overlay.visible = false;
        overlay.dim_alpha = 0.0;
        overlay.panel_rect = Rect::ZERO;
        return;
    }

    overlay.visible = true;
    overlay.dim_alpha = if state.config.enable_dim_bg {
        (state.list_alpha * state.config.dim_bg_alpha).clamp(0.0, 1.0)
    } else {
        0.0
    };
    overlay.panel_padding = state.config.panel_padding;
    overlay.panel_rounding = state.config.overlay_rounding;

    let item_pad = state.config.list_item_padding;
    let item_gap = state.config.list_item_gap.max(0.0);
    let row_h = (ctx.fonts.font_size + item_pad.y * 2.0).max(ctx.get_frame_height());

    // Measure widest rendered title (zero allocation via `find_rendered_text_end`).
    let mut max_label_w = 0.0_f32;
    for &widx in &state.mru_order {
        if let Some(win) = ctx.windows.get(widx.as_usize()) {
            let label = display_window_title(win);
            let w = ctx.fonts.calc_text_size(label).x;
            if w > max_label_w {
                max_label_w = w;
            }
        }
    }

    let count = state.mru_order.len();
    let content_h = count as f32 * row_h + count.saturating_sub(1) as f32 * item_gap;
    let content_size = Vec2::new(max_label_w + item_pad.x * 2.0, content_h);

    let panel_rect = nav_windowing_list_compute_rect(
        ctx.io.display_size,
        content_size,
        state.config.panel_padding,
        ctx.style.display_safe_area_padding,
        state.config.list_min_width,
        state.config.list_max_width,
    );
    overlay.panel_rect = panel_rect;

    let inner_x = panel_rect.min.x + state.config.panel_padding.x;
    let inner_y = panel_rect.min.y + state.config.panel_padding.y;
    let inner_w = (panel_rect.width() - state.config.panel_padding.x * 2.0).max(0.0);

    for (i, &widx) in state.mru_order.iter().enumerate() {
        let row_y = inner_y + i as f32 * (row_h + item_gap);
        let row_rect = Rect::from_pos_size(Vec2::new(inner_x, row_y), Vec2::new(inner_w, row_h));
        overlay.items.push(NavWindowingOverlayItem {
            window_idx: widx,
            rect: row_rect,
            selected: widx == state.target_idx,
        });
    }
}

/// Returns the visible title slice for a window without allocating.
#[inline]
fn display_window_title(win: &Window) -> &str {
    let visible = find_rendered_text_end(&win.name);
    if visible.is_empty() {
        if win.name.is_empty() {
            "<unnamed>"
        } else {
            &win.name
        }
    } else {
        visible
    }
}

/// Draws the precomputed overlay using disjoint references to `Context` fields.
fn render_overlay_with_refs(
    state: &NavWindowingState,
    style: &Style,
    fonts: &FontAtlas,
    windows: &[Window],
    draw_list: &mut DrawList,
) {
    let overlay = &state.overlay;

    // 1. Optional dim backdrop across the display.
    if overlay.visible && overlay.dim_alpha > 0.0 && !overlay.dim_rect.is_empty() {
        let dim_col = style.color_u32_alpha(Col::NavWindowingDimBg, overlay.dim_alpha);
        draw_list.add_rect_filled(overlay.dim_rect.min, overlay.dim_rect.max, dim_col);
    }

    // 2. Highlight outline around the currently targeted (or fading-out) window.
    if overlay.highlight_alpha > 0.0 && !overlay.highlight_rect.is_empty() {
        let hl_col = style.color_u32_alpha(Col::NavWindowingHighlight, overlay.highlight_alpha);
        draw_list.add_rect_ex(
            overlay.highlight_rect.min,
            overlay.highlight_rect.max,
            hl_col,
            overlay.highlight_rounding,
            DrawFlags::ROUND_CORNERS_ALL,
            overlay.highlight_thickness,
        );
    }

    // 3. Centered MRU switcher panel and rows.
    if !overlay.visible || overlay.panel_rect.is_empty() || state.list_alpha <= 0.0 {
        return;
    }

    let alpha = state.list_alpha.clamp(0.0, 1.0);
    let bg_col = style.color_u32_alpha(Col::PopupBg, alpha);
    let border_col = style.color_u32_alpha(Col::Border, alpha);
    let sel_col = style.color_u32_alpha(Col::HeaderHovered, alpha);
    let text_col = style.color_u32_alpha(Col::Text, alpha);

    draw_list.add_rect_filled_ex(
        overlay.panel_rect.min,
        overlay.panel_rect.max,
        bg_col,
        overlay.panel_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    draw_list.add_rect_ex(
        overlay.panel_rect.min,
        overlay.panel_rect.max,
        border_col,
        overlay.panel_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        style.popup_border_size.max(1.0),
    );

    draw_list.push_clip_rect(overlay.panel_rect.min, overlay.panel_rect.max, true);
    let item_pad = state.config.list_item_padding;
    for item in &overlay.items {
        if item.selected {
            draw_list.add_rect_filled_ex(
                item.rect.min,
                item.rect.max,
                sel_col,
                style.frame_rounding,
                DrawFlags::ROUND_CORNERS_ALL,
            );
        }
        if let Some(win) = windows.get(item.window_idx.as_usize()) {
            let label = display_window_title(win);
            let text_y =
                item.rect.min.y + ((item.rect.height() - fonts.font_size) * 0.5).max(0.0);
            let text_pos = Vec2::new(item.rect.min.x + item_pad.x, text_y).floor();
            draw_list.add_text_with_atlas(fonts, text_pos, text_col, label);
        }
    }
    draw_list.pop_clip_rect();
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    /// Builds a context with three top-level windows A, B, C (C is frontmost/MRU)
    /// and focuses C, ready for a new frame with `was_active == true`.
    fn setup_three_windows() -> (Context, WindowIdx, WindowIdx, WindowIdx) {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.io.delta_time = 1.0 / 60.0;

        ctx.new_frame();
        for (name, pos) in [
            ("Alpha", Vec2::new(20.0, 20.0)),
            ("Beta##HiddenId", Vec2::new(120.0, 80.0)),
            ("Gamma", Vec2::new(240.0, 140.0)),
        ] {
            ctx.set_next_window_pos(pos, Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(200.0, 150.0), Cond::ALWAYS);
            ctx.begin(name);
            ctx.end();
        }
        ctx.end_frame();

        let a = ctx.find_window_by_name("Alpha").unwrap();
        let b = ctx.find_window_by_name("Beta##HiddenId").unwrap();
        let c = ctx.find_window_by_name("Gamma").unwrap();
        ctx.focus_window(c, true);
        (ctx, a, b, c)
    }

    fn submit_three_windows(ctx: &mut Context) {
        for name in ["Alpha", "Beta##HiddenId", "Gamma"] {
            ctx.begin(name);
            ctx.end();
        }
        ctx.end_frame();
    }

    fn step_frame(ctx: &mut Context, sw: &mut NavWindowingState) -> NavWindowingAction {
        ctx.new_frame();
        let action = sw.update(ctx);
        submit_three_windows(ctx);
        action
    }

    #[test]
    fn mru_list_orders_frontmost_first_and_skips_non_focusable() {
        let (mut ctx, a, b, c) = setup_three_windows();
        ctx.new_frame();
        // Add a tooltip and a NO_NAV_FOCUS window.
        ctx.begin_ex("Tip", None, WindowFlags::TOOLTIP);
        ctx.end();
        ctx.begin_ex("NoNav", None, WindowFlags::NO_NAV_FOCUS);
        ctx.end();
        submit_three_windows(&mut ctx);
        // Rotate active -> was_active via new_frame.
        ctx.new_frame();

        let mut sw = NavWindowingState::new();
        sw.update_mru_list(&ctx);
        assert_eq!(sw.mru_order, vec![c, b, a]);
    }

    #[test]
    fn ctrl_tab_cycles_forward_backward_and_commits_on_release() {
        let (mut ctx, a, b, c) = setup_three_windows();
        let mut sw = NavWindowingState::new();

        // Press Ctrl+Tab -> starts and moves from C (MRU) to B.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Tab, true);
        let act = step_frame(&mut ctx, &mut sw);
        assert_eq!(act, NavWindowingAction::Started(b));
        assert!(sw.is_active());
        assert!(ctx.io.want_capture_keyboard);

        // Release Tab, keep Ctrl held -> remains on B.
        ctx.add_key_event(Key::Tab, false);
        assert_eq!(step_frame(&mut ctx, &mut sw), NavWindowingAction::None);
        assert_eq!(sw.active_target(), Some(b));

        // Press Tab again -> moves B -> A.
        ctx.add_key_event(Key::Tab, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Cycled(a)
        );

        // Release Tab, press Tab again -> wraps A -> C.
        ctx.add_key_event(Key::Tab, false);
        step_frame(&mut ctx, &mut sw);
        ctx.add_key_event(Key::Tab, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Cycled(c)
        );

        // Hold Shift and press Tab -> cycles backward C -> A.
        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::LeftShift, true);
        step_frame(&mut ctx, &mut sw);
        ctx.add_key_event(Key::Tab, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Cycled(a)
        );

        // Release Ctrl -> commits A and brings A to front.
        ctx.add_key_event(Key::LeftCtrl, false);
        ctx.add_key_event(Key::LeftShift, false);
        ctx.add_key_event(Key::Tab, false);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Committed(a)
        );
        assert!(!sw.is_active());
        assert_eq!(ctx.nav_window_idx, a);
        assert_eq!(ctx.windows_focus_order.last().copied(), Some(a));
        assert_eq!(sw.mru_order, vec![a, c, b]);
    }

    #[test]
    fn alt_tab_trigger_ignores_ctrl_tab_and_commits_on_alt_release() {
        let (mut ctx, _a, b, c) = setup_three_windows();
        let mut sw = NavWindowingState::alt_tab();

        // Ctrl+Tab must be ignored in AltTab mode.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Tab, true);
        assert_eq!(step_frame(&mut ctx, &mut sw), NavWindowingAction::None);
        assert!(!sw.is_active());

        // Reset keys, then press Alt+Tab.
        ctx.add_key_event(Key::LeftCtrl, false);
        ctx.add_key_event(Key::Tab, false);
        step_frame(&mut ctx, &mut sw);

        ctx.add_key_event(Key::LeftAlt, true);
        ctx.add_key_event(Key::Tab, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Started(b)
        );
        assert_eq!(sw.toggle_mod, Some(NavWindowingModifier::Alt));

        // Release Alt -> commits B.
        ctx.add_key_event(Key::LeftAlt, false);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Committed(b)
        );
        assert_eq!(ctx.nav_window_idx, b);
        assert_eq!(sw.mru_order[0], b);
        assert_eq!(sw.mru_order[1], c);
    }

    #[test]
    fn escape_cancels_without_changing_focus() {
        let (mut ctx, _a, b, c) = setup_three_windows();
        let mut sw = NavWindowingState::new();

        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Tab, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Started(b)
        );

        // Cancel with Escape while Ctrl is still down.
        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::Escape, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Cancelled
        );
        assert!(!sw.is_active());
        assert!(!sw.overlay.visible);
        assert_eq!(ctx.nav_window_idx, c);
        assert_eq!(ctx.windows_focus_order.last().copied(), Some(c));
    }

    #[test]
    fn overlay_delay_geometry_and_rendering() {
        let (mut ctx, a, b, c) = setup_three_windows();
        let mut sw = NavWindowingState::new();
        sw.config.list_appear_delay = 0.20;
        ctx.io.delta_time = 0.05;

        // Open switcher: timer starts at 0.0 -> overlay stays hidden on quick tap.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Tab, true);
        step_frame(&mut ctx, &mut sw);
        assert!(!sw.overlay.visible);
        assert_eq!(sw.highlight_alpha, 0.0);

        // Hold Ctrl across several frames past 0.20s delay.
        ctx.add_key_event(Key::Tab, false);
        for _ in 0..6 {
            step_frame(&mut ctx, &mut sw);
        }

        assert!(sw.overlay.visible);
        assert!(sw.highlight_alpha > 0.0);
        assert!(sw.overlay.dim_alpha > 0.0);
        assert_eq!(sw.overlay.items.len(), 3);
        assert_eq!(sw.overlay.items[0].window_idx, c);
        assert_eq!(sw.overlay.items[1].window_idx, b);
        assert_eq!(sw.overlay.items[2].window_idx, a);
        assert!(sw.overlay.items[1].selected);

        // Panel is centered within display bounds.
        let panel_center = sw.overlay.panel_rect.center();
        let disp_center = ctx.io.display_size * 0.5;
        assert!((panel_center.x - disp_center.x).abs() <= 1.0);
        assert!((panel_center.y - disp_center.y).abs() <= 1.0);

        // Rows do not overlap and stay inside panel_rect.
        for pair in sw.overlay.items.windows(2) {
            assert!(pair[0].rect.max.y <= pair[1].rect.min.y);
            assert!(sw.overlay.panel_rect.contains_rect(pair[0].rect));
        }
        assert!(sw.overlay.panel_rect.contains_rect(sw.overlay.items[2].rect));

        // Rendering emits vertices and indices without panicking.
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        sw.render_overlay(&ctx, &mut dl);
        assert!(!dl.vtx_buffer.is_empty());
        assert!(!dl.idx_buffer.is_empty());

        // Foreground convenience helper also works with disjoint borrows.
        ctx.foreground_draw_list.reset_for_new_frame();
        sw.render_overlay_to_foreground(&mut ctx);
        assert!(!ctx.foreground_draw_list.vtx_buffer.is_empty());
    }

    #[test]
    fn single_window_and_empty_focus_lists_never_panic() {
        let mut ctx = Context::new();
        let mut sw = NavWindowingState::new();

        // Zero windows: Ctrl+Tab does nothing.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Tab, true);
        ctx.new_frame();
        assert_eq!(sw.update(&mut ctx), NavWindowingAction::None);
        assert!(!sw.is_active());
        ctx.end_frame();

        // Create a single window and focus it.
        ctx.add_key_event(Key::LeftCtrl, false);
        ctx.add_key_event(Key::Tab, false);
        ctx.new_frame();
        ctx.begin("Only");
        ctx.end();
        ctx.end_frame();
        let only = ctx.find_window_by_name("Only").unwrap();
        ctx.focus_window(only, true);

        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Tab, true);
        ctx.new_frame();
        assert_eq!(sw.update(&mut ctx), NavWindowingAction::Started(only));
        assert_eq!(sw.cycle(&ctx, 1), Some(only));
        assert_eq!(sw.cycle(&ctx, -1), Some(only));
        ctx.begin("Only");
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn compute_rect_clamps_gracefully_on_tiny_display() {
        let r = nav_windowing_list_compute_rect(
            Vec2::new(40.0, 20.0),
            Vec2::new(300.0, 200.0),
            Vec2::new(8.0, 8.0),
            Vec2::new(3.0, 3.0),
            180.0,
            480.0,
        );
        assert!(r.min.x >= 0.0 && r.min.y >= 0.0);
        assert!(r.width() >= 0.0 && r.height() >= 0.0);
    }

    #[test]
    fn arrow_keys_and_enter_commit_and_toggle_layer() {
        let (mut ctx, a, b, _c) = setup_three_windows();
        let mut sw = NavWindowingState::new();

        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_key_event(Key::Tab, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Started(b)
        );

        assert_eq!(sw.toggle_layer(), NavWindowingAction::ToggledLayer(true));
        assert!(sw.toggle_layer);

        // DownArrow advances B -> A.
        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::DownArrow, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Cycled(a)
        );

        // UpArrow moves A -> B.
        ctx.add_key_event(Key::DownArrow, false);
        ctx.add_key_event(Key::UpArrow, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Cycled(b)
        );

        // Enter commits immediately even while Ctrl is still held.
        ctx.add_key_event(Key::UpArrow, false);
        ctx.add_key_event(Key::Enter, true);
        assert_eq!(
            step_frame(&mut ctx, &mut sw),
            NavWindowingAction::Committed(b)
        );
        assert!(!sw.is_active());
        assert!(!sw.toggle_layer);
        assert_eq!(ctx.nav_window_idx, b);
    }
}
