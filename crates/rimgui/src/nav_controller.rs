// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! End-to-end keyboard and gamepad navigation state machine.
//!
//! Provides logical navigation inputs (`NavInput`), configuration flags
//! (`NavConfigFlags`), directional scoring candidate selection reusing
//! [`Rect`] and [`Vec2`], `Tab`/`Shift+Tab` focus cycling, `Enter`/`Space`
//! activation, `Escape` cancel/close handling, smooth focus highlight
//! rectangle animation, and input repeat timers.

use crate::define_flags;
use crate::types::{Direction, Id, Key, Rect, Vec2, WindowIdx};

// ---------------------------------------------------------------------------
// Configuration & item flags
// ---------------------------------------------------------------------------

define_flags! {
    /// Navigation configuration flags matching Dear ImGui's `ImGuiConfigFlags_Nav*`.
    pub struct NavConfigFlags(u32) {
        /// No navigation features enabled.
        const NONE = 0;
        /// Enable keyboard navigation (arrows, Tab, Enter, Space, Escape).
        const NAV_ENABLE_KEYBOARD = 1 << 0;
        /// Enable gamepad navigation (D-pad, face buttons, shoulders).
        const NAV_ENABLE_GAMEPAD = 1 << 1;
        /// Request mouse cursor warping when navigating to an item.
        const NAV_ENABLE_SET_MOUSE_POS = 1 << 2;
        /// Do not capture keyboard inputs during navigation.
        const NAV_NO_CAPTURE_KEYBOARD = 1 << 3;
        /// Pressing Escape will not clear the currently focused item when no popup/active item is open.
        const NAV_NO_ESCAPE_CLEAR_FOCUS = 1 << 4;
        /// Allow directional navigation to wrap around opposite edges when no candidate is ahead.
        const NAV_ALLOW_WRAP = 1 << 5;
    }
}

define_flags! {
    /// Per-candidate navigation flags.
    pub struct NavItemFlags(u32) {
        /// Standard focusable item.
        const NONE = 0;
        /// Excluded from Tab / Shift+Tab cycling, still reachable directionally.
        const NO_TAB_STOP = 1 << 0;
        /// Preferred initial focus candidate when nothing is focused.
        const DEFAULT_FOCUS = 1 << 1;
        /// Item is disabled and cannot receive focus or activation.
        const DISABLED = 1 << 2;
        /// Item marks the root of a popup or modal scope.
        const IS_POPUP_ROOT = 1 << 3;
        /// Item behaves like a slider/drag control for directional tweaking.
        const IS_SLIDER = 1 << 4;
    }
}

// ---------------------------------------------------------------------------
// Logical navigation inputs & repeat tracking
// ---------------------------------------------------------------------------

/// Source device that drove the most recent navigation input.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavInputSource {
    #[default]
    None = 0,
    Keyboard = 1,
    Gamepad = 2,
}

/// Logical navigation inputs modeled after Dear ImGui's `ImGuiNavInput`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NavInput {
    /// Activate / click the focused item (`Enter`, `Space`, Gamepad A).
    Activate = 0,
    /// Cancel / close popup / clear active or focus (`Escape`, Gamepad B).
    Cancel = 1,
    /// Enter text/numeric input mode on focused widget (`F2`, Gamepad Y).
    Input = 2,
    /// Toggle menu bar or windowing overlay (`Alt`, Gamepad X).
    Menu = 3,
    /// Move focus left (`LeftArrow`, D-pad Left).
    DpadLeft = 4,
    /// Move focus right (`RightArrow`, D-pad Right).
    DpadRight = 5,
    /// Move focus up (`UpArrow`, D-pad Up).
    DpadUp = 6,
    /// Move focus down (`DownArrow`, D-pad Down).
    DpadDown = 7,
    /// Cycle to previous tab stop (`Shift+Tab`, Shoulder L1).
    FocusPrev = 8,
    /// Cycle to next tab stop (`Tab`, Shoulder R1).
    FocusNext = 9,
    /// Hold modifier for slower/finer tweak repeat.
    TweakSlow = 10,
    /// Hold modifier for faster repeat.
    TweakFast = 11,
}

impl NavInput {
    pub const COUNT: usize = 12;

    /// All navigation inputs in enum discriminant order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Activate,
        Self::Cancel,
        Self::Input,
        Self::Menu,
        Self::DpadLeft,
        Self::DpadRight,
        Self::DpadUp,
        Self::DpadDown,
        Self::FocusPrev,
        Self::FocusNext,
        Self::TweakSlow,
        Self::TweakFast,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_direction(dir: Direction) -> Option<Self> {
        match dir {
            Direction::Left => Some(Self::DpadLeft),
            Direction::Right => Some(Self::DpadRight),
            Direction::Up => Some(Self::DpadUp),
            Direction::Down => Some(Self::DpadDown),
            Direction::None => None,
        }
    }

    #[inline]
    pub const fn to_direction(self) -> Option<Direction> {
        match self {
            Self::DpadLeft => Some(Direction::Left),
            Self::DpadRight => Some(Direction::Right),
            Self::DpadUp => Some(Direction::Up),
            Self::DpadDown => Some(Direction::Down),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_directional(self) -> bool {
        matches!(
            self,
            Self::DpadLeft | Self::DpadRight | Self::DpadUp | Self::DpadDown
        )
    }
}

/// Timing parameters for key/button hold repeat.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavRepeatConfig {
    /// Seconds to wait after initial press before the first repeat fires.
    pub initial_delay: f32,
    /// Seconds between subsequent repeats.
    pub repeat_rate: f32,
    /// Seconds between repeats when `TweakFast` is held.
    pub fast_repeat_rate: f32,
    /// Multiplier applied to repeat rate when `TweakSlow` is held (e.g. `2.0` slows down).
    pub slow_rate_multiplier: f32,
}

impl Default for NavRepeatConfig {
    fn default() -> Self {
        Self {
            initial_delay: 0.275,
            repeat_rate: 0.050,
            fast_repeat_rate: 0.025,
            slow_rate_multiplier: 2.0,
        }
    }
}

/// Per-input state with edge detection and repeat timer tracking.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct NavInputState {
    pub down: bool,
    pub prev_down: bool,
    pub analog: f32,
    pub down_duration: f32,
    pub repeat_timer: f32,
    pub repeat_count: u32,
    pub triggered: bool,
    pub source: NavInputSource,
}

impl NavInputState {
    /// True on the exact frame the input transitioned from up to down.
    #[inline]
    pub fn is_pressed(&self) -> bool {
        self.down && !self.prev_down
    }

    /// True on the exact frame the input transitioned from down to up.
    #[inline]
    pub fn is_released(&self) -> bool {
        !self.down && self.prev_down
    }

    /// Advance the input's edge/repeat timer by `dt` seconds.
    ///
    /// Returns `true` if the input fired on this frame (initial press or repeat tick).
    pub fn advance(&mut self, dt: f32, initial_delay: f32, repeat_rate: f32) -> bool {
        let dt = sanitize_dt(dt);
        self.triggered = false;

        if self.down {
            if !self.prev_down {
                self.down_duration = 0.0;
                self.repeat_timer = initial_delay.max(0.0);
                self.repeat_count = 0;
                self.triggered = true;
            } else {
                self.down_duration += dt;
                let rate = repeat_rate.max(0.001);
                if dt > 0.0 {
                    self.repeat_timer -= dt;
                    if self.repeat_timer <= 0.0 {
                        // Carry remainder cleanly without spiraling on large dt spikes.
                        self.repeat_timer = (self.repeat_timer + rate).max(0.0);
                        self.repeat_count = self.repeat_count.saturating_add(1);
                        self.triggered = true;
                    }
                }
            }
        } else {
            self.down_duration = -1.0;
            self.repeat_timer = 0.0;
            self.repeat_count = 0;
        }

        self.triggered
    }

    /// Commit current `down` state into `prev_down` at the end of a frame.
    #[inline]
    pub fn end_frame(&mut self) {
        self.prev_down = self.down;
        self.triggered = false;
    }

    #[inline]
    pub fn set(&mut self, down: bool, analog: f32, source: NavInputSource) {
        self.down = down;
        self.analog = if analog.is_finite() {
            analog.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if down {
            self.source = source;
        }
    }
}

// ---------------------------------------------------------------------------
// Candidates, scoring & directional selection
// ---------------------------------------------------------------------------

/// A navigable widget candidate registered for the current frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavCandidate {
    pub id: Id,
    pub rect: Rect,
    pub order: u32,
    pub flags: NavItemFlags,
    pub window_idx: WindowIdx,
}

impl NavCandidate {
    #[inline]
    pub fn new(id: Id, rect: Rect, order: u32) -> Self {
        Self {
            id,
            rect,
            order,
            flags: NavItemFlags::NONE,
            window_idx: WindowIdx::INVALID,
        }
    }

    #[inline]
    pub fn with_flags(mut self, flags: NavItemFlags) -> Self {
        self.flags = flags;
        self
    }

    #[inline]
    pub fn with_window(mut self, window_idx: WindowIdx) -> Self {
        self.window_idx = window_idx;
        self
    }

    #[inline]
    pub fn is_focusable(&self) -> bool {
        self.id.is_valid()
            && !self.flags.contains(NavItemFlags::DISABLED)
            && !self.rect.is_inverted()
    }

    #[inline]
    pub fn is_tab_stop(&self) -> bool {
        self.is_focusable() && !self.flags.contains(NavItemFlags::NO_TAB_STOP)
    }
}

/// Candidate score tuple ordered from best to worst.
///
/// Mirrors Dear ImGui's tiered navigation scoring:
/// 1. `quadrant` (0 = directly aligned band, 1 = forward cone, 2 = loose forward fallback)
/// 2. `dist_box` (edge-to-edge box distance with perpendicular bias)
/// 3. `dist_center` (Manhattan/Euclidean distance between rect centers)
/// 4. `dist_axial` (primary-axis distance along the movement direction)
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavScore {
    pub quadrant: u8,
    pub dist_box: f32,
    pub dist_center: f32,
    pub dist_axial: f32,
    pub order: u32,
}

impl NavScore {
    /// Returns `true` if `self` is strictly better (smaller score) than `other`.
    pub fn is_better_than(&self, other: &Self) -> bool {
        if self.quadrant != other.quadrant {
            return self.quadrant < other.quadrant;
        }
        if (self.dist_box - other.dist_box).abs() > 0.001 {
            return self.dist_box < other.dist_box;
        }
        if (self.dist_center - other.dist_center).abs() > 0.001 {
            return self.dist_center < other.dist_center;
        }
        if (self.dist_axial - other.dist_axial).abs() > 0.001 {
            return self.dist_axial < other.dist_axial;
        }
        self.order < other.order
    }
}

/// Compute a directional navigation score for moving from `reference` to `candidate`
/// along `dir`. Returns `None` if the candidate is not in the forward half-space.
pub fn score_nav_candidate(
    reference: Rect,
    candidate: &NavCandidate,
    dir: Direction,
) -> Option<NavScore> {
    if dir == Direction::None || !candidate.is_focusable() {
        return None;
    }

    let ref_c = reference.center();
    let cand_c = candidate.rect.center();
    let delta = cand_c - ref_c;

    // Project displacement onto primary (forward) and secondary (perpendicular) axes.
    let (primary_delta, perp_delta, primary_gap, perp_gap, band_overlap) = match dir {
        Direction::Right => {
            let p_gap = candidate.rect.min.x - reference.max.x;
            let o_gap = interval_gap(
                reference.min.y,
                reference.max.y,
                candidate.rect.min.y,
                candidate.rect.max.y,
            );
            (delta.x, delta.y.abs(), p_gap, o_gap, o_gap <= 0.0)
        }
        Direction::Left => {
            let p_gap = reference.min.x - candidate.rect.max.x;
            let o_gap = interval_gap(
                reference.min.y,
                reference.max.y,
                candidate.rect.min.y,
                candidate.rect.max.y,
            );
            (-delta.x, delta.y.abs(), p_gap, o_gap, o_gap <= 0.0)
        }
        Direction::Down => {
            let p_gap = candidate.rect.min.y - reference.max.y;
            let o_gap = interval_gap(
                reference.min.x,
                reference.max.x,
                candidate.rect.min.x,
                candidate.rect.max.x,
            );
            (delta.y, delta.x.abs(), p_gap, o_gap, o_gap <= 0.0)
        }
        Direction::Up => {
            let p_gap = reference.min.y - candidate.rect.max.y;
            let o_gap = interval_gap(
                reference.min.x,
                reference.max.x,
                candidate.rect.min.x,
                candidate.rect.max.x,
            );
            (-delta.y, delta.x.abs(), p_gap, o_gap, o_gap <= 0.0)
        }
        Direction::None => return None,
    };

    // Candidate center must lie strictly forward along the movement direction.
    if primary_delta <= 0.001 {
        return None;
    }

    let dist_axial = primary_delta;
    let dist_center = (delta.x * delta.x + delta.y * delta.y).sqrt();
    let clamped_primary_gap = primary_gap.max(0.0);

    // Tiered quadrant classification:
    // 0: overlaps reference band along perpendicular axis (ideal lane match)
    // 1: within forward 45-degree cone (primary >= perpendicular)
    // 2: elsewhere in forward half-space
    let quadrant = if band_overlap && primary_gap >= -0.001 {
        0
    } else if primary_delta >= perp_delta {
        1
    } else {
        2
    };

    // Weighted box distance biases strongly toward lane-aligned items.
    let dist_box = clamped_primary_gap + perp_gap * 2.5 + if band_overlap { 0.0 } else { 1.0 };

    Some(NavScore {
        quadrant,
        dist_box,
        dist_center,
        dist_axial,
        order: candidate.order,
    })
}

/// Select the best candidate in `dir` relative to `reference`, skipping `current_id`.
///
/// If `allow_wrap` is true and no forward candidate exists, wraps around by projecting
/// the reference rect just past the opposite edge of the candidates' bounding box.
/// Returns `(index_in_slice, wrapped)`.
pub fn find_best_nav_candidate(
    candidates: &[NavCandidate],
    current_id: Id,
    reference: Rect,
    dir: Direction,
    allow_wrap: bool,
) -> Option<(usize, bool)> {
    if dir == Direction::None || candidates.is_empty() {
        return None;
    }

    if let Some(idx) = find_best_forward(candidates, current_id, reference, dir) {
        return Some((idx, false));
    }

    if !allow_wrap {
        return None;
    }

    // Compute bounds of all other focusable candidates for wrapping.
    let mut bounds: Option<Rect> = None;
    for c in candidates {
        if !c.is_focusable() {
            continue;
        }
        bounds = Some(match bounds {
            None => c.rect,
            Some(b) => Rect::new(b.min.min(c.rect.min), b.max.max(c.rect.max)),
        });
    }
    let bounds = bounds?;

    // Place a virtual reference rect just outside the opposite edge, preserving
    // the current perpendicular span so lane alignment stays intuitive on wrap.
    let pad = 1.0;
    let wrapped_ref = match dir {
        Direction::Right => Rect::from_coords(
            bounds.min.x - reference.width().max(1.0) - pad,
            reference.min.y,
            bounds.min.x - pad,
            reference.max.y,
        ),
        Direction::Left => Rect::from_coords(
            bounds.max.x + pad,
            reference.min.y,
            bounds.max.x + reference.width().max(1.0) + pad,
            reference.max.y,
        ),
        Direction::Down => Rect::from_coords(
            reference.min.x,
            bounds.min.y - reference.height().max(1.0) - pad,
            reference.max.x,
            bounds.min.y - pad,
        ),
        Direction::Up => Rect::from_coords(
            reference.min.x,
            bounds.max.y + pad,
            reference.max.x,
            bounds.max.y + reference.height().max(1.0) + pad,
        ),
        Direction::None => return None,
    };

    find_best_forward(candidates, current_id, wrapped_ref, dir).map(|idx| (idx, true))
}

fn find_best_forward(
    candidates: &[NavCandidate],
    current_id: Id,
    reference: Rect,
    dir: Direction,
) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    let mut best_score: Option<NavScore> = None;

    for (i, cand) in candidates.iter().enumerate() {
        if cand.id == current_id || !cand.is_focusable() {
            continue;
        }
        if let Some(score) = score_nav_candidate(reference, cand, dir) {
            let replace = match &best_score {
                None => true,
                Some(b) => score.is_better_than(b),
            };
            if replace {
                best_score = Some(score);
                best_idx = Some(i);
            }
        }
    }

    best_idx
}

#[inline]
fn interval_gap(a_min: f32, a_max: f32, b_min: f32, b_max: f32) -> f32 {
    if b_min > a_max {
        b_min - a_max
    } else if a_min > b_max {
        a_min - b_max
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Focus highlight rect animation
// ---------------------------------------------------------------------------

/// Smoothly animated focus highlight rectangle.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavHighlightAnim {
    pub current_rect: Rect,
    pub target_rect: Rect,
    pub alpha: f32,
    pub target_alpha: f32,
    /// Exponential position/size interpolation speed (higher = snappier).
    pub move_speed: f32,
    /// Exponential alpha fade-in speed.
    pub fade_in_speed: f32,
    /// Exponential alpha fade-out speed.
    pub fade_out_speed: f32,
    has_rect: bool,
}

impl Default for NavHighlightAnim {
    fn default() -> Self {
        Self {
            current_rect: Rect::ZERO,
            target_rect: Rect::ZERO,
            alpha: 0.0,
            target_alpha: 0.0,
            move_speed: 18.0,
            fade_in_speed: 16.0,
            fade_out_speed: 10.0,
            has_rect: false,
        }
    }
}

impl NavHighlightAnim {
    /// Immediately snap the highlight rect to `rect` with full opacity.
    pub fn snap_to(&mut self, rect: Rect) {
        self.current_rect = rect;
        self.target_rect = rect;
        self.alpha = 1.0;
        self.target_alpha = 1.0;
        self.has_rect = true;
    }

    /// Set a new target rectangle and visibility state.
    ///
    /// If no rectangle has been set previously and `visible` is true, snaps
    /// position immediately while fading alpha in cleanly.
    pub fn set_target(&mut self, rect: Rect, visible: bool) {
        if !self.has_rect && visible {
            self.current_rect = rect;
            self.has_rect = true;
        }
        self.target_rect = rect;
        self.target_alpha = if visible { 1.0 } else { 0.0 };
    }

    /// Hide the highlight by fading its alpha out toward zero.
    pub fn hide(&mut self) {
        self.target_alpha = 0.0;
    }

    /// Advance animation by `dt` seconds.
    pub fn update(&mut self, dt: f32) {
        let dt = sanitize_dt(dt);
        if dt <= 0.0 {
            return;
        }

        let move_t = exp_smooth_factor(self.move_speed, dt);
        self.current_rect = lerp_rect(self.current_rect, self.target_rect, move_t);

        let alpha_speed = if self.target_alpha > self.alpha {
            self.fade_in_speed
        } else {
            self.fade_out_speed
        };
        let alpha_t = exp_smooth_factor(alpha_speed, dt);
        self.alpha += (self.target_alpha - self.alpha) * alpha_t;

        if (self.target_alpha - self.alpha).abs() < 0.001 {
            self.alpha = self.target_alpha;
        }
        if rect_approx_eq(self.current_rect, self.target_rect, 0.05) {
            self.current_rect = self.target_rect;
        }
    }

    #[inline]
    pub fn display_rect(&self) -> Rect {
        self.current_rect
    }

    #[inline]
    pub fn alpha(&self) -> f32 {
        self.alpha.clamp(0.0, 1.0)
    }

    #[inline]
    pub fn is_visible(&self) -> bool {
        self.alpha > 0.001
    }

    #[inline]
    pub fn is_settled(&self) -> bool {
        (self.alpha - self.target_alpha).abs() <= 0.001
            && rect_approx_eq(self.current_rect, self.target_rect, 0.05)
    }
}

#[inline]
fn sanitize_dt(dt: f32) -> f32 {
    if dt.is_finite() && dt > 0.0 {
        dt.min(0.25)
    } else {
        0.0
    }
}

#[inline]
fn exp_smooth_factor(speed: f32, dt: f32) -> f32 {
    (1.0 - (-speed.max(0.0) * dt).exp()).clamp(0.0, 1.0)
}

#[inline]
fn lerp_vec2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

#[inline]
fn lerp_rect(a: Rect, b: Rect, t: f32) -> Rect {
    Rect::new(lerp_vec2(a.min, b.min, t), lerp_vec2(a.max, b.max, t))
}

#[inline]
fn rect_approx_eq(a: Rect, b: Rect, eps: f32) -> bool {
    (a.min.x - b.min.x).abs() <= eps
        && (a.min.y - b.min.y).abs() <= eps
        && (a.max.x - b.max.x).abs() <= eps
        && (a.max.y - b.max.y).abs() <= eps
}

// ---------------------------------------------------------------------------
// Navigation actions & controller state machine
// ---------------------------------------------------------------------------

/// High-level action produced by [`NavController::process_navigation`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum NavAction {
    /// Focus moved to a different item.
    FocusChanged {
        id: Id,
        rect: Rect,
        wrapped: bool,
    },
    /// Directional movement selected a new item.
    MoveDirection {
        dir: Direction,
        id: Id,
        rect: Rect,
        wrapped: bool,
    },
    /// Focused item was activated (`Enter`, `Space`, Gamepad A).
    Activate { id: Id, source: NavInputSource },
    /// Cancel/close was triggered (`Escape`, Gamepad B).
    Cancel {
        closed_popup: bool,
        cleared_active: bool,
        cleared_focus: bool,
    },
    /// Input/edit mode requested on focused item (`F2`, Gamepad Y).
    BeginInput { id: Id },
    /// Menu/windowing toggle requested (`Alt`, Gamepad X).
    MenuToggle,
}

/// Complete keyboard and gamepad navigation controller.
#[derive(Clone, Debug)]
pub struct NavController {
    pub config_flags: NavConfigFlags,
    pub repeat_config: NavRepeatConfig,
    pub highlight: NavHighlightAnim,

    focused_id: Id,
    focused_rect: Rect,
    focused_window: WindowIdx,
    active_id: Id,
    nav_visible: bool,
    nav_active: bool,
    last_source: NavInputSource,
    popup_depth: u32,
    next_order: u32,
    shift_down: bool,

    inputs: [NavInputState; NavInput::COUNT],
    candidates: Vec<NavCandidate>,
}

impl Default for NavController {
    fn default() -> Self {
        Self::new(
            NavConfigFlags::NAV_ENABLE_KEYBOARD | NavConfigFlags::NAV_ENABLE_GAMEPAD,
        )
    }
}

impl NavController {
    pub fn new(config_flags: NavConfigFlags) -> Self {
        Self {
            config_flags,
            repeat_config: NavRepeatConfig::default(),
            highlight: NavHighlightAnim::default(),
            focused_id: Id::INVALID,
            focused_rect: Rect::ZERO,
            focused_window: WindowIdx::INVALID,
            active_id: Id::INVALID,
            nav_visible: false,
            nav_active: false,
            last_source: NavInputSource::None,
            popup_depth: 0,
            next_order: 0,
            shift_down: false,
            inputs: [NavInputState::default(); NavInput::COUNT],
            candidates: Vec::new(),
        }
    }

    // -- Frame lifecycle ----------------------------------------------------

    /// Prepare the controller for a new frame, clearing per-frame candidates and
    /// advancing input repeat timers and highlight animation.
    pub fn begin_frame(&mut self, dt: f32) {
        self.candidates.clear();
        self.next_order = 0;

        let effective_rate = self.effective_repeat_rate();
        let initial_delay = self.repeat_config.initial_delay;
        for input in &mut self.inputs {
            input.advance(dt, initial_delay, effective_rate);
        }

        self.highlight.update(dt);
    }

    /// Commit input states for the frame after processing navigation actions.
    pub fn end_frame(&mut self) {
        for input in &mut self.inputs {
            input.end_frame();
        }
    }

    /// Register a navigable candidate for the current frame.
    pub fn register_candidate(&mut self, mut candidate: NavCandidate) {
        if candidate.order == 0 && self.next_order > 0 {
            candidate.order = self.next_order;
        } else {
            self.next_order = self.next_order.max(candidate.order);
        }
        self.next_order = self.next_order.saturating_add(1);
        self.candidates.push(candidate);
    }

    /// Convenience helper to register an item with sequential submission order.
    pub fn register_item(
        &mut self,
        id: Id,
        rect: Rect,
        flags: NavItemFlags,
        window_idx: WindowIdx,
    ) {
        let order = self.next_order;
        self.next_order = self.next_order.saturating_add(1);
        self.candidates.push(NavCandidate {
            id,
            rect,
            order,
            flags,
            window_idx,
        });
    }

    // -- Input feeding ------------------------------------------------------

    /// Directly set a logical [`NavInput`] state.
    pub fn set_input(&mut self, input: NavInput, down: bool, analog: f32, source: NavInputSource) {
        self.inputs[input.index()].set(down, analog, source);
        if down {
            self.last_source = source;
        }
    }

    /// Track Shift modifier state for `Tab` vs `Shift+Tab`.
    pub fn set_shift_down(&mut self, down: bool) {
        self.shift_down = down;
    }

    /// Map a keyboard [`Key`] event into logical navigation inputs.
    pub fn apply_key_event(&mut self, key: Key, down: bool, shift: bool, _alt: bool) {
        if !self.config_flags.contains(NavConfigFlags::NAV_ENABLE_KEYBOARD) {
            return;
        }
        self.shift_down = shift;
        let src = NavInputSource::Keyboard;
        match key {
            Key::Tab => {
                if shift {
                    self.set_input(NavInput::FocusPrev, down, if down { 1.0 } else { 0.0 }, src);
                    if down {
                        self.set_input(NavInput::FocusNext, false, 0.0, src);
                    }
                } else {
                    self.set_input(NavInput::FocusNext, down, if down { 1.0 } else { 0.0 }, src);
                    if down {
                        self.set_input(NavInput::FocusPrev, false, 0.0, src);
                    }
                }
            }
            Key::LeftArrow => {
                self.set_input(NavInput::DpadLeft, down, if down { 1.0 } else { 0.0 }, src);
            }
            Key::RightArrow => {
                self.set_input(NavInput::DpadRight, down, if down { 1.0 } else { 0.0 }, src);
            }
            Key::UpArrow => {
                self.set_input(NavInput::DpadUp, down, if down { 1.0 } else { 0.0 }, src);
            }
            Key::DownArrow => {
                self.set_input(NavInput::DpadDown, down, if down { 1.0 } else { 0.0 }, src);
            }
            Key::Enter | Key::KeyPadEnter | Key::Space => {
                self.set_input(NavInput::Activate, down, if down { 1.0 } else { 0.0 }, src);
            }
            Key::Escape => {
                self.set_input(NavInput::Cancel, down, if down { 1.0 } else { 0.0 }, src);
            }
            Key::F2 => {
                self.set_input(NavInput::Input, down, if down { 1.0 } else { 0.0 }, src);
            }
            _ => {}
        }
    }

    /// Feed a gamepad state snapshot into logical navigation inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_gamepad_state(
        &mut self,
        left: bool,
        right: bool,
        up: bool,
        down: bool,
        activate: bool,
        cancel: bool,
        focus_prev: bool,
        focus_next: bool,
    ) {
        if !self.config_flags.contains(NavConfigFlags::NAV_ENABLE_GAMEPAD) {
            return;
        }
        let src = NavInputSource::Gamepad;
        let to_f = |b: bool| if b { 1.0 } else { 0.0 };
        self.set_input(NavInput::DpadLeft, left, to_f(left), src);
        self.set_input(NavInput::DpadRight, right, to_f(right), src);
        self.set_input(NavInput::DpadUp, up, to_f(up), src);
        self.set_input(NavInput::DpadDown, down, to_f(down), src);
        self.set_input(NavInput::Activate, activate, to_f(activate), src);
        self.set_input(NavInput::Cancel, cancel, to_f(cancel), src);
        self.set_input(NavInput::FocusPrev, focus_prev, to_f(focus_prev), src);
        self.set_input(NavInput::FocusNext, focus_next, to_f(focus_next), src);
    }

    // -- Navigation state machine evaluation --------------------------------

    /// Process all triggered navigation inputs against the registered candidates
    /// and return emitted [`NavAction`]s.
    pub fn process_navigation(&mut self) -> Vec<NavAction> {
        let mut actions = Vec::new();

        // Sync focused rect with this frame's candidate list if still present.
        if self.focused_id.is_valid() {
            if let Some(cand) = self.candidates.iter().find(|c| c.id == self.focused_id) {
                if cand.is_focusable() {
                    self.focused_rect = cand.rect;
                    self.focused_window = cand.window_idx;
                    self.highlight.set_target(cand.rect, self.nav_visible);
                } else {
                    self.clear_focus();
                }
            }
        }

        // 1. Cancel (Escape / Gamepad B): highest priority.
        if self.input_triggered(NavInput::Cancel) {
            let mut closed_popup = false;
            let mut cleared_active = false;
            let mut cleared_focus = false;

            if self.popup_depth > 0 {
                self.popup_depth -= 1;
                closed_popup = true;
            } else if self.active_id.is_valid() {
                self.active_id = Id::INVALID;
                cleared_active = true;
            } else if self.focused_id.is_valid()
                && !self
                    .config_flags
                    .contains(NavConfigFlags::NAV_NO_ESCAPE_CLEAR_FOCUS)
            {
                self.clear_focus();
                cleared_focus = true;
            }

            if closed_popup || cleared_active || cleared_focus {
                actions.push(NavAction::Cancel {
                    closed_popup,
                    cleared_active,
                    cleared_focus,
                });
            }
            return actions;
        }

        // 2. Menu toggle.
        if self.input_triggered(NavInput::Menu) {
            self.nav_active = true;
            self.nav_visible = true;
            actions.push(NavAction::MenuToggle);
        }

        // 3. Tab / Shift+Tab focus cycling.
        if self.input_triggered(NavInput::FocusNext) {
            self.nav_active = true;
            self.nav_visible = true;
            if let Some((cand, wrapped)) = self.cycle_tab_stop(1) {
                self.set_focus_internal(cand.id, cand.rect, cand.window_idx, false);
                actions.push(NavAction::FocusChanged {
                    id: cand.id,
                    rect: cand.rect,
                    wrapped,
                });
            }
        } else if self.input_triggered(NavInput::FocusPrev) {
            self.nav_active = true;
            self.nav_visible = true;
            if let Some((cand, wrapped)) = self.cycle_tab_stop(-1) {
                self.set_focus_internal(cand.id, cand.rect, cand.window_idx, false);
                actions.push(NavAction::FocusChanged {
                    id: cand.id,
                    rect: cand.rect,
                    wrapped,
                });
            }
        }

        // 4. Directional navigation (D-pad / Arrow keys).
        if let Some(dir) = self.triggered_direction() {
            self.nav_active = true;
            self.nav_visible = true;
            let allow_wrap = self.config_flags.contains(NavConfigFlags::NAV_ALLOW_WRAP);

            let selected = if self.focused_id.is_valid() {
                find_best_nav_candidate(
                    &self.candidates,
                    self.focused_id,
                    self.focused_rect,
                    dir,
                    allow_wrap,
                )
            } else {
                self.pick_initial_focus().map(|idx| (idx, false))
            };

            if let Some((idx, wrapped)) = selected {
                let cand = self.candidates[idx];
                self.set_focus_internal(cand.id, cand.rect, cand.window_idx, false);
                actions.push(NavAction::MoveDirection {
                    dir,
                    id: cand.id,
                    rect: cand.rect,
                    wrapped,
                });
                actions.push(NavAction::FocusChanged {
                    id: cand.id,
                    rect: cand.rect,
                    wrapped,
                });
            }
        }

        // 5. Activate (Enter / Space / Gamepad A).
        if self.input_triggered(NavInput::Activate) {
            let src = self.inputs[NavInput::Activate.index()].source;
            if !self.focused_id.is_valid() {
                if let Some(idx) = self.pick_initial_focus() {
                    let cand = self.candidates[idx];
                    self.nav_active = true;
                    self.nav_visible = true;
                    self.set_focus_internal(cand.id, cand.rect, cand.window_idx, true);
                    actions.push(NavAction::FocusChanged {
                        id: cand.id,
                        rect: cand.rect,
                        wrapped: false,
                    });
                }
            }
            if self.focused_id.is_valid() {
                self.active_id = self.focused_id;
                actions.push(NavAction::Activate {
                    id: self.focused_id,
                    source: src,
                });
            }
        }

        // 6. Text/numeric input mode request.
        if self.input_triggered(NavInput::Input) && self.focused_id.is_valid() {
            actions.push(NavAction::BeginInput {
                id: self.focused_id,
            });
        }

        actions
    }

    // -- Explicit state mutation & accessors --------------------------------

    /// Focus an item explicitly. If `snap` is true, the highlight rect jumps immediately.
    pub fn focus_id(&mut self, id: Id, rect: Rect, window_idx: WindowIdx, snap: bool) {
        self.nav_active = true;
        self.nav_visible = true;
        self.set_focus_internal(id, rect, window_idx, snap);
    }

    /// Clear current focus and hide the highlight rectangle.
    pub fn clear_focus(&mut self) {
        self.focused_id = Id::INVALID;
        self.focused_rect = Rect::ZERO;
        self.focused_window = WindowIdx::INVALID;
        self.nav_visible = false;
        self.highlight.hide();
    }

    pub fn set_active_id(&mut self, id: Id) {
        self.active_id = id;
    }

    pub fn push_popup(&mut self) {
        self.popup_depth = self.popup_depth.saturating_add(1);
    }

    pub fn pop_popup(&mut self) {
        self.popup_depth = self.popup_depth.saturating_sub(1);
    }

    pub fn set_popup_depth(&mut self, depth: u32) {
        self.popup_depth = depth;
    }

    #[inline]
    pub fn focused_id(&self) -> Id {
        self.focused_id
    }

    #[inline]
    pub fn focused_rect(&self) -> Rect {
        self.focused_rect
    }

    #[inline]
    pub fn focused_window(&self) -> WindowIdx {
        self.focused_window
    }

    #[inline]
    pub fn active_id(&self) -> Id {
        self.active_id
    }

    #[inline]
    pub fn is_focused(&self, id: Id) -> bool {
        id.is_valid() && self.focused_id == id
    }

    #[inline]
    pub fn is_active(&self, id: Id) -> bool {
        id.is_valid() && self.active_id == id
    }

    #[inline]
    pub fn is_nav_visible(&self) -> bool {
        self.nav_visible
    }

    #[inline]
    pub fn is_nav_active(&self) -> bool {
        self.nav_active
    }

    #[inline]
    pub fn last_source(&self) -> NavInputSource {
        self.last_source
    }

    #[inline]
    pub fn popup_depth(&self) -> u32 {
        self.popup_depth
    }

    #[inline]
    pub fn highlight_rect(&self) -> Rect {
        self.highlight.display_rect()
    }

    #[inline]
    pub fn highlight_alpha(&self) -> f32 {
        self.highlight.alpha()
    }

    #[inline]
    pub fn input_state(&self, input: NavInput) -> &NavInputState {
        &self.inputs[input.index()]
    }

    #[inline]
    pub fn candidate_count(&self) -> usize {
        self.candidates.len()
    }

    // -- Internal helpers ---------------------------------------------------

    fn set_focus_internal(&mut self, id: Id, rect: Rect, window_idx: WindowIdx, snap: bool) {
        self.focused_id = id;
        self.focused_rect = rect;
        self.focused_window = window_idx;
        if snap {
            self.highlight.snap_to(rect);
        } else {
            self.highlight.set_target(rect, self.nav_visible);
        }
    }

    fn effective_repeat_rate(&self) -> f32 {
        let mut rate = self.repeat_config.repeat_rate;
        if self.inputs[NavInput::TweakFast.index()].down {
            rate = self.repeat_config.fast_repeat_rate;
        } else if self.inputs[NavInput::TweakSlow.index()].down {
            rate *= self.repeat_config.slow_rate_multiplier;
        }
        rate.max(0.001)
    }

    #[inline]
    fn input_triggered(&self, input: NavInput) -> bool {
        self.inputs[input.index()].triggered
    }

    fn triggered_direction(&self) -> Option<Direction> {
        for dir in [
            Direction::Left,
            Direction::Right,
            Direction::Up,
            Direction::Down,
        ] {
            if let Some(input) = NavInput::from_direction(dir) {
                if self.input_triggered(input) {
                    return Some(dir);
                }
            }
        }
        None
    }

    fn pick_initial_focus(&self) -> Option<usize> {
        // Prefer explicit DEFAULT_FOCUS item first.
        if let Some((idx, _)) = self
            .candidates
            .iter()
            .enumerate()
            .find(|(_, c)| c.is_focusable() && c.flags.contains(NavItemFlags::DEFAULT_FOCUS))
        {
            return Some(idx);
        }
        // Otherwise pick the first focusable item.
        self.candidates
            .iter()
            .enumerate()
            .find(|(_, c)| c.is_focusable())
            .map(|(idx, _)| idx)
    }

    fn cycle_tab_stop(&self, step: i32) -> Option<(NavCandidate, bool)> {
        let mut stops: Vec<NavCandidate> = self
            .candidates
            .iter()
            .copied()
            .filter(|c| c.is_tab_stop())
            .collect();
        if stops.is_empty() {
            return None;
        }
        stops.sort_by_key(|c| c.order);

        let cur_pos = stops.iter().position(|c| c.id == self.focused_id);
        let len = stops.len();

        let (next_pos, wrapped) = match cur_pos {
            None => {
                if step >= 0 {
                    (0, false)
                } else {
                    (len - 1, false)
                }
            }
            Some(pos) => {
                if step >= 0 {
                    if pos + 1 < len {
                        (pos + 1, false)
                    } else {
                        (0, true)
                    }
                } else if pos > 0 {
                    (pos - 1, false)
                } else {
                    (len - 1, true)
                }
            }
        };

        Some((stops[next_pos], wrapped))
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u32) -> Id {
        Id(n)
    }

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::from_pos_size(Vec2::new(x, y), Vec2::new(w, h))
    }

    fn register_grid(nav: &mut NavController) {
        // 2x2 grid:
        // [1] [2]
        // [3] [4]
        nav.register_item(id(1), rect(10.0, 10.0, 80.0, 30.0), NavItemFlags::NONE, WindowIdx(0));
        nav.register_item(id(2), rect(110.0, 10.0, 80.0, 30.0), NavItemFlags::NONE, WindowIdx(0));
        nav.register_item(id(3), rect(10.0, 60.0, 80.0, 30.0), NavItemFlags::NONE, WindowIdx(0));
        nav.register_item(id(4), rect(110.0, 60.0, 80.0, 30.0), NavItemFlags::NONE, WindowIdx(0));
    }

    #[test]
    fn directional_scoring_picks_closest_aligned_neighbor() {
        let mut nav = NavController::default();
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        nav.focus_id(id(1), rect(10.0, 10.0, 80.0, 30.0), WindowIdx(0), true);

        // Move right: 1 -> 2
        nav.apply_key_event(Key::RightArrow, true, false, false);
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        let actions = nav.process_navigation();
        assert_eq!(nav.focused_id(), id(2));
        assert!(actions.iter().any(|a| matches!(
            a,
            NavAction::MoveDirection { dir: Direction::Right, id: target, wrapped: false, .. }
                if *target == id(2)
        )));
        nav.end_frame();
        nav.apply_key_event(Key::RightArrow, false, false, false);

        // Move down: 2 -> 4
        nav.apply_key_event(Key::DownArrow, true, false, false);
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        nav.process_navigation();
        assert_eq!(nav.focused_id(), id(4));
        nav.end_frame();
        nav.apply_key_event(Key::DownArrow, false, false, false);

        // Move left: 4 -> 3
        nav.apply_key_event(Key::LeftArrow, true, false, false);
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        nav.process_navigation();
        assert_eq!(nav.focused_id(), id(3));
        nav.end_frame();
        nav.apply_key_event(Key::LeftArrow, false, false, false);

        // Move up: 3 -> 1
        nav.apply_key_event(Key::UpArrow, true, false, false);
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        nav.process_navigation();
        assert_eq!(nav.focused_id(), id(1));
        nav.end_frame();
    }

    #[test]
    fn directional_wrap_when_enabled() {
        let mut nav = NavController::new(
            NavConfigFlags::NAV_ENABLE_KEYBOARD | NavConfigFlags::NAV_ALLOW_WRAP,
        );
        nav.focus_id(id(2), rect(110.0, 10.0, 80.0, 30.0), WindowIdx(0), true);
        nav.apply_key_event(Key::RightArrow, true, false, false);
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        let actions = nav.process_navigation();
        assert_eq!(nav.focused_id(), id(1));
        assert!(actions.iter().any(|a| matches!(
            a,
            NavAction::MoveDirection { wrapped: true, id: target, .. } if *target == id(1)
        )));
    }

    #[test]
    fn tab_and_shift_tab_cycle_skipping_no_tab_stop_and_disabled() {
        let mut nav = NavController::default();

        let register = |n: &mut NavController| {
            n.register_item(id(10), rect(0.0, 0.0, 50.0, 20.0), NavItemFlags::NONE, WindowIdx(0));
            n.register_item(
                id(20),
                rect(60.0, 0.0, 50.0, 20.0),
                NavItemFlags::NO_TAB_STOP,
                WindowIdx(0),
            );
            n.register_item(
                id(30),
                rect(120.0, 0.0, 50.0, 20.0),
                NavItemFlags::DISABLED,
                WindowIdx(0),
            );
            n.register_item(id(40), rect(180.0, 0.0, 50.0, 20.0), NavItemFlags::NONE, WindowIdx(0));
        };

        // First Tab focuses id(10)
        nav.apply_key_event(Key::Tab, true, false, false);
        nav.begin_frame(0.016);
        register(&mut nav);
        nav.process_navigation();
        assert_eq!(nav.focused_id(), id(10));
        nav.end_frame();
        nav.apply_key_event(Key::Tab, false, false, false);

        // Second Tab skips 20 (NO_TAB_STOP) and 30 (DISABLED) -> 40
        nav.begin_frame(0.016);
        nav.end_frame();
        nav.apply_key_event(Key::Tab, true, false, false);
        nav.begin_frame(0.016);
        register(&mut nav);
        nav.process_navigation();
        assert_eq!(nav.focused_id(), id(40));
        nav.end_frame();
        nav.apply_key_event(Key::Tab, false, false, false);

        // Third Tab wraps around -> 10
        nav.begin_frame(0.016);
        nav.end_frame();
        nav.apply_key_event(Key::Tab, true, false, false);
        nav.begin_frame(0.016);
        register(&mut nav);
        let actions = nav.process_navigation();
        assert_eq!(nav.focused_id(), id(10));
        assert!(actions.iter().any(|a| matches!(
            a,
            NavAction::FocusChanged { wrapped: true, id: target, .. } if *target == id(10)
        )));
        nav.end_frame();
        nav.apply_key_event(Key::Tab, false, false, false);

        // Shift+Tab from 10 wraps backward -> 40
        nav.begin_frame(0.016);
        nav.end_frame();
        nav.apply_key_event(Key::Tab, true, true, false);
        nav.begin_frame(0.016);
        register(&mut nav);
        let actions = nav.process_navigation();
        assert_eq!(nav.focused_id(), id(40));
        assert!(actions.iter().any(|a| matches!(
            a,
            NavAction::FocusChanged { wrapped: true, id: target, .. } if *target == id(40)
        )));
    }

    #[test]
    fn enter_and_space_activate_focused_or_default_item() {
        let mut nav = NavController::default();

        // Enter with no focus picks DEFAULT_FOCUS item and activates it.
        nav.apply_key_event(Key::Enter, true, false, false);
        nav.begin_frame(0.016);
        nav.register_item(id(1), rect(0.0, 0.0, 40.0, 20.0), NavItemFlags::NONE, WindowIdx(0));
        nav.register_item(
            id(2),
            rect(50.0, 0.0, 40.0, 20.0),
            NavItemFlags::DEFAULT_FOCUS,
            WindowIdx(0),
        );
        let actions = nav.process_navigation();
        assert_eq!(nav.focused_id(), id(2));
        assert_eq!(nav.active_id(), id(2));
        assert!(actions.iter().any(|a| matches!(
            a,
            NavAction::Activate { id: target, source: NavInputSource::Keyboard } if *target == id(2)
        )));
        nav.end_frame();
        nav.apply_key_event(Key::Enter, false, false, false);

        // Space also activates.
        nav.begin_frame(0.016);
        nav.end_frame();
        nav.set_active_id(Id::INVALID);
        nav.apply_key_event(Key::Space, true, false, false);
        nav.begin_frame(0.016);
        nav.register_item(id(2), rect(50.0, 0.0, 40.0, 20.0), NavItemFlags::DEFAULT_FOCUS, WindowIdx(0));
        let actions = nav.process_navigation();
        assert!(actions.iter().any(|a| matches!(
            a,
            NavAction::Activate { id: target, .. } if *target == id(2)
        )));
    }

    #[test]
    fn escape_cancel_precedence_popup_then_active_then_focus() {
        let mut nav = NavController::default();
        nav.focus_id(id(5), rect(0.0, 0.0, 40.0, 20.0), WindowIdx(0), true);
        nav.set_active_id(id(5));
        nav.push_popup();

        // 1. Closes popup first.
        nav.apply_key_event(Key::Escape, true, false, false);
        nav.begin_frame(0.016);
        let actions = nav.process_navigation();
        assert_eq!(nav.popup_depth(), 0);
        assert!(nav.active_id().is_valid());
        assert!(nav.focused_id().is_valid());
        assert_eq!(
            actions,
            vec![NavAction::Cancel {
                closed_popup: true,
                cleared_active: false,
                cleared_focus: false,
            }]
        );
        nav.end_frame();
        nav.apply_key_event(Key::Escape, false, false, false);

        // 2. Clears active_id second.
        nav.begin_frame(0.016);
        nav.end_frame();
        nav.apply_key_event(Key::Escape, true, false, false);
        nav.begin_frame(0.016);
        let actions = nav.process_navigation();
        assert!(!nav.active_id().is_valid());
        assert!(nav.focused_id().is_valid());
        assert_eq!(
            actions,
            vec![NavAction::Cancel {
                closed_popup: false,
                cleared_active: true,
                cleared_focus: false,
            }]
        );
        nav.end_frame();
        nav.apply_key_event(Key::Escape, false, false, false);

        // 3. Clears focus third.
        nav.begin_frame(0.016);
        nav.end_frame();
        nav.apply_key_event(Key::Escape, true, false, false);
        nav.begin_frame(0.016);
        let actions = nav.process_navigation();
        assert!(!nav.focused_id().is_valid());
        assert!(!nav.is_nav_visible());
        assert_eq!(
            actions,
            vec![NavAction::Cancel {
                closed_popup: false,
                cleared_active: false,
                cleared_focus: true,
            }]
        );
    }

    #[test]
    fn focus_highlight_rect_interpolates_and_fades() {
        let mut anim = NavHighlightAnim::default();
        let start = rect(0.0, 0.0, 100.0, 30.0);
        let end = rect(200.0, 100.0, 120.0, 40.0);

        anim.set_target(start, true);
        assert_eq!(anim.display_rect(), start);
        assert_eq!(anim.alpha(), 0.0);

        // Fade in over several frames.
        for _ in 0..20 {
            anim.update(0.016);
        }
        assert!(anim.alpha() > 0.9);
        assert!(anim.is_visible());

        // Move target smoothly without instant teleport.
        anim.set_target(end, true);
        anim.update(0.016);
        let mid = anim.display_rect();
        assert!(mid.min.x > start.min.x && mid.min.x < end.min.x);
        assert!(mid.min.y > start.min.y && mid.min.y < end.min.y);

        // Eventually converges to target.
        for _ in 0..60 {
            anim.update(0.016);
        }
        assert!(anim.is_settled());
        assert_eq!(anim.display_rect(), end);

        // Hide fades alpha back to zero.
        anim.hide();
        for _ in 0..60 {
            anim.update(0.016);
        }
        assert!(!anim.is_visible());
        assert_eq!(anim.alpha(), 0.0);
    }

    #[test]
    fn repeat_timer_fires_initial_then_after_delay_at_rate() {
        let mut state = NavInputState::default();
        let delay = 0.25;
        let rate = 0.05;

        state.set(true, 1.0, NavInputSource::Keyboard);
        // Frame 0: initial press triggers immediately.
        assert!(state.advance(0.016, delay, rate));
        state.end_frame();

        // Held before delay elapses: no repeat.
        assert!(!state.advance(0.10, delay, rate));
        state.end_frame();
        assert!(!state.advance(0.10, delay, rate));
        state.end_frame();

        // Crosses 0.25s delay: first repeat fires.
        assert!(state.advance(0.06, delay, rate));
        assert_eq!(state.repeat_count, 1);
        state.end_frame();

        // Subsequent repeat fires at ~0.05s rate.
        assert!(state.advance(0.05, delay, rate));
        assert_eq!(state.repeat_count, 2);
        state.end_frame();

        // Releasing resets repeat counter.
        state.set(false, 0.0, NavInputSource::Keyboard);
        assert!(!state.advance(0.016, delay, rate));
        assert_eq!(state.repeat_count, 0);
    }

    #[test]
    fn gamepad_dpad_and_activate_drive_navigation() {
        let mut nav = NavController::default();
        nav.focus_id(id(1), rect(10.0, 10.0, 80.0, 30.0), WindowIdx(0), true);

        nav.apply_gamepad_state(false, true, false, false, false, false, false, false);
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        nav.process_navigation();
        assert_eq!(nav.focused_id(), id(2));
        assert_eq!(nav.last_source(), NavInputSource::Gamepad);
        nav.end_frame();

        nav.apply_gamepad_state(false, false, false, false, true, false, false, false);
        nav.begin_frame(0.016);
        register_grid(&mut nav);
        let actions = nav.process_navigation();
        assert!(actions.iter().any(|a| matches!(
            a,
            NavAction::Activate { id: target, source: NavInputSource::Gamepad } if *target == id(2)
        )));
    }
}
