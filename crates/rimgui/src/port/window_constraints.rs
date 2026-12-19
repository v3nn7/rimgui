// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Window size constraints, aspect-ratio locking, square locking, step-grid
//! snapping, and viewport display-rect clamping.
//!
//! Pure safe Rust 1:1 port of Dear ImGui's `CalcWindowSizeAfterConstraint`,
//! `ImGuiSizeCallbackData`, `ClampWindowPos`, and the demo `CustomConstraints`
//! helpers (`AspectRatio`, `Square`, `Step`), with zero heap allocations.

use crate::internal::{NextWindowData, Window};
use crate::types::{NextWindowDataFlags, Rect, Style, Vec2, WindowFlags};

// ---------------------------------------------------------------------------
// Callback payload (ImGuiSizeCallbackData)
// ---------------------------------------------------------------------------

/// Mutable payload passed to window size constraint callbacks, matching Dear
/// ImGui's `ImGuiSizeCallbackData`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SizeCallbackData {
    /// Read-only window position (`ImGuiSizeCallbackData::Pos`).
    pub pos: Vec2,
    /// Read-only current full window size (`ImGuiSizeCallbackData::CurrentSize`).
    pub current_size: Vec2,
    /// Proposed window size; callbacks may read and overwrite this field
    /// (`ImGuiSizeCallbackData::DesiredSize`).
    pub desired_size: Vec2,
}

impl SizeCallbackData {
    /// Creates a new callback data packet.
    #[inline]
    pub const fn new(pos: Vec2, current_size: Vec2, desired_size: Vec2) -> Self {
        Self {
            pos,
            current_size,
            desired_size,
        }
    }
}

// ---------------------------------------------------------------------------
// Constraint strategy enums
// ---------------------------------------------------------------------------

/// Controls how [`apply_aspect_ratio_constraint`] derives the constrained size.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AspectRatioMode {
    /// Matches Dear ImGui's `CustomConstraints::AspectRatio`: width drives
    /// height (`y = (x / ratio).trunc()`).
    #[default]
    WidthDrivesHeight = 0,
    /// Height drives width (`x = (y * ratio).trunc()`).
    HeightDrivesWidth,
    /// Uses whichever axis changed more relative to `current_size` so edge
    /// dragging feels responsive on both axes.
    DominantAxis,
    /// Expands to the smallest box with the requested ratio that contains the
    /// desired size.
    OuterBox,
    /// Shrinks to the largest box with the requested ratio that fits inside the
    /// desired size.
    InnerBox,
}

/// Controls how [`apply_square_constraint`] selects the side length.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SquareMode {
    /// Matches Dear ImGui's `CustomConstraints::Square`: `max(x, y)`.
    #[default]
    Max = 0,
    /// Uses the shorter edge: `min(x, y)`.
    Min,
    /// Mirrors width onto height: `(x, x)`.
    FromWidth,
    /// Mirrors height onto width: `(y, y)`.
    FromHeight,
    /// Uses the arithmetic mean: `(x + y) * 0.5`.
    Average,
    /// Uses whichever axis changed more relative to `current_size`.
    DominantAxis,
}

/// Rounding mode used by [`apply_step_constraint`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum StepRounding {
    /// Rounds to the nearest step multiple (matches Dear ImGui's demo `Step`).
    #[default]
    Nearest = 0,
    /// Always rounds down to a step multiple.
    Floor,
    /// Always rounds up to a step multiple.
    Ceil,
}

/// Controls how window position/size are clamped against a viewport rect.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ViewportClampMode {
    /// Matches Dear ImGui's `ClampWindowPos`: keeps at least
    /// `display_window_padding` pixels visible inside the display rect.
    #[default]
    KeepVisible = 0,
    /// Keeps the entire window contained inside the display rect inset by
    /// padding.
    KeepInside,
}

/// Identifies which border or corner handle is being dragged during resize so
/// opposite edges remain anchored when constraints adjust the size.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResizeHandle {
    #[default]
    None = 0,
    Left,
    Right,
    Top,
    Bottom,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl ResizeHandle {
    /// Maps Dear ImGui's border index (`0=Left, 1=Right, 2=Top, 3=Bottom`) to a
    /// [`ResizeHandle`].
    #[inline]
    pub const fn from_border_index(border_idx: usize) -> Self {
        match border_idx {
            0 => Self::Left,
            1 => Self::Right,
            2 => Self::Top,
            3 => Self::Bottom,
            _ => Self::None,
        }
    }

    /// Returns `true` when dragging this handle moves the left edge (anchoring
    /// the right edge).
    #[inline]
    pub const fn moves_left(self) -> bool {
        matches!(self, Self::Left | Self::TopLeft | Self::BottomLeft)
    }

    /// Returns `true` when dragging this handle moves the top edge (anchoring
    /// the bottom edge).
    #[inline]
    pub const fn moves_top(self) -> bool {
        matches!(self, Self::Top | Self::TopLeft | Self::TopRight)
    }
}

// ---------------------------------------------------------------------------
// WindowSizeConstraints
// ---------------------------------------------------------------------------

/// Declarative, allocation-free window size constraint configuration matching
/// Dear ImGui's `SetNextWindowSizeConstraints` plus built-in demo constraints
/// (aspect ratio, square, step grid, viewport clamping).
///
/// Matches Dear ImGui's `-1.0` convention on `min_size` / `max_size`: if either
/// `min` or `max` is negative on a given axis, that axis preserves
/// `current_size`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WindowSizeConstraints {
    /// Minimum allowed size per axis. A negative component (or negative
    /// matching `max_size` component) preserves `current_size` on that axis.
    pub min_size: Vec2,
    /// Maximum allowed size per axis. Defaults to `(f32::MAX, f32::MAX)`.
    pub max_size: Vec2,
    /// Optional width/height ratio (`> 0.0`, finite).
    pub aspect_ratio: Option<f32>,
    /// Axis-resolution strategy when [`aspect_ratio`](Self::aspect_ratio) is set.
    pub aspect_mode: AspectRatioMode,
    /// Optional square-locking mode.
    pub square: Option<SquareMode>,
    /// Step-grid increment per axis. Values `<= 0.0` disable snapping on that axis.
    pub step: Vec2,
    /// Rounding direction for step-grid snapping.
    pub step_rounding: StepRounding,
    /// Non-snapped decoration/padding offset subtracted before step snapping and
    /// added back afterward (e.g., `title_bar_height + menu_bar_height`).
    pub step_origin: Vec2,
    /// When `true`, clamps the window size so it fits within the viewport rect.
    pub clamp_to_viewport: bool,
    /// Clamping policy applied when viewport clamping is active.
    pub clamp_mode: ViewportClampMode,
    /// When `true` and [`aspect_ratio`](Self::aspect_ratio) is set, min/max and
    /// viewport bounds are intersected along the aspect ray so the ratio stays
    /// exact.
    pub preserve_aspect_in_bounds: bool,
    /// Floors the resolved size to integer pixels, matching Dear ImGui's
    /// `IM_FLOOR(new_size)` at the end of `CalcWindowSizeAfterConstraint`.
    pub floor_result: bool,
    /// When `true`, skips enforcing `style.window_min_size` and title-bar
    /// decoration height.
    pub ignore_window_min_size: bool,
}

impl Default for WindowSizeConstraints {
    #[inline]
    fn default() -> Self {
        Self::UNCONSTRAINED
    }
}

impl WindowSizeConstraints {
    /// No size, aspect, square, step, or viewport restrictions; still floors to
    /// integer pixels and honors `style.window_min_size` like Dear ImGui.
    pub const UNCONSTRAINED: Self = Self {
        min_size: Vec2::new(0.0, 0.0),
        max_size: Vec2::new(f32::MAX, f32::MAX),
        aspect_ratio: None,
        aspect_mode: AspectRatioMode::WidthDrivesHeight,
        square: None,
        step: Vec2::new(0.0, 0.0),
        step_rounding: StepRounding::Nearest,
        step_origin: Vec2::new(0.0, 0.0),
        clamp_to_viewport: false,
        clamp_mode: ViewportClampMode::KeepVisible,
        preserve_aspect_in_bounds: false,
        floor_result: true,
        ignore_window_min_size: false,
    };

    /// Creates a new constraint set with explicit `min_size` and `max_size`.
    #[inline]
    pub const fn new(min_size: Vec2, max_size: Vec2) -> Self {
        Self {
            min_size,
            max_size,
            ..Self::UNCONSTRAINED
        }
    }

    /// Creates constraints from a `size_constraint_rect` (`min` / `max`),
    /// matching [`NextWindowData::size_constraint_rect`].
    #[inline]
    pub const fn from_constraint_rect(rect: Rect) -> Self {
        Self::new(rect.min, rect.max)
    }

    /// Creates constraints from [`NextWindowData`] if
    /// [`NextWindowDataFlags::HAS_SIZE_CONSTRAINT`] is set.
    #[inline]
    pub fn from_next_window_data(nwd: &NextWindowData) -> Option<Self> {
        if nwd.flags.contains(NextWindowDataFlags::HAS_SIZE_CONSTRAINT) {
            Some(Self::from_constraint_rect(nwd.size_constraint_rect))
        } else {
            None
        }
    }

    /// Locks width to `width` while leaving height constrained by `[min_h, max_h]`.
    #[inline]
    pub const fn fixed_width(width: f32) -> Self {
        Self::new(Vec2::new(width, 0.0), Vec2::new(width, f32::MAX))
    }

    /// Locks height to `height` while leaving width constrained by `[min_w, max_w]`.
    #[inline]
    pub const fn fixed_height(height: f32) -> Self {
        Self::new(Vec2::new(0.0, height), Vec2::new(f32::MAX, height))
    }

    /// Locks window size to an exact `(width, height)`.
    #[inline]
    pub const fn fixed_size(size: Vec2) -> Self {
        Self::new(size, size)
    }

    /// Returns a `min`/`max` [`Rect`] compatible with
    /// [`NextWindowData::size_constraint_rect`].
    #[inline]
    pub const fn to_constraint_rect(&self) -> Rect {
        Rect::new(self.min_size, self.max_size)
    }

    /// Sets `min_size` and `max_size`.
    #[inline]
    pub const fn with_bounds(mut self, min_size: Vec2, max_size: Vec2) -> Self {
        self.min_size = min_size;
        self.max_size = max_size;
        self
    }

    /// Enables aspect-ratio locking (`width / height`) using the default
    /// [`AspectRatioMode::WidthDrivesHeight`] mode.
    #[inline]
    pub const fn with_aspect_ratio(mut self, ratio: f32) -> Self {
        self.aspect_ratio = Some(ratio);
        self.aspect_mode = AspectRatioMode::WidthDrivesHeight;
        self
    }

    /// Enables aspect-ratio locking (`width / height`) with an explicit mode.
    #[inline]
    pub const fn with_aspect_ratio_ex(mut self, ratio: f32, mode: AspectRatioMode) -> Self {
        self.aspect_ratio = Some(ratio);
        self.aspect_mode = mode;
        self
    }

    /// Keeps the window square (`width == height`) using [`SquareMode::Max`],
    /// matching Dear ImGui's `CustomConstraints::Square`.
    #[inline]
    pub const fn with_square(mut self) -> Self {
        self.square = Some(SquareMode::Max);
        self
    }

    /// Keeps the window square with an explicit [`SquareMode`].
    #[inline]
    pub const fn with_square_ex(mut self, mode: SquareMode) -> Self {
        self.square = Some(mode);
        self
    }

    /// Enables step-grid snapping using [`StepRounding::Nearest`].
    #[inline]
    pub const fn with_step(mut self, step: Vec2) -> Self {
        self.step = step;
        self.step_rounding = StepRounding::Nearest;
        self
    }

    /// Enables step-grid snapping with explicit rounding and decoration origin.
    #[inline]
    pub const fn with_step_ex(
        mut self,
        step: Vec2,
        rounding: StepRounding,
        origin: Vec2,
    ) -> Self {
        self.step = step;
        self.step_rounding = rounding;
        self.step_origin = origin;
        self
    }

    /// Enables clamping against a viewport display rect.
    #[inline]
    pub const fn with_viewport_clamp(mut self, mode: ViewportClampMode) -> Self {
        self.clamp_to_viewport = true;
        self.clamp_mode = mode;
        self
    }

    /// Configures whether min/max and viewport bounds preserve the aspect ray.
    #[inline]
    pub const fn with_preserve_aspect_in_bounds(mut self, preserve: bool) -> Self {
        self.preserve_aspect_in_bounds = preserve;
        self
    }

    /// Configures whether resolved sizes are floored to integer pixels.
    #[inline]
    pub const fn with_floor_result(mut self, floor_result: bool) -> Self {
        self.floor_result = floor_result;
        self
    }

    /// Configures whether `style.window_min_size` and decoration heights are
    /// skipped during final clamping.
    #[inline]
    pub const fn with_ignore_window_min_size(mut self, ignore: bool) -> Self {
        self.ignore_window_min_size = ignore;
        self
    }

    /// Evaluates the constrained size for a window without a custom callback.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        &self,
        pos: Vec2,
        current_size: Vec2,
        desired_size: Vec2,
        style: &Style,
        flags: WindowFlags,
        decoration_up_height: f32,
        viewport_rect: Option<Rect>,
    ) -> Vec2 {
        self.resolve_ex(
            pos,
            current_size,
            desired_size,
            style,
            flags,
            decoration_up_height,
            viewport_rect,
            |_| {},
        )
    }

    /// Full evaluation matching Dear ImGui's `CalcWindowSizeAfterConstraint`,
    /// including a zero-cost safe Rust callback closure equivalent to
    /// `ImGuiSizeCallback`.
    ///
    /// Pipeline order:
    /// 1. Min/max clamp (`< 0.0` on either bound preserves `current_size`).
    /// 2. Square constraint (if enabled).
    /// 3. Aspect-ratio constraint (if enabled).
    /// 4. Step-grid snapping (if enabled).
    /// 5. Re-clamp to `[min_size, max_size]` (optionally along the aspect ray).
    /// 6. Viewport size clamping (if enabled and `viewport_rect` is `Some`).
    /// 7. User callback invocation.
    /// 8. Floor to integer pixels (if `floor_result`).
    /// 9. Style minimum size & decoration height enforcement (unless
    ///    `ignore_window_min_size` or `CHILD_WINDOW | ALWAYS_AUTO_RESIZE`).
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_ex<F>(
        &self,
        pos: Vec2,
        current_size: Vec2,
        desired_size: Vec2,
        style: &Style,
        flags: WindowFlags,
        decoration_up_height: f32,
        viewport_rect: Option<Rect>,
        mut callback: F,
    ) -> Vec2
    where
        F: FnMut(&mut SizeCallbackData),
    {
        let mut new_size = sanitize_vec2(desired_size, sanitize_vec2(current_size, Vec2::ZERO));
        let safe_current = sanitize_vec2(current_size, Vec2::ZERO);

        // 1. Min/max bounds with Dear ImGui `-1` preserve-current-size semantics.
        new_size = clamp_size_min_max(new_size, safe_current, self.min_size, self.max_size);

        // 2. Square constraint.
        if let Some(mode) = self.square {
            new_size = apply_square_constraint_ex(new_size, safe_current, mode);
        }

        // 3. Aspect-ratio constraint.
        let valid_ratio = self
            .aspect_ratio
            .filter(|&r| r.is_finite() && r > 0.0);
        if let Some(ratio) = valid_ratio {
            new_size = apply_aspect_ratio_constraint_ex(
                new_size,
                safe_current,
                ratio,
                self.aspect_mode,
            );
        }

        // 4. Step-grid snapping.
        if self.step.x > 0.0 || self.step.y > 0.0 {
            new_size =
                apply_step_constraint_ex(new_size, self.step, self.step_rounding, self.step_origin);
        }

        // 5. Re-clamp to bounds after square / aspect / step adjustments.
        if self.preserve_aspect_in_bounds {
            if let Some(ratio) = valid_ratio {
                new_size = clamp_size_with_aspect_ratio(
                    new_size,
                    safe_current,
                    self.min_size,
                    self.max_size,
                    ratio,
                );
            } else {
                new_size = clamp_size_min_max(new_size, safe_current, self.min_size, self.max_size);
            }
        } else {
            new_size = clamp_size_min_max(new_size, safe_current, self.min_size, self.max_size);
        }

        // 6. Optional viewport size clamping.
        if self.clamp_to_viewport
            && let Some(vp) = viewport_rect
            && !vp.is_inverted()
        {
            let max_vp_size = match self.clamp_mode {
                ViewportClampMode::KeepVisible => vp.size().max(Vec2::ZERO),
                ViewportClampMode::KeepInside => viewport_safe_rect(vp, style).size(),
            };
            if self.preserve_aspect_in_bounds {
                if let Some(ratio) = valid_ratio {
                    new_size = clamp_size_with_aspect_ratio(
                        new_size,
                        safe_current,
                        Vec2::ZERO,
                        max_vp_size,
                        ratio,
                    );
                } else {
                    new_size = new_size.min(max_vp_size);
                }
            } else {
                new_size = new_size.min(max_vp_size);
            }
        }

        // 7. User callback (`ImGuiSizeCallback`).
        let mut cb_data = SizeCallbackData::new(pos, safe_current, new_size);
        callback(&mut cb_data);
        new_size = sanitize_vec2(cb_data.desired_size, new_size);

        // 8. Integer floor matching Dear ImGui's `IM_FLOOR(new_size)`.
        if self.floor_result {
            new_size = new_size.floor();
        }

        // 9. Minimum window size & titlebar/menubar decoration height.
        if !self.ignore_window_min_size {
            new_size = apply_window_min_size(new_size, style, flags, decoration_up_height);
        }

        new_size
    }

    /// Resolves and applies size constraints (and optional viewport clamping)
    /// directly to `window`.
    #[inline]
    pub fn apply_to_window(
        &self,
        window: &mut Window,
        style: &Style,
        viewport_rect: Option<Rect>,
    ) {
        self.apply_to_window_ex(window, style, viewport_rect, ResizeHandle::None, |_| {});
    }

    /// Resolves and applies size constraints directly to `window`, shifting
    /// `window.pos` to keep the opposite edge pinned for `handle`, optionally
    /// clamping position into `viewport_rect`, and updating `window.size` for
    /// collapsed windows.
    pub fn apply_to_window_ex<F>(
        &self,
        window: &mut Window,
        style: &Style,
        viewport_rect: Option<Rect>,
        handle: ResizeHandle,
        callback: F,
    ) where
        F: FnMut(&mut SizeCallbackData),
    {
        let old_pos = window.pos;
        let old_size = window.size_full;
        let decoration_up_height = window.title_bar_height + window.menu_bar_height;

        let new_size = self.resolve_ex(
            old_pos,
            old_size,
            old_size,
            style,
            window.flags,
            decoration_up_height,
            viewport_rect,
            callback,
        );

        let mut new_pos = adjust_pos_for_resize(old_pos, old_size, new_size, handle);
        if self.clamp_to_viewport
            && let Some(vp) = viewport_rect
            && !vp.is_inverted()
        {
            let clamp_size = if window.collapsed && !window.flags.contains(WindowFlags::NO_TITLE_BAR)
            {
                Vec2::new(new_size.x, window.title_bar_height)
            } else {
                new_size
            };
            new_pos = clamp_pos_to_viewport_ex(
                new_pos,
                clamp_size,
                vp,
                style,
                self.clamp_mode,
                false,
                window.title_bar_height,
            );
        }

        window.pos = new_pos;
        window.size_full = new_size;
        window.size = if window.collapsed && !window.flags.contains(WindowFlags::NO_TITLE_BAR) {
            Vec2::new(new_size.x, window.title_bar_height)
        } else {
            new_size
        };
    }
}

// ---------------------------------------------------------------------------
// Standalone Dear ImGui 1:1 helper functions
// ---------------------------------------------------------------------------

/// Direct 1:1 port of Dear ImGui's `CalcWindowSizeAfterConstraint` for a
/// `size_constraint_rect` without a custom callback.
#[inline]
pub fn calc_window_size_after_constraint(
    window: &Window,
    style: &Style,
    size_desired: Vec2,
    size_constraint_rect: Option<Rect>,
) -> Vec2 {
    calc_window_size_after_constraint_ex(
        window,
        style,
        size_desired,
        size_constraint_rect,
        |_| {},
    )
}

/// Direct 1:1 port of Dear ImGui's `CalcWindowSizeAfterConstraint` with a
/// callback closure matching `ImGuiSizeCallback`.
pub fn calc_window_size_after_constraint_ex<F>(
    window: &Window,
    style: &Style,
    size_desired: Vec2,
    size_constraint_rect: Option<Rect>,
    mut callback: F,
) -> Vec2
where
    F: FnMut(&mut SizeCallbackData),
{
    let mut new_size = sanitize_vec2(size_desired, window.size_full);
    if let Some(cr) = size_constraint_rect {
        // Using -1,-1 on either X/Y axis to preserve the current size.
        new_size = clamp_size_min_max(new_size, window.size_full, cr.min, cr.max);
        let mut data = SizeCallbackData::new(window.pos, window.size_full, new_size);
        callback(&mut data);
        new_size = sanitize_vec2(data.desired_size, new_size);
        new_size = new_size.floor();
    }

    let decoration_up_height = window.title_bar_height + window.menu_bar_height;
    apply_window_min_size(new_size, style, window.flags, decoration_up_height)
}

/// Enforces `style.window_min_size` and decoration height unless the window has
/// `CHILD_WINDOW` or `ALWAYS_AUTO_RESIZE`, matching Dear ImGui.
#[inline]
pub fn apply_window_min_size(
    mut size: Vec2,
    style: &Style,
    flags: WindowFlags,
    decoration_up_height: f32,
) -> Vec2 {
    if !flags.intersects(WindowFlags::CHILD_WINDOW | WindowFlags::ALWAYS_AUTO_RESIZE) {
        size = size.max(style.window_min_size);
        let min_deco_h = decoration_up_height + (style.window_rounding - 1.0).max(0.0);
        size.y = size.y.max(min_deco_h);
    }
    size
}

/// Clamps `desired` per axis to `[min_size, max_size]`, matching Dear ImGui's
/// rule that a negative `min` or `max` on an axis preserves `current`.
///
/// Unlike `f32::clamp`, never panics if `min > max` on an axis; matches
/// `ImClamp(v, min, max)` (`v.max(min).min(max)`).
#[inline]
pub fn clamp_size_min_max(desired: Vec2, current: Vec2, min_size: Vec2, max_size: Vec2) -> Vec2 {
    let x = if min_size.x >= 0.0 && max_size.x >= 0.0 {
        clamp_safe(desired.x, min_size.x, max_size.x)
    } else {
        current.x
    };
    let y = if min_size.y >= 0.0 && max_size.y >= 0.0 {
        clamp_safe(desired.y, min_size.y, max_size.y)
    } else {
        current.y
    };
    Vec2::new(x, y)
}

/// Clamps `desired` to `[min_size, max_size]` while preserving `aspect_ratio`
/// (`width / height`) whenever the constraint box intersects the aspect ray.
///
/// Falls back to independent [`clamp_size_min_max`] clamping if the aspect ray
/// cannot satisfy contradictory `min_size` / `max_size` bounds or if
/// `aspect_ratio` is non-finite / `<= 0.0`.
pub fn clamp_size_with_aspect_ratio(
    desired: Vec2,
    current: Vec2,
    min_size: Vec2,
    max_size: Vec2,
    aspect_ratio: f32,
) -> Vec2 {
    if !aspect_ratio.is_finite() || aspect_ratio <= 0.0 {
        return clamp_size_min_max(desired, current, min_size, max_size);
    }

    // If either axis is negative-sentinel (preserve current size), fall back to
    // axis-independent clamping.
    if min_size.x < 0.0 || max_size.x < 0.0 || min_size.y < 0.0 || max_size.y < 0.0 {
        return clamp_size_min_max(desired, current, min_size, max_size);
    }

    let min_x = min_size.x.min(max_size.x);
    let min_y = min_size.y.min(max_size.y);
    let max_x = max_size.x;
    let max_y = max_size.y;

    let eff_min_y = min_y.max(min_x / aspect_ratio);
    let eff_max_y = max_y.min(max_x / aspect_ratio);

    if eff_min_y.is_finite() && eff_min_y <= eff_max_y {
        let h = clamp_safe(desired.y, eff_min_y, eff_max_y);
        let w = clamp_safe(h * aspect_ratio, min_x, max_x);
        Vec2::new(w, h)
    } else {
        clamp_size_min_max(desired, current, min_size, max_size)
    }
}

/// Locks `desired` to `aspect_ratio` (`width / height`) using Dear ImGui's
/// default [`AspectRatioMode::WidthDrivesHeight`] rule.
#[inline]
pub fn apply_aspect_ratio_constraint(desired: Vec2, aspect_ratio: f32) -> Vec2 {
    apply_aspect_ratio_constraint_ex(
        desired,
        desired,
        aspect_ratio,
        AspectRatioMode::WidthDrivesHeight,
    )
}

/// Locks `desired` to `aspect_ratio` (`width / height`) with an explicit
/// [`AspectRatioMode`]. Returns `desired` unchanged if `aspect_ratio` is
/// non-finite or `<= 0.0`.
pub fn apply_aspect_ratio_constraint_ex(
    desired: Vec2,
    current: Vec2,
    aspect_ratio: f32,
    mode: AspectRatioMode,
) -> Vec2 {
    if !aspect_ratio.is_finite() || aspect_ratio <= 0.0 {
        return desired;
    }

    match mode {
        AspectRatioMode::WidthDrivesHeight => {
            Vec2::new(desired.x, (desired.x / aspect_ratio).trunc())
        }
        AspectRatioMode::HeightDrivesWidth => {
            Vec2::new((desired.y * aspect_ratio).trunc(), desired.y)
        }
        AspectRatioMode::DominantAxis => {
            let dx = (desired.x - current.x).abs();
            let dy = (desired.y - current.y).abs();
            if dx >= dy {
                Vec2::new(desired.x, (desired.x / aspect_ratio).trunc())
            } else {
                Vec2::new((desired.y * aspect_ratio).trunc(), desired.y)
            }
        }
        AspectRatioMode::OuterBox => {
            let w = desired.x.max(desired.y * aspect_ratio);
            Vec2::new(w, w / aspect_ratio)
        }
        AspectRatioMode::InnerBox => {
            let w = desired.x.min(desired.y * aspect_ratio);
            Vec2::new(w, w / aspect_ratio)
        }
    }
}

/// Callback helper matching Dear ImGui's `CustomConstraints::AspectRatio`.
#[inline]
pub fn callback_aspect_ratio(data: &mut SizeCallbackData, aspect_ratio: f32) {
    data.desired_size = apply_aspect_ratio_constraint_ex(
        data.desired_size,
        data.current_size,
        aspect_ratio,
        AspectRatioMode::WidthDrivesHeight,
    );
}

/// Constrains `desired` to a square using Dear ImGui's `CustomConstraints::Square`
/// (`max(x, y)`).
#[inline]
pub fn apply_square_constraint(desired: Vec2) -> Vec2 {
    apply_square_constraint_ex(desired, desired, SquareMode::Max)
}

/// Constrains `desired` to a square using an explicit [`SquareMode`].
#[inline]
pub fn apply_square_constraint_ex(desired: Vec2, current: Vec2, mode: SquareMode) -> Vec2 {
    let side = match mode {
        SquareMode::Max => desired.x.max(desired.y),
        SquareMode::Min => desired.x.min(desired.y),
        SquareMode::FromWidth => desired.x,
        SquareMode::FromHeight => desired.y,
        SquareMode::Average => (desired.x + desired.y) * 0.5,
        SquareMode::DominantAxis => {
            let dx = (desired.x - current.x).abs();
            let dy = (desired.y - current.y).abs();
            if dx >= dy { desired.x } else { desired.y }
        }
    };
    Vec2::new(side, side)
}

/// Callback helper matching Dear ImGui's `CustomConstraints::Square`.
#[inline]
pub fn callback_square(data: &mut SizeCallbackData) {
    data.desired_size =
        apply_square_constraint_ex(data.desired_size, data.current_size, SquareMode::Max);
}

/// Snaps `desired` to a step grid using [`StepRounding::Nearest`], matching
/// Dear ImGui's `CustomConstraints::Step`.
#[inline]
pub fn apply_step_constraint(desired: Vec2, step: Vec2) -> Vec2 {
    apply_step_constraint_ex(desired, step, StepRounding::Nearest, Vec2::ZERO)
}

/// Snaps `desired` relative to `origin` onto a step grid with an explicit
/// [`StepRounding`] mode. A step component `<= 0.0` (or non-finite) leaves that
/// axis unsnapped.
#[inline]
pub fn apply_step_constraint_ex(
    desired: Vec2,
    step: Vec2,
    rounding: StepRounding,
    origin: Vec2,
) -> Vec2 {
    Vec2::new(
        snap_axis(desired.x, step.x, rounding, origin.x),
        snap_axis(desired.y, step.y, rounding, origin.y),
    )
}

/// Callback helper matching Dear ImGui's `CustomConstraints::Step`.
#[inline]
pub fn callback_step(data: &mut SizeCallbackData, step: f32) {
    data.desired_size =
        apply_step_constraint_ex(data.desired_size, Vec2::splat(step), StepRounding::Nearest, Vec2::ZERO);
}

/// Adjusts a window's top-left `pos` when `new_size` differs from `old_size` so
/// the edge opposite `handle` stays anchored in place.
#[inline]
pub fn adjust_pos_for_resize(
    old_pos: Vec2,
    old_size: Vec2,
    new_size: Vec2,
    handle: ResizeHandle,
) -> Vec2 {
    let mut pos = old_pos;
    if handle.moves_left() {
        pos.x += old_size.x - new_size.x;
    }
    if handle.moves_top() {
        pos.y += old_size.y - new_size.y;
    }
    pos
}

/// Returns the combined display padding (`max(display_window_padding,
/// display_safe_area_padding)`), matching Dear ImGui's viewport clamping.
#[inline]
pub fn viewport_padding(style: &Style) -> Vec2 {
    style
        .display_window_padding
        .max(style.display_safe_area_padding)
        .max(Vec2::ZERO)
}

/// Computes the safe-area rectangle inside `display_rect` using
/// `style.display_safe_area_padding`. Never returns an inverted rectangle.
#[inline]
pub fn viewport_safe_rect(display_rect: Rect, style: &Style) -> Rect {
    let pad = style.display_safe_area_padding.max(Vec2::ZERO);
    let raw_min = display_rect.min + pad;
    let raw_max = display_rect.max - pad;
    let center = display_rect.center();
    Rect::new(
        Vec2::new(
            if raw_min.x <= raw_max.x {
                raw_min.x
            } else {
                center.x
            },
            if raw_min.y <= raw_max.y {
                raw_min.y
            } else {
                center.y
            },
        ),
        Vec2::new(
            if raw_min.x <= raw_max.x {
                raw_max.x
            } else {
                center.x
            },
            if raw_min.y <= raw_max.y {
                raw_max.y
            } else {
                center.y
            },
        ),
    )
}

/// Computes Dear ImGui's visibility rectangle inside `display_rect` inset by
/// `style.display_window_padding`. Never returns an inverted rectangle.
#[inline]
pub fn viewport_visibility_rect(display_rect: Rect, style: &Style) -> Rect {
    let pad = style.display_window_padding.max(Vec2::ZERO);
    let raw_min = display_rect.min + pad;
    let raw_max = display_rect.max - pad;
    let center = display_rect.center();
    Rect::new(
        Vec2::new(
            if raw_min.x <= raw_max.x {
                raw_min.x
            } else {
                center.x
            },
            if raw_min.y <= raw_max.y {
                raw_min.y
            } else {
                center.y
            },
        ),
        Vec2::new(
            if raw_min.x <= raw_max.x {
                raw_max.x
            } else {
                center.x
            },
            if raw_min.y <= raw_max.y {
                raw_max.y
            } else {
                center.y
            },
        ),
    )
}

/// Clamps `desired_size` so it fits within `display_rect` minus `padding` on
/// each side.
#[inline]
pub fn clamp_size_to_viewport(desired_size: Vec2, display_rect: Rect, padding: Vec2) -> Vec2 {
    if display_rect.is_inverted() {
        return desired_size;
    }
    let avail = (display_rect.size() - padding.max(Vec2::ZERO) * 2.0).max(Vec2::ZERO);
    desired_size.min(avail)
}

/// Clamps window position against `display_rect` using Dear ImGui's
/// `ClampWindowPos` (`KeepVisible`) rule.
#[inline]
pub fn clamp_pos_to_viewport(
    pos: Vec2,
    size: Vec2,
    display_rect: Rect,
    style: &Style,
) -> Vec2 {
    clamp_pos_to_viewport_ex(
        pos,
        size,
        display_rect,
        style,
        ViewportClampMode::KeepVisible,
        false,
        size.y,
    )
}

/// Clamps window position against `display_rect` with explicit
/// [`ViewportClampMode`] and optional title-bar-only vertical clamping
/// (matching Dear ImGui's `io.ConfigWindowsMoveFromTitleBarOnly`).
pub fn clamp_pos_to_viewport_ex(
    pos: Vec2,
    size: Vec2,
    display_rect: Rect,
    style: &Style,
    mode: ViewportClampMode,
    move_from_title_bar_only: bool,
    title_bar_height: f32,
) -> Vec2 {
    if display_rect.is_inverted() {
        return pos;
    }

    let mut size_for_clamping = size.max(Vec2::ZERO);
    if move_from_title_bar_only && title_bar_height > 0.0 {
        size_for_clamping.y = title_bar_height;
    }

    match mode {
        ViewportClampMode::KeepVisible => {
            let vis = viewport_visibility_rect(display_rect, style);
            let min_pos = vis.min - size_for_clamping;
            let max_pos = vis.max;
            Vec2::new(
                clamp_safe(pos.x, min_pos.x, max_pos.x),
                clamp_safe(pos.y, min_pos.y, max_pos.y),
            )
        }
        ViewportClampMode::KeepInside => {
            let safe = viewport_safe_rect(display_rect, style);
            let max_pos = (safe.max - size_for_clamping).max(safe.min);
            Vec2::new(
                clamp_safe(pos.x, safe.min.x, max_pos.x),
                clamp_safe(pos.y, safe.min.y, max_pos.y),
            )
        }
    }
}

/// Clamps a full window rectangle `(pos, size)` into `display_rect` according
/// to `mode`, shrinking `size` only if necessary under `KeepInside`.
pub fn clamp_window_rect_to_viewport(
    rect: Rect,
    display_rect: Rect,
    style: &Style,
    mode: ViewportClampMode,
) -> Rect {
    if display_rect.is_inverted() {
        return rect;
    }

    let size = match mode {
        ViewportClampMode::KeepVisible => rect.size().max(Vec2::ZERO),
        ViewportClampMode::KeepInside => {
            let safe = viewport_safe_rect(display_rect, style);
            rect.size().max(Vec2::ZERO).min(safe.size())
        }
    };
    let pos = clamp_pos_to_viewport_ex(rect.min, size, display_rect, style, mode, false, size.y);
    Rect::from_pos_size(pos, size)
}

// ---------------------------------------------------------------------------
// Internal numeric helpers
// ---------------------------------------------------------------------------

#[inline]
fn clamp_safe(v: f32, min: f32, max: f32) -> f32 {
    v.max(min).min(max)
}

#[inline]
fn sanitize_vec2(v: Vec2, fallback: Vec2) -> Vec2 {
    Vec2::new(
        if v.x.is_finite() { v.x } else { fallback.x },
        if v.y.is_finite() { v.y } else { fallback.y },
    )
}

#[inline]
fn snap_axis(value: f32, step: f32, rounding: StepRounding, origin: f32) -> f32 {
    if !value.is_finite() || !step.is_finite() || step <= 0.0 || !origin.is_finite() {
        return value;
    }
    let rel = value - origin;
    let snapped = match rounding {
        StepRounding::Nearest => (rel / step).round() * step,
        StepRounding::Floor => (rel / step).floor() * step,
        StepRounding::Ceil => (rel / step).ceil() * step,
    };
    origin + snapped
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Id, WindowIdx};

    fn test_window(pos: Vec2, size: Vec2, flags: WindowFlags) -> Window {
        let mut w = Window::new(WindowIdx(0), Id(1), "Test", 0);
        w.pos = pos;
        w.size = size;
        w.size_full = size;
        w.flags = flags;
        w.title_bar_height = 20.0;
        w.menu_bar_height = 0.0;
        w
    }

    #[test]
    fn min_max_and_preserve_current_axis_sentinel() {
        let style = Style::dark();
        let w = test_window(Vec2::new(10.0, 20.0), Vec2::new(300.0, 200.0), WindowFlags::NONE);

        // Normal clamp on both axes.
        let r = calc_window_size_after_constraint(
            &w,
            &style,
            Vec2::new(50.0, 800.0),
            Some(Rect::new(Vec2::new(100.0, 100.0), Vec2::new(400.0, 500.0))),
        );
        assert_eq!(r, Vec2::new(100.0, 500.0));

        // Dear ImGui `-1,-1` on X preserves current width while constraining Y.
        let r = calc_window_size_after_constraint(
            &w,
            &style,
            Vec2::new(999.0, 50.0),
            Some(Rect::new(Vec2::new(-1.0, 120.0), Vec2::new(-1.0, 400.0))),
        );
        assert_eq!(r, Vec2::new(300.0, 120.0));

        // Inverted bounds (min > max) do not panic and match ImClamp (`max`).
        let clamped = clamp_size_min_max(
            Vec2::new(250.0, 250.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(300.0, 300.0),
            Vec2::new(200.0, 200.0),
        );
        assert_eq!(clamped, Vec2::new(200.0, 200.0));
    }

    #[test]
    fn min_size_and_decoration_height_enforcement() {
        let mut style = Style::dark();
        style.window_min_size = Vec2::new(80.0, 40.0);
        style.window_rounding = 6.0;

        let mut w = test_window(Vec2::ZERO, Vec2::new(100.0, 100.0), WindowFlags::NONE);
        w.title_bar_height = 24.0;
        w.menu_bar_height = 18.0; // decoration_up_height = 42, + (6 - 1) = 47

        let r = calc_window_size_after_constraint(&w, &style, Vec2::new(10.0, 10.0), None);
        assert_eq!(r, Vec2::new(80.0, 47.0));

        // Child / AlwaysAutoResize bypass style.window_min_size.
        let child = test_window(Vec2::ZERO, Vec2::new(20.0, 20.0), WindowFlags::CHILD_WINDOW);
        let rc = calc_window_size_after_constraint(&child, &style, Vec2::new(10.0, 12.0), None);
        assert_eq!(rc, Vec2::new(10.0, 12.0));
    }

    #[test]
    fn aspect_ratio_modes_and_invalid_ratios() {
        // 3:2 (1.5) is exact in IEEE 754 binary32.
        let r = apply_aspect_ratio_constraint(Vec2::new(300.0, 500.0), 1.5);
        assert_eq!(r, Vec2::new(300.0, 200.0));

        // 16:9 matches Dear ImGui's `(float)(int)(x / ratio)` truncation.
        let r_16_9 = apply_aspect_ratio_constraint(Vec2::new(320.0, 500.0), 16.0 / 9.0);
        assert_eq!(r_16_9.x, 320.0);
        assert!((r_16_9.y - 180.0).abs() <= 1.0);

        let rh = apply_aspect_ratio_constraint_ex(
            Vec2::new(500.0, 200.0),
            Vec2::new(300.0, 200.0),
            1.5,
            AspectRatioMode::HeightDrivesWidth,
        );
        assert_eq!(rh, Vec2::new(300.0, 200.0));

        // Dominant axis reacts to the axis that moved more.
        let cur = Vec2::new(200.0, 100.0);
        let d_y = apply_aspect_ratio_constraint_ex(
            Vec2::new(205.0, 200.0),
            cur,
            2.0,
            AspectRatioMode::DominantAxis,
        );
        assert_eq!(d_y, Vec2::new(400.0, 200.0));

        // OuterBox contains desired, InnerBox fits inside desired.
        let outer = apply_aspect_ratio_constraint_ex(
            Vec2::new(100.0, 100.0),
            cur,
            2.0,
            AspectRatioMode::OuterBox,
        );
        assert_eq!(outer, Vec2::new(200.0, 100.0));

        let inner = apply_aspect_ratio_constraint_ex(
            Vec2::new(100.0, 100.0),
            cur,
            2.0,
            AspectRatioMode::InnerBox,
        );
        assert_eq!(inner, Vec2::new(100.0, 50.0));

        // Invalid ratios are safe no-ops.
        assert_eq!(
            apply_aspect_ratio_constraint(Vec2::new(123.0, 456.0), 0.0),
            Vec2::new(123.0, 456.0)
        );
        assert_eq!(
            apply_aspect_ratio_constraint(Vec2::new(123.0, 456.0), -1.5),
            Vec2::new(123.0, 456.0)
        );
        assert_eq!(
            apply_aspect_ratio_constraint(Vec2::new(123.0, 456.0), f32::NAN),
            Vec2::new(123.0, 456.0)
        );
    }

    #[test]
    fn preserve_aspect_in_bounds() {
        let clamped = clamp_size_with_aspect_ratio(
            Vec2::new(1000.0, 1000.0),
            Vec2::new(400.0, 200.0),
            Vec2::new(200.0, 100.0),
            Vec2::new(800.0, 300.0),
            2.0,
        );
        // Height max of 300 limits width to 600 to keep exact 2:1 ratio.
        assert_eq!(clamped, Vec2::new(600.0, 300.0));

        let style = Style::dark();
        let c = WindowSizeConstraints::new(Vec2::new(200.0, 100.0), Vec2::new(800.0, 300.0))
            .with_aspect_ratio(2.0)
            .with_preserve_aspect_in_bounds(true);
        let res = c.resolve(
            Vec2::ZERO,
            Vec2::new(400.0, 200.0),
            Vec2::new(900.0, 900.0),
            &style,
            WindowFlags::NONE,
            20.0,
            None,
        );
        assert_eq!(res, Vec2::new(600.0, 300.0));
    }

    #[test]
    fn square_constraint_modes() {
        assert_eq!(
            apply_square_constraint(Vec2::new(150.0, 220.0)),
            Vec2::new(220.0, 220.0)
        );
        assert_eq!(
            apply_square_constraint_ex(Vec2::new(150.0, 220.0), Vec2::ZERO, SquareMode::Min),
            Vec2::new(150.0, 150.0)
        );
        assert_eq!(
            apply_square_constraint_ex(
                Vec2::new(150.0, 220.0),
                Vec2::ZERO,
                SquareMode::FromWidth
            ),
            Vec2::new(150.0, 150.0)
        );
        assert_eq!(
            apply_square_constraint_ex(
                Vec2::new(150.0, 220.0),
                Vec2::ZERO,
                SquareMode::FromHeight
            ),
            Vec2::new(220.0, 220.0)
        );
        assert_eq!(
            apply_square_constraint_ex(Vec2::new(100.0, 200.0), Vec2::ZERO, SquareMode::Average),
            Vec2::new(150.0, 150.0)
        );
    }

    #[test]
    fn step_grid_snapping_and_origin() {
        assert_eq!(
            apply_step_constraint(Vec2::new(115.0, 145.0), Vec2::splat(64.0)),
            Vec2::new(128.0, 128.0)
        );
        assert_eq!(
            apply_step_constraint_ex(
                Vec2::new(115.0, 145.0),
                Vec2::splat(64.0),
                StepRounding::Floor,
                Vec2::ZERO
            ),
            Vec2::new(64.0, 128.0)
        );
        assert_eq!(
            apply_step_constraint_ex(
                Vec2::new(65.0, 129.0),
                Vec2::splat(64.0),
                StepRounding::Ceil,
                Vec2::ZERO
            ),
            Vec2::new(128.0, 192.0)
        );

        // Origin reserves decoration pixels before snapping content area.
        assert_eq!(
            apply_step_constraint_ex(
                Vec2::new(110.0, 140.0),
                Vec2::new(32.0, 16.0),
                StepRounding::Nearest,
                Vec2::new(16.0, 20.0)
            ),
            Vec2::new(112.0, 148.0)
        );

        // Zero or negative step disables snapping on that axis.
        assert_eq!(
            apply_step_constraint(Vec2::new(115.0, 145.0), Vec2::new(0.0, -5.0)),
            Vec2::new(115.0, 145.0)
        );
    }

    #[test]
    fn viewport_clamping_keep_visible_and_keep_inside() {
        let mut style = Style::dark();
        style.display_window_padding = Vec2::new(19.0, 19.0);
        style.display_safe_area_padding = Vec2::new(3.0, 3.0);
        let vp = Rect::from_coords(0.0, 0.0, 800.0, 600.0);

        // KeepVisible leaves at least 19px inside the display rect.
        let p_right = clamp_pos_to_viewport(Vec2::new(900.0, 700.0), Vec2::new(200.0, 150.0), vp, &style);
        assert_eq!(p_right, Vec2::new(781.0, 581.0));

        let p_left = clamp_pos_to_viewport(Vec2::new(-500.0, -500.0), Vec2::new(200.0, 150.0), vp, &style);
        assert_eq!(p_left, Vec2::new(-181.0, -131.0));

        // MoveFromTitleBarOnly prevents dragging the title bar above the screen.
        let p_tb = clamp_pos_to_viewport_ex(
            Vec2::new(100.0, -500.0),
            Vec2::new(200.0, 150.0),
            vp,
            &style,
            ViewportClampMode::KeepVisible,
            true,
            20.0,
        );
        assert_eq!(p_tb, Vec2::new(100.0, -1.0));

        // KeepInside contains the full window within display_safe_area_padding.
        let rect = clamp_window_rect_to_viewport(
            Rect::from_pos_size(Vec2::new(700.0, 500.0), Vec2::new(900.0, 200.0)),
            vp,
            &style,
            ViewportClampMode::KeepInside,
        );
        assert_eq!(rect.size(), Vec2::new(794.0, 200.0));
        assert_eq!(rect.min, Vec2::new(3.0, 397.0));

        // Tiny viewport does not invert safe/visibility rects.
        let tiny = Rect::from_coords(0.0, 0.0, 4.0, 4.0);
        assert!(!viewport_visibility_rect(tiny, &style).is_inverted());
        assert!(!viewport_safe_rect(tiny, &style).is_inverted());
    }

    #[test]
    fn callback_floor_and_anchored_resize() {
        let style = Style::dark();
        let mut w = test_window(Vec2::new(100.0, 100.0), Vec2::new(200.0, 200.0), WindowFlags::NONE);
        let c = WindowSizeConstraints::new(Vec2::new(100.0, 100.0), Vec2::new(400.0, 400.0))
            .with_viewport_clamp(ViewportClampMode::KeepInside);
        let vp = Rect::from_coords(0.0, 0.0, 800.0, 600.0);

        let mut called = false;
        c.apply_to_window_ex(&mut w, &style, Some(vp), ResizeHandle::TopLeft, |data| {
            called = true;
            assert_eq!(data.pos, Vec2::new(100.0, 100.0));
            assert_eq!(data.current_size, Vec2::new(200.0, 200.0));
            data.desired_size = Vec2::new(150.7, 120.9);
        });
        assert!(called);
        // Floored size.
        assert_eq!(w.size_full, Vec2::new(150.0, 120.0));
        assert_eq!(w.size, Vec2::new(150.0, 120.0));
        // Bottom-right corner stayed anchored at (300, 300).
        assert_eq!(w.pos, Vec2::new(150.0, 180.0));
        assert_eq!(w.pos + w.size_full, Vec2::new(300.0, 300.0));
    }

    #[test]
    fn collapsed_window_keeps_title_bar_height_and_roundtrips_nwd() {
        let style = Style::dark();
        let mut w = test_window(Vec2::new(50.0, 50.0), Vec2::new(300.0, 250.0), WindowFlags::NONE);
        w.collapsed = true;
        w.title_bar_height = 22.0;

        let mut nwd = NextWindowData::default();
        nwd.flags.insert(NextWindowDataFlags::HAS_SIZE_CONSTRAINT);
        nwd.size_constraint_rect = Rect::new(Vec2::new(100.0, 100.0), Vec2::new(240.0, 200.0));

        let c = WindowSizeConstraints::from_next_window_data(&nwd).unwrap();
        assert_eq!(c.to_constraint_rect(), nwd.size_constraint_rect);

        c.apply_to_window(&mut w, &style, None);
        assert_eq!(w.size_full, Vec2::new(240.0, 200.0));
        assert_eq!(w.size, Vec2::new(240.0, 22.0));
    }

    #[test]
    fn nan_desired_size_falls_back_cleanly() {
        let style = Style::dark();
        let c = WindowSizeConstraints::new(Vec2::new(50.0, 50.0), Vec2::new(500.0, 500.0));
        let res = c.resolve(
            Vec2::ZERO,
            Vec2::new(200.0, 150.0),
            Vec2::new(f32::NAN, f32::INFINITY),
            &style,
            WindowFlags::NONE,
            20.0,
            None,
        );
        assert_eq!(res, Vec2::new(200.0, 150.0));
    }

    #[test]
    fn resize_handle_border_index_mapping() {
        assert_eq!(ResizeHandle::from_border_index(0), ResizeHandle::Left);
        assert_eq!(ResizeHandle::from_border_index(1), ResizeHandle::Right);
        assert_eq!(ResizeHandle::from_border_index(2), ResizeHandle::Top);
        assert_eq!(ResizeHandle::from_border_index(3), ResizeHandle::Bottom);
        assert_eq!(ResizeHandle::from_border_index(9), ResizeHandle::None);
        assert!(ResizeHandle::TopLeft.moves_left() && ResizeHandle::TopLeft.moves_top());
        assert!(!ResizeHandle::BottomRight.moves_left() && !ResizeHandle::BottomRight.moves_top());
    }
}
