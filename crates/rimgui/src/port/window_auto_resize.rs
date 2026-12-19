// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 port of window auto-resize sizing (`CalcWindowAutoFitSize`),
//! constraint clamping (`CalcWindowSizeAfterConstraint`), ideal vs actual
//! content measurement, display-edge recovery (`ClampWindowPos` & off-screen
//! pop-in/flip), and the `AutoFitFramesX` / `AutoFitFramesY` state machine.
//!
//! Ported from Dear ImGui (`imgui.cpp`):
//! - `CalcWindowAutoFitSize` -> [`calc_window_auto_fit_size`],
//!   [`calc_window_auto_fit_size_detailed`],
//!   [`calc_window_auto_fit_size_for_window`]
//! - `CalcWindowSizeAfterConstraint` -> [`calc_window_size_after_constraint`],
//!   [`calc_window_size_after_constraint_with_callback`]
//! - `ClampWindowPos` & edge recovery -> [`clamp_window_pos_imgui`],
//!   [`apply_display_edge_recovery`]
//! - `ContentSize` vs `ContentSizeIdeal` resolution ->
//!   [`ideal_vs_actual_content_size`]
//! - `AutoFitFramesX` / `AutoFitFramesY` countdown & lifecycle ->
//!   [`WindowAutoFitState`], [`update_auto_fit_frames`], [`step_auto_fit_frame`]
//! - `CalcWindowExpectedRect` -> [`WindowAutoFitState::calc_expected_rect`]
//!
//! Pure safe Rust (Edition 2024): zero external dependencies, zero heap
//! allocations, zero `unsafe`, zero `static mut`, zero `Rc<RefCell<_>>`.

use crate::internal::Window;
use crate::types::{Cond, Rect, Style, Vec2, WindowFlags};

// ---------------------------------------------------------------------------
// Constants matching Dear ImGui imgui.cpp
// ---------------------------------------------------------------------------

/// Default number of auto-fit frames assigned to newly created windows in Dear
/// ImGui (`AutoFitFramesX = AutoFitFramesY = 2`).
pub const AUTO_FIT_DEFAULT_FRAMES: i8 = 2;

/// Minimum auto-fit size used for popups and child menus when bypassing
/// `style.window_min_size`, matching Dear ImGui's `ImVec2(4.0f, 4.0f)`.
pub const POPUP_AUTO_FIT_MIN_SIZE: Vec2 = Vec2::new(4.0, 4.0);

/// Default oscillation tolerance in logical pixels for hysteresis damping.
pub const DEFAULT_OSCILLATION_TOLERANCE: f32 = 2.0;

/// Default number of alternating sign flips required before damping kicks in.
pub const DEFAULT_OSCILLATION_FLIP_LIMIT: u8 = 3;

/// Maximum number of scrollbar-compensation refinement passes allowed when
/// [`AutoFitConfig::two_pass_scrollbars`] is enabled.
pub const MAX_SCROLLBAR_PASSES: u8 = 3;

/// Small epsilon used for floating-point comparisons on scrollbars and bounds.
const SIZE_EPSILON: f32 = 1e-4;

// ---------------------------------------------------------------------------
// Scalar & vector helpers (allocation-free, NaN/Inf-safe)
// ---------------------------------------------------------------------------

/// Replaces non-finite values component-wise with `fallback`.
#[inline]
pub fn sanitize_vec2(v: Vec2, fallback: Vec2) -> Vec2 {
    Vec2::new(
        if v.x.is_finite() { v.x } else { fallback.x },
        if v.y.is_finite() { v.y } else { fallback.y },
    )
}

/// Replaces a non-finite scalar with `fallback`.
#[inline]
pub fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Clamps `v` into `[min_v, max_v]` using Dear ImGui's `ImClamp` order:
/// `ImMax(min_v, ImMin(max_v, v))`. When `min_v > max_v`, `min_v` wins.
#[inline]
pub fn clamp_imgui(v: f32, min_v: f32, max_v: f32) -> f32 {
    min_v.max(max_v.min(v))
}

/// Component-wise Dear ImGui `ImClamp(v, min_v, max_v)`. When `min_v > max_v`
/// on an axis, `min_v` wins.
#[inline]
pub fn clamp_vec2_imgui(v: Vec2, min_v: Vec2, max_v: Vec2) -> Vec2 {
    Vec2::new(
        clamp_imgui(v.x, min_v.x, max_v.x),
        clamp_imgui(v.y, min_v.y, max_v.y),
    )
}

/// Returns `v` with non-negative finite components.
#[inline]
pub fn non_negative_vec2(v: Vec2) -> Vec2 {
    let s = sanitize_vec2(v, Vec2::ZERO);
    Vec2::new(s.x.max(0.0), s.y.max(0.0))
}

/// Floors both components of `v` (matching Dear ImGui's `IM_FLOOR`).
#[inline]
pub fn floor_vec2(v: Vec2) -> Vec2 {
    v.floor()
}

/// Returns `true` if `flags` represents a popup or child menu window.
#[inline]
pub const fn is_popup_or_menu_window(flags: WindowFlags) -> bool {
    flags.contains(WindowFlags::POPUP) || flags.contains(WindowFlags::CHILD_MENU)
}

/// Returns `true` if `flags` represents a tooltip window.
#[inline]
pub const fn is_tooltip_window(flags: WindowFlags) -> bool {
    flags.contains(WindowFlags::TOOLTIP)
}

/// Returns `true` if `flags` requests continuous per-frame auto-resizing.
#[inline]
pub const fn is_always_auto_resize(flags: WindowFlags) -> bool {
    flags.contains(WindowFlags::ALWAYS_AUTO_RESIZE)
}

/// Returns the visible outer size of a window, accounting for collapsed state.
#[inline]
pub fn effective_window_size(
    size_full: Vec2,
    collapsed: bool,
    flags: WindowFlags,
    title_bar_height: f32,
) -> Vec2 {
    if collapsed && !flags.contains(WindowFlags::NO_TITLE_BAR) {
        Vec2::new(size_full.x, title_bar_height.max(0.0))
    } else {
        size_full
    }
}

/// Computes Dear ImGui's `pos` adjustment needed to keep `pivot` fixed when a
/// window resizes from `old_size` to `new_size`.
#[inline]
pub fn apply_pivot_compensation(pos: Vec2, old_size: Vec2, new_size: Vec2, pivot: Vec2) -> Vec2 {
    let safe_pivot = sanitize_vec2(pivot, Vec2::ZERO);
    let delta = old_size - new_size;
    pos + Vec2::new(delta.x * safe_pivot.x, delta.y * safe_pivot.y)
}

// ---------------------------------------------------------------------------
// Axis mask
// ---------------------------------------------------------------------------

/// Bitmask selecting horizontal (`X`), vertical (`Y`), both, or neither axis.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AxisMask(pub u8);

impl AxisMask {
    pub const NONE: Self = Self(0);
    pub const X: Self = Self(1 << 0);
    pub const Y: Self = Self(1 << 1);
    pub const BOTH: Self = Self(Self::X.0 | Self::Y.0);

    /// Creates a mask from per-axis booleans.
    #[inline]
    pub const fn from_bools(x: bool, y: bool) -> Self {
        Self((x as u8) | ((y as u8) << 1))
    }

    /// Returns `true` if the X axis bit is set.
    #[inline]
    pub const fn has_x(self) -> bool {
        (self.0 & Self::X.0) != 0
    }

    /// Returns `true` if the Y axis bit is set.
    #[inline]
    pub const fn has_y(self) -> bool {
        (self.0 & Self::Y.0) != 0
    }

    /// Returns `true` if neither axis is set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if both axes are set.
    #[inline]
    pub const fn is_both(self) -> bool {
        (self.0 & Self::BOTH.0) == Self::BOTH.0
    }

    /// Returns the union of two masks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of two masks.
    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

// ---------------------------------------------------------------------------
// Strategy enums
// ---------------------------------------------------------------------------

/// Strategy used by [`apply_display_edge_recovery`] when a window extends
/// outside the visible display/work rectangle.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DisplayEdgeRecoveryMode {
    /// Exact Dear ImGui `ClampWindowPos` behavior: keep at least
    /// `display_window_padding` pixels visible inside the display rect.
    #[default]
    KeepMinVisible = 0,
    /// Shift the window so its entire rectangle sits inside the safe rect
    /// (`display_rect` inset by `display_safe_area_padding`). If larger than
    /// the safe rect on an axis, pin that axis to `safe_rect.min`.
    KeepFullyInside,
    /// Shift only by the overhang past `safe_rect.max`, then clamp against
    /// `safe_rect.min`. Ideal for appearing windows and tooltips so existing
    /// positions remain untouched whenever they already fit.
    PopInFromEdges,
    /// For popups/menus/tooltips with an anchor rect: flip across the anchor on
    /// overflowing axes if the flipped side provides more room, then clamp into
    /// `safe_rect`.
    FlipAroundAnchor,
    /// Shift inside `display_rect` inset by `custom_margin`, and optionally
    /// shrink window size to fit when `allow_shrink_to_fit` is enabled.
    SoftShiftWithMargin,
}

/// Optional aspect-ratio enforcement applied inside
/// [`calc_window_size_after_constraint`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AspectConstraintMode {
    /// Width drives height: `y = x / ratio`.
    #[default]
    WidthDrivesHeight = 0,
    /// Height drives width: `x = y * ratio`.
    HeightDrivesWidth,
    /// Uses the axis whose delta from `current_size` is larger.
    DominantAxis,
    /// Expands to the smallest box with `ratio` enclosing the desired size.
    Enclose,
    /// Shrinks to the largest box with `ratio` fitting inside the desired size.
    FitInside,
}

/// Controls how [`AutoFitConfig`] accounts for `AutoFitFrames` while a window
/// is collapsed, hidden, or skipping items.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CollapsedCountdownPolicy {
    /// Matches Dear ImGui's typical behavior: pause countdown while collapsed,
    /// hidden, or skipping items so the window still auto-fits once reopened.
    #[default]
    PauseWhileInactive = 0,
    /// Always decrement `auto_fit_frames` once per submitted frame even when
    /// collapsed.
    AlwaysDecrement,
}

/// Controls how [`ideal_vs_actual_content_size`] resolves `content_size_ideal`
/// relative to `content_size`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContentSizePolicy {
    /// Dear ImGui default: `ideal = max(actual, ideal_measured)`, preferring
    /// `content_size_ideal` while auto-fitting and `content_size` otherwise.
    #[default]
    IdealWhileAutoFitting = 0,
    /// Always return `content_size_ideal` regardless of auto-fit state.
    AlwaysIdeal,
    /// Always return actual laid-out `content_size`.
    AlwaysActual,
    /// Blend smoothly toward ideal using the element-wise maximum of both.
    MaxOfBoth,
}

// ---------------------------------------------------------------------------
// Decoration metrics
// ---------------------------------------------------------------------------

/// Outer window decoration dimensions surrounding the content area.
///
/// Captures both Dear ImGui's legacy `(title_bar_height + menu_bar_height)` and
/// the modern `DecoOuterSize{X1,Y1,X2,Y2}` fields stored on [`Window`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct WindowDecorationMetrics {
    /// Left outer decoration thickness (e.g., dock/border chrome).
    pub outer_x1: f32,
    /// Top outer decoration thickness (typically title bar + menu bar).
    pub outer_y1: f32,
    /// Right outer decoration thickness.
    pub outer_x2: f32,
    /// Bottom outer decoration thickness.
    pub outer_y2: f32,
    /// Title bar height alone (used for collapsed height calculations).
    pub title_bar_height: f32,
    /// Menu bar height alone.
    pub menu_bar_height: f32,
    /// Inner window padding per side (`window.window_padding`).
    pub window_padding: Vec2,
    /// Window border size (`window.window_border_size`).
    pub window_border_size: f32,
}

impl WindowDecorationMetrics {
    /// Constructs metrics from explicit title-bar, menu-bar, and padding values
    /// (matching classic Dear ImGui `CalcWindowAutoFitSize`).
    #[inline]
    pub const fn from_heights(
        title_bar_height: f32,
        menu_bar_height: f32,
        window_padding: Vec2,
    ) -> Self {
        Self {
            outer_x1: 0.0,
            outer_y1: title_bar_height + menu_bar_height,
            outer_x2: 0.0,
            outer_y2: 0.0,
            title_bar_height,
            menu_bar_height,
            window_padding,
            window_border_size: 1.0,
        }
    }

    /// Constructs metrics from Dear ImGui's `DecoOuterSize{X1,Y1,X2,Y2}` plus
    /// title/menu heights and padding.
    #[inline]
    pub const fn from_outer_sizes(
        outer_x1: f32,
        outer_y1: f32,
        outer_x2: f32,
        outer_y2: f32,
        title_bar_height: f32,
        menu_bar_height: f32,
        window_padding: Vec2,
    ) -> Self {
        Self {
            outer_x1,
            outer_y1,
            outer_x2,
            outer_y2,
            title_bar_height,
            menu_bar_height,
            window_padding,
            window_border_size: 1.0,
        }
    }

    /// Snapshots decoration metrics from a [`Window`].
    ///
    /// If `deco_outer_size_y1` is still `0.0` while `title_bar_height` or
    /// `menu_bar_height` is non-zero (e.g., before layout populates deco fields),
    /// falls back to `title_bar_height + menu_bar_height`.
    #[inline]
    pub fn from_window(win: &Window) -> Self {
        let sum_up = (win.title_bar_height + win.menu_bar_height).max(0.0);
        let outer_y1 = if win.deco_outer_size_y1 > 0.0 {
            win.deco_outer_size_y1
        } else {
            sum_up
        };
        Self {
            outer_x1: win.deco_outer_size_x1.max(0.0),
            outer_y1,
            outer_x2: win.deco_outer_size_x2.max(0.0),
            outer_y2: win.deco_outer_size_y2.max(0.0),
            title_bar_height: win.title_bar_height.max(0.0),
            menu_bar_height: win.menu_bar_height.max(0.0),
            window_padding: non_negative_vec2(win.window_padding),
            window_border_size: win.window_border_size.max(0.0),
        }
    }

    /// Top decoration height (`title_bar_height + menu_bar_height`).
    #[inline]
    pub fn decoration_up_height(&self) -> f32 {
        (sanitize_f32(self.title_bar_height, 0.0) + sanitize_f32(self.menu_bar_height, 0.0))
            .max(0.0)
    }

    /// Total horizontal outer decoration (`outer_x1 + outer_x2`).
    #[inline]
    pub fn outer_width(&self) -> f32 {
        (sanitize_f32(self.outer_x1, 0.0) + sanitize_f32(self.outer_x2, 0.0)).max(0.0)
    }

    /// Total vertical outer decoration (`outer_y1 + outer_y2`), falling back to
    /// `decoration_up_height()` if both outer fields are zero.
    #[inline]
    pub fn outer_height(&self) -> f32 {
        let outer = (sanitize_f32(self.outer_y1, 0.0) + sanitize_f32(self.outer_y2, 0.0)).max(0.0);
        if outer > 0.0 {
            outer
        } else {
            self.decoration_up_height()
        }
    }

    /// Total padding on both sides (`window_padding * 2.0`).
    #[inline]
    pub fn size_pad(&self) -> Vec2 {
        non_negative_vec2(self.window_padding) * 2.0
    }

    /// Total non-content overhead (`size_pad + outer_deco`).
    #[inline]
    pub fn total_overhead(&self) -> Vec2 {
        self.size_pad() + Vec2::new(self.outer_width(), self.outer_height())
    }

    /// Overhead when only `title_bar_height + menu_bar_height` is counted
    /// (matching classic Dear ImGui `CalcWindowAutoFitSize` strictly).
    #[inline]
    pub fn classic_overhead(&self) -> Vec2 {
        self.size_pad() + Vec2::new(0.0, self.decoration_up_height())
    }
}

// ---------------------------------------------------------------------------
// Size constraints & callback payload
// ---------------------------------------------------------------------------

/// Callback payload passed to user size constraints, mirroring Dear ImGui's
/// `ImGuiSizeCallbackData`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AutoFitSizeConstraintData {
    /// Window position (read-only by convention).
    pub pos: Vec2,
    /// Current full window size before this constraint pass.
    pub current_size: Vec2,
    /// Proposed size; callbacks may read and overwrite this field.
    pub desired_size: Vec2,
}

impl AutoFitSizeConstraintData {
    #[inline]
    pub const fn new(pos: Vec2, current_size: Vec2, desired_size: Vec2) -> Self {
        Self {
            pos,
            current_size,
            desired_size,
        }
    }
}

/// Optional min/max and aspect-ratio bounds fed into
/// [`calc_window_size_after_constraint`].
///
/// Follows Dear ImGui's `-1.0` preserve-current-size convention: if either
/// `min_size` or `max_size` is negative on an axis, that axis preserves
/// `current_size`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AutoFitSizeConstraint {
    /// Minimum size per axis (`< 0.0` preserves `current_size` on that axis).
    pub min_size: Vec2,
    /// Maximum size per axis (`< 0.0` preserves `current_size` on that axis).
    pub max_size: Vec2,
    /// Optional width/height ratio constraint (`> 0.0` and finite).
    pub aspect_ratio: Option<f32>,
    /// Strategy used when `aspect_ratio` is set.
    pub aspect_mode: AspectConstraintMode,
    /// Whether this constraint is active (mirrors `NextWindowDataFlags::HAS_SIZE_CONSTRAINT`).
    pub active: bool,
    /// Floors the final constrained size to integer pixels (`IM_FLOOR`).
    pub floor_result: bool,
    /// When `true`, skips enforcing `style.window_min_size` / decoration height.
    pub ignore_window_min_size: bool,
}

impl Default for AutoFitSizeConstraint {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

impl AutoFitSizeConstraint {
    /// Inactive constraint that still floors to integer pixels and honors
    /// `style.window_min_size` and decoration heights.
    pub const NONE: Self = Self {
        min_size: Vec2::new(0.0, 0.0),
        max_size: Vec2::new(f32::MAX, f32::MAX),
        aspect_ratio: None,
        aspect_mode: AspectConstraintMode::WidthDrivesHeight,
        active: false,
        floor_result: true,
        ignore_window_min_size: false,
    };

    /// Creates an active min/max size constraint.
    #[inline]
    pub const fn min_max(min_size: Vec2, max_size: Vec2) -> Self {
        Self {
            min_size,
            max_size,
            aspect_ratio: None,
            aspect_mode: AspectConstraintMode::WidthDrivesHeight,
            active: true,
            floor_result: true,
            ignore_window_min_size: false,
        }
    }

    /// Creates an active aspect-ratio constraint with optional bounds.
    #[inline]
    pub const fn with_aspect(mut self, ratio: f32, mode: AspectConstraintMode) -> Self {
        self.aspect_ratio = Some(ratio);
        self.aspect_mode = mode;
        self.active = true;
        self
    }

    /// Enables or disables flooring the result to integer pixels.
    #[inline]
    pub const fn with_floor(mut self, floor_result: bool) -> Self {
        self.floor_result = floor_result;
        self
    }

    /// Overrides whether `style.window_min_size` is enforced.
    #[inline]
    pub const fn with_ignore_window_min_size(mut self, ignore: bool) -> Self {
        self.ignore_window_min_size = ignore;
        self
    }
}

// ---------------------------------------------------------------------------
// AutoFitConfig
// ---------------------------------------------------------------------------

/// Configuration controlling Dear ImGui's window auto-fit solver, scrollbar
/// compensation, constraint enforcement, display-edge recovery, and optional
/// oscillation damping.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AutoFitConfig {
    /// Use full `DecoOuterSize{X1,Y1,X2,Y2}` overhead instead of strictly
    /// `(0.0, title_bar_height + menu_bar_height)`.
    pub use_outer_deco_sizes: bool,
    /// When `true`, tooltips return `contents + pad + deco` directly without
    /// viewport clamping or scrollbar compensation (exact Dear ImGui behavior).
    pub tooltip_unclamped: bool,
    /// Minimum size used for popups and child menus when bypassing
    /// `style.window_min_size`.
    pub popup_min_size: Vec2,
    /// When `true`, run up to [`MAX_SCROLLBAR_PASSES`] compensation passes so
    /// adding a vertical scrollbar can also trigger horizontal scrollbar
    /// compensation (and vice versa). When `false`, performs Dear ImGui's exact
    /// single-pass check.
    pub two_pass_scrollbars: bool,
    /// Re-clamp the final auto-fit size to the available viewport size after
    /// adding scrollbar compensation. Dear ImGui leaves this `false` (noting
    /// `FIXME: Might turn bigger than ViewportSize-WindowPadding`).
    pub clamp_after_scrollbar_compensation: bool,
    /// Floor the final auto-fit size to integer pixels.
    pub floor_result: bool,
    /// Extra margin subtracted from `viewport_work_rect` on top of
    /// `style.display_safe_area_padding * 2.0`.
    pub extra_viewport_margin: Vec2,
    /// Policy for choosing `content_size_ideal` vs `content_size`.
    pub content_size_policy: ContentSizePolicy,
    /// Display-edge recovery strategy used by [`apply_display_edge_recovery`].
    pub edge_recovery_mode: DisplayEdgeRecoveryMode,
    /// Custom margin used when `edge_recovery_mode` is
    /// [`DisplayEdgeRecoveryMode::SoftShiftWithMargin`].
    pub custom_edge_margin: Vec2,
    /// When `true`, `SoftShiftWithMargin` may shrink window size to fit inside
    /// the available rect.
    pub allow_shrink_to_fit: bool,
    /// How `auto_fit_frames_x/y` behave while collapsed, hidden, or skipping.
    pub collapsed_policy: CollapsedCountdownPolicy,
    /// Number of auto-fit frames assigned on window creation / re-arm.
    pub default_auto_fit_frames: i8,
    /// When `true`, re-arms `auto_fit_frames` if the window transitions from
    /// inactive to appearing and `ALWAYS_AUTO_RESIZE` is not set.
    pub rearm_on_appearing: bool,
    /// When `true`, enables sign-flip oscillation detection and locks to the
    /// larger size on the oscillating axis to break wrapping/scrollbar loops.
    pub enable_oscillation_damping: bool,
    /// Minimum delta between oscillating steps (in logical pixels) ignored as
    /// jitter once locked.
    pub oscillation_tolerance: f32,
    /// Number of consecutive sign flips before damping engages.
    pub oscillation_flip_limit: u8,
    /// Optional magnitude change that resets oscillation damping when real
    /// content changes substantially.
    pub oscillation_reset_threshold: f32,
    /// Optional size constraint applied inside `CalcWindowAutoFitSize` and
    /// `step_auto_fit_frame`.
    pub size_constraint: AutoFitSizeConstraint,
}

impl Default for AutoFitConfig {
    #[inline]
    fn default() -> Self {
        Self::IMGUI_DEFAULT
    }
}

impl AutoFitConfig {
    /// Strict 1:1 Dear ImGui `CalcWindowAutoFitSize` behavior: single-pass
    /// scrollbar compensation, tooltips bypass clamping, popups/menus use a
    /// `4x4` minimum, no post-scrollbar re-clamp, no oscillation damping.
    pub const IMGUI_DEFAULT: Self = Self {
        use_outer_deco_sizes: false,
        tooltip_unclamped: true,
        popup_min_size: POPUP_AUTO_FIT_MIN_SIZE,
        two_pass_scrollbars: false,
        clamp_after_scrollbar_compensation: false,
        floor_result: true,
        extra_viewport_margin: Vec2::ZERO,
        content_size_policy: ContentSizePolicy::IdealWhileAutoFitting,
        edge_recovery_mode: DisplayEdgeRecoveryMode::KeepMinVisible,
        custom_edge_margin: Vec2::ZERO,
        allow_shrink_to_fit: false,
        collapsed_policy: CollapsedCountdownPolicy::PauseWhileInactive,
        default_auto_fit_frames: AUTO_FIT_DEFAULT_FRAMES,
        rearm_on_appearing: false,
        enable_oscillation_damping: false,
        oscillation_tolerance: DEFAULT_OSCILLATION_TOLERANCE,
        oscillation_flip_limit: DEFAULT_OSCILLATION_FLIP_LIMIT,
        oscillation_reset_threshold: 24.0,
        size_constraint: AutoFitSizeConstraint::NONE,
    };

    /// Preset matching modern Dear ImGui with `DecoOuterSize` enabled,
    /// two-pass scrollbar resolution, and oscillation damping enabled to
    /// prevent wrapping/scrollbar feedback loops.
    pub const TWO_PASS_STABLE: Self = Self {
        use_outer_deco_sizes: true,
        tooltip_unclamped: true,
        popup_min_size: POPUP_AUTO_FIT_MIN_SIZE,
        two_pass_scrollbars: true,
        clamp_after_scrollbar_compensation: true,
        floor_result: true,
        extra_viewport_margin: Vec2::ZERO,
        content_size_policy: ContentSizePolicy::IdealWhileAutoFitting,
        edge_recovery_mode: DisplayEdgeRecoveryMode::PopInFromEdges,
        custom_edge_margin: Vec2::ZERO,
        allow_shrink_to_fit: false,
        collapsed_policy: CollapsedCountdownPolicy::PauseWhileInactive,
        default_auto_fit_frames: AUTO_FIT_DEFAULT_FRAMES,
        rearm_on_appearing: false,
        enable_oscillation_damping: true,
        oscillation_tolerance: DEFAULT_OSCILLATION_TOLERANCE,
        oscillation_flip_limit: DEFAULT_OSCILLATION_FLIP_LIMIT,
        oscillation_reset_threshold: 24.0,
        size_constraint: AutoFitSizeConstraint::NONE,
    };

    /// Preset tuned for tooltip windows: unclamped raw fit, pop-in recovery.
    pub const TOOLTIP_DEFAULT: Self = Self {
        tooltip_unclamped: true,
        edge_recovery_mode: DisplayEdgeRecoveryMode::PopInFromEdges,
        clamp_after_scrollbar_compensation: false,
        ..Self::IMGUI_DEFAULT
    };

    /// Preset tuned for popups and nested menus: `4x4` min size, anchor flip
    /// recovery, two-pass scrollbars clamped inside viewport.
    pub const POPUP_DEFAULT: Self = Self {
        tooltip_unclamped: false,
        popup_min_size: POPUP_AUTO_FIT_MIN_SIZE,
        two_pass_scrollbars: true,
        clamp_after_scrollbar_compensation: true,
        edge_recovery_mode: DisplayEdgeRecoveryMode::FlipAroundAnchor,
        ..Self::IMGUI_DEFAULT
    };

    /// Builder: overrides `two_pass_scrollbars`.
    #[inline]
    pub const fn with_two_pass_scrollbars(mut self, enabled: bool) -> Self {
        self.two_pass_scrollbars = enabled;
        self
    }

    /// Builder: overrides `clamp_after_scrollbar_compensation`.
    #[inline]
    pub const fn with_clamp_after_scrollbar(mut self, enabled: bool) -> Self {
        self.clamp_after_scrollbar_compensation = enabled;
        self
    }

    /// Builder: overrides `edge_recovery_mode`.
    #[inline]
    pub const fn with_edge_recovery(mut self, mode: DisplayEdgeRecoveryMode) -> Self {
        self.edge_recovery_mode = mode;
        self
    }

    /// Builder: overrides `size_constraint`.
    #[inline]
    pub const fn with_constraint(mut self, constraint: AutoFitSizeConstraint) -> Self {
        self.size_constraint = constraint;
        self
    }

    /// Builder: enables or disables oscillation damping.
    #[inline]
    pub const fn with_oscillation_damping(mut self, enabled: bool) -> Self {
        self.enable_oscillation_damping = enabled;
        self
    }

    /// Builder: overrides `use_outer_deco_sizes`.
    #[inline]
    pub const fn with_outer_deco_sizes(mut self, enabled: bool) -> Self {
        self.use_outer_deco_sizes = enabled;
        self
    }
}

// ---------------------------------------------------------------------------
// Ideal vs actual content size resolution
// ---------------------------------------------------------------------------

/// Input snapshot used to compute actual and ideal window content sizes
/// (mirroring `DC.CursorStartPos`, `DC.CursorMaxPos`, `DC.IdealMaxPos`,
/// `Scroll`, and `ContentSizeExplicit`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ContentMeasurementInput {
    /// Content origin (`DC.CursorStartPos - Scroll`).
    pub cursor_start_pos: Vec2,
    /// Actual farthest cursor position submitted this frame (`DC.CursorMaxPos`).
    pub cursor_max_pos: Vec2,
    /// Ideal farthest cursor position ignoring artificial clipping (`DC.IdealMaxPos`).
    pub ideal_max_pos: Vec2,
    /// Current scroll offset (`window.scroll`).
    pub scroll: Vec2,
    /// Explicit content size requested via `SetNextWindowContentSize`
    /// (`0.0` on an axis means unset, matching Dear ImGui).
    pub content_size_explicit: Vec2,
    /// Minimum width floor contributed by menu bar or table headers.
    pub min_content_width: f32,
    /// Minimum height floor contributed by inner widgets or layout rules.
    pub min_content_height: f32,
    /// Whether the window is currently auto-fitting on each axis.
    pub auto_fitting_axes: AxisMask,
}

impl ContentMeasurementInput {
    /// Creates a minimal measurement packet from already-computed actual,
    /// ideal, and explicit content sizes.
    #[inline]
    pub const fn from_content_sizes(
        actual: Vec2,
        ideal: Vec2,
        explicit: Vec2,
        auto_fitting_axes: AxisMask,
    ) -> Self {
        Self {
            cursor_start_pos: Vec2::ZERO,
            cursor_max_pos: actual,
            ideal_max_pos: ideal,
            scroll: Vec2::ZERO,
            content_size_explicit: explicit,
            min_content_width: 0.0,
            min_content_height: 0.0,
            auto_fitting_axes,
        }
    }
}

/// Resolved actual vs ideal content size metrics produced by
/// [`ideal_vs_actual_content_size`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ContentSizeMetrics {
    /// Actual laid-out content size (with explicit overrides applied).
    pub actual: Vec2,
    /// Ideal unclipped content size (always `>= actual` when un-overridden).
    pub ideal: Vec2,
    /// Effective content size selected for auto-fit according to policy.
    pub selected: Vec2,
    /// Element-wise difference `ideal - actual`.
    pub delta: Vec2,
    /// Per-axis indicator of whether `content_size_explicit` overrode measurement.
    pub explicit_override: AxisMask,
    /// Per-axis indicator of whether `ideal > actual + eps`.
    pub ideal_exceeds_actual: AxisMask,
}

impl ContentSizeMetrics {
    /// Returns `true` if ideal size exceeds actual size on either axis.
    #[inline]
    pub const fn has_clipped_content(&self) -> bool {
        !self.ideal_exceeds_actual.is_empty()
    }
}

/// Computes actual vs ideal content size matching Dear ImGui's `End()` /
/// `Begin()` content-size tracking rules.
///
/// - `actual = floor(max(0, cursor_max_pos - cursor_start_pos + scroll))`
/// - `ideal  = floor(max(actual, ideal_max_pos - cursor_start_pos + scroll))`
/// - Floor minimums (`min_content_width` / `min_content_height`) apply before
///   explicit overrides.
/// - Non-zero finite components of `content_size_explicit` override the
///   corresponding axis for both `actual` and `ideal` (matching Dear ImGui's
///   `ContentSizeExplicit.x != 0.0f` convention).
/// - `selected` picks `ideal` or `actual` according to `policy` and
///   `input.auto_fitting_axes`.
pub fn ideal_vs_actual_content_size(
    input: &ContentMeasurementInput,
    policy: ContentSizePolicy,
) -> ContentSizeMetrics {
    let start = sanitize_vec2(input.cursor_start_pos, Vec2::ZERO);
    let cursor_max = sanitize_vec2(input.cursor_max_pos, start);
    let ideal_max = sanitize_vec2(input.ideal_max_pos, cursor_max);
    let scroll = non_negative_vec2(input.scroll);
    let min_floor = Vec2::new(
        sanitize_f32(input.min_content_width, 0.0).max(0.0),
        sanitize_f32(input.min_content_height, 0.0).max(0.0),
    );

    let raw_actual = non_negative_vec2(cursor_max - start + scroll)
        .max(min_floor)
        .floor();
    let raw_ideal = non_negative_vec2(ideal_max - start + scroll)
        .max(raw_actual)
        .floor();

    let explicit = sanitize_vec2(input.content_size_explicit, Vec2::ZERO);
    let override_x = explicit.x > 0.0;
    let override_y = explicit.y > 0.0;

    let actual = Vec2::new(
        if override_x {
            explicit.x.floor()
        } else {
            raw_actual.x
        },
        if override_y {
            explicit.y.floor()
        } else {
            raw_actual.y
        },
    );
    let ideal = Vec2::new(
        if override_x {
            explicit.x.floor()
        } else {
            raw_ideal.x
        },
        if override_y {
            explicit.y.floor()
        } else {
            raw_ideal.y
        },
    );

    let selected = select_auto_fit_content_size(actual, ideal, explicit, input.auto_fitting_axes, policy);
    let delta = ideal - actual;
    let exceeds_x = ideal.x > actual.x + SIZE_EPSILON;
    let exceeds_y = ideal.y > actual.y + SIZE_EPSILON;

    ContentSizeMetrics {
        actual,
        ideal,
        selected,
        delta,
        explicit_override: AxisMask::from_bools(override_x, override_y),
        ideal_exceeds_actual: AxisMask::from_bools(exceeds_x, exceeds_y),
    }
}

/// Selects the effective content size fed to [`calc_window_auto_fit_size`]
/// given actual, ideal, and explicit sizes plus the active policy.
#[inline]
pub fn select_auto_fit_content_size(
    actual: Vec2,
    ideal: Vec2,
    explicit: Vec2,
    auto_fitting_axes: AxisMask,
    policy: ContentSizePolicy,
) -> Vec2 {
    let safe_actual = non_negative_vec2(actual);
    let safe_ideal = non_negative_vec2(ideal);
    let safe_explicit = sanitize_vec2(explicit, Vec2::ZERO);

    let base_x = match policy {
        ContentSizePolicy::IdealWhileAutoFitting => {
            if auto_fitting_axes.has_x() {
                safe_ideal.x
            } else {
                safe_actual.x
            }
        }
        ContentSizePolicy::AlwaysIdeal => safe_ideal.x,
        ContentSizePolicy::AlwaysActual => safe_actual.x,
        ContentSizePolicy::MaxOfBoth => safe_actual.x.max(safe_ideal.x),
    };
    let base_y = match policy {
        ContentSizePolicy::IdealWhileAutoFitting => {
            if auto_fitting_axes.has_y() {
                safe_ideal.y
            } else {
                safe_actual.y
            }
        }
        ContentSizePolicy::AlwaysIdeal => safe_ideal.y,
        ContentSizePolicy::AlwaysActual => safe_actual.y,
        ContentSizePolicy::MaxOfBoth => safe_actual.y.max(safe_ideal.y),
    };

    Vec2::new(
        if safe_explicit.x > 0.0 {
            safe_explicit.x
        } else {
            base_x
        },
        if safe_explicit.y > 0.0 {
            safe_explicit.y
        } else {
            base_y
        },
    )
}

/// Applies non-zero positive `content_size_explicit` overrides onto `measured`.
#[inline]
pub fn resolve_explicit_content_size(measured: Vec2, explicit: Vec2) -> Vec2 {
    let m = non_negative_vec2(measured);
    let e = sanitize_vec2(explicit, Vec2::ZERO);
    Vec2::new(
        if e.x > 0.0 { e.x } else { m.x },
        if e.y > 0.0 { e.y } else { m.y },
    )
}

// ---------------------------------------------------------------------------
// CalcWindowSizeAfterConstraint
// ---------------------------------------------------------------------------

/// Applies an aspect-ratio lock to `desired` relative to `current`.
pub fn apply_aspect_ratio_fit(
    desired: Vec2,
    current: Vec2,
    ratio: f32,
    mode: AspectConstraintMode,
) -> Vec2 {
    if !ratio.is_finite() || ratio <= 0.0 {
        return desired;
    }
    let d = non_negative_vec2(desired);
    let c = non_negative_vec2(current);
    match mode {
        AspectConstraintMode::WidthDrivesHeight => Vec2::new(d.x, d.x / ratio),
        AspectConstraintMode::HeightDrivesWidth => Vec2::new(d.y * ratio, d.y),
        AspectConstraintMode::DominantAxis => {
            let dx = (d.x - c.x).abs();
            let dy = (d.y - c.y).abs();
            if dx >= dy {
                Vec2::new(d.x, d.x / ratio)
            } else {
                Vec2::new(d.y * ratio, d.y)
            }
        }
        AspectConstraintMode::Enclose => {
            let w_from_h = d.y * ratio;
            if w_from_h >= d.x {
                Vec2::new(w_from_h, d.y)
            } else {
                Vec2::new(d.x, d.x / ratio)
            }
        }
        AspectConstraintMode::FitInside => {
            let w_from_h = d.y * ratio;
            if w_from_h <= d.x {
                Vec2::new(w_from_h, d.y)
            } else {
                Vec2::new(d.x, d.x / ratio)
            }
        }
    }
}

/// Applies Dear ImGui's `min_size` / `max_size` clamp with `-1.0`
/// preserve-current-size semantics per axis.
#[inline]
pub fn apply_min_max_preserve(desired: Vec2, current: Vec2, min_size: Vec2, max_size: Vec2) -> Vec2 {
    let min_s = sanitize_vec2(min_size, Vec2::ZERO);
    let max_s = sanitize_vec2(max_size, Vec2::splat(f32::MAX));
    let x = if min_s.x < 0.0 || max_s.x < 0.0 {
        current.x
    } else {
        clamp_imgui(desired.x, min_s.x, max_s.x)
    };
    let y = if min_s.y < 0.0 || max_s.y < 0.0 {
        current.y
    } else {
        clamp_imgui(desired.y, min_s.y, max_s.y)
    };
    Vec2::new(x, y)
}

/// Computes the minimum enforceable window size for `CalcWindowSizeAfterConstraint`.
#[inline]
pub fn minimum_window_size(
    style: &Style,
    flags: WindowFlags,
    decoration_up_height: f32,
    popup_min_size: Vec2,
) -> Vec2 {
    let deco_h = sanitize_f32(decoration_up_height, 0.0).max(0.0);
    if is_tooltip_window(flags) {
        Vec2::new(0.0, deco_h)
    } else if is_popup_or_menu_window(flags) {
        let pm = non_negative_vec2(popup_min_size);
        Vec2::new(pm.x, pm.y.max(deco_h))
    } else {
        let wm = non_negative_vec2(style.window_min_size);
        Vec2::new(wm.x, wm.y.max(deco_h))
    }
}

/// 1:1 port of Dear ImGui's `CalcWindowSizeAfterConstraint`.
///
/// Applies min/max constraints (with `-1` preserve-current semantics), optional
/// aspect ratio, optional user size callback, integer flooring, and minimum
/// window/decoration size enforcement.
pub fn calc_window_size_after_constraint_with_callback<F>(
    pos: Vec2,
    current_size: Vec2,
    desired_size: Vec2,
    style: &Style,
    flags: WindowFlags,
    decoration_up_height: f32,
    constraint: &AutoFitSizeConstraint,
    popup_min_size: Vec2,
    mut callback: F,
) -> Vec2
where
    F: FnMut(&mut AutoFitSizeConstraintData),
{
    let safe_current = non_negative_vec2(current_size);
    let mut new_size = sanitize_vec2(desired_size, safe_current);

    if constraint.active {
        new_size = apply_min_max_preserve(
            new_size,
            safe_current,
            constraint.min_size,
            constraint.max_size,
        );

        if let Some(ratio) = constraint.aspect_ratio
            && ratio.is_finite()
            && ratio > 0.0
        {
            new_size = apply_aspect_ratio_fit(new_size, safe_current, ratio, constraint.aspect_mode);
            new_size = apply_min_max_preserve(
                new_size,
                safe_current,
                constraint.min_size,
                constraint.max_size,
            );
        }

        let mut data = AutoFitSizeConstraintData::new(pos, safe_current, new_size);
        callback(&mut data);
        new_size = sanitize_vec2(data.desired_size, new_size);
    }

    if constraint.floor_result {
        new_size = new_size.floor();
    }

    if !constraint.ignore_window_min_size {
        let min_win = minimum_window_size(style, flags, decoration_up_height, popup_min_size);
        new_size = new_size.max(min_win);
    } else {
        new_size = non_negative_vec2(new_size);
    }

    new_size
}

/// Convenience wrapper around [`calc_window_size_after_constraint_with_callback`]
/// with no user callback.
#[inline]
pub fn calc_window_size_after_constraint(
    pos: Vec2,
    current_size: Vec2,
    desired_size: Vec2,
    style: &Style,
    flags: WindowFlags,
    decoration_up_height: f32,
    constraint: &AutoFitSizeConstraint,
) -> Vec2 {
    calc_window_size_after_constraint_with_callback(
        pos,
        current_size,
        desired_size,
        style,
        flags,
        decoration_up_height,
        constraint,
        POPUP_AUTO_FIT_MIN_SIZE,
        |_| {},
    )
}

// ---------------------------------------------------------------------------
// CalcWindowAutoFitSize
// ---------------------------------------------------------------------------

/// Scrollbar prediction returned by [`predict_scrollbars`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ScrollbarPrediction {
    pub x: bool,
    pub y: bool,
}

impl ScrollbarPrediction {
    #[inline]
    pub const fn any(self) -> bool {
        self.x || self.y
    }

    #[inline]
    pub const fn both(self) -> bool {
        self.x && self.y
    }
}

/// Computes Dear ImGui's `will_have_scrollbar_x` and `will_have_scrollbar_y`
/// flags for an auto-fitted candidate size.
///
/// Matches Dear ImGui `CalcWindowAutoFitSize`:
/// - `will_have_scrollbar_x = (constrained.x - overhead_x < content.x && !NO_SCROLLBAR && HORIZONTAL_SCROLLBAR) || ALWAYS_HORIZONTAL_SCROLLBAR`
/// - `will_have_scrollbar_y = (constrained.y - overhead_y < content.y && !NO_SCROLLBAR) || ALWAYS_VERTICAL_SCROLLBAR`
#[inline]
pub fn predict_scrollbars(
    constrained_size: Vec2,
    overhead: Vec2,
    size_contents: Vec2,
    flags: WindowFlags,
) -> ScrollbarPrediction {
    let no_scrollbar = flags.contains(WindowFlags::NO_SCROLLBAR);
    let allow_horiz = flags.contains(WindowFlags::HORIZONTAL_SCROLLBAR);
    let always_horiz = flags.contains(WindowFlags::ALWAYS_HORIZONTAL_SCROLLBAR);
    let always_vert = flags.contains(WindowFlags::ALWAYS_VERTICAL_SCROLLBAR);

    let avail_x = constrained_size.x - overhead.x;
    let avail_y = constrained_size.y - overhead.y;

    let will_x = (avail_x + SIZE_EPSILON < size_contents.x && !no_scrollbar && allow_horiz)
        || always_horiz;
    let will_y = (avail_y + SIZE_EPSILON < size_contents.y && !no_scrollbar) || always_vert;

    ScrollbarPrediction {
        x: will_x,
        y: will_y,
    }
}

/// Computes the maximum auto-fit size available within `viewport_work_rect`
/// after subtracting `style.display_safe_area_padding * 2.0` and
/// `config.extra_viewport_margin`, floored against `size_min`.
#[inline]
pub fn calc_max_auto_fit_size(
    viewport_work_rect: Rect,
    style: &Style,
    size_min: Vec2,
    config: &AutoFitConfig,
) -> Vec2 {
    if viewport_work_rect.is_inverted() {
        return size_min;
    }
    let avail = non_negative_vec2(viewport_work_rect.size());
    let safe_pad = non_negative_vec2(style.display_safe_area_padding) * 2.0;
    let extra = non_negative_vec2(config.extra_viewport_margin);
    (avail - safe_pad - extra).max(size_min)
}

/// Full diagnostic output produced by [`calc_window_auto_fit_size_detailed`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AutoFitSizeResult {
    /// Raw desired window size (`size_contents + overhead`).
    pub desired_size: Vec2,
    /// Size after clamping to `[size_min, size_max_avail]`.
    pub clamped_size: Vec2,
    /// Candidate size after running [`calc_window_size_after_constraint`].
    pub constrained_size: Vec2,
    /// Final returned auto-fit size (after scrollbar compensation and optional
    /// post-clamp / floor).
    pub final_size: Vec2,
    /// Effective minimum size enforced during auto-fit.
    pub size_min: Vec2,
    /// Effective maximum size available inside the viewport work rect.
    pub size_max_avail: Vec2,
    /// Non-content overhead (`padding * 2 + decoration`).
    pub overhead: Vec2,
    /// Predicted horizontal/vertical scrollbars.
    pub scrollbars: ScrollbarPrediction,
    /// Total pixel compensation added for predicted scrollbars.
    pub scrollbar_compensation: Vec2,
    /// Whether the desired size was clamped on X.
    pub clamped_x: bool,
    /// Whether the desired size was clamped on Y.
    pub clamped_y: bool,
    /// Whether tooltip fast-path bypassed clamping and scrollbars.
    pub is_tooltip: bool,
    /// Whether popup/menu minimum size was used instead of `style.window_min_size`.
    pub is_popup_or_menu: bool,
    /// Number of scrollbar-compensation refinement passes executed.
    pub passes: u8,
}

/// Detailed 1:1 port of Dear ImGui's `CalcWindowAutoFitSize`.
///
/// Arguments:
/// - `size_contents`: content size (typically selected via [`ideal_vs_actual_content_size`]).
/// - `pos`: current window position (forwarded to size constraint callback).
/// - `current_size`: current `window.size_full` (used for `-1` constraint preservation).
/// - `deco`: window padding & outer/title/menu decoration metrics.
/// - `style`: active [`Style`].
/// - `flags`: active [`WindowFlags`].
/// - `viewport_work_rect`: available viewport work rect (e.g., main viewport work rect
///   or `window.parent_work_rect` for popups).
/// - `config`: solver configuration.
pub fn calc_window_auto_fit_size_detailed(
    size_contents: Vec2,
    pos: Vec2,
    current_size: Vec2,
    deco: &WindowDecorationMetrics,
    style: &Style,
    flags: WindowFlags,
    viewport_work_rect: Rect,
    config: &AutoFitConfig,
) -> AutoFitSizeResult {
    let contents = non_negative_vec2(size_contents);
    let overhead = if config.use_outer_deco_sizes {
        deco.total_overhead()
    } else {
        deco.classic_overhead()
    };
    let deco_up = if config.use_outer_deco_sizes {
        deco.outer_height()
    } else {
        deco.decoration_up_height()
    };
    let desired_size = contents + overhead;

    let is_tooltip = is_tooltip_window(flags);
    let is_popup_or_menu = is_popup_or_menu_window(flags);

    if is_tooltip && config.tooltip_unclamped {
        let final_size = if config.floor_result {
            desired_size.floor()
        } else {
            desired_size
        };
        return AutoFitSizeResult {
            desired_size,
            clamped_size: desired_size,
            constrained_size: final_size,
            final_size,
            size_min: Vec2::ZERO,
            size_max_avail: Vec2::splat(f32::MAX),
            overhead,
            scrollbars: ScrollbarPrediction::default(),
            scrollbar_compensation: Vec2::ZERO,
            clamped_x: false,
            clamped_y: false,
            is_tooltip: true,
            is_popup_or_menu,
            passes: 0,
        };
    }

    let size_min = if is_popup_or_menu || is_tooltip {
        non_negative_vec2(config.popup_min_size)
    } else {
        non_negative_vec2(style.window_min_size)
    };
    let size_max_avail = calc_max_auto_fit_size(viewport_work_rect, style, size_min, config);
    let clamped_size = clamp_vec2_imgui(desired_size, size_min, size_max_avail);
    let clamped_x = desired_size.x > size_max_avail.x + SIZE_EPSILON;
    let clamped_y = desired_size.y > size_max_avail.y + SIZE_EPSILON;

    let scrollbar_size = sanitize_f32(style.scrollbar_size, 0.0).max(0.0);
    let mut size_auto_fit = clamped_size;
    let mut scrollbars = ScrollbarPrediction::default();
    let mut scrollbar_compensation = Vec2::ZERO;
    let mut constrained_size = clamped_size;
    let mut passes = 0u8;

    let max_passes = if config.two_pass_scrollbars {
        MAX_SCROLLBAR_PASSES
    } else {
        1
    };

    for _ in 0..max_passes {
        passes += 1;
        constrained_size = calc_window_size_after_constraint_with_callback(
            pos,
            current_size,
            size_auto_fit,
            style,
            flags,
            deco_up,
            &config.size_constraint,
            config.popup_min_size,
            |_| {},
        );

        let effective_overhead = overhead + scrollbar_compensation;
        let predicted = predict_scrollbars(constrained_size, effective_overhead, contents, flags);

        let mut changed = false;
        if predicted.x && !scrollbars.x {
            size_auto_fit.y += scrollbar_size;
            scrollbar_compensation.y += scrollbar_size;
            scrollbars.x = true;
            changed = true;
        }
        if predicted.y && !scrollbars.y {
            size_auto_fit.x += scrollbar_size;
            scrollbar_compensation.x += scrollbar_size;
            scrollbars.y = true;
            changed = true;
        }

        if config.clamp_after_scrollbar_compensation {
            size_auto_fit = clamp_vec2_imgui(size_auto_fit, size_min, size_max_avail);
        }

        if !changed || !config.two_pass_scrollbars {
            break;
        }
    }

    let final_size = if config.floor_result {
        size_auto_fit.floor()
    } else {
        size_auto_fit
    };

    AutoFitSizeResult {
        desired_size,
        clamped_size,
        constrained_size,
        final_size,
        size_min,
        size_max_avail,
        overhead,
        scrollbars,
        scrollbar_compensation,
        clamped_x,
        clamped_y,
        is_tooltip,
        is_popup_or_menu,
        passes,
    }
}

/// 1:1 Dear ImGui `CalcWindowAutoFitSize` returning the resolved window size.
#[inline]
pub fn calc_window_auto_fit_size(
    size_contents: Vec2,
    pos: Vec2,
    current_size: Vec2,
    deco: &WindowDecorationMetrics,
    style: &Style,
    flags: WindowFlags,
    viewport_work_rect: Rect,
    config: &AutoFitConfig,
) -> Vec2 {
    calc_window_auto_fit_size_detailed(
        size_contents,
        pos,
        current_size,
        deco,
        style,
        flags,
        viewport_work_rect,
        config,
    )
    .final_size
}

/// Computes `CalcWindowAutoFitSize` directly from a [`Window`] using its
/// current content, decoration, position, size, and flag fields.
pub fn calc_window_auto_fit_size_for_window(
    window: &Window,
    style: &Style,
    viewport_work_rect: Rect,
    config: &AutoFitConfig,
) -> AutoFitSizeResult {
    let deco = WindowDecorationMetrics::from_window(window);
    let auto_axes = AxisMask::from_bools(
        window.auto_fit_frames_x > 0 || is_always_auto_resize(window.flags),
        window.auto_fit_frames_y > 0 || is_always_auto_resize(window.flags),
    );
    let content = select_auto_fit_content_size(
        window.content_size,
        window.content_size_ideal,
        window.content_size_explicit,
        auto_axes,
        config.content_size_policy,
    );
    calc_window_auto_fit_size_detailed(
        content,
        window.pos,
        window.size_full,
        &deco,
        style,
        window.flags,
        viewport_work_rect,
        config,
    )
}

// ---------------------------------------------------------------------------
// Display-edge recovery (ClampWindowPos & popup/tooltip flip)
// ---------------------------------------------------------------------------

/// Detailed output returned by [`apply_display_edge_recovery`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EdgeRecoveryResult {
    /// Adjusted window position.
    pub pos: Vec2,
    /// Adjusted window size (unchanged unless `allow_shrink_to_fit` shrunk it).
    pub size: Vec2,
    /// Position offset applied (`pos - original_pos`).
    pub shift: Vec2,
    /// Overflow detected on each edge before adjustment.
    pub clipped_left: bool,
    pub clipped_right: bool,
    pub clipped_top: bool,
    pub clipped_bottom: bool,
    /// Whether `FlipAroundAnchor` flipped the window across the anchor rect.
    pub flipped_x: bool,
    pub flipped_y: bool,
    /// Whether `SoftShiftWithMargin` shrunk the window to fit.
    pub shrunk_x: bool,
    pub shrunk_y: bool,
}

impl EdgeRecoveryResult {
    /// Returns `true` if either position or size was modified.
    #[inline]
    pub fn was_adjusted(&self) -> bool {
        self.shift.x.abs() > SIZE_EPSILON
            || self.shift.y.abs() > SIZE_EPSILON
            || self.shrunk_x
            || self.shrunk_y
    }

    /// Returns `true` if any edge clipped against the target rect.
    #[inline]
    pub const fn had_overflow(&self) -> bool {
        self.clipped_left || self.clipped_right || self.clipped_top || self.clipped_bottom
    }
}

/// Exact 1:1 port of Dear ImGui's `ClampWindowPos`.
///
/// Ensures at least `padding` pixels of the window stay visible inside
/// `visibility_rect`.
#[inline]
pub fn clamp_window_pos_imgui(
    pos: Vec2,
    size: Vec2,
    visibility_rect: Rect,
    padding: Vec2,
) -> Vec2 {
    if visibility_rect.is_inverted() {
        return pos;
    }
    let safe_pos = sanitize_vec2(pos, visibility_rect.min);
    let safe_size = non_negative_vec2(size);
    let safe_pad = non_negative_vec2(padding);

    let min_x = visibility_rect.min.x + safe_pad.x - safe_size.x;
    let max_x = visibility_rect.max.x - safe_pad.x;
    let min_y = visibility_rect.min.y + safe_pad.y - safe_size.y;
    let max_y = visibility_rect.max.y - safe_pad.y;

    let mut out = safe_pos;
    out.x = clamp_imgui(out.x, min_x, max_x.max(min_x));
    out.y = clamp_imgui(out.y, min_y, max_y.max(min_y));
    out
}

/// Computes an anchor-flipped position for one axis if placing `size` at `pos`
/// overflows `safe_rect.max` and flipping across `[anchor_min, anchor_max]`
/// gives more visible space inside `safe_rect`.
#[inline]
fn try_flip_axis(
    pos: f32,
    size: f32,
    anchor_min: f32,
    anchor_max: f32,
    safe_min: f32,
    safe_max: f32,
) -> (f32, bool) {
    let overflow_right = (pos + size) - safe_max;
    if overflow_right <= SIZE_EPSILON {
        return (pos, false);
    }
    let flipped = anchor_min - size;
    let room_original = (safe_max - pos).max(0.0);
    let room_flipped = (anchor_min - safe_min).max(0.0);
    if flipped >= safe_min - SIZE_EPSILON || room_flipped > room_original + SIZE_EPSILON {
        (flipped, true)
    } else if anchor_max > safe_max {
        (flipped, true)
    } else {
        (pos, false)
    }
}

/// Computes a flipped candidate position around `anchor` inside `safe_rect`
/// without applying final edge clamping.
#[inline]
pub fn compute_anchor_flip_pos(
    pos: Vec2,
    size: Vec2,
    anchor: Rect,
    safe_rect: Rect,
) -> (Vec2, bool, bool) {
    let (fx, flipped_x) = try_flip_axis(
        pos.x,
        size.x,
        anchor.min.x,
        anchor.max.x,
        safe_rect.min.x,
        safe_rect.max.x,
    );
    let (fy, flipped_y) = try_flip_axis(
        pos.y,
        size.y,
        anchor.min.y,
        anchor.max.y,
        safe_rect.min.y,
        safe_rect.max.y,
    );
    (Vec2::new(fx, fy), flipped_x, flipped_y)
}

/// Recovers a window position (and optionally size) when auto-resize or
/// appearing causes it to spill past `display_rect`.
///
/// - `pos`: proposed window top-left position.
/// - `size`: effective window size (use [`effective_window_size`] if collapsed).
/// - `display_rect`: viewport work area or display bounds.
/// - `style`: active [`Style`] providing `display_window_padding` and
///   `display_safe_area_padding`.
/// - `anchor_rect`: optional anchor rectangle used by
///   [`DisplayEdgeRecoveryMode::FlipAroundAnchor`].
/// - `config`: recovery mode, custom margins, and shrink-to-fit flag.
pub fn apply_display_edge_recovery(
    pos: Vec2,
    size: Vec2,
    display_rect: Rect,
    style: &Style,
    anchor_rect: Option<Rect>,
    config: &AutoFitConfig,
) -> EdgeRecoveryResult {
    let safe_pos = sanitize_vec2(pos, Vec2::ZERO);
    let safe_size = non_negative_vec2(size);

    if display_rect.is_inverted() {
        return EdgeRecoveryResult {
            pos: safe_pos,
            size: safe_size,
            ..EdgeRecoveryResult::default()
        };
    }

    let safe_pad = non_negative_vec2(style.display_safe_area_padding);
    let safe_rect = Rect::new(display_rect.min + safe_pad, display_rect.max - safe_pad);
    let clipped_left = safe_pos.x < safe_rect.min.x - SIZE_EPSILON;
    let clipped_top = safe_pos.y < safe_rect.min.y - SIZE_EPSILON;
    let clipped_right = safe_pos.x + safe_size.x > safe_rect.max.x + SIZE_EPSILON;
    let clipped_bottom = safe_pos.y + safe_size.y > safe_rect.max.y + SIZE_EPSILON;

    let mut out_pos = safe_pos;
    let mut out_size = safe_size;
    let mut flipped_x = false;
    let mut flipped_y = false;
    let mut shrunk_x = false;
    let mut shrunk_y = false;

    match config.edge_recovery_mode {
        DisplayEdgeRecoveryMode::KeepMinVisible => {
            out_pos = clamp_window_pos_imgui(
                safe_pos,
                safe_size,
                display_rect,
                style.display_window_padding,
            );
        }
        DisplayEdgeRecoveryMode::KeepFullyInside => {
            let eff_min = safe_rect.min;
            let eff_max = safe_rect.max;
            let max_pos_x = (eff_max.x - safe_size.x).max(eff_min.x);
            let max_pos_y = (eff_max.y - safe_size.y).max(eff_min.y);
            out_pos.x = clamp_imgui(out_pos.x, eff_min.x, max_pos_x);
            out_pos.y = clamp_imgui(out_pos.y, eff_min.y, max_pos_y);
        }
        DisplayEdgeRecoveryMode::PopInFromEdges => {
            let eff_min = safe_rect.min;
            let eff_max = safe_rect.max;
            if out_pos.x + out_size.x > eff_max.x {
                out_pos.x = eff_max.x - out_size.x;
            }
            if out_pos.y + out_size.y > eff_max.y {
                out_pos.y = eff_max.y - out_size.y;
            }
            if out_pos.x < eff_min.x {
                out_pos.x = eff_min.x;
            }
            if out_pos.y < eff_min.y {
                out_pos.y = eff_min.y;
            }
        }
        DisplayEdgeRecoveryMode::FlipAroundAnchor => {
            if let Some(anchor) = anchor_rect
                && !anchor.is_inverted()
            {
                let (fp, fx, fy) = compute_anchor_flip_pos(out_pos, out_size, anchor, safe_rect);
                out_pos = fp;
                flipped_x = fx;
                flipped_y = fy;
            }
            let max_pos_x = (safe_rect.max.x - out_size.x).max(safe_rect.min.x);
            let max_pos_y = (safe_rect.max.y - out_size.y).max(safe_rect.min.y);
            out_pos.x = clamp_imgui(out_pos.x, safe_rect.min.x, max_pos_x);
            out_pos.y = clamp_imgui(out_pos.y, safe_rect.min.y, max_pos_y);
        }
        DisplayEdgeRecoveryMode::SoftShiftWithMargin => {
            let margin = non_negative_vec2(config.custom_edge_margin);
            let eff_min = display_rect.min + margin;
            let eff_max = display_rect.max - margin;
            let avail_x = (eff_max.x - eff_min.x).max(0.0);
            let avail_y = (eff_max.y - eff_min.y).max(0.0);

            if config.allow_shrink_to_fit {
                if out_size.x > avail_x + SIZE_EPSILON {
                    out_size.x = avail_x;
                    shrunk_x = true;
                }
                if out_size.y > avail_y + SIZE_EPSILON {
                    out_size.y = avail_y;
                    shrunk_y = true;
                }
            }

            let max_pos_x = (eff_max.x - out_size.x).max(eff_min.x);
            let max_pos_y = (eff_max.y - out_size.y).max(eff_min.y);
            out_pos.x = clamp_imgui(out_pos.x, eff_min.x, max_pos_x);
            out_pos.y = clamp_imgui(out_pos.y, eff_min.y, max_pos_y);
        }
    }

    if config.floor_result {
        out_pos = out_pos.floor();
        out_size = out_size.floor();
    }

    EdgeRecoveryResult {
        pos: out_pos,
        size: out_size,
        shift: out_pos - safe_pos,
        clipped_left,
        clipped_right,
        clipped_top,
        clipped_bottom,
        flipped_x,
        flipped_y,
        shrunk_x,
        shrunk_y,
    }
}

// ---------------------------------------------------------------------------
// AutoFitFrames lifecycle & state machine
// ---------------------------------------------------------------------------

/// Event flags fed into [`update_auto_fit_frames`] for a single frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoFitFrameEvents {
    /// Window flags for this frame (`ALWAYS_AUTO_RESIZE`, `TOOLTIP`, etc.).
    pub flags: WindowFlags,
    /// Whether the window is collapsed this frame.
    pub collapsed: bool,
    /// Whether the window is hidden this frame.
    pub hidden: bool,
    /// Whether the window is skipping items this frame.
    pub skip_items: bool,
    /// Whether the window appeared this frame (was not active last frame).
    pub appearing: bool,
    /// Whether the user manually dragged a resize border or grip this frame.
    pub manual_resize: bool,
    /// Axes explicitly set by `SetNextWindowSize` this frame.
    pub explicit_size_axes: AxisMask,
}

/// Outcome returned by [`update_auto_fit_frames`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AutoFitFramesOutcome {
    /// Axes on which auto-fit should be applied **during this frame** (before
    /// decrementing `auto_fit_frames_x/y`).
    pub applied_axes: AxisMask,
    /// Updated `auto_fit_frames_x` after this frame's transition.
    pub next_frames_x: i8,
    /// Updated `auto_fit_frames_y` after this frame's transition.
    pub next_frames_y: i8,
    /// Whether `auto_fit_only_grows` remains active after this frame.
    pub next_only_grows: bool,
    /// Whether the countdown actually decremented on X/Y this frame.
    pub decremented_axes: AxisMask,
    /// Whether a manual resize cancelled pending auto-fit frames.
    pub cancelled_by_user: bool,
    /// Whether an explicit `SetNextWindowSize` cancelled pending auto-fit.
    pub cancelled_by_explicit_size: bool,
    /// Whether `rearm_on_appearing` re-initialized the countdown.
    pub rearmed_on_appearing: bool,
}

/// Pure transition function updating Dear ImGui's `AutoFitFramesX`,
/// `AutoFitFramesY`, and `AutoFitOnlyGrows` for one frame.
///
/// Order of precedence (matching `imgui.cpp` `Begin()`):
/// 1. Explicit `SetNextWindowSize` clears auto-fit on the specified axes.
/// 2. Manual user resize clears both axes and disables `auto_fit_only_grows`.
/// 3. Optional `rearm_on_appearing` re-arms countdown when appearing (if not
///    suppressed by explicit size).
/// 4. Determine `applied_axes`: any axis with `frames > 0` or
///    `ALWAYS_AUTO_RESIZE` (unless collapsed, hidden, or skipping items — in
///    which case application is skipped while preserving frames according to
///    `config.collapsed_policy`).
/// 5. Decrement positive `frames` down to `0` (never underflowing negative
///    values).
pub fn update_auto_fit_frames(
    frames_x: i8,
    frames_y: i8,
    auto_fit_only_grows: bool,
    events: &AutoFitFrameEvents,
    config: &AutoFitConfig,
) -> AutoFitFramesOutcome {
    let mut fx = frames_x.max(0);
    let mut fy = frames_y.max(0);
    let mut only_grows = auto_fit_only_grows;
    let mut cancelled_by_user = false;
    let mut cancelled_by_explicit_size = false;
    let mut rearmed_on_appearing = false;

    if !events.explicit_size_axes.is_empty() {
        if events.explicit_size_axes.has_x() {
            fx = 0;
        }
        if events.explicit_size_axes.has_y() {
            fy = 0;
        }
        cancelled_by_explicit_size = true;
    }

    if events.manual_resize {
        fx = 0;
        fy = 0;
        only_grows = false;
        cancelled_by_user = true;
    } else if events.appearing && config.rearm_on_appearing && !cancelled_by_explicit_size {
        let default_frames = config.default_auto_fit_frames.max(1);
        if !events.explicit_size_axes.has_x() && fx == 0 {
            fx = default_frames;
            rearmed_on_appearing = true;
        }
        if !events.explicit_size_axes.has_y() && fy == 0 {
            fy = default_frames;
            rearmed_on_appearing = true;
        }
    }

    let always_fit = is_always_auto_resize(events.flags);
    let is_inactive = events.collapsed || events.hidden || events.skip_items;

    let applied_x = !is_inactive && (fx > 0 || always_fit);
    let applied_y = !is_inactive && (fy > 0 || always_fit);

    let should_decrement = match config.collapsed_policy {
        CollapsedCountdownPolicy::PauseWhileInactive => !is_inactive,
        CollapsedCountdownPolicy::AlwaysDecrement => !events.hidden,
    };

    let mut dec_x = false;
    let mut dec_y = false;
    if should_decrement {
        if fx > 0 {
            fx = fx.saturating_sub(1);
            dec_x = true;
        }
        if fy > 0 {
            fy = fy.saturating_sub(1);
            dec_y = true;
        }
    }

    AutoFitFramesOutcome {
        applied_axes: AxisMask::from_bools(applied_x, applied_y),
        next_frames_x: fx,
        next_frames_y: fy,
        next_only_grows: only_grows,
        decremented_axes: AxisMask::from_bools(dec_x, dec_y),
        cancelled_by_user,
        cancelled_by_explicit_size,
        rearmed_on_appearing,
    }
}

/// Complete per-axis oscillation tracker embedded in [`WindowAutoFitState`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct AxisOscillationTracker {
    has_last: bool,
    has_prev: bool,
    last: f32,
    prev: f32,
    flips: u8,
    locked_size: Option<f32>,
}

impl AxisOscillationTracker {
    #[inline]
    const fn new() -> Self {
        Self {
            has_last: false,
            has_prev: false,
            last: 0.0,
            prev: 0.0,
            flips: 0,
            locked_size: None,
        }
    }

    #[inline]
    fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feeds a candidate auto-fit size on this axis and returns the stabilized
    /// value if oscillation damping is enabled and engaged.
    fn observe(&mut self, value: f32, tolerance: f32, flip_limit: u8, reset_threshold: f32) -> f32 {
        let tol = tolerance.max(0.0);
        let reset_th = reset_threshold.max(tol + 1.0);
        let limit = flip_limit.max(2);

        if let Some(locked) = self.locked_size {
            if (value - locked).abs() >= reset_th {
                self.reset();
            } else {
                // Keep the larger stable value while oscillating.
                let new_locked = locked.max(value);
                self.locked_size = Some(new_locked);
                return new_locked;
            }
        }

        if self.has_last && self.has_prev {
            let d1 = self.last - self.prev;
            let d2 = value - self.last;
            let significant_prev = d1.abs() > tol * 0.5;
            let significant_now = d2.abs() > tol * 0.5;
            let reversed = (d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0);
            let bounded = (value - self.prev).abs() <= reset_th;

            if significant_prev && significant_now && reversed && bounded {
                self.flips = self.flips.saturating_add(1);
                if self.flips >= limit {
                    let stable = self.last.max(self.prev).max(value);
                    self.locked_size = Some(stable);
                    self.prev = self.last;
                    self.last = stable;
                    return stable;
                }
            } else if d2.abs() > reset_th {
                self.flips = 0;
            } else if (d2.abs() <= tol * 0.25) && self.flips > 0 {
                self.flips = self.flips.saturating_sub(1);
            }
        }

        if self.has_last {
            self.prev = self.last;
            self.has_prev = true;
        }
        self.last = value;
        self.has_last = true;
        value
    }
}

/// Complete, allocation-free auto-fit state for a single Dear ImGui window.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WindowAutoFitState {
    pub flags: WindowFlags,
    pub pos: Vec2,
    pub size: Vec2,
    pub size_full: Vec2,
    pub content_size: Vec2,
    pub content_size_ideal: Vec2,
    pub content_size_explicit: Vec2,
    pub deco: WindowDecorationMetrics,
    pub scrollbar_sizes: Vec2,
    pub auto_fit_frames_x: i8,
    pub auto_fit_frames_y: i8,
    pub auto_fit_only_grows: bool,
    pub collapsed: bool,
    pub hidden: bool,
    pub skip_items: bool,
    pub appearing: bool,
    /// Pivot applied when auto-fitting resizes the window (e.g., `(0.5, 0.5)`
    /// keeps the center pinned; `(0.0, 0.0)` keeps top-left pinned).
    pub auto_fit_pivot: Vec2,
    /// Optional anchor rectangle for popup/menu/tooltip flip recovery.
    pub anchor_rect: Option<Rect>,
    /// Total number of frames where auto-fit adjusted `size_full`.
    pub auto_fit_applied_count: u32,
    /// Last resolved auto-fit size (for debugging/metrics inspection).
    pub last_auto_fit_size: Vec2,
    /// Last predicted scrollbars.
    pub last_scrollbars: ScrollbarPrediction,
    /// Whether this window had an explicit `SetNextWindowSize` applied this frame.
    pending_explicit_size_axes: AxisMask,
    osc_x: AxisOscillationTracker,
    osc_y: AxisOscillationTracker,
}

impl Default for WindowAutoFitState {
    #[inline]
    fn default() -> Self {
        Self::new(WindowFlags::NONE, Vec2::new(60.0, 60.0), Vec2::ZERO)
    }
}

impl WindowAutoFitState {
    /// Creates a new auto-fit state initialized with Dear ImGui's default
    /// `auto_fit_frames_x = auto_fit_frames_y = 2`.
    #[inline]
    pub const fn new(flags: WindowFlags, pos: Vec2, initial_size: Vec2) -> Self {
        Self {
            flags,
            pos,
            size: initial_size,
            size_full: initial_size,
            content_size: Vec2::ZERO,
            content_size_ideal: Vec2::ZERO,
            content_size_explicit: Vec2::ZERO,
            deco: WindowDecorationMetrics::from_heights(22.0, 0.0, Vec2::new(8.0, 8.0)),
            scrollbar_sizes: Vec2::ZERO,
            auto_fit_frames_x: AUTO_FIT_DEFAULT_FRAMES,
            auto_fit_frames_y: AUTO_FIT_DEFAULT_FRAMES,
            auto_fit_only_grows: false,
            collapsed: false,
            hidden: false,
            skip_items: false,
            appearing: true,
            auto_fit_pivot: Vec2::ZERO,
            anchor_rect: None,
            auto_fit_applied_count: 0,
            last_auto_fit_size: Vec2::ZERO,
            last_scrollbars: ScrollbarPrediction { x: false, y: false },
            pending_explicit_size_axes: AxisMask::NONE,
            osc_x: AxisOscillationTracker::new(),
            osc_y: AxisOscillationTracker::new(),
        }
    }

    /// Snapshots all auto-fit relevant fields from a [`Window`].
    pub fn from_window(win: &Window) -> Self {
        Self {
            flags: win.flags,
            pos: win.pos,
            size: win.size,
            size_full: win.size_full,
            content_size: win.content_size,
            content_size_ideal: win.content_size_ideal,
            content_size_explicit: win.content_size_explicit,
            deco: WindowDecorationMetrics::from_window(win),
            scrollbar_sizes: win.scrollbar_sizes,
            auto_fit_frames_x: win.auto_fit_frames_x,
            auto_fit_frames_y: win.auto_fit_frames_y,
            auto_fit_only_grows: win.auto_fit_only_grows,
            collapsed: win.collapsed,
            hidden: win.hidden,
            skip_items: win.skip_items,
            appearing: win.appearing,
            auto_fit_pivot: Vec2::ZERO,
            anchor_rect: None,
            auto_fit_applied_count: 0,
            last_auto_fit_size: win.size_full,
            last_scrollbars: ScrollbarPrediction {
                x: win.scrollbar_x,
                y: win.scrollbar_y,
            },
            pending_explicit_size_axes: AxisMask::NONE,
            osc_x: AxisOscillationTracker::new(),
            osc_y: AxisOscillationTracker::new(),
        }
    }

    /// Writes resolved geometry and auto-fit counters back onto a [`Window`].
    pub fn apply_to_window(&self, win: &mut Window) {
        win.pos = self.pos;
        win.size_full = self.size_full;
        win.size = self.size;
        win.content_size = self.content_size;
        win.content_size_ideal = self.content_size_ideal;
        win.content_size_explicit = self.content_size_explicit;
        win.auto_fit_frames_x = self.auto_fit_frames_x;
        win.auto_fit_frames_y = self.auto_fit_frames_y;
        win.auto_fit_only_grows = self.auto_fit_only_grows;
        win.scrollbar_x = self.last_scrollbars.x;
        win.scrollbar_y = self.last_scrollbars.y;
    }

    /// Requests auto-fit for `frames` frames on both axes (optionally
    /// preserving `auto_fit_only_grows`).
    #[inline]
    pub fn request_auto_fit(&mut self, frames: i8, only_grows: bool) {
        let f = frames.max(0);
        self.auto_fit_frames_x = f;
        self.auto_fit_frames_y = f;
        self.auto_fit_only_grows = only_grows;
        self.osc_x.reset();
        self.osc_y.reset();
    }

    /// Requests auto-fit on individual axes.
    #[inline]
    pub fn request_auto_fit_axes(&mut self, frames_x: i8, frames_y: i8, only_grows: bool) {
        self.auto_fit_frames_x = frames_x.max(0);
        self.auto_fit_frames_y = frames_y.max(0);
        self.auto_fit_only_grows = only_grows;
    }

    /// Cancels all pending auto-fit frames immediately.
    #[inline]
    pub fn cancel_auto_fit(&mut self) {
        self.auto_fit_frames_x = 0;
        self.auto_fit_frames_y = 0;
        self.auto_fit_only_grows = false;
    }

    /// Notifies the state machine that the user manually resized the window.
    #[inline]
    pub fn notify_manual_resize(&mut self, new_size_full: Vec2) {
        self.size_full = non_negative_vec2(new_size_full);
        self.size = effective_window_size(
            self.size_full,
            self.collapsed,
            self.flags,
            self.deco.title_bar_height,
        );
        self.cancel_auto_fit();
        self.osc_x.reset();
        self.osc_y.reset();
    }

    /// Applies Dear ImGui's `SetNextWindowSize(size, cond)` semantics.
    ///
    /// Positive non-zero components overwrite `size_full` and mark that axis to
    /// cancel pending auto-fit during the next [`step_auto_fit_frame`].
    pub fn apply_set_next_window_size(&mut self, requested: Vec2, cond: Cond, allow_flags: Cond) -> bool {
        if cond != Cond::NONE && !allow_flags.contains(cond) {
            return false;
        }
        let r = sanitize_vec2(requested, Vec2::ZERO);
        let mut applied_x = false;
        let mut applied_y = false;

        if r.x > 0.0 {
            self.size_full.x = r.x;
            self.auto_fit_frames_x = 0;
            applied_x = true;
        }
        if r.y > 0.0 {
            self.size_full.y = r.y;
            self.auto_fit_frames_y = 0;
            applied_y = true;
        }

        if applied_x || applied_y {
            self.pending_explicit_size_axes = self
                .pending_explicit_size_axes
                .union(AxisMask::from_bools(applied_x, applied_y));
            self.size = effective_window_size(
                self.size_full,
                self.collapsed,
                self.flags,
                self.deco.title_bar_height,
            );
            self.osc_x.reset();
            self.osc_y.reset();
            true
        } else {
            false
        }
    }

    /// Sets `content_size_explicit` (`0.0` clears an axis).
    #[inline]
    pub fn set_explicit_content_size(&mut self, explicit: Vec2) {
        self.content_size_explicit = non_negative_vec2(explicit);
    }

    /// Clears oscillation damping locks on both axes.
    #[inline]
    pub fn reset_oscillation_guard(&mut self) {
        self.osc_x.reset();
        self.osc_y.reset();
    }

    /// Returns `true` if either axis is currently locked by oscillation damping.
    #[inline]
    pub const fn is_oscillating(&self) -> bool {
        self.osc_x.locked_size.is_some() || self.osc_y.locked_size.is_some()
    }

    /// Returns `true` if auto-fit is active on the X axis.
    #[inline]
    pub const fn is_auto_fitting_x(&self) -> bool {
        self.auto_fit_frames_x > 0 || is_always_auto_resize(self.flags)
    }

    /// Returns `true` if auto-fit is active on the Y axis.
    #[inline]
    pub const fn is_auto_fitting_y(&self) -> bool {
        self.auto_fit_frames_y > 0 || is_always_auto_resize(self.flags)
    }

    /// Returns `true` if auto-fit is active on either axis.
    #[inline]
    pub const fn is_auto_fitting(&self) -> bool {
        self.is_auto_fitting_x() || self.is_auto_fitting_y()
    }

    /// Mirrors Dear ImGui's `CalcWindowExpectedRect`: predicts the window's
    /// outer rect accounting for pending auto-fit on X/Y and collapsed state.
    pub fn calc_expected_rect(
        &self,
        style: &Style,
        viewport_work_rect: Rect,
        config: &AutoFitConfig,
    ) -> Rect {
        let mut expected = self.size_full;
        let auto_axes = AxisMask::from_bools(self.is_auto_fitting_x(), self.is_auto_fitting_y());
        if !auto_axes.is_empty() && !self.collapsed {
            let content = select_auto_fit_content_size(
                self.content_size,
                self.content_size_ideal,
                self.content_size_explicit,
                auto_axes,
                config.content_size_policy,
            );
            let fit = calc_window_auto_fit_size(
                content,
                self.pos,
                self.size_full,
                &self.deco,
                style,
                self.flags,
                viewport_work_rect,
                config,
            );
            if auto_axes.has_x() {
                expected.x = if self.auto_fit_only_grows {
                    expected.x.max(fit.x)
                } else {
                    fit.x
                };
            }
            if auto_axes.has_y() {
                expected.y = if self.auto_fit_only_grows {
                    expected.y.max(fit.y)
                } else {
                    fit.y
                };
            }
        }
        let eff_size = effective_window_size(
            expected,
            self.collapsed,
            self.flags,
            self.deco.title_bar_height,
        );
        Rect::from_pos_size(self.pos, eff_size)
    }
}

/// Complete report returned by [`step_auto_fit_frame`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct AutoFitFrameReport {
    /// Content metrics computed by [`ideal_vs_actual_content_size`].
    pub content: ContentSizeMetrics,
    /// Detailed auto-fit sizing calculation (if auto-fit ran this frame).
    pub auto_fit: Option<AutoFitSizeResult>,
    /// Frame counter transition outcome.
    pub frames: AutoFitFramesOutcome,
    /// Display-edge recovery outcome.
    pub recovery: EdgeRecoveryResult,
    /// Window position at the start of the frame.
    pub old_pos: Vec2,
    /// Window `size_full` at the start of the frame.
    pub old_size_full: Vec2,
    /// Window position at the end of the frame.
    pub new_pos: Vec2,
    /// Window `size_full` at the end of the frame.
    pub new_size_full: Vec2,
    /// Visible window size (reflects collapsed state).
    pub new_size: Vec2,
    /// Whether oscillation damping altered the candidate auto-fit size.
    pub damped_x: bool,
    pub damped_y: bool,
}

impl AutoFitFrameReport {
    /// Returns `true` if `size_full` changed on either axis this frame.
    #[inline]
    pub fn size_changed(&self) -> bool {
        (self.new_size_full.x - self.old_size_full.x).abs() > SIZE_EPSILON
            || (self.new_size_full.y - self.old_size_full.y).abs() > SIZE_EPSILON
    }

    /// Returns `true` if `pos` changed on either axis this frame.
    #[inline]
    pub fn pos_changed(&self) -> bool {
        (self.new_pos.x - self.old_pos.x).abs() > SIZE_EPSILON
            || (self.new_pos.y - self.old_pos.y).abs() > SIZE_EPSILON
    }
}

/// Executes one full Dear ImGui auto-fit frame on `state`:
///
/// 1. Advances `auto_fit_frames_x/y` via [`update_auto_fit_frames`].
/// 2. Resolves actual vs ideal content size via [`ideal_vs_actual_content_size`].
/// 3. Computes [`calc_window_auto_fit_size_detailed`] when any axis auto-fits.
/// 4. Applies optional oscillation damping and `auto_fit_only_grows`.
/// 5. Enforces [`calc_window_size_after_constraint`].
/// 6. Applies pivot compensation (`state.auto_fit_pivot`).
/// 7. Runs [`apply_display_edge_recovery`] against `viewport_work_rect`.
/// 8. Updates `state.pos`, `state.size_full`, `state.size`, and counters.
pub fn step_auto_fit_frame(
    state: &mut WindowAutoFitState,
    measurement: &ContentMeasurementInput,
    style: &Style,
    viewport_work_rect: Rect,
    manual_resize: bool,
    config: &AutoFitConfig,
) -> AutoFitFrameReport {
    let old_pos = state.pos;
    let old_size_full = state.size_full;

    let explicit_axes = state.pending_explicit_size_axes;
    state.pending_explicit_size_axes = AxisMask::NONE;

    let events = AutoFitFrameEvents {
        flags: state.flags,
        collapsed: state.collapsed,
        hidden: state.hidden,
        skip_items: state.skip_items,
        appearing: state.appearing,
        manual_resize,
        explicit_size_axes: explicit_axes,
    };

    let frames = update_auto_fit_frames(
        state.auto_fit_frames_x,
        state.auto_fit_frames_y,
        state.auto_fit_only_grows,
        &events,
        config,
    );

    let mut meas = *measurement;
    meas.auto_fitting_axes = frames.applied_axes;
    if meas.content_size_explicit == Vec2::ZERO {
        meas.content_size_explicit = state.content_size_explicit;
    }
    let content = ideal_vs_actual_content_size(&meas, config.content_size_policy);
    state.content_size = content.actual;
    state.content_size_ideal = content.ideal;

    let mut candidate_size = state.size_full;
    let mut auto_fit_result = None;
    let mut damped_x = false;
    let mut damped_y = false;

    if !frames.applied_axes.is_empty() {
        let detailed = calc_window_auto_fit_size_detailed(
            content.selected,
            state.pos,
            state.size_full,
            &state.deco,
            style,
            state.flags,
            viewport_work_rect,
            config,
        );
        let mut fit = detailed.final_size;

        if config.enable_oscillation_damping {
            if frames.applied_axes.has_x() {
                let stabilized = state.osc_x.observe(
                    fit.x,
                    config.oscillation_tolerance,
                    config.oscillation_flip_limit,
                    config.oscillation_reset_threshold,
                );
                if (stabilized - fit.x).abs() > SIZE_EPSILON {
                    fit.x = stabilized;
                    damped_x = true;
                }
            }
            if frames.applied_axes.has_y() {
                let stabilized = state.osc_y.observe(
                    fit.y,
                    config.oscillation_tolerance,
                    config.oscillation_flip_limit,
                    config.oscillation_reset_threshold,
                );
                if (stabilized - fit.y).abs() > SIZE_EPSILON {
                    fit.y = stabilized;
                    damped_y = true;
                }
            }
        }

        if frames.applied_axes.has_x() {
            candidate_size.x = if frames.next_only_grows {
                candidate_size.x.max(fit.x)
            } else {
                fit.x
            };
        }
        if frames.applied_axes.has_y() {
            candidate_size.y = if frames.next_only_grows {
                candidate_size.y.max(fit.y)
            } else {
                fit.y
            };
        }

        state.last_auto_fit_size = fit;
        state.last_scrollbars = detailed.scrollbars;
        state.auto_fit_applied_count = state.auto_fit_applied_count.saturating_add(1);
        auto_fit_result = Some(detailed);
    }

    let deco_up = if config.use_outer_deco_sizes {
        state.deco.outer_height()
    } else {
        state.deco.decoration_up_height()
    };

    let constrained_size = calc_window_size_after_constraint_with_callback(
        state.pos,
        state.size_full,
        candidate_size,
        style,
        state.flags,
        deco_up,
        &config.size_constraint,
        config.popup_min_size,
        |_| {},
    );

    let pivoted_pos = if !frames.applied_axes.is_empty() {
        apply_pivot_compensation(state.pos, old_size_full, constrained_size, state.auto_fit_pivot)
    } else {
        state.pos
    };

    let visible_before_recovery = effective_window_size(
        constrained_size,
        state.collapsed,
        state.flags,
        state.deco.title_bar_height,
    );

    let recovery = apply_display_edge_recovery(
        pivoted_pos,
        visible_before_recovery,
        viewport_work_rect,
        style,
        state.anchor_rect,
        config,
    );

    let new_size_full = if recovery.shrunk_x || recovery.shrunk_y {
        Vec2::new(
            if recovery.shrunk_x {
                recovery.size.x
            } else {
                constrained_size.x
            },
            if recovery.shrunk_y {
                recovery.size.y
            } else {
                constrained_size.y
            },
        )
    } else {
        constrained_size
    };

    state.pos = recovery.pos;
    state.size_full = new_size_full;
    state.size = effective_window_size(
        new_size_full,
        state.collapsed,
        state.flags,
        state.deco.title_bar_height,
    );
    state.auto_fit_frames_x = frames.next_frames_x;
    state.auto_fit_frames_y = frames.next_frames_y;
    state.auto_fit_only_grows = frames.next_only_grows;
    state.appearing = false;

    AutoFitFrameReport {
        content,
        auto_fit: auto_fit_result,
        frames,
        recovery,
        old_pos,
        old_size_full,
        new_pos: state.pos,
        new_size_full: state.size_full,
        new_size: state.size,
        damped_x,
        damped_y,
    }
}

/// Result summary from [`simulate_auto_fit_convergence`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ConvergenceSummary {
    /// Number of simulated frames executed.
    pub frames_run: u32,
    /// First frame index where both position and size stopped changing (`None`
    /// if it never converged within `max_frames`).
    pub converged_at_frame: Option<u32>,
    /// Final stabilized position.
    pub final_pos: Vec2,
    /// Final stabilized `size_full`.
    pub final_size_full: Vec2,
    /// Whether oscillation damping engaged during the simulation.
    pub oscillation_damped: bool,
}

/// Repeatedly calls [`step_auto_fit_frame`] using `measure_fn(frame_idx, state)`
/// until `max_frames` is reached or the window stabilizes with zero remaining
/// `auto_fit_frames` and no geometry change for two consecutive frames.
pub fn simulate_auto_fit_convergence<F>(
    state: &mut WindowAutoFitState,
    style: &Style,
    viewport_work_rect: Rect,
    config: &AutoFitConfig,
    max_frames: u32,
    mut measure_fn: F,
) -> ConvergenceSummary
where
    F: FnMut(u32, &WindowAutoFitState) -> ContentMeasurementInput,
{
    let mut stable_streak = 0u32;
    let mut converged_at = None;
    let mut oscillation_damped = false;
    let mut frames_run = 0u32;

    for frame in 0..max_frames {
        let meas = measure_fn(frame, state);
        let report = step_auto_fit_frame(state, &meas, style, viewport_work_rect, false, config);
        frames_run = frame + 1;
        if report.damped_x || report.damped_y {
            oscillation_damped = true;
        }

        let idle = !report.size_changed()
            && !report.pos_changed()
            && report.frames.next_frames_x == 0
            && report.frames.next_frames_y == 0;
        if idle {
            stable_streak += 1;
            if stable_streak >= 2 {
                converged_at = Some(frame);
                break;
            }
        } else {
            stable_streak = 0;
        }
    }

    ConvergenceSummary {
        frames_run,
        converged_at_frame: converged_at,
        final_pos: state.pos,
        final_size_full: state.size_full,
        oscillation_damped,
    }
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn default_style() -> Style {
        Style::default()
    }

    fn viewport(w: f32, h: f32) -> Rect {
        Rect::from_coords(0.0, 0.0, w, h)
    }

    fn std_deco() -> WindowDecorationMetrics {
        WindowDecorationMetrics::from_heights(22.0, 0.0, Vec2::new(8.0, 8.0))
    }

    // -----------------------------------------------------------------------
    // Helper & AxisMask tests
    // -----------------------------------------------------------------------

    #[test]
    fn sanitize_and_clamp_helpers_handle_non_finite_and_inverted_bounds() {
        let s = sanitize_vec2(Vec2::new(f32::NAN, f32::INFINITY), Vec2::new(10.0, 20.0));
        assert_eq!(s, Vec2::new(10.0, 20.0));
        assert_eq!(sanitize_f32(f32::NEG_INFINITY, 42.0), 42.0);
        // Dear ImGui ImClamp: min wins when min > max.
        assert_eq!(clamp_imgui(50.0, 100.0, 80.0), 100.0);
        assert_eq!(clamp_imgui(50.0, 10.0, 80.0), 50.0);
        assert_eq!(clamp_imgui(5.0, 10.0, 80.0), 10.0);
        assert_eq!(clamp_imgui(95.0, 10.0, 80.0), 80.0);
        assert_eq!(non_negative_vec2(Vec2::new(-5.0, f32::NAN)), Vec2::ZERO);
    }

    #[test]
    fn axis_mask_operations() {
        assert!(AxisMask::NONE.is_empty());
        assert!(!AxisMask::X.has_y());
        assert!(AxisMask::X.has_x());
        assert!(AxisMask::Y.has_y());
        assert!(AxisMask::BOTH.is_both());
        assert_eq!(AxisMask::X.union(AxisMask::Y), AxisMask::BOTH);
        assert_eq!(AxisMask::BOTH.intersection(AxisMask::X), AxisMask::X);
        assert_eq!(AxisMask::from_bools(true, false), AxisMask::X);
        assert_eq!(AxisMask::from_bools(false, true), AxisMask::Y);
    }

    #[test]
    fn pivot_compensation_preserves_anchor_point() {
        let pos = Vec2::new(100.0, 200.0);
        let old = Vec2::new(100.0, 80.0);
        let new = Vec2::new(140.0, 120.0);
        // Top-left pivot keeps pos unchanged.
        assert_eq!(apply_pivot_compensation(pos, old, new, Vec2::ZERO), pos);
        // Center pivot keeps center unchanged.
        let centered = apply_pivot_compensation(pos, old, new, Vec2::splat(0.5));
        assert_eq!(centered + new * 0.5, pos + old * 0.5);
        // Bottom-right pivot keeps bottom-right corner unchanged.
        let br = apply_pivot_compensation(pos, old, new, Vec2::ONE);
        assert_eq!(br + new, pos + old);
    }

    #[test]
    fn effective_window_size_handles_collapsed_and_no_title_bar() {
        let full = Vec2::new(300.0, 200.0);
        assert_eq!(
            effective_window_size(full, true, WindowFlags::NONE, 22.0),
            Vec2::new(300.0, 22.0)
        );
        assert_eq!(
            effective_window_size(full, true, WindowFlags::NO_TITLE_BAR, 22.0),
            full
        );
        assert_eq!(
            effective_window_size(full, false, WindowFlags::NONE, 22.0),
            full
        );
    }

    // -----------------------------------------------------------------------
    // ideal_vs_actual_content_size tests
    // -----------------------------------------------------------------------

    #[test]
    fn ideal_vs_actual_content_size_basic_and_policy_selection() {
        let input = ContentMeasurementInput {
            cursor_start_pos: Vec2::new(10.0, 20.0),
            cursor_max_pos: Vec2::new(110.0, 90.0),
            ideal_max_pos: Vec2::new(190.0, 110.0),
            scroll: Vec2::new(5.0, 10.0),
            content_size_explicit: Vec2::ZERO,
            min_content_width: 0.0,
            min_content_height: 0.0,
            auto_fitting_axes: AxisMask::X,
        };
        let metrics =
            ideal_vs_actual_content_size(&input, ContentSizePolicy::IdealWhileAutoFitting);
        assert_eq!(metrics.actual, Vec2::new(105.0, 80.0));
        assert_eq!(metrics.ideal, Vec2::new(185.0, 100.0));
        // X is auto-fitting -> ideal; Y is not -> actual.
        assert_eq!(metrics.selected, Vec2::new(185.0, 80.0));
        assert_eq!(metrics.delta, Vec2::new(80.0, 20.0));
        assert!(metrics.has_clipped_content());
        assert_eq!(metrics.ideal_exceeds_actual, AxisMask::BOTH);
        assert_eq!(metrics.explicit_override, AxisMask::NONE);

        let always_actual = ideal_vs_actual_content_size(&input, ContentSizePolicy::AlwaysActual);
        assert_eq!(always_actual.selected, Vec2::new(105.0, 80.0));
        let always_ideal = ideal_vs_actual_content_size(&input, ContentSizePolicy::AlwaysIdeal);
        assert_eq!(always_ideal.selected, Vec2::new(185.0, 100.0));
    }

    #[test]
    fn ideal_vs_actual_explicit_override_and_min_floors() {
        let input = ContentMeasurementInput {
            cursor_start_pos: Vec2::ZERO,
            cursor_max_pos: Vec2::new(50.0, 30.0),
            ideal_max_pos: Vec2::new(40.0, 20.0), // smaller than actual -> clamped up to actual
            scroll: Vec2::ZERO,
            content_size_explicit: Vec2::new(240.0, 0.0),
            min_content_width: 100.0,
            min_content_height: 60.0,
            auto_fitting_axes: AxisMask::BOTH,
        };
        let m = ideal_vs_actual_content_size(&input, ContentSizePolicy::IdealWhileAutoFitting);
        assert_eq!(m.actual, Vec2::new(240.0, 60.0));
        assert_eq!(m.ideal, Vec2::new(240.0, 60.0));
        assert_eq!(m.explicit_override, AxisMask::X);
        assert!(!m.has_clipped_content());
    }

    #[test]
    fn ideal_vs_actual_sanitizes_negative_and_nan() {
        let input = ContentMeasurementInput {
            cursor_start_pos: Vec2::new(100.0, 100.0),
            cursor_max_pos: Vec2::new(50.0, f32::NAN),
            ideal_max_pos: Vec2::new(20.0, 50.0),
            scroll: Vec2::new(-10.0, -5.0),
            content_size_explicit: Vec2::new(-5.0, f32::INFINITY),
            min_content_width: -1.0,
            min_content_height: f32::NAN,
            auto_fitting_axes: AxisMask::BOTH,
        };
        let m = ideal_vs_actual_content_size(&input, ContentSizePolicy::MaxOfBoth);
        assert_eq!(m.actual, Vec2::ZERO);
        assert_eq!(m.ideal, Vec2::ZERO);
        assert_eq!(m.selected, Vec2::ZERO);
    }

    // -----------------------------------------------------------------------
    // calc_window_size_after_constraint tests
    // -----------------------------------------------------------------------

    #[test]
    fn constraint_enforces_window_min_and_deco_height() {
        let style = default_style(); // window_min_size = (32, 32)
        let res = calc_window_size_after_constraint(
            Vec2::ZERO,
            Vec2::new(100.0, 100.0),
            Vec2::new(10.0, 15.0),
            &style,
            WindowFlags::NONE,
            40.0,
            &AutoFitSizeConstraint::NONE,
        );
        assert_eq!(res, Vec2::new(32.0, 40.0));

        // Popup bypasses style.window_min_size down to 4x4 (still honors deco).
        let popup = calc_window_size_after_constraint(
            Vec2::ZERO,
            Vec2::new(100.0, 100.0),
            Vec2::new(1.0, 1.0),
            &style,
            WindowFlags::POPUP,
            12.0,
            &AutoFitSizeConstraint::NONE,
        );
        assert_eq!(popup, Vec2::new(4.0, 12.0));

        // Tooltip allows width down to 0.
        let tooltip = calc_window_size_after_constraint(
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::new(2.7, 3.9),
            &style,
            WindowFlags::TOOLTIP,
            0.0,
            &AutoFitSizeConstraint::NONE,
        );
        assert_eq!(tooltip, Vec2::new(2.0, 3.0));
    }

    #[test]
    fn constraint_min_max_and_negative_preserve_current() {
        let style = default_style();
        let c = AutoFitSizeConstraint::min_max(Vec2::new(100.0, -1.0), Vec2::new(200.0, -1.0));
        let res = calc_window_size_after_constraint(
            Vec2::ZERO,
            Vec2::new(150.0, 333.0),
            Vec2::new(50.0, 12.0),
            &style,
            WindowFlags::NONE,
            22.0,
            &c,
        );
        assert_eq!(res, Vec2::new(100.0, 333.0));

        let res_max = calc_window_size_after_constraint(
            Vec2::ZERO,
            Vec2::new(150.0, 333.0),
            Vec2::new(999.0, 12.0),
            &style,
            WindowFlags::NONE,
            22.0,
            &c,
        );
        assert_eq!(res_max, Vec2::new(200.0, 333.0));
    }

    #[test]
    fn constraint_aspect_ratio_modes() {
        let cur = Vec2::new(100.0, 100.0);
        let desired = Vec2::new(200.0, 150.0);
        assert_eq!(
            apply_aspect_ratio_fit(desired, cur, 2.0, AspectConstraintMode::WidthDrivesHeight),
            Vec2::new(200.0, 100.0)
        );
        assert_eq!(
            apply_aspect_ratio_fit(desired, cur, 2.0, AspectConstraintMode::HeightDrivesWidth),
            Vec2::new(300.0, 150.0)
        );
        assert_eq!(
            apply_aspect_ratio_fit(desired, cur, 2.0, AspectConstraintMode::DominantAxis),
            Vec2::new(200.0, 100.0)
        );
        assert_eq!(
            apply_aspect_ratio_fit(desired, cur, 2.0, AspectConstraintMode::Enclose),
            Vec2::new(300.0, 150.0)
        );
        assert_eq!(
            apply_aspect_ratio_fit(desired, cur, 2.0, AspectConstraintMode::FitInside),
            Vec2::new(200.0, 100.0)
        );
        // Invalid ratio returns desired unchanged.
        assert_eq!(
            apply_aspect_ratio_fit(desired, cur, 0.0, AspectConstraintMode::WidthDrivesHeight),
            desired
        );
        assert_eq!(
            apply_aspect_ratio_fit(desired, cur, f32::NAN, AspectConstraintMode::Enclose),
            desired
        );
    }

    #[test]
    fn constraint_callback_runs_and_sanitizes_nan() {
        let style = default_style();
        let c = AutoFitSizeConstraint::min_max(Vec2::new(80.0, 60.0), Vec2::new(400.0, 300.0));
        let mut saw_pos = Vec2::ZERO;
        let out = calc_window_size_after_constraint_with_callback(
            Vec2::new(12.0, 34.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(200.0, 150.0),
            &style,
            WindowFlags::NONE,
            22.0,
            &c,
            POPUP_AUTO_FIT_MIN_SIZE,
            |data| {
                saw_pos = data.pos;
                data.desired_size = Vec2::new(250.7, f32::NAN);
            },
        );
        assert_eq!(saw_pos, Vec2::new(12.0, 34.0));
        assert_eq!(out, Vec2::new(250.0, 150.0));
    }

    // -----------------------------------------------------------------------
    // calc_window_auto_fit_size tests
    // -----------------------------------------------------------------------

    #[test]
    fn auto_fit_regular_window_adds_padding_and_deco() {
        let style = default_style();
        let deco = std_deco(); // pad 8*2=16, deco_y=22
        let res = calc_window_auto_fit_size_detailed(
            Vec2::new(200.0, 100.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::NONE,
            viewport(1280.0, 720.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert_eq!(res.desired_size, Vec2::new(216.0, 138.0));
        assert_eq!(res.final_size, Vec2::new(216.0, 138.0));
        assert!(!res.clamped_x);
        assert!(!res.clamped_y);
        assert!(!res.scrollbars.any());
        assert_eq!(res.passes, 1);
    }

    #[test]
    fn auto_fit_tooltip_bypasses_viewport_clamping_and_scrollbars() {
        let style = default_style();
        let deco = WindowDecorationMetrics::from_heights(0.0, 0.0, Vec2::new(8.0, 8.0));
        let res = calc_window_auto_fit_size_detailed(
            Vec2::new(500.0, 400.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::TOOLTIP | WindowFlags::ALWAYS_VERTICAL_SCROLLBAR,
            viewport(200.0, 150.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert!(res.is_tooltip);
        assert_eq!(res.final_size, Vec2::new(516.0, 416.0));
        assert!(!res.clamped_x);
        assert!(!res.clamped_y);
        assert!(!res.scrollbars.any());
    }

    #[test]
    fn auto_fit_popup_and_menu_use_4x4_min_size() {
        let style = default_style(); // window_min_size = 32x32
        let deco = WindowDecorationMetrics::from_heights(0.0, 0.0, Vec2::ZERO);
        let popup = calc_window_auto_fit_size(
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::POPUP,
            viewport(800.0, 600.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert_eq!(popup, Vec2::new(4.0, 4.0));

        let menu = calc_window_auto_fit_size(
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::CHILD_MENU,
            viewport(800.0, 600.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert_eq!(menu, Vec2::new(4.0, 4.0));

        let regular = calc_window_auto_fit_size(
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::NONE,
            viewport(800.0, 600.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert_eq!(regular, Vec2::new(32.0, 32.0));
    }

    #[test]
    fn auto_fit_clamps_to_viewport_and_adds_vertical_scrollbar_width() {
        let style = default_style(); // safe_pad = 3, scrollbar = 14
        let deco = std_deco(); // pad = 16, deco_y = 22
        let res = calc_window_auto_fit_size_detailed(
            Vec2::new(200.0, 500.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::NONE,
            viewport(800.0, 300.0), // max_avail = (794, 294)
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert!(!res.clamped_x);
        assert!(res.clamped_y);
        assert!(!res.scrollbars.x);
        assert!(res.scrollbars.y);
        assert_eq!(res.scrollbar_compensation, Vec2::new(14.0, 0.0));
        // Width grows from 216 to 230 to fit expected vertical scrollbar.
        assert_eq!(res.final_size, Vec2::new(230.0, 294.0));
    }

    #[test]
    fn auto_fit_no_scrollbar_suppresses_dynamic_but_always_flags_force() {
        let style = default_style();
        let deco = std_deco();
        let no_sb = calc_window_auto_fit_size_detailed(
            Vec2::new(200.0, 500.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::NO_SCROLLBAR | WindowFlags::HORIZONTAL_SCROLLBAR,
            viewport(400.0, 200.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert!(!no_sb.scrollbars.any());
        assert_eq!(no_sb.scrollbar_compensation, Vec2::ZERO);

        let always = calc_window_auto_fit_size_detailed(
            Vec2::new(100.0, 50.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::ALWAYS_VERTICAL_SCROLLBAR | WindowFlags::ALWAYS_HORIZONTAL_SCROLLBAR,
            viewport(800.0, 600.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert!(always.scrollbars.both());
        assert_eq!(always.scrollbar_compensation, Vec2::new(14.0, 14.0));
        assert_eq!(always.final_size, Vec2::new(130.0, 102.0));
    }

    #[test]
    fn auto_fit_two_pass_scrollbar_cascade_resolves_mutual_dependency() {
        let style = default_style(); // scrollbar = 14, safe_pad = 3
        let deco = std_deco(); // pad = 16, deco_y = 22
        // Window constrained to width 216. Content width is 200 (fits exact!).
        // Content height is 500 (overflows viewport 300), triggering vertical
        // scrollbar -> takes 14px from X -> content width 200 no longer fits
        // in 216-16-14=186 -> triggers horizontal scrollbar on pass 2!
        let cfg = AutoFitConfig::IMGUI_DEFAULT
            .with_two_pass_scrollbars(true)
            .with_constraint(AutoFitSizeConstraint::min_max(
                Vec2::ZERO,
                Vec2::new(216.0, 250.0),
            ));
        let res = calc_window_auto_fit_size_detailed(
            Vec2::new(200.0, 500.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::HORIZONTAL_SCROLLBAR,
            viewport(800.0, 600.0),
            &cfg,
        );
        assert!(res.scrollbars.x);
        assert!(res.scrollbars.y);
        assert_eq!(res.passes, 3);
        assert_eq!(res.scrollbar_compensation, Vec2::new(14.0, 14.0));
    }

    #[test]
    fn auto_fit_outer_deco_sizes_vs_classic_heights() {
        let style = default_style();
        let deco = WindowDecorationMetrics::from_outer_sizes(
            4.0,
            28.0,
            6.0,
            10.0,
            22.0,
            0.0,
            Vec2::new(8.0, 8.0),
        );
        let classic = calc_window_auto_fit_size(
            Vec2::new(100.0, 50.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::NONE,
            viewport(800.0, 600.0),
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        // Classic: content + pad*2 + (0, title_bar_height) = (116, 88)
        assert_eq!(classic, Vec2::new(116.0, 88.0));

        let modern = calc_window_auto_fit_size(
            Vec2::new(100.0, 50.0),
            Vec2::ZERO,
            Vec2::ZERO,
            &deco,
            &style,
            WindowFlags::NONE,
            viewport(800.0, 600.0),
            &AutoFitConfig::IMGUI_DEFAULT.with_outer_deco_sizes(true),
        );
        // Modern: content + pad*2 + (4+6, 28+10) = (126, 104)
        assert_eq!(modern, Vec2::new(126.0, 104.0));
    }

    // -----------------------------------------------------------------------
    // apply_display_edge_recovery tests
    // -----------------------------------------------------------------------

    #[test]
    fn edge_recovery_keep_min_visible_matches_clamp_window_pos() {
        let style = default_style(); // display_window_padding = (19, 19)
        let vp = viewport(800.0, 600.0);
        // Far off right & bottom: must leave 19px visible.
        let r = apply_display_edge_recovery(
            Vec2::new(900.0, 700.0),
            Vec2::new(200.0, 150.0),
            vp,
            &style,
            None,
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert_eq!(r.pos, Vec2::new(781.0, 581.0));
        assert!(r.clipped_right);
        assert!(r.clipped_bottom);
        assert!(r.was_adjusted());

        // Far off left & top: must leave 19px visible on right/bottom of window.
        let r2 = apply_display_edge_recovery(
            Vec2::new(-500.0, -400.0),
            Vec2::new(200.0, 150.0),
            vp,
            &style,
            None,
            &AutoFitConfig::IMGUI_DEFAULT,
        );
        assert_eq!(r2.pos, Vec2::new(-181.0, -131.0));
        assert!(r2.clipped_left);
        assert!(r2.clipped_top);
    }

    #[test]
    fn edge_recovery_pop_in_preserves_fitting_position_and_shifts_overhang() {
        let style = default_style(); // safe_pad = (3, 3) -> safe = [3..797, 3..597]
        let vp = viewport(800.0, 600.0);
        let cfg = AutoFitConfig::IMGUI_DEFAULT
            .with_edge_recovery(DisplayEdgeRecoveryMode::PopInFromEdges);

        // Already fits -> untouched.
        let ok = apply_display_edge_recovery(
            Vec2::new(100.0, 120.0),
            Vec2::new(200.0, 150.0),
            vp,
            &style,
            None,
            &cfg,
        );
        assert_eq!(ok.pos, Vec2::new(100.0, 120.0));
        assert!(!ok.was_adjusted());
        assert!(!ok.had_overflow());

        // Spills past right/bottom -> shifted back just enough.
        let shifted = apply_display_edge_recovery(
            Vec2::new(700.0, 520.0),
            Vec2::new(200.0, 150.0),
            vp,
            &style,
            None,
            &cfg,
        );
        assert_eq!(shifted.pos, Vec2::new(597.0, 447.0));
        assert_eq!(shifted.shift, Vec2::new(-103.0, -73.0));
        assert!(shifted.clipped_right);
        assert!(shifted.clipped_bottom);
    }

    #[test]
    fn edge_recovery_keep_fully_inside_pins_oversized_window_to_min() {
        let style = default_style();
        let vp = viewport(400.0, 300.0);
        let cfg = AutoFitConfig::IMGUI_DEFAULT
            .with_edge_recovery(DisplayEdgeRecoveryMode::KeepFullyInside);

        let r = apply_display_edge_recovery(
            Vec2::new(50.0, 40.0),
            Vec2::new(600.0, 500.0),
            vp,
            &style,
            None,
            &cfg,
        );
        assert_eq!(r.pos, Vec2::new(3.0, 3.0));
        assert_eq!(r.size, Vec2::new(600.0, 500.0));
        assert!(!r.shrunk_x);
        assert!(!r.shrunk_y);
    }

    #[test]
    fn edge_recovery_flip_around_anchor() {
        let style = default_style();
        let vp = viewport(800.0, 600.0);
        let anchor = Rect::from_pos_size(Vec2::new(720.0, 520.0), Vec2::new(60.0, 24.0));
        let cfg = AutoFitConfig::POPUP_DEFAULT;

        let r = apply_display_edge_recovery(
            Vec2::new(720.0, 544.0),
            Vec2::new(200.0, 150.0),
            vp,
            &style,
            Some(anchor),
            &cfg,
        );
        assert!(r.flipped_x);
        assert!(r.flipped_y);
        assert_eq!(r.pos, Vec2::new(520.0, 370.0));
    }

    #[test]
    fn edge_recovery_soft_shift_with_margin_and_shrink_to_fit() {
        let style = default_style();
        let vp = viewport(400.0, 300.0);
        let mut cfg = AutoFitConfig::IMGUI_DEFAULT
            .with_edge_recovery(DisplayEdgeRecoveryMode::SoftShiftWithMargin);
        cfg.custom_edge_margin = Vec2::new(10.0, 10.0);
        cfg.allow_shrink_to_fit = true;

        let r = apply_display_edge_recovery(
            Vec2::new(50.0, 50.0),
            Vec2::new(500.0, 200.0),
            vp,
            &style,
            None,
            &cfg,
        );
        assert!(r.shrunk_x);
        assert!(!r.shrunk_y);
        assert_eq!(r.size, Vec2::new(380.0, 200.0));
        assert_eq!(r.pos, Vec2::new(10.0, 50.0));
    }

    // -----------------------------------------------------------------------
    // update_auto_fit_frames tests
    // -----------------------------------------------------------------------

    #[test]
    fn auto_fit_frames_countdown_2_1_0_then_idle() {
        let cfg = AutoFitConfig::IMGUI_DEFAULT;
        let ev = AutoFitFrameEvents::default();

        let f1 = update_auto_fit_frames(2, 2, false, &ev, &cfg);
        assert_eq!(f1.applied_axes, AxisMask::BOTH);
        assert_eq!((f1.next_frames_x, f1.next_frames_y), (1, 1));
        assert_eq!(f1.decremented_axes, AxisMask::BOTH);

        let f2 = update_auto_fit_frames(f1.next_frames_x, f1.next_frames_y, false, &ev, &cfg);
        assert_eq!(f2.applied_axes, AxisMask::BOTH);
        assert_eq!((f2.next_frames_x, f2.next_frames_y), (0, 0));

        let f3 = update_auto_fit_frames(f2.next_frames_x, f2.next_frames_y, false, &ev, &cfg);
        assert_eq!(f3.applied_axes, AxisMask::NONE);
        assert_eq!((f3.next_frames_x, f3.next_frames_y), (0, 0));
        assert_eq!(f3.decremented_axes, AxisMask::NONE);
    }

    #[test]
    fn auto_fit_frames_always_auto_resize_keeps_applying_at_zero() {
        let cfg = AutoFitConfig::IMGUI_DEFAULT;
        let ev = AutoFitFrameEvents {
            flags: WindowFlags::ALWAYS_AUTO_RESIZE,
            ..AutoFitFrameEvents::default()
        };
        let out = update_auto_fit_frames(0, 0, false, &ev, &cfg);
        assert_eq!(out.applied_axes, AxisMask::BOTH);
        assert_eq!((out.next_frames_x, out.next_frames_y), (0, 0));
    }

    #[test]
    fn auto_fit_frames_collapsed_pauses_or_decrements_by_policy() {
        let ev = AutoFitFrameEvents {
            collapsed: true,
            ..AutoFitFrameEvents::default()
        };
        let paused = update_auto_fit_frames(2, 1, false, &ev, &AutoFitConfig::IMGUI_DEFAULT);
        assert_eq!(paused.applied_axes, AxisMask::NONE);
        assert_eq!((paused.next_frames_x, paused.next_frames_y), (2, 1));

        let mut cfg_dec = AutoFitConfig::IMGUI_DEFAULT;
        cfg_dec.collapsed_policy = CollapsedCountdownPolicy::AlwaysDecrement;
        let dec = update_auto_fit_frames(2, 1, false, &ev, &cfg_dec);
        assert_eq!(dec.applied_axes, AxisMask::NONE);
        assert_eq!((dec.next_frames_x, dec.next_frames_y), (1, 0));
    }

    #[test]
    fn auto_fit_frames_manual_resize_and_explicit_axis_cancel() {
        let cfg = AutoFitConfig::IMGUI_DEFAULT;
        let manual = AutoFitFrameEvents {
            manual_resize: true,
            ..AutoFitFrameEvents::default()
        };
        let out = update_auto_fit_frames(2, 2, true, &manual, &cfg);
        assert!(out.cancelled_by_user);
        assert_eq!(out.applied_axes, AxisMask::NONE);
        assert_eq!((out.next_frames_x, out.next_frames_y), (0, 0));
        assert!(!out.next_only_grows);

        let partial = AutoFitFrameEvents {
            explicit_size_axes: AxisMask::X,
            ..AutoFitFrameEvents::default()
        };
        let out_p = update_auto_fit_frames(2, 2, false, &partial, &cfg);
        assert!(out_p.cancelled_by_explicit_size);
        assert_eq!(out_p.applied_axes, AxisMask::Y);
        assert_eq!((out_p.next_frames_x, out_p.next_frames_y), (0, 1));
    }

    #[test]
    fn auto_fit_frames_rearm_on_appearing() {
        let mut cfg = AutoFitConfig::IMGUI_DEFAULT;
        cfg.rearm_on_appearing = true;
        let ev = AutoFitFrameEvents {
            appearing: true,
            ..AutoFitFrameEvents::default()
        };
        let out = update_auto_fit_frames(0, 0, false, &ev, &cfg);
        assert!(out.rearmed_on_appearing);
        assert_eq!(out.applied_axes, AxisMask::BOTH);
        assert_eq!((out.next_frames_x, out.next_frames_y), (1, 1));
    }

    // -----------------------------------------------------------------------
    // End-to-end step_auto_fit_frame, convergence & Window roundtrip tests
    // -----------------------------------------------------------------------

    #[test]
    fn convergence_settles_in_two_frames_and_stops() {
        let style = default_style();
        let vp = viewport(1280.0, 720.0);
        let cfg = AutoFitConfig::IMGUI_DEFAULT;
        let mut state = WindowAutoFitState::new(WindowFlags::NONE, Vec2::new(40.0, 50.0), Vec2::ZERO);

        let summary = simulate_auto_fit_convergence(&mut state, &style, vp, &cfg, 10, |f, _| {
            let content = if f == 0 {
                Vec2::new(150.0, 80.0)
            } else {
                Vec2::new(220.0, 120.0)
            };
            ContentMeasurementInput::from_content_sizes(content, content, Vec2::ZERO, AxisMask::BOTH)
        });
        assert_eq!(summary.final_size_full, Vec2::new(236.0, 158.0));
        assert!(summary.converged_at_frame.is_some());
        assert!(!summary.oscillation_damped);
        assert_eq!((state.auto_fit_frames_x, state.auto_fit_frames_y), (0, 0));
    }

    #[test]
    fn auto_fit_only_grows_refuses_to_shrink() {
        let style = default_style();
        let vp = viewport(1280.0, 720.0);
        let cfg = AutoFitConfig::IMGUI_DEFAULT;
        let mut state = WindowAutoFitState::new(
            WindowFlags::ALWAYS_AUTO_RESIZE,
            Vec2::new(20.0, 20.0),
            Vec2::new(300.0, 200.0),
        );
        state.auto_fit_only_grows = true;

        let small = ContentMeasurementInput::from_content_sizes(
            Vec2::new(100.0, 50.0),
            Vec2::new(100.0, 50.0),
            Vec2::ZERO,
            AxisMask::BOTH,
        );
        let r1 = step_auto_fit_frame(&mut state, &small, &style, vp, false, &cfg);
        assert_eq!(r1.new_size_full, Vec2::new(300.0, 200.0));

        let big = ContentMeasurementInput::from_content_sizes(
            Vec2::new(400.0, 250.0),
            Vec2::new(400.0, 250.0),
            Vec2::ZERO,
            AxisMask::BOTH,
        );
        let r2 = step_auto_fit_frame(&mut state, &big, &style, vp, false, &cfg);
        assert_eq!(r2.new_size_full, Vec2::new(416.0, 288.0));
    }

    #[test]
    fn oscillation_damping_stabilizes_alternating_content_width() {
        let style = default_style();
        let vp = viewport(1280.0, 720.0);
        let mut cfg = AutoFitConfig::TWO_PASS_STABLE;
        cfg.oscillation_flip_limit = 3;
        cfg.oscillation_tolerance = 2.0;
        cfg.oscillation_reset_threshold = 30.0;

        let mut state = WindowAutoFitState::new(
            WindowFlags::ALWAYS_AUTO_RESIZE,
            Vec2::new(40.0, 40.0),
            Vec2::new(200.0, 100.0),
        );
        let summary = simulate_auto_fit_convergence(&mut state, &style, vp, &cfg, 16, |f, _| {
            // Simulate 14px scrollbar feedback loop alternating between 200 and 214.
            let w = if f % 2 == 0 { 200.0 } else { 214.0 };
            let c = Vec2::new(w, 80.0);
            ContentMeasurementInput::from_content_sizes(c, c, Vec2::ZERO, AxisMask::BOTH)
        });
        assert!(summary.oscillation_damped);
        assert!(state.is_oscillating());
        assert_eq!(summary.final_size_full.x, 230.0); // 214 + 16 pad

        // A large real content change (> reset_threshold) unlocks damping.
        let big = ContentMeasurementInput::from_content_sizes(
            Vec2::new(350.0, 120.0),
            Vec2::new(350.0, 120.0),
            Vec2::ZERO,
            AxisMask::BOTH,
        );
        let r = step_auto_fit_frame(&mut state, &big, &style, vp, false, &cfg);
        assert!(!state.is_oscillating());
        assert_eq!(r.new_size_full.x, 366.0);
    }

    #[test]
    fn set_next_window_size_respects_cond_and_cancels_only_set_axis() {
        let mut state = WindowAutoFitState::new(WindowFlags::NONE, Vec2::ZERO, Vec2::new(50.0, 50.0));
        assert!(!state.apply_set_next_window_size(
            Vec2::new(300.0, 0.0),
            Cond::FIRST_USE_EVER,
            Cond::ALWAYS,
        ));
        assert!(state.apply_set_next_window_size(
            Vec2::new(300.0, 0.0),
            Cond::ONCE,
            Cond::ALWAYS | Cond::ONCE,
        ));
        assert_eq!(state.size_full, Vec2::new(300.0, 50.0));
        assert_eq!(state.auto_fit_frames_x, 0);
        assert_eq!(state.auto_fit_frames_y, AUTO_FIT_DEFAULT_FRAMES);
    }

    #[test]
    fn expected_rect_and_window_roundtrip() {
        use crate::types::{Id, WindowIdx};

        let style = default_style();
        let vp = viewport(1024.0, 768.0);
        let cfg = AutoFitConfig::IMGUI_DEFAULT;

        let mut win = Window::new(WindowIdx(0), Id(123), "AutoFitTest", 0);
        win.pos = Vec2::new(25.0, 30.0);
        win.size_full = Vec2::new(100.0, 80.0);
        win.size = win.size_full;
        win.title_bar_height = 22.0;
        win.content_size = Vec2::new(120.0, 60.0);
        win.content_size_ideal = Vec2::new(200.0, 90.0);
        win.auto_fit_frames_x = 2;
        win.auto_fit_frames_y = 2;

        let mut state = WindowAutoFitState::from_window(&win);
        let expected = state.calc_expected_rect(&style, vp, &cfg);
        // Uses ideal content (200, 90) + pad (16, 16) + title (0, 22) = (216, 128).
        assert_eq!(expected.min, Vec2::new(25.0, 30.0));
        assert_eq!(expected.size(), Vec2::new(216.0, 128.0));

        let meas = ContentMeasurementInput::from_content_sizes(
            win.content_size,
            win.content_size_ideal,
            Vec2::ZERO,
            AxisMask::BOTH,
        );
        let report = step_auto_fit_frame(&mut state, &meas, &style, vp, false, &cfg);
        assert_eq!(report.new_size_full, Vec2::new(216.0, 128.0));
        assert_eq!(state.auto_fit_frames_x, 1);
        assert_eq!(state.auto_fit_frames_y, 1);

        state.apply_to_window(&mut win);
        assert_eq!(win.size_full, Vec2::new(216.0, 128.0));
        assert_eq!(win.size, Vec2::new(216.0, 128.0));
        assert_eq!(win.auto_fit_frames_x, 1);
        assert_eq!(win.auto_fit_frames_y, 1);
    }

    #[test]
    fn calc_window_auto_fit_size_for_window_matches_detailed() {
        use crate::types::{Id, WindowIdx};

        let style = default_style();
        let vp = viewport(1024.0, 768.0);
        let cfg = AutoFitConfig::IMGUI_DEFAULT;

        let mut win = Window::new(WindowIdx(1), Id(456), "Direct", 0);
        win.title_bar_height = 22.0;
        win.menu_bar_height = 18.0;
        win.content_size_ideal = Vec2::new(180.0, 120.0);
        win.content_size = Vec2::new(140.0, 90.0);
        win.auto_fit_frames_x = 1;
        win.auto_fit_frames_y = 0;

        let res = calc_window_auto_fit_size_for_window(&win, &style, vp, &cfg);
        // X auto-fits using ideal 180 (+16=196), Y uses actual 90 (+16+40=146).
        assert_eq!(res.final_size, Vec2::new(196.0, 146.0));
    }
}
