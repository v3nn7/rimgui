// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `HoveredFlags` hover delay and mouse-stationary state machine.
//!
//! Ports Dear ImGui's `ImGuiHoveredFlags_` delay/tooltip bits
//! (`DelayNone`, `DelayShort`, `DelayNormal`, `NoSharedDelay`, `Stationary`,
//! `ForTooltip`, `NoNavOverride`) together with the frame-by-frame delay timer,
//! grace-window clear logic, and stationary unlock tracking used by
//! `IsItemHovered()`, `IsWindowHovered()`, and `BeginItemTooltip()`.
//!
//! Because RimGui's core `HoveredFlags` lives in `crate::types` (bits `0..=10`),
//! this module defines [`HoverDelayFlags`] with Dear ImGui's exact upper bit
//! positions (`1 << 11` ..= `1 << 17`) and converts losslessly to/from
//! [`HoveredFlags`] via [`HoveredFlags::bits`] / [`HoveredFlags::from_bits_retain`].

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::types::{HoveredFlags, Id, Vec2, WindowIdx};
use crate::widgets::{begin_tooltip, end_tooltip, text_unformatted};

// ---------------------------------------------------------------------------
// HoverDelayFlags (ImGuiHoveredFlags_ tooltip/delay/stationary extension bits)
// ---------------------------------------------------------------------------

crate::define_flags! {
    /// Dear ImGui hover delay, stationary, and tooltip mode flags.
    ///
    /// Bit positions match Dear ImGui's `ImGuiHoveredFlags_` 1:1 so flags can
    /// be combined losslessly with [`HoveredFlags`].
    pub struct HoverDelayFlags(u32) {
        /// No delay or stationary flags set.
        const NONE = 0;
        /// Disable using keyboard/gamepad navigation state to override hover (`ImGuiHoveredFlags_NoNavOverride`).
        const NO_NAV_OVERRIDE = 1 << 11;
        /// Apply tooltip hover template from [`HoverDelayConfig`] (`ImGuiHoveredFlags_ForTooltip`).
        const FOR_TOOLTIP = 1 << 12;
        /// Require the mouse to have stayed stationary for `hover_stationary_delay` (`ImGuiHoveredFlags_Stationary`).
        const STATIONARY = 1 << 13;
        /// Return `true` immediately without waiting for any delay (`ImGuiHoveredFlags_DelayNone`).
        const DELAY_NONE = 1 << 14;
        /// Wait for `hover_delay_short` (default `0.15s`) before returning `true` (`ImGuiHoveredFlags_DelayShort`).
        const DELAY_SHORT = 1 << 15;
        /// Wait for `hover_delay_normal` (default `0.40s`) before returning `true` (`ImGuiHoveredFlags_DelayNormal`).
        const DELAY_NORMAL = 1 << 16;
        /// Do not share or reuse the partially elapsed delay timer from other items (`ImGuiHoveredFlags_NoSharedDelay`).
        const NO_SHARED_DELAY = 1 << 17;

        /// Mask covering `DELAY_NONE | DELAY_SHORT | DELAY_NORMAL`.
        const DELAY_MASK = Self::DELAY_NONE.0 | Self::DELAY_SHORT.0 | Self::DELAY_NORMAL.0;
        /// Mask covering all tooltip timing/stationary modifiers.
        const TOOLTIP_MASK = Self::DELAY_MASK.0 | Self::STATIONARY.0 | Self::NO_SHARED_DELAY.0;
    }
}

impl HoverDelayFlags {
    /// Extracts delay/tooltip/stationary bits stored inside a [`HoveredFlags`].
    #[inline]
    pub const fn from_hovered_flags(flags: HoveredFlags) -> Self {
        Self(flags.bits() & (Self::NO_NAV_OVERRIDE.0 | Self::FOR_TOOLTIP.0 | Self::TOOLTIP_MASK.0))
    }

    /// Converts these bits into a [`HoveredFlags`] value via `from_bits_retain`.
    #[inline]
    pub const fn to_hovered_flags(self) -> HoveredFlags {
        HoveredFlags::from_bits_retain(self.0)
    }

    /// Combines these extension flags with a base [`HoveredFlags`] value.
    #[inline]
    pub const fn combine_with(self, base: HoveredFlags) -> HoveredFlags {
        HoveredFlags::from_bits_retain(base.bits() | self.0)
    }

    /// Returns `true` if more than one mutually exclusive delay flag is set
    /// (`DELAY_NONE`, `DELAY_SHORT`, `DELAY_NORMAL`).
    ///
    /// Dear ImGui asserts against mixing these flags; this module resolves
    /// conflicts deterministically with precedence `NORMAL > SHORT > NONE`.
    #[inline]
    pub const fn has_conflicting_delay_flags(self) -> bool {
        (self.0 & Self::DELAY_MASK.0).count_ones() > 1
    }

    /// Returns the resolved [`HoverDelayMode`] using precedence
    /// `Normal > Short > None > Unspecified`.
    #[inline]
    pub const fn resolved_delay_mode(self) -> HoverDelayMode {
        if self.contains(Self::DELAY_NORMAL) {
            HoverDelayMode::Normal
        } else if self.contains(Self::DELAY_SHORT) {
            HoverDelayMode::Short
        } else if self.contains(Self::DELAY_NONE) {
            HoverDelayMode::None
        } else {
            HoverDelayMode::Unspecified
        }
    }
}

/// Mutually exclusive delay mode extracted from [`HoverDelayFlags`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HoverDelayMode {
    /// No `DELAY_*` flag was provided.
    Unspecified,
    /// `DELAY_NONE` — immediate response, does not prime shared delay timer.
    None,
    /// `DELAY_SHORT` — waits `HoverDelayConfig::hover_delay_short`.
    Short,
    /// `DELAY_NORMAL` — waits `HoverDelayConfig::hover_delay_normal`.
    Normal,
}

// ---------------------------------------------------------------------------
// HoverDelayConfig (mirrors ImGuiStyle hover delay fields)
// ---------------------------------------------------------------------------

/// Timing thresholds and tooltip templates matching Dear ImGui's `ImGuiStyle` defaults.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HoverDelayConfig {
    /// Seconds the mouse must remain stationary before `STATIONARY` unlocks (`style.HoverStationaryDelay`).
    pub hover_stationary_delay: f32,
    /// Delay duration for `DELAY_SHORT` in seconds (`style.HoverDelayShort`).
    pub hover_delay_short: f32,
    /// Delay duration for `DELAY_NORMAL` in seconds (`style.HoverDelayNormal`).
    pub hover_delay_normal: f32,
    /// Grace duration in seconds before resetting the shared delay timer after leaving delayed items.
    pub delay_clear_grace_time: f32,
    /// Squared mouse delta threshold considered stationary (`0.0` = exact Dear ImGui zero-delta check).
    pub stationary_dist_threshold_sqr: f32,
    /// Default flags applied for `FOR_TOOLTIP` when triggered by mouse (`style.HoverFlagsForTooltipMouse`).
    pub hover_flags_for_tooltip_mouse: HoveredFlags,
    /// Default flags applied for `FOR_TOOLTIP` when triggered by nav (`style.HoverFlagsForTooltipNav`).
    pub hover_flags_for_tooltip_nav: HoveredFlags,
}

impl Default for HoverDelayConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HoverDelayConfig {
    /// Default Dear ImGui hover delay configuration.
    #[inline]
    pub const fn new() -> Self {
        Self {
            hover_stationary_delay: 0.15,
            hover_delay_short: 0.15,
            hover_delay_normal: 0.40,
            delay_clear_grace_time: 0.15,
            stationary_dist_threshold_sqr: 0.0,
            hover_flags_for_tooltip_mouse: HoveredFlags::from_bits_retain(
                HoveredFlags::ALLOW_WHEN_DISABLED.bits()
                    | HoverDelayFlags::STATIONARY.bits()
                    | HoverDelayFlags::DELAY_SHORT.bits(),
            ),
            hover_flags_for_tooltip_nav: HoveredFlags::from_bits_retain(
                HoverDelayFlags::NO_SHARED_DELAY.bits() | HoverDelayFlags::DELAY_NORMAL.bits(),
            ),
        }
    }

    /// Returns the delay duration in seconds for `flags`, or `None` when no
    /// positive delay flag (`DELAY_SHORT` / `DELAY_NORMAL`) is active.
    #[inline]
    pub fn resolve_delay(&self, flags: HoverDelayFlags) -> Option<f32> {
        match flags.resolved_delay_mode() {
            HoverDelayMode::Normal => Some(sanitize_non_negative(self.hover_delay_normal)),
            HoverDelayMode::Short => Some(sanitize_non_negative(self.hover_delay_short)),
            HoverDelayMode::None | HoverDelayMode::Unspecified => None,
        }
    }

    /// Expands `FOR_TOOLTIP` using the mouse or navigation template while
    /// preserving any explicit delay, stationary, no-shared-delay, or
    /// allow-when-disabled flags supplied by the caller.
    pub fn apply_for_tooltip(&self, flags: HoveredFlags, is_nav: bool) -> HoveredFlags {
        let mut bits = flags.bits();
        if (bits & HoverDelayFlags::FOR_TOOLTIP.bits()) == 0 {
            return flags;
        }
        let template = if is_nav {
            self.hover_flags_for_tooltip_nav.bits()
        } else {
            self.hover_flags_for_tooltip_mouse.bits()
        };

        if (bits & HoverDelayFlags::DELAY_MASK.bits()) == 0 {
            bits |= template & HoverDelayFlags::DELAY_MASK.bits();
        }
        if (bits & HoverDelayFlags::STATIONARY.bits()) == 0 {
            bits |= template & HoverDelayFlags::STATIONARY.bits();
        }
        if (bits & HoverDelayFlags::NO_SHARED_DELAY.bits()) == 0 {
            bits |= template & HoverDelayFlags::NO_SHARED_DELAY.bits();
        }
        if (bits & HoveredFlags::ALLOW_WHEN_DISABLED.bits()) == 0 {
            bits |= template & HoveredFlags::ALLOW_WHEN_DISABLED.bits();
        }
        bits &= !HoverDelayFlags::FOR_TOOLTIP.bits();
        HoveredFlags::from_bits_retain(bits)
    }
}

// ---------------------------------------------------------------------------
// HoverDelayState (per-context state machine, zero heap allocations)
// ---------------------------------------------------------------------------

/// Standalone Dear ImGui hover delay and mouse-stationary state machine.
///
/// Mirrors `g.HoverItemDelayId`, `g.HoverItemDelayIdPreviousFrame`,
/// `g.HoverItemDelayTimer`, `g.HoverItemDelayClearTimer`,
/// `g.HoverItemUnlockedStationaryId`, `g.HoverWindowUnlockedStationaryId`,
/// `g.MouseStationaryTimer`, `g.HoveredIdTimer`, and
/// `g.HoveredIdNotActiveTimer`.
#[derive(Clone, Debug)]
pub struct HoverDelayState {
    pub config: HoverDelayConfig,

    /// First item ID queried with a shared delay flag during the current frame.
    pub hover_item_delay_id: Id,
    /// Shared delay item ID recorded during the previous frame.
    pub hover_item_delay_id_previous_frame: Id,
    /// Shared hover delay accumulator shared across adjacent delayed items.
    pub hover_item_delay_timer: f32,
    /// Grace timer accumulating while no shared-delay item is hovered.
    pub hover_item_delay_clear_timer: f32,

    /// Item ID currently unlocked for `STATIONARY` (resets only when hovered item changes).
    pub hover_item_unlocked_stationary_id: Id,
    /// Window ID currently unlocked for `STATIONARY` (resets only when hovered window changes).
    pub hover_window_unlocked_stationary_id: Id,

    /// Continuous time in seconds the mouse has remained stationary.
    pub mouse_stationary_timer: f32,
    /// Continuous time in seconds `prev_hovered_id` has been hovered (resets on item change).
    pub hovered_id_timer: f32,
    /// Continuous time in seconds `prev_hovered_id` has been hovered with no active item.
    pub hovered_id_not_active_timer: f32,
    /// Continuous time in seconds `prev_hovered_window_id` has been hovered.
    pub hovered_window_timer: f32,

    /// Hovered item ID from the previous frame.
    pub prev_hovered_id: Id,
    /// Hovered window ID from the previous frame.
    pub prev_hovered_window_id: Id,
    /// Previous mouse position (used by [`Self::new_frame_with_mouse_pos`]).
    pub prev_mouse_pos: Vec2,
    /// Whether `prev_mouse_pos` holds a valid previous position.
    pub has_prev_mouse_pos: bool,
    /// Last `Context::frame_count` synced via [`Self::sync_from_context`].
    pub last_frame_count: i32,
}

impl Default for HoverDelayState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HoverDelayState {
    /// Creates a new state machine with Dear ImGui's default [`HoverDelayConfig`].
    #[inline]
    pub const fn new() -> Self {
        Self::with_config(HoverDelayConfig::new())
    }

    /// Creates a new state machine with a custom [`HoverDelayConfig`].
    #[inline]
    pub const fn with_config(config: HoverDelayConfig) -> Self {
        Self {
            config,
            hover_item_delay_id: Id::INVALID,
            hover_item_delay_id_previous_frame: Id::INVALID,
            hover_item_delay_timer: 0.0,
            hover_item_delay_clear_timer: 0.0,
            hover_item_unlocked_stationary_id: Id::INVALID,
            hover_window_unlocked_stationary_id: Id::INVALID,
            mouse_stationary_timer: 0.0,
            hovered_id_timer: 0.0,
            hovered_id_not_active_timer: 0.0,
            hovered_window_timer: 0.0,
            prev_hovered_id: Id::INVALID,
            prev_hovered_window_id: Id::INVALID,
            prev_mouse_pos: Vec2::ZERO,
            has_prev_mouse_pos: false,
            last_frame_count: -1,
        }
    }

    /// Clears all timers and tracked IDs while preserving `self.config`.
    pub fn reset(&mut self) {
        let config = self.config;
        *self = Self::with_config(config);
    }

    /// Advances the state machine by one frame using explicit inputs.
    ///
    /// `hovered_id` and `hovered_window_id` should be the previous frame's
    /// hovered IDs (matching Dear ImGui's `NewFrame()` lifecycle).
    pub fn new_frame(
        &mut self,
        delta_time: f32,
        mouse_delta: Vec2,
        hovered_id: Id,
        active_id: Id,
        hovered_window_id: Id,
    ) {
        let dt = sanitize_non_negative(delta_time);
        let stationary_thresh = sanitize_non_negative(self.config.stationary_dist_threshold_sqr);
        let stationary_delay = sanitize_non_negative(self.config.hover_stationary_delay);
        let clear_grace = sanitize_non_negative(self.config.delay_clear_grace_time);

        // 1. Update mouse stationary timer.
        let delta_sqr = mouse_delta.length_sqr();
        if delta_sqr.is_finite() && delta_sqr <= stationary_thresh {
            self.mouse_stationary_timer += dt;
        } else {
            self.mouse_stationary_timer = 0.0;
        }

        // 2. Update per-item timers (reset immediately on item change, unlike Context::hovered_id_timer).
        if hovered_id.is_valid() {
            if hovered_id == self.prev_hovered_id {
                self.hovered_id_timer += dt;
                if !active_id.is_valid() {
                    self.hovered_id_not_active_timer += dt;
                } else {
                    self.hovered_id_not_active_timer = 0.0;
                }
            } else {
                self.hovered_id_timer = dt;
                self.hovered_id_not_active_timer = if !active_id.is_valid() { dt } else { 0.0 };
            }
        } else {
            self.hovered_id_timer = 0.0;
            self.hovered_id_not_active_timer = 0.0;
        }

        // 3. Update per-window hover timer.
        if hovered_window_id.is_valid() {
            if hovered_window_id == self.prev_hovered_window_id {
                self.hovered_window_timer += dt;
            } else {
                self.hovered_window_timer = dt;
            }
        } else {
            self.hovered_window_timer = 0.0;
        }

        // 4. Advance or grace-clear shared hover item delay timer.
        self.hover_item_delay_id_previous_frame = self.hover_item_delay_id;
        self.hover_item_delay_id = Id::INVALID;
        if self.hover_item_delay_id_previous_frame.is_valid() {
            self.hover_item_delay_timer += dt;
            self.hover_item_delay_clear_timer = 0.0;
        } else if self.hover_item_delay_timer > 0.0 {
            self.hover_item_delay_clear_timer += dt;
            if self.hover_item_delay_clear_timer >= clear_grace {
                self.hover_item_delay_timer = 0.0;
                self.hover_item_delay_clear_timer = 0.0;
            }
        }

        // 5. Update stationary unlock IDs (stay unlocked on the same item/window despite tiny nudges).
        if self.hover_item_unlocked_stationary_id != hovered_id {
            self.hover_item_unlocked_stationary_id = Id::INVALID;
        }
        if hovered_id.is_valid()
            && !active_id.is_valid()
            && self.mouse_stationary_timer >= stationary_delay
        {
            self.hover_item_unlocked_stationary_id = hovered_id;
        }

        if self.hover_window_unlocked_stationary_id != hovered_window_id {
            self.hover_window_unlocked_stationary_id = Id::INVALID;
        }
        if hovered_window_id.is_valid() && self.mouse_stationary_timer >= stationary_delay {
            self.hover_window_unlocked_stationary_id = hovered_window_id;
        }

        self.prev_hovered_id = hovered_id;
        self.prev_hovered_window_id = hovered_window_id;
    }

    /// Convenience wrapper deriving `mouse_delta` from consecutive cursor positions.
    ///
    /// When `mouse_pos_valid` is `false`, `mouse_stationary_timer` is reset and
    /// position tracking restarts cleanly on the next valid frame.
    pub fn new_frame_with_mouse_pos(
        &mut self,
        delta_time: f32,
        mouse_pos: Vec2,
        mouse_pos_valid: bool,
        hovered_id: Id,
        active_id: Id,
        hovered_window_id: Id,
    ) {
        let mouse_delta = if mouse_pos_valid && self.has_prev_mouse_pos {
            mouse_pos - self.prev_mouse_pos
        } else {
            // Force stationary reset on invalid cursor or first observed position.
            Vec2::new(f32::INFINITY, f32::INFINITY)
        };

        if mouse_pos_valid {
            self.prev_mouse_pos = mouse_pos;
            self.has_prev_mouse_pos = true;
        } else {
            self.has_prev_mouse_pos = false;
            self.hover_item_unlocked_stationary_id = Id::INVALID;
            self.hover_window_unlocked_stationary_id = Id::INVALID;
        }

        self.new_frame(delta_time, mouse_delta, hovered_id, active_id, hovered_window_id);
    }

    /// Synchronizes state once per `Context::frame_count` from a RimGui [`Context`].
    ///
    /// Calling this multiple times during the same frame is a no-op.
    pub fn sync_from_context(&mut self, ctx: &Context) {
        if self.last_frame_count == ctx.frame_count {
            return;
        }
        self.last_frame_count = ctx.frame_count;

        let hovered_window_id = window_id_at(ctx, ctx.hovered_window_idx);
        let mouse_valid = ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos);
        let mouse_delta = if mouse_valid {
            ctx.io.mouse_delta
        } else {
            self.hover_item_unlocked_stationary_id = Id::INVALID;
            self.hover_window_unlocked_stationary_id = Id::INVALID;
            Vec2::new(f32::INFINITY, f32::INFINITY)
        };

        self.new_frame(
            ctx.io.delta_time,
            mouse_delta,
            ctx.hovered_id_previous_frame,
            ctx.active_id_previous_frame,
            hovered_window_id,
        );
    }

    /// Evaluates stationary and delay gating for an item whose base hover check
    /// already returned `base_hovered`.
    pub fn evaluate_item_delay(
        &mut self,
        item_id: Id,
        base_hovered: bool,
        flags: HoveredFlags,
        is_nav: bool,
    ) -> bool {
        if !base_hovered || !item_id.is_valid() {
            return false;
        }

        let resolved = self.config.apply_for_tooltip(flags, is_nav);
        let delay_flags = HoverDelayFlags::from_hovered_flags(resolved);

        // Stationary is checked before delay flags so sweeping across items
        // never primes the shared hover delay timer.
        if delay_flags.contains(HoverDelayFlags::STATIONARY)
            && self.hover_item_unlocked_stationary_id != item_id
        {
            return false;
        }

        let Some(delay) = self.config.resolve_delay(delay_flags) else {
            // Unspecified or DELAY_NONE: immediate, does not prime shared timer.
            return true;
        };

        let no_shared_delay = delay_flags.contains(HoverDelayFlags::NO_SHARED_DELAY);
        if !no_shared_delay && !self.hover_item_delay_id.is_valid() {
            self.hover_item_delay_id = item_id;
        }

        let timer = if no_shared_delay {
            if self.prev_hovered_id == item_id {
                if resolved.contains(HoveredFlags::ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM) {
                    self.hovered_id_timer
                } else {
                    self.hovered_id_not_active_timer
                }
            } else {
                0.0
            }
        } else {
            self.hover_item_delay_timer
        };

        timer >= delay
    }

    /// Evaluates stationary and delay gating for a window whose base hover check
    /// already returned `base_hovered`.
    pub fn evaluate_window_delay(
        &mut self,
        window_id: Id,
        base_hovered: bool,
        flags: HoveredFlags,
        is_nav: bool,
    ) -> bool {
        if !base_hovered || !window_id.is_valid() {
            return false;
        }

        let resolved = self.config.apply_for_tooltip(flags, is_nav);
        let delay_flags = HoverDelayFlags::from_hovered_flags(resolved);

        if delay_flags.contains(HoverDelayFlags::STATIONARY)
            && self.hover_window_unlocked_stationary_id != window_id
        {
            return false;
        }

        let Some(delay) = self.config.resolve_delay(delay_flags) else {
            return true;
        };

        let no_shared_delay = delay_flags.contains(HoverDelayFlags::NO_SHARED_DELAY);
        if !no_shared_delay && !self.hover_item_delay_id.is_valid() {
            self.hover_item_delay_id = window_id;
        }

        let timer = if no_shared_delay {
            if self.prev_hovered_window_id == window_id {
                self.hovered_window_timer
            } else {
                0.0
            }
        } else {
            self.hover_item_delay_timer
        };

        timer >= delay
    }

    /// Returns `true` if `item_id` is currently unlocked for `STATIONARY`.
    #[inline]
    pub fn is_item_stationary_unlocked(&self, item_id: Id) -> bool {
        item_id.is_valid() && self.hover_item_unlocked_stationary_id == item_id
    }

    /// Returns `true` if `window_id` is currently unlocked for `STATIONARY`.
    #[inline]
    pub fn is_window_stationary_unlocked(&self, window_id: Id) -> bool {
        window_id.is_valid() && self.hover_window_unlocked_stationary_id == window_id
    }
}

// ---------------------------------------------------------------------------
// Context-aware _ex query & tooltip helpers
// ---------------------------------------------------------------------------

/// Checks whether the previously submitted item is hovered, applying
/// `HoverDelayFlags` (`DELAY_NONE`, `DELAY_SHORT`, `DELAY_NORMAL`,
/// `NO_SHARED_DELAY`, `STATIONARY`, `FOR_TOOLTIP`) and `ALLOW_WHEN_DISABLED`.
pub fn is_item_hovered_ex(
    ctx: &Context,
    state: &mut HoverDelayState,
    flags: HoveredFlags,
) -> bool {
    state.sync_from_context(ctx);

    let is_nav =
        ctx.nav_cursor_visible && !flags.contains(HoverDelayFlags::NO_NAV_OVERRIDE.to_hovered_flags());
    let resolved = state.config.apply_for_tooltip(flags, is_nav);

    if ctx.hovered_id_disabled && !resolved.contains(HoveredFlags::ALLOW_WHEN_DISABLED) {
        return false;
    }

    let base_hovered = ctx.is_item_hovered(resolved);
    state.evaluate_item_delay(ctx.last_item_data.id, base_hovered, resolved, is_nav)
}

/// Convenience helper equivalent to [`is_item_hovered_ex`] with [`HoveredFlags::NONE`]
/// combined with `delay_flags`.
#[inline]
pub fn is_item_hovered_delayed(
    ctx: &Context,
    state: &mut HoverDelayState,
    delay_flags: HoverDelayFlags,
) -> bool {
    is_item_hovered_ex(ctx, state, delay_flags.to_hovered_flags())
}

/// Checks whether the current (or any) window is hovered, applying
/// `HoverDelayFlags` (`DELAY_NONE`, `DELAY_SHORT`, `DELAY_NORMAL`,
/// `NO_SHARED_DELAY`, `STATIONARY`, `FOR_TOOLTIP`).
pub fn is_window_hovered_ex(
    ctx: &Context,
    state: &mut HoverDelayState,
    flags: HoveredFlags,
) -> bool {
    state.sync_from_context(ctx);

    let is_nav =
        ctx.nav_cursor_visible && !flags.contains(HoverDelayFlags::NO_NAV_OVERRIDE.to_hovered_flags());
    let resolved = state.config.apply_for_tooltip(flags, is_nav);

    let base_hovered = ctx.is_window_hovered(resolved);
    let target_idx = if resolved.contains(HoveredFlags::ANY_WINDOW) {
        ctx.hovered_window_idx
    } else {
        ctx.current_window_idx
    };
    let window_id = window_id_at(ctx, target_idx);
    state.evaluate_window_delay(window_id, base_hovered, resolved, is_nav)
}

/// Begins a tooltip window if the previously submitted item passes
/// [`is_item_hovered_ex`] with `flags` (`ImGui::BeginItemTooltip`).
pub fn begin_item_tooltip_ex(
    ctx: &mut Context,
    state: &mut HoverDelayState,
    flags: HoveredFlags,
) -> bool {
    if is_item_hovered_ex(ctx, state, flags) {
        begin_tooltip(ctx)
    } else {
        false
    }
}

/// Displays a single-line tooltip when the previous item passes the default
/// `FOR_TOOLTIP` delay and stationary checks (`ImGui::SetItemTooltip`).
#[inline]
pub fn set_item_tooltip(ctx: &mut Context, state: &mut HoverDelayState, tip: &str) -> bool {
    set_item_tooltip_ex(
        ctx,
        state,
        HoverDelayFlags::FOR_TOOLTIP.to_hovered_flags(),
        tip,
    )
}

/// Displays a single-line tooltip when the previous item passes
/// [`is_item_hovered_ex`] with `flags`.
pub fn set_item_tooltip_ex(
    ctx: &mut Context,
    state: &mut HoverDelayState,
    flags: HoveredFlags,
    tip: &str,
) -> bool {
    if begin_item_tooltip_ex(ctx, state, flags) {
        text_unformatted(ctx, tip);
        end_tooltip(ctx);
        true
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn window_id_at(ctx: &Context, idx: WindowIdx) -> Id {
    if idx.is_valid() {
        ctx.windows
            .get(idx.as_usize())
            .map_or(Id::INVALID, |w| w.id)
    } else {
        Id::INVALID
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;
    use crate::widgets::button_ex;

    fn flags(delay: HoverDelayFlags) -> HoveredFlags {
        delay.to_hovered_flags()
    }

    #[test]
    fn delay_flags_bits_match_imgui_and_roundtrip() {
        assert_eq!(HoverDelayFlags::NO_NAV_OVERRIDE.bits(), 1 << 11);
        assert_eq!(HoverDelayFlags::FOR_TOOLTIP.bits(), 1 << 12);
        assert_eq!(HoverDelayFlags::STATIONARY.bits(), 1 << 13);
        assert_eq!(HoverDelayFlags::DELAY_NONE.bits(), 1 << 14);
        assert_eq!(HoverDelayFlags::DELAY_SHORT.bits(), 1 << 15);
        assert_eq!(HoverDelayFlags::DELAY_NORMAL.bits(), 1 << 16);
        assert_eq!(HoverDelayFlags::NO_SHARED_DELAY.bits(), 1 << 17);

        let existing = HoveredFlags::ROOT_AND_CHILD_WINDOWS
            | HoveredFlags::ANY_WINDOW
            | HoveredFlags::NO_POPUP_HIERARCHY
            | HoveredFlags::RECT_ONLY
            | HoveredFlags::ALLOW_WHEN_DISABLED;
        assert_eq!(existing.bits() & HoverDelayFlags::TOOLTIP_MASK.bits(), 0);
        assert_eq!(existing.bits() & HoverDelayFlags::FOR_TOOLTIP.bits(), 0);
        assert_eq!(existing.bits() & HoverDelayFlags::NO_NAV_OVERRIDE.bits(), 0);

        let combined =
            (HoverDelayFlags::STATIONARY | HoverDelayFlags::DELAY_SHORT).combine_with(existing);
        assert!(combined.contains(HoveredFlags::ALLOW_WHEN_DISABLED));
        assert_eq!(
            HoverDelayFlags::from_hovered_flags(combined),
            HoverDelayFlags::STATIONARY | HoverDelayFlags::DELAY_SHORT
        );
        assert!(!HoverDelayFlags::DELAY_SHORT.has_conflicting_delay_flags());
        assert!(
            (HoverDelayFlags::DELAY_NONE | HoverDelayFlags::DELAY_SHORT)
                .has_conflicting_delay_flags()
        );
        assert!(
            (HoverDelayFlags::DELAY_SHORT | HoverDelayFlags::DELAY_NORMAL)
                .has_conflicting_delay_flags()
        );
    }

    #[test]
    fn delay_none_returns_immediately_without_priming_shared_timer() {
        let mut st = HoverDelayState::new();
        let a = Id(1);

        st.new_frame(0.1, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_NONE), false));
        assert_eq!(st.hover_item_delay_id, Id::INVALID);

        st.new_frame(0.5, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert_eq!(st.hover_item_delay_timer, 0.0);
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_NONE), false));
        assert!(!st.evaluate_item_delay(a, false, flags(HoverDelayFlags::DELAY_NONE), false));
    }

    #[test]
    fn delay_short_and_normal_wait_for_configured_thresholds() {
        let mut st = HoverDelayState::new();
        let a = Id(10);

        // Frame 1: timer = 0.0
        st.new_frame(0.10, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_SHORT), false));
        assert_eq!(st.hover_item_delay_id, a);

        // Frame 2: timer = 0.10 < 0.15
        st.new_frame(0.10, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_SHORT), false));

        // Frame 3: timer = 0.20 >= 0.15 (short passes), < 0.40 (normal still waits)
        st.new_frame(0.10, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_SHORT), false));
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_NORMAL), false));

        // Frame 4: timer = 0.30 < 0.40
        st.new_frame(0.10, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_NORMAL), false));

        // Frame 5: timer = 0.40 >= 0.40
        st.new_frame(0.10, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_NORMAL), false));
    }

    #[test]
    fn delay_normal_takes_precedence_over_short_and_none() {
        let both = HoverDelayFlags::DELAY_SHORT | HoverDelayFlags::DELAY_NORMAL;
        assert!(both.has_conflicting_delay_flags());
        assert_eq!(both.resolved_delay_mode(), HoverDelayMode::Normal);

        let none_and_short = HoverDelayFlags::DELAY_NONE | HoverDelayFlags::DELAY_SHORT;
        assert!(none_and_short.has_conflicting_delay_flags());
        assert_eq!(none_and_short.resolved_delay_mode(), HoverDelayMode::Short);

        let mut st = HoverDelayState::new();
        let a = Id(3);
        st.new_frame(0.10, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(a, true, flags(both), false));
        st.new_frame(0.20, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        // 0.20 >= short (0.15) but < normal (0.40), so Normal wins.
        assert!(!st.evaluate_item_delay(a, true, flags(both), false));
        st.new_frame(0.20, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(a, true, flags(both), false));
    }

    #[test]
    fn shared_delay_carries_over_across_adjacent_items_within_grace_window() {
        let mut st = HoverDelayState::new();
        let a = Id(1);
        let b = Id(2);

        // Warm up shared delay on item A.
        st.new_frame(0.10, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_SHORT), false));
        st.new_frame(0.20, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_SHORT), false));

        // Slide directly to item B with zero gap frames -> instant pass.
        st.new_frame(0.016, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(b, true, flags(HoverDelayFlags::DELAY_SHORT), false));

        // Leave all delayed items for 0.10s (< 0.15s grace): timer stays warm.
        st.new_frame(0.05, Vec2::ZERO, b, Id::INVALID, Id::INVALID);
        st.new_frame(0.05, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        st.new_frame(0.05, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert!(st.hover_item_delay_timer > 0.0);
        assert!(st.evaluate_item_delay(b, true, flags(HoverDelayFlags::DELAY_SHORT), false));

        // Leave for >= 0.15s grace: shared timer resets and B must wait again.
        st.new_frame(0.05, Vec2::ZERO, b, Id::INVALID, Id::INVALID);
        st.new_frame(0.08, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        st.new_frame(0.08, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert_eq!(st.hover_item_delay_timer, 0.0);
        assert!(!st.evaluate_item_delay(b, true, flags(HoverDelayFlags::DELAY_SHORT), false));
    }

    #[test]
    fn no_shared_delay_waits_full_delay_even_when_shared_timer_is_warm() {
        let mut st = HoverDelayState::new();
        let a = Id(1);
        let b = Id(2);
        let c = Id(3);

        // Warm shared delay on item A.
        st.new_frame(0.10, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_SHORT), false));
        st.new_frame(0.20, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::DELAY_SHORT), false));
        assert!(st.hover_item_delay_timer >= 0.15);

        // Slide directly to B on the next frame with NO_SHARED_DELAY -> must wait full delay on B.
        st.new_frame(0.016, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        let unshared = flags(HoverDelayFlags::DELAY_SHORT | HoverDelayFlags::NO_SHARED_DELAY);
        assert!(!st.evaluate_item_delay(b, true, unshared, false));
        assert_eq!(st.hover_item_delay_id, Id::INVALID);

        st.new_frame(0.10, Vec2::ZERO, b, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(b, true, unshared, false));
        st.new_frame(0.10, Vec2::ZERO, b, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(b, true, unshared, false));

        // Reset and confirm hovering an unshared item never primes shared delay for C.
        st.reset();
        st.new_frame(0.10, Vec2::ZERO, Id::INVALID, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(b, true, unshared, false));
        st.new_frame(0.20, Vec2::ZERO, b, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(b, true, unshared, false));
        assert_eq!(st.hover_item_delay_timer, 0.0);
        assert!(!st.evaluate_item_delay(c, true, flags(HoverDelayFlags::DELAY_SHORT), false));
    }

    #[test]
    fn stationary_blocks_moving_mouse_and_unlocks_without_jitter_flicker() {
        let mut st = HoverDelayState::new();
        let a = Id(11);
        let b = Id(22);

        // Moving onto A keeps stationary locked.
        st.new_frame_with_mouse_pos(0.10, Vec2::new(10.0, 10.0), true, a, Id::INVALID, Id::INVALID);
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::STATIONARY), false));

        // Stopping for 0.10s (< 0.15s) is still locked.
        st.new_frame_with_mouse_pos(0.10, Vec2::new(10.0, 10.0), true, a, Id::INVALID, Id::INVALID);
        assert!(!st.is_item_stationary_unlocked(a));
        assert!(!st.evaluate_item_delay(a, true, flags(HoverDelayFlags::STATIONARY), false));

        // Stopping another 0.10s (total 0.20s >= 0.15s) unlocks A.
        st.new_frame_with_mouse_pos(0.10, Vec2::new(10.0, 10.0), true, a, Id::INVALID, Id::INVALID);
        assert!(st.is_item_stationary_unlocked(a));
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::STATIONARY), false));

        // Nudging the mouse slightly while staying on A must NOT flicker off.
        st.new_frame_with_mouse_pos(0.016, Vec2::new(12.0, 11.0), true, a, Id::INVALID, Id::INVALID);
        assert_eq!(st.mouse_stationary_timer, 0.0);
        assert!(st.is_item_stationary_unlocked(a));
        assert!(st.evaluate_item_delay(a, true, flags(HoverDelayFlags::STATIONARY), false));

        // Moving to B immediately re-locks.
        assert!(!st.evaluate_item_delay(b, true, flags(HoverDelayFlags::STATIONARY), false));
        st.new_frame_with_mouse_pos(0.016, Vec2::new(40.0, 11.0), true, b, Id::INVALID, Id::INVALID);
        assert!(!st.is_item_stationary_unlocked(a));
        assert!(!st.is_item_stationary_unlocked(b));
    }

    #[test]
    fn stationary_combined_with_delay_short_does_not_prime_while_moving() {
        let mut st = HoverDelayState::new();
        let a = Id(5);
        let both = flags(HoverDelayFlags::STATIONARY | HoverDelayFlags::DELAY_SHORT);

        // Moving across item for 0.50s should neither unlock nor prime shared delay.
        for i in 0..5 {
            st.new_frame(
                0.10,
                Vec2::new(3.0 + i as f32, 0.0),
                a,
                Id::INVALID,
                Id::INVALID,
            );
            assert!(!st.evaluate_item_delay(a, true, both, false));
            assert_eq!(st.hover_item_delay_id, Id::INVALID);
            assert_eq!(st.hover_item_delay_timer, 0.0);
        }

        // Stop for 0.16s -> stationary unlocks and primes shared delay ID.
        st.new_frame(0.16, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.is_item_stationary_unlocked(a));
        assert!(!st.evaluate_item_delay(a, true, both, false));
        assert_eq!(st.hover_item_delay_id, a);

        // Wait another 0.16s -> delay_short now passes.
        st.new_frame(0.16, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.evaluate_item_delay(a, true, both, false));
    }

    #[test]
    fn stationary_window_unlock_and_relock() {
        let mut st = HoverDelayState::new();
        let w1 = Id(100);
        let w2 = Id(200);

        st.new_frame(0.10, Vec2::new(5.0, 0.0), Id::INVALID, Id::INVALID, w1);
        assert!(!st.evaluate_window_delay(w1, true, flags(HoverDelayFlags::STATIONARY), false));

        st.new_frame(0.20, Vec2::ZERO, Id::INVALID, Id::INVALID, w1);
        assert!(st.is_window_stationary_unlocked(w1));
        assert!(st.evaluate_window_delay(w1, true, flags(HoverDelayFlags::STATIONARY), false));

        // Moving to another window locks immediately.
        assert!(!st.evaluate_window_delay(w2, true, flags(HoverDelayFlags::STATIONARY), false));
        st.new_frame(0.05, Vec2::new(10.0, 0.0), Id::INVALID, Id::INVALID, w2);
        assert!(!st.is_window_stationary_unlocked(w1));
        assert!(!st.is_window_stationary_unlocked(w2));
    }

    #[test]
    fn for_tooltip_applies_mouse_or_nav_template_and_preserves_overrides() {
        let cfg = HoverDelayConfig::new();

        let mouse = cfg.apply_for_tooltip(flags(HoverDelayFlags::FOR_TOOLTIP), false);
        assert!(mouse.contains(HoveredFlags::ALLOW_WHEN_DISABLED));
        let mouse_delay = HoverDelayFlags::from_hovered_flags(mouse);
        assert!(mouse_delay.contains(HoverDelayFlags::STATIONARY));
        assert!(mouse_delay.contains(HoverDelayFlags::DELAY_SHORT));
        assert!(!mouse_delay.contains(HoverDelayFlags::FOR_TOOLTIP));

        let nav = cfg.apply_for_tooltip(flags(HoverDelayFlags::FOR_TOOLTIP), true);
        let nav_delay = HoverDelayFlags::from_hovered_flags(nav);
        assert!(nav_delay.contains(HoverDelayFlags::NO_SHARED_DELAY));
        assert!(nav_delay.contains(HoverDelayFlags::DELAY_NORMAL));
        assert!(!nav_delay.contains(HoverDelayFlags::STATIONARY));

        // Explicit caller DELAY_NONE overrides template delay while keeping other template flags.
        let override_flags =
            flags(HoverDelayFlags::FOR_TOOLTIP | HoverDelayFlags::DELAY_NONE);
        let resolved = cfg.apply_for_tooltip(override_flags, false);
        let resolved_delay = HoverDelayFlags::from_hovered_flags(resolved);
        assert_eq!(resolved_delay.resolved_delay_mode(), HoverDelayMode::None);
        assert!(resolved_delay.contains(HoverDelayFlags::STATIONARY));
        assert!(resolved.contains(HoveredFlags::ALLOW_WHEN_DISABLED));
    }

    #[test]
    fn invalid_mouse_pos_and_non_finite_dt_are_handled_safely() {
        let mut st = HoverDelayState::new();
        let a = Id(7);

        st.new_frame_with_mouse_pos(0.20, Vec2::new(5.0, 5.0), true, a, Id::INVALID, Id::INVALID);
        st.new_frame_with_mouse_pos(0.20, Vec2::new(5.0, 5.0), true, a, Id::INVALID, Id::INVALID);
        assert!(st.is_item_stationary_unlocked(a));

        // Invalid cursor position resets stationary tracking.
        st.new_frame_with_mouse_pos(0.20, Vec2::ZERO, false, a, Id::INVALID, Id::INVALID);
        assert_eq!(st.mouse_stationary_timer, 0.0);
        assert!(!st.is_item_stationary_unlocked(a));

        // Non-finite or negative dt behaves as 0.0 without NaN propagation.
        st.new_frame(f32::NAN, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        st.new_frame(f32::INFINITY, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        st.new_frame(-1.0, Vec2::ZERO, a, Id::INVALID, Id::INVALID);
        assert!(st.mouse_stationary_timer.is_finite());
        assert!(st.hovered_id_timer.is_finite());
        assert!(st.hover_item_delay_timer.is_finite());
        assert_eq!(st.mouse_stationary_timer, 0.0);
    }

    #[test]
    fn no_shared_delay_respects_active_id_unless_allowed() {
        let mut st = HoverDelayState::new();
        let a = Id(9);
        let active = Id(99);
        let unshared = flags(HoverDelayFlags::DELAY_SHORT | HoverDelayFlags::NO_SHARED_DELAY);
        let unshared_allow_active =
            (HoverDelayFlags::DELAY_SHORT | HoverDelayFlags::NO_SHARED_DELAY)
                .combine_with(HoveredFlags::ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM);

        st.new_frame(0.10, Vec2::ZERO, a, active, Id::INVALID);
        st.new_frame(0.10, Vec2::ZERO, a, active, Id::INVALID);
        assert_eq!(st.hovered_id_not_active_timer, 0.0);
        assert!(st.hovered_id_timer >= 0.15);
        assert!(!st.evaluate_item_delay(a, true, unshared, false));
        assert!(st.evaluate_item_delay(a, true, unshared_allow_active, false));
    }

    #[test]
    fn context_integration_sync_and_disabled_filtering() {
        let mut ctx = Context::new();
        let mut st = HoverDelayState::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.io.delta_time = 0.10;

        // Frame 1: establish button geometry and move cursor onto it.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.begin("DelayTest");
        button_ex(&mut ctx, "TipBtn", Vec2::new(100.0, 30.0));
        let center = ctx.last_item_data.rect.center();
        ctx.end();
        ctx.render();

        // Frame 2: cursor moves onto button -> hovered, but DELAY_SHORT waits.
        ctx.add_mouse_pos_event(center.x, center.y);
        ctx.new_frame();
        ctx.begin("DelayTest");
        button_ex(&mut ctx, "TipBtn", Vec2::new(100.0, 30.0));
        assert!(is_item_hovered_delayed(&ctx, &mut st, HoverDelayFlags::DELAY_NONE));
        assert!(!is_item_hovered_delayed(&ctx, &mut st, HoverDelayFlags::DELAY_SHORT));
        assert!(!set_item_tooltip_ex(
            &mut ctx,
            &mut st,
            flags(HoverDelayFlags::DELAY_SHORT),
            "Hello"
        ));
        ctx.end();
        ctx.render();

        // Frame 3: 0.10s elapsed < 0.15s.
        ctx.new_frame();
        ctx.begin("DelayTest");
        button_ex(&mut ctx, "TipBtn", Vec2::new(100.0, 30.0));
        assert!(!is_item_hovered_delayed(&ctx, &mut st, HoverDelayFlags::DELAY_SHORT));
        ctx.end();
        ctx.render();

        // Frame 4: 0.20s elapsed >= 0.15s -> delay passes and disabled check filters properly.
        ctx.new_frame();
        ctx.begin("DelayTest");
        button_ex(&mut ctx, "TipBtn", Vec2::new(100.0, 30.0));
        assert!(is_item_hovered_delayed(&ctx, &mut st, HoverDelayFlags::DELAY_SHORT));

        // Simulate disabled hovered item: blocked without ALLOW_WHEN_DISABLED, allowed with it.
        ctx.hovered_id_disabled = true;
        assert!(!is_item_hovered_ex(
            &ctx,
            &mut st,
            flags(HoverDelayFlags::DELAY_NONE)
        ));
        assert!(is_item_hovered_ex(
            &ctx,
            &mut st,
            HoverDelayFlags::DELAY_NONE.combine_with(HoveredFlags::ALLOW_WHEN_DISABLED)
        ));
        ctx.hovered_id_disabled = false;

        assert!(set_item_tooltip_ex(
            &mut ctx,
            &mut st,
            flags(HoverDelayFlags::DELAY_SHORT),
            "Hello"
        ));
        ctx.end();
        ctx.render();
    }
}
