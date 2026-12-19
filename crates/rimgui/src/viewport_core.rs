// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Multi-viewport coordinator and registry for Dear ImGui-style viewports.
//!
//! Pure-Rust, zero-dependency implementation with no `static mut`, no
//! `Rc<RefCell<_>>`, and no raw pointers. Provides:
//! - [`ViewportId`] and [`ViewportFlags`]
//! - [`MonitorInfo`] and DPI/monitor lookup helpers
//! - [`PlatformViewportState`] describing main and secondary OS viewports
//! - Screen <-> local (and viewport <-> viewport / framebuffer) coordinate conversion
//! - Deterministic auto-detach / reattach state machine for moving windows
//!   out of the main viewport onto secondary OS windows and back
//! - [`ViewportRegistry`] coordinating state and emitting [`ViewportPlatformCommand`]s

use std::collections::BTreeMap;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not};

// ---------------------------------------------------------------------------
// ViewportId
// ---------------------------------------------------------------------------

/// Stable identifier for a platform viewport.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ViewportId(pub u32);

impl ViewportId {
    /// Sentinel invalid viewport ID.
    pub const NONE: Self = Self(0);
    /// Well-known ID for the primary/main application viewport.
    pub const MAIN: Self = Self(0x1111_1111);

    #[inline]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn is_main(self) -> bool {
        self.0 == Self::MAIN.0
    }
}

// ---------------------------------------------------------------------------
// ViewportFlags
// ---------------------------------------------------------------------------

/// Bitflags describing viewport behavior and platform state.
///
/// Mirrors Dear ImGui's `ImGuiViewportFlags`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ViewportFlags(pub u32);

impl ViewportFlags {
    pub const NONE: Self = Self(0);
    pub const IS_PLATFORM_WINDOW: Self = Self(1 << 0);
    pub const IS_PLATFORM_MONITOR: Self = Self(1 << 1);
    pub const OWNED_BY_APP: Self = Self(1 << 2);
    pub const NO_DECORATION: Self = Self(1 << 3);
    pub const NO_TASK_BAR_ICON: Self = Self(1 << 4);
    pub const NO_FOCUS_ON_APPEARING: Self = Self(1 << 5);
    pub const NO_FOCUS_ON_CLICK: Self = Self(1 << 6);
    pub const NO_INPUTS: Self = Self(1 << 7);
    pub const NO_RENDERER_CLEAR: Self = Self(1 << 8);
    pub const NO_AUTO_MERGE: Self = Self(1 << 9);
    pub const TOP_MOST: Self = Self(1 << 10);
    pub const CAN_HOST_OTHER_WINDOWS: Self = Self(1 << 11);
    pub const IS_MINIMIZED: Self = Self(1 << 12);
    pub const IS_FOCUSED: Self = Self(1 << 13);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    #[inline]
    pub fn set(&mut self, other: Self, enabled: bool) {
        if enabled {
            self.insert(other);
        } else {
            self.remove(other);
        }
    }
}

impl BitOr for ViewportFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for ViewportFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for ViewportFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for ViewportFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl Not for ViewportFlags {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0)
    }
}

// ---------------------------------------------------------------------------
// Internal geometry helpers
// ---------------------------------------------------------------------------

#[inline]
fn sanitize_dpi_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

#[inline]
fn sanitize_size(size: [f32; 2]) -> [f32; 2] {
    [
        if size[0].is_finite() && size[0] >= 0.0 {
            size[0]
        } else {
            0.0
        },
        if size[1].is_finite() && size[1] >= 0.0 {
            size[1]
        } else {
            0.0
        },
    ]
}

#[inline]
fn rect_contains_point(pos: [f32; 2], size: [f32; 2], p: [f32; 2]) -> bool {
    p[0] >= pos[0] && p[1] >= pos[1] && p[0] <= pos[0] + size[0] && p[1] <= pos[1] + size[1]
}

#[inline]
fn rect_contains_rect(
    outer_pos: [f32; 2],
    outer_size: [f32; 2],
    inner_pos: [f32; 2],
    inner_size: [f32; 2],
    margin: f32,
) -> bool {
    let min_x = outer_pos[0] - margin;
    let min_y = outer_pos[1] - margin;
    let max_x = outer_pos[0] + outer_size[0] + margin;
    let max_y = outer_pos[1] + outer_size[1] + margin;

    inner_pos[0] >= min_x
        && inner_pos[1] >= min_y
        && inner_pos[0] + inner_size[0] <= max_x
        && inner_pos[1] + inner_size[1] <= max_y
}

#[inline]
fn rects_intersect(
    a_pos: [f32; 2],
    a_size: [f32; 2],
    b_pos: [f32; 2],
    b_size: [f32; 2],
    expand_b: f32,
) -> bool {
    let b_min_x = b_pos[0] - expand_b;
    let b_min_y = b_pos[1] - expand_b;
    let b_max_x = b_pos[0] + b_size[0] + expand_b;
    let b_max_y = b_pos[1] + b_size[1] + expand_b;

    a_pos[0] < b_max_x
        && a_pos[0] + a_size[0] > b_min_x
        && a_pos[1] < b_max_y
        && a_pos[1] + a_size[1] > b_min_y
}

#[inline]
fn distance_sq_to_rect(pos: [f32; 2], size: [f32; 2], p: [f32; 2]) -> f32 {
    let cx = p[0].clamp(pos[0], pos[0] + size[0]);
    let cy = p[1].clamp(pos[1], pos[1] + size[1]);
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    dx * dx + dy * dy
}

// ---------------------------------------------------------------------------
// MonitorInfo
// ---------------------------------------------------------------------------

/// Metadata describing a connected platform display/monitor.
#[derive(Clone, Debug, PartialEq)]
pub struct MonitorInfo {
    pub id: u32,
    pub name: String,
    /// Full monitor origin in virtual desktop screen coordinates.
    pub main_pos: [f32; 2],
    /// Full monitor size in logical screen units.
    pub main_size: [f32; 2],
    /// Usable work area origin (excluding taskbar/menu bar).
    pub work_pos: [f32; 2],
    /// Usable work area size.
    pub work_size: [f32; 2],
    /// Monitor DPI scale factor (e.g. `1.0`, `1.25`, `2.0`).
    pub dpi_scale: f32,
    pub primary: bool,
}

impl MonitorInfo {
    pub fn new(
        id: u32,
        name: impl Into<String>,
        main_pos: [f32; 2],
        main_size: [f32; 2],
        dpi_scale: f32,
        primary: bool,
    ) -> Self {
        let main_size = sanitize_size(main_size);
        Self {
            id,
            name: name.into(),
            main_pos,
            main_size,
            work_pos: main_pos,
            work_size: main_size,
            dpi_scale: sanitize_dpi_scale(dpi_scale),
            primary,
        }
    }

    pub fn with_work_area(mut self, work_pos: [f32; 2], work_size: [f32; 2]) -> Self {
        self.work_pos = work_pos;
        self.work_size = sanitize_size(work_size);
        self
    }

    #[inline]
    pub fn effective_dpi_scale(&self) -> f32 {
        sanitize_dpi_scale(self.dpi_scale)
    }

    #[inline]
    pub fn main_rect(&self) -> ([f32; 2], [f32; 2]) {
        (
            self.main_pos,
            [
                self.main_pos[0] + self.main_size[0],
                self.main_pos[1] + self.main_size[1],
            ],
        )
    }

    #[inline]
    pub fn work_rect(&self) -> ([f32; 2], [f32; 2]) {
        (
            self.work_pos,
            [
                self.work_pos[0] + self.work_size[0],
                self.work_pos[1] + self.work_size[1],
            ],
        )
    }

    #[inline]
    pub fn contains_point(&self, screen_pos: [f32; 2]) -> bool {
        rect_contains_point(self.main_pos, self.main_size, screen_pos)
    }

    #[inline]
    pub fn work_contains_point(&self, screen_pos: [f32; 2]) -> bool {
        rect_contains_point(self.work_pos, self.work_size, screen_pos)
    }
}

// ---------------------------------------------------------------------------
// PlatformViewportState
// ---------------------------------------------------------------------------

/// Platform window state tracked for each viewport (main or secondary OS window).
#[derive(Clone, Debug, PartialEq)]
pub struct PlatformViewportState {
    pub id: ViewportId,
    /// Top-left position of the viewport in virtual desktop screen coordinates.
    pub pos: [f32; 2],
    /// Logical size of the viewport.
    pub size: [f32; 2],
    /// Insets from the viewport edges to the usable work area.
    pub work_offset_min: [f32; 2],
    pub work_offset_max: [f32; 2],
    /// Current DPI scale factor.
    pub dpi_scale: f32,
    pub minimized: bool,
    pub focused: bool,
    pub title: String,
    pub flags: ViewportFlags,
    pub parent_id: Option<ViewportId>,
    pub monitor_id: Option<u32>,
    pub owned_by_app: bool,
    pub frame_count_created: u64,
    pub frame_count_last_used: u64,
    pub platform_request_close: bool,
    pub platform_request_move: bool,
    pub platform_request_resize: bool,
    pub platform_request_focus: bool,
}

impl PlatformViewportState {
    pub fn new(
        id: ViewportId,
        pos: [f32; 2],
        size: [f32; 2],
        dpi_scale: f32,
        title: impl Into<String>,
        flags: ViewportFlags,
    ) -> Self {
        let mut state = Self {
            id,
            pos,
            size: sanitize_size(size),
            work_offset_min: [0.0, 0.0],
            work_offset_max: [0.0, 0.0],
            dpi_scale: sanitize_dpi_scale(dpi_scale),
            minimized: flags.contains(ViewportFlags::IS_MINIMIZED),
            focused: flags.contains(ViewportFlags::IS_FOCUSED),
            title: title.into(),
            flags,
            parent_id: None,
            monitor_id: None,
            owned_by_app: flags.contains(ViewportFlags::OWNED_BY_APP),
            frame_count_created: 0,
            frame_count_last_used: 0,
            platform_request_close: false,
            platform_request_move: false,
            platform_request_resize: false,
            platform_request_focus: false,
        };
        state.sync_state_flags();
        state
    }

    pub fn main(pos: [f32; 2], size: [f32; 2], dpi_scale: f32) -> Self {
        let flags = ViewportFlags::IS_PLATFORM_WINDOW
            | ViewportFlags::OWNED_BY_APP
            | ViewportFlags::CAN_HOST_OTHER_WINDOWS
            | ViewportFlags::IS_FOCUSED;
        Self::new(ViewportId::MAIN, pos, size, dpi_scale, "Main", flags)
    }

    /// Ensures `flags` mirrors `minimized`, `focused`, and `owned_by_app`.
    pub fn sync_state_flags(&mut self) {
        self.flags.set(ViewportFlags::IS_MINIMIZED, self.minimized);
        self.flags.set(ViewportFlags::IS_FOCUSED, self.focused);
        self.flags
            .set(ViewportFlags::OWNED_BY_APP, self.owned_by_app);
    }

    pub fn set_minimized(&mut self, minimized: bool) {
        self.minimized = minimized;
        self.flags.set(ViewportFlags::IS_MINIMIZED, minimized);
    }

    pub fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
        self.flags.set(ViewportFlags::IS_FOCUSED, focused);
    }

    pub fn set_dpi_scale(&mut self, scale: f32) {
        self.dpi_scale = sanitize_dpi_scale(scale);
    }

    #[inline]
    pub fn work_pos(&self) -> [f32; 2] {
        [
            self.pos[0] + self.work_offset_min[0],
            self.pos[1] + self.work_offset_min[1],
        ]
    }

    #[inline]
    pub fn work_size(&self) -> [f32; 2] {
        let w = (self.size[0] - self.work_offset_min[0] - self.work_offset_max[0]).max(0.0);
        let h = (self.size[1] - self.work_offset_min[1] - self.work_offset_max[1]).max(0.0);
        [w, h]
    }

    #[inline]
    pub fn bounds(&self) -> ([f32; 2], [f32; 2]) {
        (
            self.pos,
            [self.pos[0] + self.size[0], self.pos[1] + self.size[1]],
        )
    }

    #[inline]
    pub fn contains_screen_point(&self, screen_pos: [f32; 2]) -> bool {
        rect_contains_point(self.pos, self.size, screen_pos)
    }

    #[inline]
    pub fn framebuffer_size(&self) -> [u32; 2] {
        let scale = sanitize_dpi_scale(self.dpi_scale);
        let w = (self.size[0] * scale).round().max(0.0) as u32;
        let h = (self.size[1] * scale).round().max(0.0) as u32;
        [w, h]
    }

    /// Convert virtual desktop screen coordinates into this viewport's local coordinates.
    #[inline]
    pub fn screen_to_local(&self, screen_pos: [f32; 2]) -> [f32; 2] {
        [screen_pos[0] - self.pos[0], screen_pos[1] - self.pos[1]]
    }

    /// Convert this viewport's local coordinates into virtual desktop screen coordinates.
    #[inline]
    pub fn local_to_screen(&self, local_pos: [f32; 2]) -> [f32; 2] {
        [local_pos[0] + self.pos[0], local_pos[1] + self.pos[1]]
    }

    /// Convert virtual desktop screen coordinates into physical framebuffer pixel coordinates.
    #[inline]
    pub fn screen_to_framebuffer(&self, screen_pos: [f32; 2]) -> [f32; 2] {
        let local = self.screen_to_local(screen_pos);
        let scale = sanitize_dpi_scale(self.dpi_scale);
        [local[0] * scale, local[1] * scale]
    }

    /// Convert physical framebuffer pixel coordinates into virtual desktop screen coordinates.
    #[inline]
    pub fn framebuffer_to_screen(&self, fb_pos: [f32; 2]) -> [f32; 2] {
        let inv = sanitize_dpi_scale(self.dpi_scale).recip();
        let local = [fb_pos[0] * inv, fb_pos[1] * inv];
        self.local_to_screen(local)
    }
}

// ---------------------------------------------------------------------------
// Auto-detach / reattach state machine types
// ---------------------------------------------------------------------------

/// Attachment state of an application window relative to the main viewport.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum WindowAttachmentState {
    /// Window is hosted inside the main viewport.
    AttachedToMain,
    /// Window moved outside the main viewport and is queued to detach on `end_frame`.
    PendingDetach {
        target_pos: [f32; 2],
        target_size: [f32; 2],
    },
    /// Window is hosted on a secondary OS platform viewport.
    Detached { viewport_id: ViewportId },
    /// Window moved back inside the main viewport and is queued to reattach on `end_frame`.
    PendingReattach { viewport_id: ViewportId },
}

impl WindowAttachmentState {
    #[inline]
    pub fn is_attached(self) -> bool {
        matches!(self, Self::AttachedToMain)
    }

    #[inline]
    pub fn is_detached(self) -> bool {
        matches!(
            self,
            Self::Detached { .. } | Self::PendingReattach { .. }
        )
    }

    #[inline]
    pub fn viewport_id(self) -> ViewportId {
        match self {
            Self::AttachedToMain | Self::PendingDetach { .. } => ViewportId::MAIN,
            Self::Detached { viewport_id } | Self::PendingReattach { viewport_id } => viewport_id,
        }
    }
}

/// Tracked window metadata used by the auto-detach/reattach coordinator.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowHostRecord {
    pub window_id: u32,
    pub title: String,
    pub screen_pos: [f32; 2],
    pub size: [f32; 2],
    pub no_auto_merge: bool,
    pub is_dragging: bool,
    pub state: WindowAttachmentState,
    pub last_seen_frame: u64,
}

/// Tuning policy for auto-detaching and reattaching windows.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DetachPolicy {
    /// Master switch for multi-viewport secondary OS windows.
    pub multi_viewport_enabled: bool,
    /// Extra tolerance outside the main viewport before a window is considered outside.
    pub detach_margin: f32,
    /// Distance inside the main viewport a detached window must enter before reattaching.
    /// Provides hysteresis to prevent rapid detach/reattach flicker along the border.
    pub reattach_margin: f32,
    /// When `true`, defer detach/reattach transitions until the user finishes dragging.
    pub transition_only_when_released: bool,
    /// Number of unused frames after which an unreferenced secondary viewport is destroyed.
    pub destroy_unused_after_frames: u64,
}

impl Default for DetachPolicy {
    fn default() -> Self {
        Self {
            multi_viewport_enabled: true,
            detach_margin: 0.0,
            reattach_margin: 12.0,
            transition_only_when_released: false,
            destroy_unused_after_frames: 1,
        }
    }
}

/// Commands emitted by [`ViewportRegistry`] for a platform backend to execute.
#[derive(Clone, Debug, PartialEq)]
pub enum ViewportPlatformCommand {
    CreateWindow {
        id: ViewportId,
        pos: [f32; 2],
        size: [f32; 2],
        dpi_scale: f32,
        title: String,
        flags: ViewportFlags,
    },
    DestroyWindow {
        id: ViewportId,
    },
    SetWindowPos {
        id: ViewportId,
        pos: [f32; 2],
    },
    SetWindowSize {
        id: ViewportId,
        size: [f32; 2],
    },
    SetWindowTitle {
        id: ViewportId,
        title: String,
    },
    SetWindowFocus {
        id: ViewportId,
    },
    SetWindowMinimized {
        id: ViewportId,
        minimized: bool,
    },
    SetWindowDpiScale {
        id: ViewportId,
        dpi_scale: f32,
    },
}

// ---------------------------------------------------------------------------
// ViewportRegistry
// ---------------------------------------------------------------------------

/// Central registry and multi-viewport coordinator.
///
/// Tracks the main viewport, connected monitors, secondary OS viewports, and
/// window attachment states, emitting [`ViewportPlatformCommand`]s for the
/// host platform layer.
pub struct ViewportRegistry {
    viewports: Vec<PlatformViewportState>,
    monitors: Vec<MonitorInfo>,
    windows: BTreeMap<u32, WindowHostRecord>,
    pending_commands: Vec<ViewportPlatformCommand>,
    pub policy: DetachPolicy,
    frame_count: u64,
    next_viewport_id: u32,
}

impl ViewportRegistry {
    /// Creates a new registry with a single main viewport.
    pub fn new(main_pos: [f32; 2], main_size: [f32; 2], main_dpi_scale: f32) -> Self {
        let main = PlatformViewportState::main(main_pos, main_size, main_dpi_scale);
        Self {
            viewports: vec![main],
            monitors: Vec::new(),
            windows: BTreeMap::new(),
            pending_commands: Vec::new(),
            policy: DetachPolicy::default(),
            frame_count: 0,
            next_viewport_id: 1,
        }
    }

    #[inline]
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    #[inline]
    pub fn viewports(&self) -> &[PlatformViewportState] {
        &self.viewports
    }

    pub fn secondary_viewports(&self) -> impl Iterator<Item = &PlatformViewportState> {
        self.viewports.iter().filter(|vp| !vp.id.is_main())
    }

    #[inline]
    pub fn main_viewport(&self) -> &PlatformViewportState {
        // Invariant: index 0 is always ViewportId::MAIN and cannot be destroyed.
        &self.viewports[0]
    }

    #[inline]
    pub fn main_viewport_mut(&mut self) -> &mut PlatformViewportState {
        &mut self.viewports[0]
    }

    pub fn get(&self, id: ViewportId) -> Option<&PlatformViewportState> {
        self.viewports.iter().find(|vp| vp.id == id)
    }

    pub fn get_mut(&mut self, id: ViewportId) -> Option<&mut PlatformViewportState> {
        self.viewports.iter_mut().find(|vp| vp.id == id)
    }

    pub fn viewport_count(&self) -> usize {
        self.viewports.len()
    }

    pub fn secondary_count(&self) -> usize {
        self.viewports.len().saturating_sub(1)
    }

    // -- Monitors & DPI -----------------------------------------------------

    pub fn monitors(&self) -> &[MonitorInfo] {
        &self.monitors
    }

    pub fn set_monitors(&mut self, monitors: Vec<MonitorInfo>) {
        self.monitors = monitors;
        // Refresh monitor assignments and DPI for existing viewports.
        for vp in &mut self.viewports {
            let center = [vp.pos[0] + vp.size[0] * 0.5, vp.pos[1] + vp.size[1] * 0.5];
            if let Some(mon) = find_monitor_for_point(&self.monitors, center) {
                vp.monitor_id = Some(mon.id);
            }
        }
    }

    pub fn monitor_for_point(&self, screen_pos: [f32; 2]) -> Option<&MonitorInfo> {
        find_monitor_for_point(&self.monitors, screen_pos)
    }

    pub fn monitor_for_viewport(&self, id: ViewportId) -> Option<&MonitorInfo> {
        let vp = self.get(id)?;
        let center = [vp.pos[0] + vp.size[0] * 0.5, vp.pos[1] + vp.size[1] * 0.5];
        self.monitor_for_point(center)
    }

    pub fn dpi_scale_for_point(&self, screen_pos: [f32; 2]) -> f32 {
        self.monitor_for_point(screen_pos)
            .map(MonitorInfo::effective_dpi_scale)
            .unwrap_or_else(|| self.main_viewport().dpi_scale)
    }

    /// Clamps a window rectangle so it remains visible on the nearest monitor's work area.
    pub fn clamp_pos_to_nearest_monitor(&self, pos: [f32; 2], size: [f32; 2]) -> [f32; 2] {
        if self.monitors.is_empty() {
            return pos;
        }
        let center = [pos[0] + size[0] * 0.5, pos[1] + size[1] * 0.5];
        let Some(mon) = find_monitor_for_point(&self.monitors, center) else {
            return pos;
        };
        let max_x = (mon.work_pos[0] + mon.work_size[0] - size[0]).max(mon.work_pos[0]);
        let max_y = (mon.work_pos[1] + mon.work_size[1] - size[1]).max(mon.work_pos[1]);
        [
            pos[0].clamp(mon.work_pos[0], max_x),
            pos[1].clamp(mon.work_pos[1], max_y),
        ]
    }

    // -- Coordinate conversion ----------------------------------------------

    pub fn screen_to_local(&self, id: ViewportId, screen_pos: [f32; 2]) -> Option<[f32; 2]> {
        self.get(id).map(|vp| vp.screen_to_local(screen_pos))
    }

    pub fn local_to_screen(&self, id: ViewportId, local_pos: [f32; 2]) -> Option<[f32; 2]> {
        self.get(id).map(|vp| vp.local_to_screen(local_pos))
    }

    pub fn convert_between_viewports(
        &self,
        from: ViewportId,
        to: ViewportId,
        local_pos: [f32; 2],
    ) -> Option<[f32; 2]> {
        let screen = self.local_to_screen(from, local_pos)?;
        self.screen_to_local(to, screen)
    }

    pub fn screen_rect_to_local(
        &self,
        id: ViewportId,
        min: [f32; 2],
        max: [f32; 2],
    ) -> Option<([f32; 2], [f32; 2])> {
        let vp = self.get(id)?;
        Some((vp.screen_to_local(min), vp.screen_to_local(max)))
    }

    pub fn local_rect_to_screen(
        &self,
        id: ViewportId,
        min: [f32; 2],
        max: [f32; 2],
    ) -> Option<([f32; 2], [f32; 2])> {
        let vp = self.get(id)?;
        Some((vp.local_to_screen(min), vp.local_to_screen(max)))
    }

    /// Returns the topmost non-minimized viewport containing `screen_pos`.
    /// Prefers focused secondary viewports, then other secondary viewports in
    /// reverse creation order, then the main viewport.
    pub fn viewport_at_screen_point(&self, screen_pos: [f32; 2]) -> Option<ViewportId> {
        if let Some(vp) = self
            .viewports
            .iter()
            .rev()
            .find(|vp| !vp.id.is_main() && !vp.minimized && vp.focused && vp.contains_screen_point(screen_pos))
        {
            return Some(vp.id);
        }
        if let Some(vp) = self
            .viewports
            .iter()
            .rev()
            .find(|vp| !vp.id.is_main() && !vp.minimized && vp.contains_screen_point(screen_pos))
        {
            return Some(vp.id);
        }
        let main = self.main_viewport();
        if !main.minimized && main.contains_screen_point(screen_pos) {
            return Some(main.id);
        }
        None
    }

    // -- Viewport lifecycle -------------------------------------------------

    fn alloc_viewport_id(&mut self) -> ViewportId {
        loop {
            let raw = self.next_viewport_id;
            self.next_viewport_id = self.next_viewport_id.wrapping_add(1).max(1);
            let candidate = ViewportId(raw);
            if candidate != ViewportId::MAIN && self.get(candidate).is_none() {
                return candidate;
            }
        }
    }

    /// Creates a new secondary OS viewport and queues [`ViewportPlatformCommand::CreateWindow`].
    pub fn create_secondary_viewport(
        &mut self,
        pos: [f32; 2],
        size: [f32; 2],
        title: impl Into<String>,
        flags: ViewportFlags,
    ) -> ViewportId {
        let id = self.alloc_viewport_id();
        let title = title.into();
        let size = sanitize_size(size);
        let center = [pos[0] + size[0] * 0.5, pos[1] + size[1] * 0.5];
        let dpi_scale = self.dpi_scale_for_point(center);
        let monitor_id = self.monitor_for_point(center).map(|m| m.id);

        let mut vp_flags = flags | ViewportFlags::IS_PLATFORM_WINDOW;
        vp_flags.remove(ViewportFlags::OWNED_BY_APP);

        let mut vp = PlatformViewportState::new(id, pos, size, dpi_scale, title.clone(), vp_flags);
        vp.parent_id = Some(ViewportId::MAIN);
        vp.monitor_id = monitor_id;
        vp.frame_count_created = self.frame_count;
        vp.frame_count_last_used = self.frame_count;
        self.viewports.push(vp);

        self.pending_commands
            .push(ViewportPlatformCommand::CreateWindow {
                id,
                pos,
                size,
                dpi_scale,
                title,
                flags: vp_flags,
            });

        id
    }

    /// Destroys a secondary viewport and queues [`ViewportPlatformCommand::DestroyWindow`].
    /// Returns `false` if `id` is the main viewport or does not exist.
    pub fn destroy_viewport(&mut self, id: ViewportId) -> bool {
        if id.is_main() {
            return false;
        }
        let Some(idx) = self.viewports.iter().position(|vp| vp.id == id) else {
            return false;
        };
        self.viewports.remove(idx);

        // Any window still pointing at this viewport falls back to main.
        for rec in self.windows.values_mut() {
            if rec.state.viewport_id() == id {
                rec.state = WindowAttachmentState::AttachedToMain;
            }
        }

        self.pending_commands
            .push(ViewportPlatformCommand::DestroyWindow { id });
        true
    }

    /// Drains all queued platform commands in FIFO order.
    pub fn drain_commands(&mut self) -> Vec<ViewportPlatformCommand> {
        core::mem::take(&mut self.pending_commands)
    }

    pub fn pending_commands(&self) -> &[ViewportPlatformCommand] {
        &self.pending_commands
    }

    // -- Platform state updates ---------------------------------------------

    pub fn set_viewport_pos(&mut self, id: ViewportId, pos: [f32; 2]) -> bool {
        let Some(vp) = self.get_mut(id) else {
            return false;
        };
        if vp.pos == pos {
            return true;
        }
        vp.pos = pos;
        let center = [vp.pos[0] + vp.size[0] * 0.5, vp.pos[1] + vp.size[1] * 0.5];
        let monitor_id = find_monitor_for_point(&self.monitors, center).map(|m| m.id);
        let vp = self.get_mut(id).expect("viewport exists");
        vp.monitor_id = monitor_id;
        vp.platform_request_move = false;
        if !id.is_main() {
            self.pending_commands
                .push(ViewportPlatformCommand::SetWindowPos { id, pos });
        }
        true
    }

    pub fn set_viewport_size(&mut self, id: ViewportId, size: [f32; 2]) -> bool {
        let size = sanitize_size(size);
        let Some(vp) = self.get_mut(id) else {
            return false;
        };
        if vp.size == size {
            return true;
        }
        vp.size = size;
        vp.platform_request_resize = false;
        if !id.is_main() {
            self.pending_commands
                .push(ViewportPlatformCommand::SetWindowSize { id, size });
        }
        true
    }

    pub fn set_viewport_title(&mut self, id: ViewportId, title: impl Into<String>) -> bool {
        let title = title.into();
        let Some(vp) = self.get_mut(id) else {
            return false;
        };
        if vp.title == title {
            return true;
        }
        vp.title = title.clone();
        if !id.is_main() {
            self.pending_commands
                .push(ViewportPlatformCommand::SetWindowTitle { id, title });
        }
        true
    }

    pub fn set_viewport_focused(&mut self, id: ViewportId, focused: bool) -> bool {
        if self.get(id).is_none() {
            return false;
        }
        if focused {
            for vp in &mut self.viewports {
                vp.set_focused(vp.id == id);
            }
            if let Some(vp) = self.get_mut(id) {
                vp.platform_request_focus = false;
            }
            if !id.is_main() {
                self.pending_commands
                    .push(ViewportPlatformCommand::SetWindowFocus { id });
            }
        } else if let Some(vp) = self.get_mut(id) {
            vp.set_focused(false);
        }
        true
    }

    pub fn set_viewport_minimized(&mut self, id: ViewportId, minimized: bool) -> bool {
        let Some(vp) = self.get_mut(id) else {
            return false;
        };
        if vp.minimized == minimized {
            return true;
        }
        vp.set_minimized(minimized);
        if !id.is_main() {
            self.pending_commands
                .push(ViewportPlatformCommand::SetWindowMinimized { id, minimized });
        }
        true
    }

    pub fn set_viewport_dpi_scale(&mut self, id: ViewportId, dpi_scale: f32) -> bool {
        let scale = sanitize_dpi_scale(dpi_scale);
        let Some(vp) = self.get_mut(id) else {
            return false;
        };
        if (vp.dpi_scale - scale).abs() <= f32::EPSILON {
            return true;
        }
        vp.set_dpi_scale(scale);
        if !id.is_main() {
            self.pending_commands
                .push(ViewportPlatformCommand::SetWindowDpiScale {
                    id,
                    dpi_scale: scale,
                });
        }
        true
    }

    pub fn request_viewport_close(&mut self, id: ViewportId) -> bool {
        let Some(vp) = self.get_mut(id) else {
            return false;
        };
        vp.platform_request_close = true;
        true
    }

    /// Consumes `platform_request_close` flags on secondary viewports and returns
    /// the associated window IDs so the caller can close them cleanly.
    pub fn take_close_requests(&mut self) -> Vec<u32> {
        let mut closed_vp_ids = Vec::new();
        for vp in &mut self.viewports {
            if !vp.id.is_main() && vp.platform_request_close {
                vp.platform_request_close = false;
                closed_vp_ids.push(vp.id);
            }
        }
        if closed_vp_ids.is_empty() {
            return Vec::new();
        }
        let mut window_ids = Vec::new();
        for (&win_id, rec) in &self.windows {
            if closed_vp_ids.contains(&rec.state.viewport_id()) {
                window_ids.push(win_id);
            }
        }
        window_ids
    }

    // -- Frame & auto-detach/reattach state machine -------------------------

    /// Advances the registry to a new frame.
    pub fn begin_frame(&mut self) {
        self.frame_count = self.frame_count.wrapping_add(1);
        self.main_viewport_mut().frame_count_last_used = self.frame_count;
    }

    /// Registers or updates a window's screen bounds and evaluates the
    /// auto-detach / reattach state machine.
    #[allow(clippy::too_many_arguments)]
    pub fn update_window(
        &mut self,
        window_id: u32,
        title: impl Into<String>,
        screen_pos: [f32; 2],
        size: [f32; 2],
        is_dragging: bool,
        no_auto_merge: bool,
    ) -> WindowAttachmentState {
        let title = title.into();
        let size = sanitize_size(size);
        let frame = self.frame_count;
        let main_pos = self.main_viewport().pos;
        let main_size = self.main_viewport().size;
        let policy = self.policy;

        let rec = self
            .windows
            .entry(window_id)
            .or_insert_with(|| WindowHostRecord {
                window_id,
                title: title.clone(),
                screen_pos,
                size,
                no_auto_merge,
                is_dragging,
                state: WindowAttachmentState::AttachedToMain,
                last_seen_frame: frame,
            });

        rec.title = title;
        rec.screen_pos = screen_pos;
        rec.size = size;
        rec.no_auto_merge = no_auto_merge;
        rec.is_dragging = is_dragging;
        rec.last_seen_frame = frame;

        if !policy.multi_viewport_enabled {
            // If multi-viewport was disabled, reattach any detached window.
            if let WindowAttachmentState::Detached { viewport_id } = rec.state {
                rec.state = WindowAttachmentState::PendingReattach { viewport_id };
            } else if matches!(rec.state, WindowAttachmentState::PendingDetach { .. }) {
                rec.state = WindowAttachmentState::AttachedToMain;
            }
            return rec.state;
        }

        let can_transition = !policy.transition_only_when_released || !is_dragging;
        let fully_inside_detach =
            rect_contains_rect(main_pos, main_size, screen_pos, size, policy.detach_margin);
        let reattach_margin = policy.reattach_margin.max(0.0);
        let inside_reattach =
            if main_size[0] > reattach_margin * 2.0 && main_size[1] > reattach_margin * 2.0 {
                rect_contains_rect(
                    [main_pos[0] + reattach_margin, main_pos[1] + reattach_margin],
                    [
                        main_size[0] - reattach_margin * 2.0,
                        main_size[1] - reattach_margin * 2.0,
                    ],
                    screen_pos,
                    size,
                    0.0,
                )
            } else {
                rects_intersect(screen_pos, size, main_pos, main_size, 0.0)
            };

        match rec.state {
            WindowAttachmentState::AttachedToMain => {
                if can_transition && (!fully_inside_detach || no_auto_merge) {
                    rec.state = WindowAttachmentState::PendingDetach {
                        target_pos: screen_pos,
                        target_size: size,
                    };
                }
            }
            WindowAttachmentState::PendingDetach { .. } => {
                if !no_auto_merge && fully_inside_detach {
                    rec.state = WindowAttachmentState::AttachedToMain;
                } else {
                    rec.state = WindowAttachmentState::PendingDetach {
                        target_pos: screen_pos,
                        target_size: size,
                    };
                }
            }
            WindowAttachmentState::Detached { viewport_id } => {
                // Keep the backing viewport alive this frame.
                if let Some(vp) = self.viewports.iter_mut().find(|vp| vp.id == viewport_id) {
                    vp.frame_count_last_used = frame;
                }
                if can_transition && !no_auto_merge && inside_reattach {
                    rec.state = WindowAttachmentState::PendingReattach { viewport_id };
                }
            }
            WindowAttachmentState::PendingReattach { viewport_id } => {
                if no_auto_merge || !inside_reattach {
                    rec.state = WindowAttachmentState::Detached { viewport_id };
                }
            }
        }

        rec.state
    }

    /// Immediately detaches a known window onto a secondary OS viewport.
    pub fn force_detach(&mut self, window_id: u32) -> Option<ViewportId> {
        let (title, pos, size, state) = {
            let rec = self.windows.get(&window_id)?;
            (rec.title.clone(), rec.screen_pos, rec.size, rec.state)
        };
        if let WindowAttachmentState::Detached { viewport_id } = state {
            return Some(viewport_id);
        }
        let vp_id = match state {
            WindowAttachmentState::PendingReattach { viewport_id }
                if self.get(viewport_id).is_some() =>
            {
                viewport_id
            }
            _ => self.create_secondary_viewport(
                pos,
                size,
                title,
                ViewportFlags::NO_DECORATION,
            ),
        };
        if let Some(rec) = self.windows.get_mut(&window_id) {
            rec.state = WindowAttachmentState::Detached { viewport_id: vp_id };
        }
        Some(vp_id)
    }

    /// Immediately reattaches a detached window back to the main viewport.
    pub fn force_reattach(&mut self, window_id: u32) -> bool {
        let Some(rec) = self.windows.get_mut(&window_id) else {
            return false;
        };
        let old_vp = match rec.state {
            WindowAttachmentState::Detached { viewport_id }
            | WindowAttachmentState::PendingReattach { viewport_id } => Some(viewport_id),
            WindowAttachmentState::AttachedToMain | WindowAttachmentState::PendingDetach { .. } => {
                rec.state = WindowAttachmentState::AttachedToMain;
                return false;
            }
        };
        rec.state = WindowAttachmentState::AttachedToMain;
        if let Some(vp_id) = old_vp {
            self.destroy_viewport(vp_id);
        }
        true
    }

    pub fn window_state(&self, window_id: u32) -> Option<WindowAttachmentState> {
        self.windows.get(&window_id).map(|rec| rec.state)
    }

    pub fn window_viewport_id(&self, window_id: u32) -> ViewportId {
        self.windows
            .get(&window_id)
            .map(|rec| rec.state.viewport_id())
            .unwrap_or(ViewportId::MAIN)
    }

    pub fn window_record(&self, window_id: u32) -> Option<&WindowHostRecord> {
        self.windows.get(&window_id)
    }

    /// Finalizes pending detach/reattach transitions, syncs secondary viewport
    /// transforms/titles, and garbage-collects stale secondary viewports.
    pub fn end_frame(&mut self) {
        let frame = self.frame_count;
        let mut to_detach: Vec<(u32, [f32; 2], [f32; 2], String)> = Vec::new();
        let mut to_reattach: Vec<(u32, ViewportId)> = Vec::new();
        let mut to_sync: Vec<(ViewportId, [f32; 2], [f32; 2], String)> = Vec::new();

        for (&win_id, rec) in &self.windows {
            match rec.state {
                WindowAttachmentState::PendingDetach {
                    target_pos,
                    target_size,
                } => {
                    to_detach.push((win_id, target_pos, target_size, rec.title.clone()));
                }
                WindowAttachmentState::PendingReattach { viewport_id } => {
                    to_reattach.push((win_id, viewport_id));
                }
                WindowAttachmentState::Detached { viewport_id } => {
                    to_sync.push((viewport_id, rec.screen_pos, rec.size, rec.title.clone()));
                }
                WindowAttachmentState::AttachedToMain => {}
            }
        }

        // Apply detach transitions.
        for (win_id, pos, size, title) in to_detach {
            let vp_id =
                self.create_secondary_viewport(pos, size, title, ViewportFlags::NO_DECORATION);
            if let Some(rec) = self.windows.get_mut(&win_id) {
                rec.state = WindowAttachmentState::Detached { viewport_id: vp_id };
            }
        }

        // Apply reattach transitions.
        for (win_id, vp_id) in to_reattach {
            if let Some(rec) = self.windows.get_mut(&win_id) {
                rec.state = WindowAttachmentState::AttachedToMain;
            }
            self.destroy_viewport(vp_id);
        }

        // Sync detached viewport bounds, titles, and monitor DPI.
        for (vp_id, pos, size, title) in to_sync {
            self.set_viewport_pos(vp_id, pos);
            self.set_viewport_size(vp_id, size);
            self.set_viewport_title(vp_id, title);
            let center = [pos[0] + size[0] * 0.5, pos[1] + size[1] * 0.5];
            if let Some(mon) = self.monitor_for_point(center) {
                let scale = mon.effective_dpi_scale();
                self.set_viewport_dpi_scale(vp_id, scale);
            }
        }

        // Destroy secondary viewports that have not been used recently.
        let max_idle = self.policy.destroy_unused_after_frames;
        let stale: Vec<ViewportId> = self
            .viewports
            .iter()
            .filter(|vp| {
                !vp.id.is_main()
                    && !vp.owned_by_app
                    && frame.saturating_sub(vp.frame_count_last_used) > max_idle
            })
            .map(|vp| vp.id)
            .collect();
        for vp_id in stale {
            self.destroy_viewport(vp_id);
        }
    }
}

fn find_monitor_for_point(monitors: &[MonitorInfo], screen_pos: [f32; 2]) -> Option<&MonitorInfo> {
    if monitors.is_empty() {
        return None;
    }
    if let Some(exact) = monitors.iter().find(|m| m.contains_point(screen_pos)) {
        return Some(exact);
    }
    // Fall back to nearest monitor by squared Euclidean distance.
    monitors.iter().min_by(|a, b| {
        let da = distance_sq_to_rect(a.main_pos, a.main_size, screen_pos);
        let db = distance_sq_to_rect(b.main_pos, b.main_size, screen_pos);
        da.partial_cmp(&db).unwrap_or(core::cmp::Ordering::Equal)
    })
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn dual_monitors() -> Vec<MonitorInfo> {
        vec![
            MonitorInfo::new(0, "Primary", [0.0, 0.0], [1920.0, 1080.0], 1.0, true)
                .with_work_area([0.0, 0.0], [1920.0, 1040.0]),
            MonitorInfo::new(1, "Secondary", [1920.0, 0.0], [2560.0, 1440.0], 2.0, false)
                .with_work_area([1920.0, 0.0], [2560.0, 1400.0]),
        ]
    }

    #[test]
    fn viewport_flags_bitwise_ops() {
        let mut flags = ViewportFlags::IS_PLATFORM_WINDOW | ViewportFlags::TOP_MOST;
        assert!(flags.contains(ViewportFlags::IS_PLATFORM_WINDOW));
        assert!(flags.contains(ViewportFlags::TOP_MOST));
        assert!(!flags.contains(ViewportFlags::NO_DECORATION));

        flags.set(ViewportFlags::NO_DECORATION, true);
        assert!(flags.contains(ViewportFlags::NO_DECORATION));
        flags.remove(ViewportFlags::TOP_MOST);
        assert!(!flags.contains(ViewportFlags::TOP_MOST));

        let masked = flags & ViewportFlags::NO_DECORATION;
        assert_eq!(masked, ViewportFlags::NO_DECORATION);
        assert!(!(!flags).contains(ViewportFlags::NO_DECORATION));
    }

    #[test]
    fn viewport_id_helpers() {
        assert!(!ViewportId::NONE.is_valid());
        assert!(ViewportId::MAIN.is_valid());
        assert!(ViewportId::MAIN.is_main());
        let custom = ViewportId::new(42);
        assert!(custom.is_valid());
        assert!(!custom.is_main());
        assert_eq!(custom.raw(), 42);
    }

    #[test]
    fn screen_local_and_framebuffer_conversions() {
        let vp = PlatformViewportState::new(
            ViewportId::new(2),
            [100.0, 200.0],
            [800.0, 600.0],
            1.5,
            "Tools",
            ViewportFlags::IS_PLATFORM_WINDOW,
        );

        let local = vp.screen_to_local([250.0, 320.0]);
        assert_eq!(local, [150.0, 120.0]);
        assert_eq!(vp.local_to_screen(local), [250.0, 320.0]);

        let fb = vp.screen_to_framebuffer([250.0, 320.0]);
        assert_eq!(fb, [225.0, 180.0]);
        assert_eq!(vp.framebuffer_to_screen(fb), [250.0, 320.0]);
        assert_eq!(vp.framebuffer_size(), [1200, 900]);
    }

    #[test]
    fn cross_viewport_conversion_and_hit_testing() {
        let mut reg = ViewportRegistry::new([0.0, 0.0], [1280.0, 720.0], 1.0);
        let sec = reg.create_secondary_viewport(
            [1000.0, 100.0],
            [400.0, 300.0],
            "Inspector",
            ViewportFlags::NO_DECORATION,
        );

        // Local (50, 40) in secondary is screen (1050, 140), which is local (1050, 140) in main.
        let in_main = reg
            .convert_between_viewports(sec, ViewportId::MAIN, [50.0, 40.0])
            .expect("conversion succeeds");
        assert_eq!(in_main, [1050.0, 140.0]);

        // Hit-test favors secondary over overlapping main.
        assert_eq!(reg.viewport_at_screen_point([1100.0, 200.0]), Some(sec));
        assert_eq!(
            reg.viewport_at_screen_point([100.0, 100.0]),
            Some(ViewportId::MAIN)
        );
        assert_eq!(reg.viewport_at_screen_point([-50.0, -50.0]), None);

        // Minimized secondary should be skipped during hit-testing.
        reg.set_viewport_minimized(sec, true);
        assert_eq!(
            reg.viewport_at_screen_point([1100.0, 200.0]),
            Some(ViewportId::MAIN)
        );
    }

    #[test]
    fn monitor_lookup_and_dpi_tracking() {
        let mut reg = ViewportRegistry::new([100.0, 100.0], [1280.0, 720.0], 1.0);
        reg.set_monitors(dual_monitors());

        assert_eq!(reg.dpi_scale_for_point([500.0, 500.0]), 1.0);
        assert_eq!(reg.dpi_scale_for_point([2200.0, 400.0]), 2.0);
        // Out-of-bounds point resolves to nearest monitor (Secondary).
        assert_eq!(reg.monitor_for_point([9999.0, 100.0]).unwrap().id, 1);

        let clamped = reg.clamp_pos_to_nearest_monitor([4400.0, 1300.0], [400.0, 300.0]);
        assert_eq!(clamped, [4080.0, 1100.0]);
    }

    #[test]
    fn auto_detach_and_reattach_state_machine() {
        let mut reg = ViewportRegistry::new([0.0, 0.0], [1280.0, 720.0], 1.0);
        reg.set_monitors(dual_monitors());

        // Frame 1: window fully inside main stays attached.
        reg.begin_frame();
        let st = reg.update_window(7, "Console", [100.0, 100.0], [300.0, 200.0], false, false);
        assert_eq!(st, WindowAttachmentState::AttachedToMain);
        reg.end_frame();
        assert_eq!(reg.secondary_count(), 0);
        assert!(reg.drain_commands().is_empty());

        // Frame 2: drag window outside main viewport -> pending detach -> detached on end_frame.
        reg.begin_frame();
        let st = reg.update_window(7, "Console", [2100.0, 200.0], [300.0, 200.0], true, false);
        assert!(matches!(st, WindowAttachmentState::PendingDetach { .. }));
        reg.end_frame();

        let detached_state = reg.window_state(7).unwrap();
        assert!(detached_state.is_detached());
        let vp_id = detached_state.viewport_id();
        assert_ne!(vp_id, ViewportId::MAIN);
        assert_eq!(reg.secondary_count(), 1);
        assert_eq!(reg.get(vp_id).unwrap().dpi_scale, 2.0);

        let cmds = reg.drain_commands();
        assert_eq!(cmds.len(), 1);
        assert!(matches!(
            &cmds[0],
            ViewportPlatformCommand::CreateWindow { id, dpi_scale, title, .. }
            if *id == vp_id && *dpi_scale == 2.0 && title == "Console"
        ));

        // Frame 3: move inside main border within hysteresis margin -> stays detached.
        reg.begin_frame();
        let st = reg.update_window(7, "Console", [4.0, 100.0], [300.0, 200.0], false, false);
        assert_eq!(st, WindowAttachmentState::Detached { viewport_id: vp_id });
        reg.end_frame();
        assert_eq!(reg.secondary_count(), 1);
        let _ = reg.drain_commands();

        // Frame 4: move well inside main viewport -> pending reattach -> destroyed on end_frame.
        reg.begin_frame();
        let st = reg.update_window(7, "Console", [200.0, 200.0], [300.0, 200.0], false, false);
        assert_eq!(
            st,
            WindowAttachmentState::PendingReattach {
                viewport_id: vp_id
            }
        );
        reg.end_frame();

        assert_eq!(reg.window_state(7), Some(WindowAttachmentState::AttachedToMain));
        assert_eq!(reg.secondary_count(), 0);
        let cmds = reg.drain_commands();
        assert!(cmds.contains(&ViewportPlatformCommand::DestroyWindow { id: vp_id }));
    }

    #[test]
    fn transition_only_when_released_policy() {
        let mut reg = ViewportRegistry::new([0.0, 0.0], [1280.0, 720.0], 1.0);
        reg.policy.transition_only_when_released = true;

        reg.begin_frame();
        let st = reg.update_window(1, "Inspector", [1500.0, 50.0], [300.0, 200.0], true, false);
        assert_eq!(st, WindowAttachmentState::AttachedToMain);
        reg.end_frame();
        assert_eq!(reg.secondary_count(), 0);

        // Once drag ends, detach triggers.
        reg.begin_frame();
        let st = reg.update_window(1, "Inspector", [1500.0, 50.0], [300.0, 200.0], false, false);
        assert!(matches!(st, WindowAttachmentState::PendingDetach { .. }));
        reg.end_frame();
        assert_eq!(reg.secondary_count(), 1);
    }

    #[test]
    fn stale_secondary_viewport_gc_and_close_requests() {
        let mut reg = ViewportRegistry::new([0.0, 0.0], [1280.0, 720.0], 1.0);
        reg.policy.destroy_unused_after_frames = 1;

        reg.begin_frame();
        reg.update_window(9, "Metrics", [1400.0, 100.0], [250.0, 200.0], false, false);
        reg.end_frame();
        let vp_id = reg.window_viewport_id(9);
        assert_ne!(vp_id, ViewportId::MAIN);

        assert!(reg.request_viewport_close(vp_id));
        assert_eq!(reg.take_close_requests(), vec![9]);

        // Advance two frames without touching window 9 -> stale viewport GC'd.
        reg.begin_frame();
        reg.end_frame();
        assert_eq!(reg.secondary_count(), 1);

        reg.begin_frame();
        reg.end_frame();
        assert_eq!(reg.secondary_count(), 0);
        assert_eq!(reg.window_state(9), Some(WindowAttachmentState::AttachedToMain));
    }

    #[test]
    fn cannot_destroy_main_viewport() {
        let mut reg = ViewportRegistry::new([0.0, 0.0], [1280.0, 720.0], 1.0);
        assert!(!reg.destroy_viewport(ViewportId::MAIN));
        assert_eq!(reg.viewport_count(), 1);
    }
}
