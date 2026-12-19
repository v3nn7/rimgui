// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Viewport, monitor, and DPI metadata matching Dear ImGui's `ImGuiViewport`,
//! `ImGuiViewportFlags_`, and `ImGuiPlatformMonitor`.
//!
//! Pure safe Rust with zero external dependencies and zero raw pointers.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::internal::Io;
use crate::types::{Id, Rect, Vec2, WindowIdx};

/// Standard reference DPI corresponding to a `1.0` scale factor (96 DPI).
pub const DEFAULT_DPI: f32 = 96.0;

/// Default ID assigned to the main viewport, matching Dear ImGui's
/// `IMGUI_VIEWPORT_DEFAULT_ID` (`0x11111111`).
pub const MAIN_VIEWPORT_ID: Id = Id(0x1111_1111);

// ---------------------------------------------------------------------------
// ViewportFlags (ImGuiViewportFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Flags describing a viewport's platform window role and behavior,
    /// matching Dear ImGui's `ImGuiViewportFlags_`.
    pub struct ViewportFlags(u32) {
        const NONE = 0;
        /// Represented by a platform window created/managed by the backend.
        const IS_PLATFORM_WINDOW = 1 << 0;
        /// Represented by a platform monitor (unused/reserved in standard ImGui).
        const IS_PLATFORM_MONITOR = 1 << 1;
        /// Platform window was created by the application rather than the backend.
        const OWNED_BY_APP = 1 << 2;
        /// Platform window should have no decorations (title bar, borders, etc.).
        const NO_DECORATION = 1 << 3;
        /// Platform window should not show an icon in the OS taskbar.
        const NO_TASK_BAR_ICON = 1 << 4;
        /// Platform window should not take focus when first appearing.
        const NO_FOCUS_ON_APPEARING = 1 << 5;
        /// Platform window should not take focus when clicked.
        const NO_FOCUS_ON_CLICK = 1 << 6;
        /// Platform window ignores mouse and keyboard input (click-through).
        const NO_INPUTS = 1 << 7;
        /// Backend renderer should skip clearing this viewport's framebuffer.
        const NO_RENDERER_CLEAR = 1 << 8;
        /// Prevent merging this viewport into the main viewport.
        const NO_AUTO_MERGE = 1 << 9;
        /// Keep this platform window above normal windows.
        const TOP_MOST = 1 << 10;
        /// Viewport can host other Dear ImGui windows.
        const CAN_HOST_OTHER_WINDOWS = 1 << 11;
        /// Platform window is currently minimized.
        const IS_MINIMIZED = 1 << 12;
        /// Platform window currently has OS focus.
        const IS_FOCUSED = 1 << 13;
    }
}

// ---------------------------------------------------------------------------
// PlatformMonitor (ImGuiPlatformMonitor)
// ---------------------------------------------------------------------------

/// Metadata describing a physical or virtual display monitor, matching Dear
/// ImGui's `ImGuiPlatformMonitor`.
///
/// The raw `void* PlatformHandle` is represented safely as an opaque `u64`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlatformMonitor {
    /// Top-left position of the full monitor display area.
    pub main_pos: Vec2,
    /// Size of the full monitor display area.
    pub main_size: Vec2,
    /// Top-left position of the usable work area (excluding OS taskbars/docks).
    pub work_pos: Vec2,
    /// Size of the usable work area (excluding OS taskbars/docks).
    pub work_size: Vec2,
    /// Monitor DPI scale factor (`1.0` = 96 DPI).
    pub dpi_scale: f32,
    /// Opaque backend-defined monitor handle (`0` when unset).
    pub platform_handle: u64,
}

impl Default for PlatformMonitor {
    #[inline]
    fn default() -> Self {
        Self {
            main_pos: Vec2::ZERO,
            main_size: Vec2::ZERO,
            work_pos: Vec2::ZERO,
            work_size: Vec2::ZERO,
            dpi_scale: 1.0,
            platform_handle: 0,
        }
    }
}

impl PlatformMonitor {
    /// Creates a monitor whose work area initially equals its full main area
    /// with a default DPI scale of `1.0` (96 DPI).
    #[inline]
    pub const fn new(main_pos: Vec2, main_size: Vec2) -> Self {
        Self {
            main_pos,
            main_size,
            work_pos: main_pos,
            work_size: main_size,
            dpi_scale: 1.0,
            platform_handle: 0,
        }
    }

    /// Sets the monitor's usable work area (excluding taskbars/menu bars).
    #[inline]
    pub const fn with_work_area(mut self, work_pos: Vec2, work_size: Vec2) -> Self {
        self.work_pos = work_pos;
        self.work_size = work_size;
        self
    }

    /// Sets the monitor's DPI scale factor, sanitizing non-positive or non-finite values to `1.0`.
    #[inline]
    pub fn with_dpi_scale(mut self, dpi_scale: f32) -> Self {
        self.dpi_scale = sanitize_dpi_scale(dpi_scale);
        self
    }

    /// Attaches an opaque backend monitor handle.
    #[inline]
    pub const fn with_platform_handle(mut self, handle: u64) -> Self {
        self.platform_handle = handle;
        self
    }

    /// Returns the full monitor rectangle.
    #[inline]
    pub fn main_rect(&self) -> Rect {
        Rect::from_pos_size(self.main_pos, self.main_size)
    }

    /// Returns the usable work area rectangle.
    #[inline]
    pub fn work_rect(&self) -> Rect {
        Rect::from_pos_size(self.work_pos, self.work_size)
    }

    /// Returns the center point of the full monitor area.
    #[inline]
    pub fn main_center(&self) -> Vec2 {
        Vec2::new(
            self.main_pos.x + self.main_size.x * 0.5,
            self.main_pos.y + self.main_size.y * 0.5,
        )
    }

    /// Returns the center point of the usable work area.
    #[inline]
    pub fn work_center(&self) -> Vec2 {
        Vec2::new(
            self.work_pos.x + self.work_size.x * 0.5,
            self.work_pos.y + self.work_size.y * 0.5,
        )
    }

    /// Returns the effective DPI value (`dpi_scale * 96.0`), falling back to `96.0` if invalid.
    #[inline]
    pub fn effective_dpi(&self) -> f32 {
        scale_to_dpi(self.dpi_scale)
    }

    /// Returns `true` if the monitor has strictly positive finite dimensions and DPI scale.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.main_size.x > 0.0
            && self.main_size.y > 0.0
            && self.main_size.x.is_finite()
            && self.main_size.y.is_finite()
            && self.dpi_scale > 0.0
            && self.dpi_scale.is_finite()
    }

    /// Returns `true` if `pos` lies inside the monitor's main area (half-open bounds).
    #[inline]
    pub fn contains_point(&self, pos: Vec2) -> bool {
        self.main_rect().contains(pos)
    }

    /// Clamps a window top-left position so a window of `window_size` fits inside
    /// the monitor's work area. If the window is larger than the work area on an
    /// axis, the work area's minimum edge wins.
    #[inline]
    pub fn clamp_window_pos(&self, pos: Vec2, window_size: Vec2) -> Vec2 {
        let max_pos = Vec2::new(
            self.work_pos.x + (self.work_size.x - window_size.x).max(0.0),
            self.work_pos.y + (self.work_size.y - window_size.y).max(0.0),
        );
        pos.clamp(self.work_pos, max_pos)
    }
}

// ---------------------------------------------------------------------------
// Viewport (ImGuiViewport + ImGuiViewportP metadata)
// ---------------------------------------------------------------------------

/// Represents a platform window or the main viewport, matching Dear ImGui's
/// `ImGuiViewport` along with safe Rust equivalents of key `ImGuiViewportP`
/// work-area inset fields.
///
/// Raw pointers (`ImGuiWindow*`, `void* PlatformHandle`) are replaced by
/// [`WindowIdx`] and opaque `u64` handles.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Viewport {
    /// Unique identifier for this viewport ([`MAIN_VIEWPORT_ID`] for the main viewport).
    pub id: Id,
    /// Role and behavior flags for this viewport.
    pub flags: ViewportFlags,
    /// Main area: top-left position of the viewport in desktop coordinates.
    pub pos: Vec2,
    /// Main area: size of the viewport in logical units.
    pub size: Vec2,
    /// Density scale mapping logical units to framebuffer pixels.
    pub framebuffer_scale: Vec2,
    /// Work area: top-left position excluding taskbars, menu bars, and status bars.
    pub work_pos: Vec2,
    /// Work area: size excluding taskbars, menu bars, and status bars.
    pub work_size: Vec2,
    /// Inward top-left inset accumulated while building the frame's work area
    /// (safe equivalent of `ImGuiViewportP::BuildWorkInsetMin`).
    pub build_work_inset_min: Vec2,
    /// Inward bottom-right inset accumulated while building the frame's work area
    /// (safe equivalent of `ImGuiViewportP::BuildWorkInsetMax`).
    pub build_work_inset_max: Vec2,
    /// DPI scale factor (`1.0` = 96 DPI).
    pub dpi_scale: f32,
    /// Identifier of the parent viewport, or [`Id::INVALID`] for a root/main viewport.
    pub parent_viewport_id: Id,
    /// Optional host window index in `Context::windows` (`WindowIdx::INVALID` if none).
    pub window_idx: WindowIdx,
    /// Index into the platform monitor list (`-1` if unset/unknown).
    pub platform_monitor: i32,
    /// Opaque backend handle for the underlying platform window (`0` if none).
    pub platform_handle: u64,
    /// Whether the backend has created the platform window.
    pub platform_window_created: bool,
    /// Backend request flag indicating the window position was changed by ImGui.
    pub platform_request_move: bool,
    /// Backend request flag indicating the window size was changed by ImGui.
    pub platform_request_resize: bool,
    /// Backend request flag indicating the user requested closing the window.
    pub platform_request_close: bool,
    /// Frame number during which this viewport was last active (`-1` if never).
    pub last_frame_active: i32,
}

impl Default for Viewport {
    #[inline]
    fn default() -> Self {
        Self {
            id: MAIN_VIEWPORT_ID,
            flags: ViewportFlags::NONE,
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            framebuffer_scale: Vec2::ONE,
            work_pos: Vec2::ZERO,
            work_size: Vec2::ZERO,
            build_work_inset_min: Vec2::ZERO,
            build_work_inset_max: Vec2::ZERO,
            dpi_scale: 1.0,
            parent_viewport_id: Id::INVALID,
            window_idx: WindowIdx::INVALID,
            platform_monitor: -1,
            platform_handle: 0,
            platform_window_created: false,
            platform_request_move: false,
            platform_request_resize: false,
            platform_request_close: false,
            last_frame_active: -1,
        }
    }
}

impl Viewport {
    /// Creates a new viewport with `work_pos = pos`, `work_size = size`,
    /// `framebuffer_scale = Vec2::ONE`, and `dpi_scale = 1.0`.
    #[inline]
    pub const fn new(id: Id, pos: Vec2, size: Vec2) -> Self {
        Self {
            id,
            flags: ViewportFlags::NONE,
            pos,
            size,
            framebuffer_scale: Vec2::ONE,
            work_pos: pos,
            work_size: size,
            build_work_inset_min: Vec2::ZERO,
            build_work_inset_max: Vec2::ZERO,
            dpi_scale: 1.0,
            parent_viewport_id: Id::INVALID,
            window_idx: WindowIdx::INVALID,
            platform_monitor: -1,
            platform_handle: 0,
            platform_window_created: false,
            platform_request_move: false,
            platform_request_resize: false,
            platform_request_close: false,
            last_frame_active: -1,
        }
    }

    /// Creates the default main viewport covering `[0, 0]..display_size`.
    #[inline]
    pub fn main_viewport(display_size: Vec2, framebuffer_scale: Vec2) -> Self {
        let mut vp = Self::new(MAIN_VIEWPORT_ID, Vec2::ZERO, display_size.max(Vec2::ZERO));
        vp.flags = ViewportFlags::OWNED_BY_APP | ViewportFlags::CAN_HOST_OTHER_WINDOWS;
        vp.framebuffer_scale = sanitize_framebuffer_scale(framebuffer_scale);
        vp
    }

    /// Builds a main viewport snapshot from an [`Io`] struct.
    #[inline]
    pub fn from_io(io: &Io) -> Self {
        Self::main_viewport(io.display_size, io.display_framebuffer_scale)
    }

    /// Updates size, framebuffer scale, and DPI scale from host IO state while
    /// preserving any accumulated work-area insets and refreshing `work_pos` /
    /// `work_size`.
    #[inline]
    pub fn sync_from_io(&mut self, display_size: Vec2, framebuffer_scale: Vec2, dpi_scale: f32) {
        self.size = display_size.max(Vec2::ZERO);
        self.framebuffer_scale = sanitize_framebuffer_scale(framebuffer_scale);
        self.dpi_scale = sanitize_dpi_scale(dpi_scale);
        self.update_work_rect();
    }

    /// Returns the center of the main viewport area (`ImGuiViewport::GetCenter`).
    #[inline]
    pub fn center(&self) -> Vec2 {
        Vec2::new(
            self.pos.x + self.size.x * 0.5,
            self.pos.y + self.size.y * 0.5,
        )
    }

    /// Returns the center of the usable work area (`ImGuiViewport::GetWorkCenter`).
    #[inline]
    pub fn work_center(&self) -> Vec2 {
        Vec2::new(
            self.work_pos.x + self.work_size.x * 0.5,
            self.work_pos.y + self.work_size.y * 0.5,
        )
    }

    /// Returns the full viewport rectangle (`ImGuiViewportP::GetMainRect`).
    #[inline]
    pub fn main_rect(&self) -> Rect {
        Rect::from_pos_size(self.pos, self.size)
    }

    /// Returns the usable work area rectangle (`ImGuiViewportP::GetWorkRect`).
    #[inline]
    pub fn work_rect(&self) -> Rect {
        Rect::from_pos_size(self.work_pos, self.work_size)
    }

    /// Returns the work rectangle computed from `pos`, `size`, and the current
    /// `build_work_inset_min` / `build_work_inset_max` values
    /// (`ImGuiViewportP::GetBuildWorkRect`).
    #[inline]
    pub fn build_work_rect(&self) -> Rect {
        let pos = self.calc_work_rect_pos(self.build_work_inset_min);
        let size = self.calc_work_rect_size(self.build_work_inset_min, self.build_work_inset_max);
        Rect::from_pos_size(pos, size)
    }

    /// Computes a work-area top-left position for a given inward top-left inset
    /// (`ImGuiViewportP::CalcWorkRectPos`).
    #[inline]
    pub fn calc_work_rect_pos(&self, inset_min: Vec2) -> Vec2 {
        self.pos + inset_min
    }

    /// Computes a work-area size for given inward top-left (`inset_min`) and
    /// bottom-right (`inset_max`) insets, clamped to `Vec2::ZERO`.
    ///
    /// Matches Dear ImGui's `ImGuiViewportP::CalcWorkRectSize` using non-negative
    /// inward insets on both sides.
    #[inline]
    pub fn calc_work_rect_size(&self, inset_min: Vec2, inset_max: Vec2) -> Vec2 {
        (self.size - inset_min - inset_max).max(Vec2::ZERO)
    }

    /// Recomputes `work_pos` and `work_size` from `pos`, `size`, and the
    /// current build work insets (`ImGuiViewportP::UpdateWorkRect`).
    #[inline]
    pub fn update_work_rect(&mut self) {
        self.work_pos = self.calc_work_rect_pos(self.build_work_inset_min);
        self.work_size =
            self.calc_work_rect_size(self.build_work_inset_min, self.build_work_inset_max);
    }

    /// Resets both work-area insets to zero and restores `work_pos = pos`,
    /// `work_size = size`.
    #[inline]
    pub fn reset_work_insets(&mut self) {
        self.build_work_inset_min = Vec2::ZERO;
        self.build_work_inset_max = Vec2::ZERO;
        self.update_work_rect();
    }

    /// Replaces the work-area inward insets and immediately updates `work_pos` / `work_size`.
    #[inline]
    pub fn set_work_insets(&mut self, inset_min: Vec2, inset_max: Vec2) {
        self.build_work_inset_min = inset_min;
        self.build_work_inset_max = inset_max;
        self.update_work_rect();
    }

    /// Accumulates additional inward work-area insets (for example, main menu
    /// bars or status bars) and immediately updates `work_pos` / `work_size`.
    #[inline]
    pub fn add_work_inset(&mut self, inset_min: Vec2, inset_max: Vec2) {
        self.build_work_inset_min += inset_min;
        self.build_work_inset_max += inset_max;
        self.update_work_rect();
    }

    /// Updates `pos` and `size` and recalculates `work_pos` / `work_size` from
    /// the current insets.
    #[inline]
    pub fn set_main_rect(&mut self, pos: Vec2, size: Vec2) {
        self.pos = pos;
        self.size = size.max(Vec2::ZERO);
        self.update_work_rect();
    }

    /// Explicitly sets `work_pos` and `work_size` and synchronizes
    /// `build_work_inset_min` / `build_work_inset_max` so subsequent
    /// [`Self::build_work_rect`] calls agree.
    #[inline]
    pub fn set_work_rect(&mut self, pos: Vec2, size: Vec2) {
        let clamped_size = size.max(Vec2::ZERO);
        self.work_pos = pos;
        self.work_size = clamped_size;
        self.build_work_inset_min = pos - self.pos;
        self.build_work_inset_max = (self.pos + self.size) - (pos + clamped_size);
    }

    /// Applies monitor index and sanitized DPI metadata from a [`PlatformMonitor`].
    #[inline]
    pub fn apply_monitor(&mut self, monitor_idx: i32, monitor: &PlatformMonitor) {
        self.platform_monitor = monitor_idx;
        self.dpi_scale = sanitize_dpi_scale(monitor.dpi_scale);
    }

    /// Returns the viewport's main size converted to physical framebuffer pixels.
    #[inline]
    pub fn to_physical_size(&self) -> Vec2 {
        logical_to_physical_size(self.size, self.framebuffer_scale)
    }

    /// Returns the viewport's main rect converted to physical framebuffer pixels.
    #[inline]
    pub fn to_physical_rect(&self) -> Rect {
        logical_to_physical_rect(self.main_rect(), self.framebuffer_scale)
    }

    /// Returns the viewport's work rect converted to physical framebuffer pixels.
    #[inline]
    pub fn work_to_physical_rect(&self) -> Rect {
        logical_to_physical_rect(self.work_rect(), self.framebuffer_scale)
    }

    /// Returns `true` if this is the main viewport.
    #[inline]
    pub const fn is_main(&self) -> bool {
        self.id.0 == MAIN_VIEWPORT_ID.0
    }

    /// Returns `true` if this viewport is backed by a platform window.
    #[inline]
    pub const fn is_platform_window(&self) -> bool {
        self.flags.contains(ViewportFlags::IS_PLATFORM_WINDOW)
    }

    /// Returns `true` if this viewport is currently minimized.
    #[inline]
    pub const fn is_minimized(&self) -> bool {
        self.flags.contains(ViewportFlags::IS_MINIMIZED)
    }

    /// Returns `true` if this viewport currently has platform focus.
    #[inline]
    pub const fn is_focused(&self) -> bool {
        self.flags.contains(ViewportFlags::IS_FOCUSED)
    }

    /// Returns `true` if the viewport has strictly positive logical dimensions.
    #[inline]
    pub fn has_valid_size(&self) -> bool {
        self.size.x > 0.0 && self.size.y > 0.0
    }

    /// Clears all pending backend move/resize/close request flags.
    #[inline]
    pub fn clear_platform_requests(&mut self) {
        self.platform_request_move = false;
        self.platform_request_resize = false;
        self.platform_request_close = false;
    }

    /// Clamps `pos` to lie within `[work_pos, work_pos + work_size]`.
    #[inline]
    pub fn clamp_point_to_work_area(&self, pos: Vec2) -> Vec2 {
        pos.clamp(self.work_pos, self.work_pos + self.work_size)
    }

    /// Translates `rect` minimally so it fits within `work_rect`. If `rect` is
    /// larger than `work_rect` on an axis, `rect.min` is aligned to `work_pos`.
    #[inline]
    pub fn clamp_rect_to_work_area(&self, rect: Rect) -> Rect {
        let size = rect.size();
        let max_min = Vec2::new(
            self.work_pos.x + (self.work_size.x - size.x).max(0.0),
            self.work_pos.y + (self.work_size.y - size.y).max(0.0),
        );
        let min = rect.min.clamp(self.work_pos, max_min);
        Rect::from_pos_size(min, size)
    }
}

// ---------------------------------------------------------------------------
// DPI & framebuffer scale helpers
// ---------------------------------------------------------------------------

/// Sanitizes a scalar DPI scale factor, replacing non-positive, NaN, or
/// infinite values with `1.0`.
#[inline]
pub fn sanitize_dpi_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Sanitizes a per-axis framebuffer scale factor, replacing invalid components
/// with `1.0`.
#[inline]
pub fn sanitize_framebuffer_scale(scale: Vec2) -> Vec2 {
    Vec2::new(sanitize_dpi_scale(scale.x), sanitize_dpi_scale(scale.y))
}

/// Converts a DPI value (e.g. `144.0`) to a scale factor relative to [`DEFAULT_DPI`] (`1.5`).
/// Invalid values (`<= 0.0`, NaN, infinite) return `1.0`.
#[inline]
pub fn dpi_to_scale(dpi: f32) -> f32 {
    if dpi.is_finite() && dpi > 0.0 {
        dpi / DEFAULT_DPI
    } else {
        1.0
    }
}

/// Converts a scale factor (e.g. `1.5`) to DPI (`144.0`).
/// Invalid values (`<= 0.0`, NaN, infinite) return [`DEFAULT_DPI`].
#[inline]
pub fn scale_to_dpi(scale: f32) -> f32 {
    sanitize_dpi_scale(scale) * DEFAULT_DPI
}

/// Converts a logical position to physical framebuffer coordinates.
#[inline]
pub fn logical_to_physical_pos(logical: Vec2, scale: Vec2) -> Vec2 {
    logical * sanitize_framebuffer_scale(scale)
}

/// Converts a physical framebuffer position back to logical coordinates.
#[inline]
pub fn physical_to_logical_pos(physical: Vec2, scale: Vec2) -> Vec2 {
    physical / sanitize_framebuffer_scale(scale)
}

/// Converts a logical size to physical framebuffer pixels.
#[inline]
pub fn logical_to_physical_size(logical: Vec2, scale: Vec2) -> Vec2 {
    logical * sanitize_framebuffer_scale(scale)
}

/// Converts a physical framebuffer size back to logical units.
#[inline]
pub fn physical_to_logical_size(physical: Vec2, scale: Vec2) -> Vec2 {
    physical / sanitize_framebuffer_scale(scale)
}

/// Converts a logical rectangle to physical framebuffer coordinates.
#[inline]
pub fn logical_to_physical_rect(rect: Rect, scale: Vec2) -> Rect {
    let s = sanitize_framebuffer_scale(scale);
    Rect::new(rect.min * s, rect.max * s)
}

/// Converts a physical framebuffer rectangle back to logical coordinates.
#[inline]
pub fn physical_to_logical_rect(rect: Rect, scale: Vec2) -> Rect {
    let s = sanitize_framebuffer_scale(scale);
    Rect::new(rect.min / s, rect.max / s)
}

// ---------------------------------------------------------------------------
// Monitor lookup helpers (zero allocations)
// ---------------------------------------------------------------------------

/// Returns the index of the first valid monitor whose main area contains `pos`.
pub fn find_monitor_for_point(monitors: &[PlatformMonitor], pos: Vec2) -> Option<usize> {
    monitors
        .iter()
        .enumerate()
        .find(|(_, m)| m.is_valid() && m.contains_point(pos))
        .map(|(idx, _)| idx)
}

/// Returns the index of the valid monitor containing `pos`, or the valid
/// monitor closest to `pos` by squared distance to its main rectangle.
pub fn find_nearest_monitor(monitors: &[PlatformMonitor], pos: Vec2) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    let mut best_dist_sqr = f32::INFINITY;

    for (idx, monitor) in monitors.iter().enumerate() {
        if !monitor.is_valid() {
            continue;
        }
        let rect = monitor.main_rect();
        if rect.contains(pos) {
            return Some(idx);
        }
        let closest = pos.clamp(rect.min, rect.max);
        let dist_sqr = (pos - closest).length_sqr();
        if dist_sqr < best_dist_sqr {
            best_dist_sqr = dist_sqr;
            best_idx = Some(idx);
        }
    }

    best_idx
}

/// Returns the index of the valid monitor with the largest overlap area with
/// `rect`. If no monitor overlaps `rect`, falls back to the valid monitor
/// nearest to `rect.center()`.
pub fn find_monitor_for_rect(monitors: &[PlatformMonitor], rect: Rect) -> Option<usize> {
    if monitors.is_empty() {
        return None;
    }

    let mut best_overlap_idx: Option<usize> = None;
    let mut best_overlap_area = 0.0f32;

    for (idx, monitor) in monitors.iter().enumerate() {
        if !monitor.is_valid() {
            continue;
        }
        let clipped = monitor.main_rect().clip_with(rect);
        if !clipped.is_empty() {
            let area = clipped.area();
            if area > best_overlap_area {
                best_overlap_area = area;
                best_overlap_idx = Some(idx);
            }
        }
    }

    if best_overlap_idx.is_some() {
        return best_overlap_idx;
    }

    find_nearest_monitor(monitors, rect.center())
}

/// Returns the sanitized DPI scale of the monitor best matching `rect`, or
/// `sanitize_dpi_scale(fallback)` when no valid monitor is available.
#[inline]
pub fn dpi_scale_for_rect(monitors: &[PlatformMonitor], rect: Rect, fallback: f32) -> f32 {
    match find_monitor_for_rect(monitors, rect) {
        Some(idx) => sanitize_dpi_scale(monitors[idx].dpi_scale),
        None => sanitize_dpi_scale(fallback),
    }
}

/// Computes the union bounding box of all valid monitors' main rectangles.
/// Returns `None` if `monitors` contains no valid monitors.
pub fn virtual_desktop_bounds(monitors: &[PlatformMonitor]) -> Option<Rect> {
    let mut iter = monitors.iter().filter(|m| m.is_valid());
    let first = iter.next()?;
    let mut bounds = first.main_rect();
    for monitor in iter {
        bounds.add_rect(monitor.main_rect());
    }
    Some(bounds)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_flags_bit_positions_and_ops() {
        assert_eq!(ViewportFlags::NONE.bits(), 0);
        assert_eq!(ViewportFlags::IS_PLATFORM_WINDOW.bits(), 1 << 0);
        assert_eq!(ViewportFlags::IS_PLATFORM_MONITOR.bits(), 1 << 1);
        assert_eq!(ViewportFlags::OWNED_BY_APP.bits(), 1 << 2);
        assert_eq!(ViewportFlags::NO_DECORATION.bits(), 1 << 3);
        assert_eq!(ViewportFlags::NO_TASK_BAR_ICON.bits(), 1 << 4);
        assert_eq!(ViewportFlags::NO_FOCUS_ON_APPEARING.bits(), 1 << 5);
        assert_eq!(ViewportFlags::NO_FOCUS_ON_CLICK.bits(), 1 << 6);
        assert_eq!(ViewportFlags::NO_INPUTS.bits(), 1 << 7);
        assert_eq!(ViewportFlags::NO_RENDERER_CLEAR.bits(), 1 << 8);
        assert_eq!(ViewportFlags::NO_AUTO_MERGE.bits(), 1 << 9);
        assert_eq!(ViewportFlags::TOP_MOST.bits(), 1 << 10);
        assert_eq!(ViewportFlags::CAN_HOST_OTHER_WINDOWS.bits(), 1 << 11);
        assert_eq!(ViewportFlags::IS_MINIMIZED.bits(), 1 << 12);
        assert_eq!(ViewportFlags::IS_FOCUSED.bits(), 1 << 13);

        let mut flags = ViewportFlags::IS_PLATFORM_WINDOW | ViewportFlags::TOP_MOST;
        assert!(flags.contains(ViewportFlags::IS_PLATFORM_WINDOW));
        assert!(flags.contains(ViewportFlags::TOP_MOST));
        assert!(!flags.contains(ViewportFlags::IS_MINIMIZED));

        flags.set(ViewportFlags::IS_FOCUSED, true);
        assert!(flags.intersects(ViewportFlags::IS_FOCUSED));
        flags.remove(ViewportFlags::TOP_MOST);
        assert!(!flags.contains(ViewportFlags::TOP_MOST));
    }

    #[test]
    fn viewport_main_and_work_geometry() {
        let mut vp = Viewport::new(MAIN_VIEWPORT_ID, Vec2::new(100.0, 50.0), Vec2::new(1280.0, 720.0));
        assert!(vp.is_main());
        assert!(vp.has_valid_size());
        assert_eq!(vp.center(), Vec2::new(740.0, 410.0));
        assert_eq!(vp.work_center(), Vec2::new(740.0, 410.0));
        assert_eq!(vp.main_rect(), Rect::from_coords(100.0, 50.0, 1380.0, 770.0));
        assert_eq!(vp.work_rect(), vp.main_rect());

        // Add menu bar (24px top), taskbar (40px bottom), left dock (60px), right dock (20px)
        vp.add_work_inset(Vec2::new(60.0, 24.0), Vec2::new(20.0, 40.0));
        assert_eq!(vp.work_pos, Vec2::new(160.0, 74.0));
        assert_eq!(vp.work_size, Vec2::new(1200.0, 656.0));
        assert_eq!(vp.work_center(), Vec2::new(760.0, 402.0));
        assert_eq!(vp.build_work_rect(), vp.work_rect());
        assert!(vp.main_rect().contains_rect(vp.work_rect()));

        // Oversized insets clamp work size to zero rather than negative
        vp.set_work_insets(Vec2::new(900.0, 500.0), Vec2::new(900.0, 500.0));
        assert_eq!(vp.work_size, Vec2::ZERO);

        vp.reset_work_insets();
        assert_eq!(vp.work_pos, vp.pos);
        assert_eq!(vp.work_size, vp.size);
    }

    #[test]
    fn viewport_set_work_rect_roundtrips_insets() {
        let mut vp = Viewport::new(Id(42), Vec2::new(10.0, 20.0), Vec2::new(800.0, 600.0));
        vp.set_work_rect(Vec2::new(30.0, 50.0), Vec2::new(740.0, 520.0));
        assert_eq!(vp.build_work_inset_min, Vec2::new(20.0, 30.0));
        assert_eq!(vp.build_work_inset_max, Vec2::new(40.0, 50.0));
        assert_eq!(vp.build_work_rect(), vp.work_rect());
    }

    #[test]
    fn viewport_sync_from_io_and_requests() {
        let mut io = Io::new();
        io.display_size = Vec2::new(1920.0, 1080.0);
        io.display_framebuffer_scale = Vec2::splat(2.0);

        let mut vp = Viewport::from_io(&io);
        assert!(vp.is_main());
        assert!(vp.flags.contains(ViewportFlags::OWNED_BY_APP));
        assert!(vp.flags.contains(ViewportFlags::CAN_HOST_OTHER_WINDOWS));
        assert_eq!(vp.to_physical_size(), Vec2::new(3840.0, 2160.0));

        vp.add_work_inset(Vec2::new(0.0, 20.0), Vec2::new(0.0, 48.0));
        vp.sync_from_io(Vec2::new(1600.0, 900.0), Vec2::new(0.0, -1.0), f32::NAN);
        assert_eq!(vp.size, Vec2::new(1600.0, 900.0));
        assert_eq!(vp.framebuffer_scale, Vec2::ONE);
        assert_eq!(vp.dpi_scale, 1.0);
        assert_eq!(vp.work_pos, Vec2::new(0.0, 20.0));
        assert_eq!(vp.work_size, Vec2::new(1600.0, 832.0));

        vp.platform_request_move = true;
        vp.platform_request_resize = true;
        vp.platform_request_close = true;
        vp.clear_platform_requests();
        assert!(!vp.platform_request_move);
        assert!(!vp.platform_request_resize);
        assert!(!vp.platform_request_close);
    }

    #[test]
    fn viewport_clamp_rect_to_work_area() {
        let mut vp = Viewport::new(MAIN_VIEWPORT_ID, Vec2::ZERO, Vec2::new(800.0, 600.0));
        vp.set_work_insets(Vec2::new(0.0, 20.0), Vec2::new(0.0, 40.0));

        // Off the bottom-right corner
        let clamped = vp.clamp_rect_to_work_area(Rect::from_pos_size(
            Vec2::new(750.0, 520.0),
            Vec2::new(200.0, 100.0),
        ));
        assert_eq!(clamped, Rect::from_pos_size(Vec2::new(600.0, 460.0), Vec2::new(200.0, 100.0)));

        // Larger than work area aligns min to work_pos
        let oversized = vp.clamp_rect_to_work_area(Rect::from_pos_size(
            Vec2::new(-50.0, -50.0),
            Vec2::new(1000.0, 800.0),
        ));
        assert_eq!(oversized.min, vp.work_pos);
        assert_eq!(oversized.size(), Vec2::new(1000.0, 800.0));
    }

    #[test]
    fn dpi_and_scale_conversions() {
        assert_eq!(sanitize_dpi_scale(0.0), 1.0);
        assert_eq!(sanitize_dpi_scale(-2.0), 1.0);
        assert_eq!(sanitize_dpi_scale(f32::NAN), 1.0);
        assert_eq!(sanitize_dpi_scale(f32::INFINITY), 1.0);
        assert_eq!(sanitize_dpi_scale(1.5), 1.5);

        assert_eq!(dpi_to_scale(96.0), 1.0);
        assert_eq!(dpi_to_scale(144.0), 1.5);
        assert_eq!(dpi_to_scale(192.0), 2.0);
        assert_eq!(dpi_to_scale(-10.0), 1.0);
        assert_eq!(scale_to_dpi(1.25), 120.0);
        assert_eq!(scale_to_dpi(0.0), DEFAULT_DPI);

        let scale = Vec2::new(2.0, 1.5);
        let logical = Rect::from_coords(10.0, 20.0, 110.0, 120.0);
        let physical = logical_to_physical_rect(logical, scale);
        assert_eq!(physical, Rect::from_coords(20.0, 30.0, 220.0, 180.0));
        assert_eq!(physical_to_logical_rect(physical, scale), logical);
    }

    #[test]
    fn monitor_lookup_and_virtual_bounds() {
        let m0 = PlatformMonitor::new(Vec2::ZERO, Vec2::new(1920.0, 1080.0))
            .with_work_area(Vec2::ZERO, Vec2::new(1920.0, 1040.0))
            .with_dpi_scale(1.0);
        let m1 = PlatformMonitor::new(Vec2::new(1920.0, 0.0), Vec2::new(2560.0, 1440.0))
            .with_work_area(Vec2::new(1920.0, 24.0), Vec2::new(2560.0, 1416.0))
            .with_dpi_scale(1.5)
            .with_platform_handle(77);
        let invalid = PlatformMonitor::default();
        let monitors = [invalid, m0, m1];

        assert!(!monitors[0].is_valid());
        assert_eq!(monitors[2].effective_dpi(), 144.0);
        assert_eq!(monitors[2].platform_handle, 77);
        assert_eq!(monitors[1].work_center(), Vec2::new(960.0, 520.0));

        assert_eq!(find_monitor_for_point(&monitors, Vec2::new(500.0, 500.0)), Some(1));
        assert_eq!(find_monitor_for_point(&monitors, Vec2::new(1920.0, 100.0)), Some(2));
        assert_eq!(find_monitor_for_point(&monitors, Vec2::new(-100.0, 0.0)), None);
        assert_eq!(find_nearest_monitor(&monitors, Vec2::new(-100.0, 200.0)), Some(1));

        // Rect mostly on monitor 2 (index 2)
        let straddling = Rect::from_coords(1820.0, 100.0, 2420.0, 500.0);
        assert_eq!(find_monitor_for_rect(&monitors, straddling), Some(2));
        assert_eq!(dpi_scale_for_rect(&monitors, straddling, 1.0), 1.5);

        // Rect completely outside falls back to nearest monitor (m0 at index 1)
        let offscreen = Rect::from_coords(-400.0, 100.0, -200.0, 300.0);
        assert_eq!(find_monitor_for_rect(&monitors, offscreen), Some(1));

        // Apply monitor metadata to viewport
        let mut vp = Viewport::default();
        vp.apply_monitor(2, &monitors[2]);
        assert_eq!(vp.platform_monitor, 2);
        assert_eq!(vp.dpi_scale, 1.5);

        // Virtual desktop bounds exclude invalid monitor
        assert_eq!(
            virtual_desktop_bounds(&monitors),
            Some(Rect::from_coords(0.0, 0.0, 4480.0, 1440.0))
        );
        assert_eq!(virtual_desktop_bounds(&[invalid]), None);
        assert_eq!(find_monitor_for_rect(&[], offscreen), None);
        assert_eq!(dpi_scale_for_rect(&[], offscreen, 1.25), 1.25);

        // Clamp window inside monitor work area
        assert_eq!(
            m1.clamp_window_pos(Vec2::new(1900.0, 0.0), Vec2::new(300.0, 200.0)),
            Vec2::new(1920.0, 24.0)
        );
    }
}
