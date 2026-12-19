// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Host-side multi-viewport manager for detaching editor panels into
//! secondary OS windows and reattaching them back into the main viewport.
//!
//! Pure safe Rust with zero external dependencies and no global mutable state.

use crate::context::Context;
use crate::port::viewport::{MAIN_VIEWPORT_ID, Viewport, ViewportFlags};
use crate::types::{Id, Rect, Vec2};

/// Opaque identifier for a platform viewport host window.
///
/// `ViewportHostId(0)` is reserved for the main application viewport; detached
/// secondary panels receive strictly positive monotonically increasing IDs.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ViewportHostId(pub u32);

impl ViewportHostId {
    /// Identifier reserved for the main application viewport.
    pub const MAIN: Self = Self(0);

    /// Returns `true` if this identifier refers to the main viewport.
    #[inline]
    pub const fn is_main(self) -> bool {
        self.0 == 0
    }
}

/// Request queued for the platform backend to spawn a secondary OS window
/// hosting a detached panel.
#[derive(Clone, Debug, PartialEq)]
pub struct DetachedPanelRequest {
    /// Stable ImGui window identifier for the detached panel.
    pub window_name: String,
    /// OS window title shown for the detached host window.
    pub title: String,
    /// Desired initial logical size of the detached window.
    pub size: Vec2,
    /// Desired initial desktop position of the detached window.
    pub pos: Vec2,
}

/// Tracked state of a panel currently detached into its own viewport host.
#[derive(Clone, Debug, PartialEq)]
pub struct DetachedPanelState {
    /// Host window identifier assigned when the panel was detached.
    pub id: ViewportHostId,
    /// Stable ImGui window identifier for the detached panel.
    pub window_name: String,
    /// OS window title shown for the detached host window.
    pub title: String,
    /// Current logical size of the detached window.
    pub size: Vec2,
    /// Current desktop position of the detached window.
    pub pos: Vec2,
    /// Whether the detached host window is currently open.
    pub open: bool,
}

impl DetachedPanelState {
    /// Returns the detached panel's logical rectangle in desktop coordinates.
    #[inline]
    pub fn rect(&self) -> Rect {
        Rect::from_pos_size(self.pos, self.size)
    }
}

/// Tracks detached panels, queues platform spawn/close requests, and keeps
/// [`Viewport`] metadata synchronized with [`Context`] and backend geometry.
#[derive(Clone, Debug)]
pub struct ViewportManager {
    next_host_id: u32,
    main_viewport: Viewport,
    secondary_viewports: Vec<Viewport>,
    panels: Vec<DetachedPanelState>,
    pending_spawns: Vec<DetachedPanelRequest>,
    pending_closes: Vec<ViewportHostId>,
}

impl Default for ViewportManager {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ViewportManager {
    /// Creates a new manager initialized with a default main viewport and no
    /// detached panels or pending requests.
    pub fn new() -> Self {
        let mut main_viewport = Viewport::new(MAIN_VIEWPORT_ID, Vec2::ZERO, Vec2::ZERO);
        main_viewport.flags = ViewportFlags::OWNED_BY_APP | ViewportFlags::CAN_HOST_OTHER_WINDOWS;
        Self {
            next_host_id: 1,
            main_viewport,
            secondary_viewports: Vec::new(),
            panels: Vec::new(),
            pending_spawns: Vec::new(),
            pending_closes: Vec::new(),
        }
    }

    /// Detaches a panel into its own secondary viewport host and queues a
    /// spawn request for the platform backend.
    ///
    /// If a panel with the same `window_name` is already detached, its existing
    /// [`ViewportHostId`] is returned without queuing a duplicate spawn.
    pub fn detach_panel(&mut self, request: DetachedPanelRequest) -> ViewportHostId {
        if let Some(existing) = self
            .panels
            .iter()
            .find(|panel| panel.window_name == request.window_name && panel.open)
        {
            return existing.id;
        }

        let id = self.alloc_host_id();
        let size = request.size.max(Vec2::ZERO);

        let mut viewport = Viewport::new(Id(id.0), request.pos, size);
        viewport.flags = ViewportFlags::IS_PLATFORM_WINDOW | ViewportFlags::NO_AUTO_MERGE;
        viewport.parent_viewport_id = MAIN_VIEWPORT_ID;
        viewport.platform_handle = u64::from(id.0);

        self.secondary_viewports.push(viewport);
        self.panels.push(DetachedPanelState {
            id,
            window_name: request.window_name.clone(),
            title: request.title.clone(),
            size,
            pos: request.pos,
            open: true,
        });
        self.pending_spawns.push(DetachedPanelRequest {
            window_name: request.window_name,
            title: request.title,
            size,
            pos: request.pos,
        });

        id
    }

    /// Reattaches a detached panel back into the main viewport and queues a
    /// close request for its secondary OS window.
    ///
    /// Returns the closed host ID if the panel was detached, or `None` if no
    /// detached panel matched `window_name`.
    pub fn reattach_panel(&mut self, window_name: &str) -> Option<ViewportHostId> {
        let idx = self
            .panels
            .iter()
            .position(|panel| panel.window_name == window_name)?;
        let removed = self.panels.remove(idx);

        if let Some(vp_idx) = self
            .secondary_viewports
            .iter()
            .position(|vp| vp.id == Id(removed.id.0))
        {
            self.secondary_viewports.remove(vp_idx);
        }

        self.pending_closes.push(removed.id);
        Some(removed.id)
    }

    /// Returns `true` if `window_name` is currently detached and open.
    #[inline]
    pub fn is_detached(&self, window_name: &str) -> bool {
        self.panels
            .iter()
            .any(|panel| panel.window_name == window_name && panel.open)
    }

    /// Drains and returns all pending platform window spawn requests.
    #[inline]
    pub fn take_spawn_requests(&mut self) -> Vec<DetachedPanelRequest> {
        core::mem::take(&mut self.pending_spawns)
    }

    /// Drains and returns all pending platform window close requests.
    #[inline]
    pub fn take_close_requests(&mut self) -> Vec<ViewportHostId> {
        core::mem::take(&mut self.pending_closes)
    }

    /// Updates the position and logical size of a detached panel and its
    /// backing [`Viewport`]. Negative size components are clamped to `0.0`.
    ///
    /// Returns `true` if a detached panel with `id` was found and updated.
    pub fn update_panel_rect(&mut self, id: ViewportHostId, pos: Vec2, size: Vec2) -> bool {
        let clamped_size = size.max(Vec2::ZERO);
        let Some(panel) = self.panels.iter_mut().find(|panel| panel.id == id) else {
            return false;
        };
        panel.pos = pos;
        panel.size = clamped_size;

        if let Some(vp) = self
            .secondary_viewports
            .iter_mut()
            .find(|vp| vp.id == Id(id.0))
        {
            vp.set_main_rect(pos, clamped_size);
        }

        true
    }

    /// Returns a slice of all currently detached panels.
    #[inline]
    pub fn detached_panels(&self) -> &[DetachedPanelState] {
        &self.panels
    }

    /// Returns a slice of all secondary [`Viewport`] snapshots.
    #[inline]
    pub fn secondary_viewports(&self) -> &[Viewport] {
        &self.secondary_viewports
    }

    /// Returns a reference to the main [`Viewport`].
    #[inline]
    pub fn main_viewport(&self) -> &Viewport {
        &self.main_viewport
    }

    /// Returns the [`Viewport`] associated with `id`, if present.
    pub fn viewport_for_panel(&self, id: ViewportHostId) -> Option<&Viewport> {
        if id.is_main() {
            return Some(&self.main_viewport);
        }
        self.secondary_viewports
            .iter()
            .find(|vp| vp.id == Id(id.0))
    }

    /// Looks up a detached panel by its [`ViewportHostId`].
    #[inline]
    pub fn panel_by_id(&self, id: ViewportHostId) -> Option<&DetachedPanelState> {
        self.panels.iter().find(|panel| panel.id == id)
    }

    /// Looks up a detached panel by its ImGui `window_name`.
    #[inline]
    pub fn panel_by_name(&self, window_name: &str) -> Option<&DetachedPanelState> {
        self.panels
            .iter()
            .find(|panel| panel.window_name == window_name)
    }

    /// Synchronizes the main viewport's size, framebuffer scale, DPI scale,
    /// and active frame stamp from `ctx`.
    pub fn sync_main_viewport(&mut self, ctx: &Context) {
        self.main_viewport.sync_from_io(
            ctx.io.display_size,
            ctx.io.display_framebuffer_scale,
            ctx.io.display_framebuffer_scale.x,
        );
        self.main_viewport.last_frame_active = ctx.frame_count;
    }

    fn alloc_host_id(&mut self) -> ViewportHostId {
        let id = ViewportHostId(self.next_host_id);
        self.next_host_id = self.next_host_id.wrapping_add(1).max(1);
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request(window_name: &str, title: &str) -> DetachedPanelRequest {
        DetachedPanelRequest {
            window_name: window_name.to_owned(),
            title: title.to_owned(),
            size: Vec2::new(420.0, 640.0),
            pos: Vec2::new(120.0, 80.0),
        }
    }

    #[test]
    fn new_and_default_initialize_main_viewport_only() {
        let mgr = ViewportManager::new();
        assert!(mgr.detached_panels().is_empty());
        assert!(mgr.secondary_viewports().is_empty());
        assert!(!mgr.is_detached("Inspector"));

        let main = mgr.main_viewport();
        assert!(main.is_main());
        assert_eq!(main.id, MAIN_VIEWPORT_ID);
        assert!(main.flags.contains(ViewportFlags::OWNED_BY_APP));
        assert!(main.flags.contains(ViewportFlags::CAN_HOST_OTHER_WINDOWS));
        assert_eq!(mgr.viewport_for_panel(ViewportHostId::MAIN), Some(main));
        assert!(ViewportHostId::MAIN.is_main());
    }

    #[test]
    fn detach_spawn_update_reattach_close_lifecycle() {
        let mut mgr = ViewportManager::default();

        // Detach and queue spawn request
        let id = mgr.detach_panel(sample_request("Inspector", "Inspector Panel"));
        assert!(!id.is_main());
        assert!(mgr.is_detached("Inspector"));
        assert_eq!(mgr.detached_panels().len(), 1);

        let panel = mgr.panel_by_id(id).expect("panel should exist");
        assert_eq!(panel.window_name, "Inspector");
        assert_eq!(panel.title, "Inspector Panel");
        assert_eq!(panel.pos, Vec2::new(120.0, 80.0));
        assert_eq!(panel.size, Vec2::new(420.0, 640.0));
        assert!(panel.open);
        assert_eq!(
            panel.rect(),
            Rect::from_pos_size(Vec2::new(120.0, 80.0), Vec2::new(420.0, 640.0))
        );

        let spawns = mgr.take_spawn_requests();
        assert_eq!(spawns.len(), 1);
        assert_eq!(spawns[0].window_name, "Inspector");
        assert_eq!(spawns[0].title, "Inspector Panel");
        assert_eq!(spawns[0].size, Vec2::new(420.0, 640.0));
        assert_eq!(spawns[0].pos, Vec2::new(120.0, 80.0));
        assert!(mgr.take_spawn_requests().is_empty());

        // Update rect updates both panel state and backing viewport, clamping negatives
        assert!(mgr.update_panel_rect(id, Vec2::new(300.0, 150.0), Vec2::new(500.0, -20.0)));
        let updated = mgr.panel_by_name("Inspector").expect("panel should exist");
        assert_eq!(updated.pos, Vec2::new(300.0, 150.0));
        assert_eq!(updated.size, Vec2::new(500.0, 0.0));

        let vp = mgr.viewport_for_panel(id).expect("viewport should exist");
        assert!(vp.flags.contains(ViewportFlags::IS_PLATFORM_WINDOW));
        assert!(vp.flags.contains(ViewportFlags::NO_AUTO_MERGE));
        assert_eq!(vp.parent_viewport_id, MAIN_VIEWPORT_ID);
        assert_eq!(vp.pos, Vec2::new(300.0, 150.0));
        assert_eq!(vp.size, Vec2::new(500.0, 0.0));
        assert_eq!(vp.work_size, Vec2::new(500.0, 0.0));

        // Updating an unknown host ID returns false
        assert!(!mgr.update_panel_rect(ViewportHostId(999), Vec2::ZERO, Vec2::ONE));

        // Reattach removes panel and queues close request
        assert_eq!(mgr.reattach_panel("Inspector"), Some(id));
        assert!(!mgr.is_detached("Inspector"));
        assert!(mgr.detached_panels().is_empty());
        assert!(mgr.secondary_viewports().is_empty());
        assert!(mgr.viewport_for_panel(id).is_none());

        // Reattaching again is a no-op
        assert_eq!(mgr.reattach_panel("Inspector"), None);

        let closes = mgr.take_close_requests();
        assert_eq!(closes, vec![id]);
        assert!(mgr.take_close_requests().is_empty());
    }

    #[test]
    fn duplicate_detach_returns_existing_id_without_extra_spawn() {
        let mut mgr = ViewportManager::new();
        let first = mgr.detach_panel(sample_request("Console", "Console"));
        let second = mgr.detach_panel(sample_request("Console", "Console Duplicate"));

        assert_eq!(first, second);
        assert_eq!(mgr.detached_panels().len(), 1);
        assert_eq!(mgr.take_spawn_requests().len(), 1);
    }

    #[test]
    fn multiple_detach_and_redetach_assign_distinct_ids() {
        let mut mgr = ViewportManager::new();
        let id_a = mgr.detach_panel(sample_request("Hierarchy", "Hierarchy"));
        let id_b = mgr.detach_panel(sample_request("Assets", "Asset Browser"));
        assert_ne!(id_a, id_b);
        assert!(!id_a.is_main());
        assert!(!id_b.is_main());

        assert_eq!(mgr.reattach_panel("Hierarchy"), Some(id_a));
        assert!(mgr.is_detached("Assets"));
        assert!(!mgr.is_detached("Hierarchy"));

        let id_a_reopened = mgr.detach_panel(sample_request("Hierarchy", "Hierarchy"));
        assert_ne!(id_a_reopened, id_a);
        assert_ne!(id_a_reopened, id_b);
        assert_eq!(mgr.take_close_requests(), vec![id_a]);
        assert_eq!(mgr.take_spawn_requests().len(), 3);
    }

    #[test]
    fn sync_main_viewport_updates_metrics_and_sanitizes_scales() {
        let mut mgr = ViewportManager::new();
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1920.0, 1080.0);
        ctx.io.display_framebuffer_scale = Vec2::new(2.0, 2.0);
        ctx.frame_count = 42;

        mgr.sync_main_viewport(&ctx);
        let main = mgr.main_viewport();
        assert_eq!(main.size, Vec2::new(1920.0, 1080.0));
        assert_eq!(main.work_size, Vec2::new(1920.0, 1080.0));
        assert_eq!(main.framebuffer_scale, Vec2::new(2.0, 2.0));
        assert_eq!(main.dpi_scale, 2.0);
        assert_eq!(main.to_physical_size(), Vec2::new(3840.0, 2160.0));
        assert_eq!(main.last_frame_active, 42);

        // Invalid scales and negative dimensions are sanitized safely
        ctx.io.display_size = Vec2::new(-100.0, 720.0);
        ctx.io.display_framebuffer_scale = Vec2::new(f32::NAN, -1.0);
        ctx.frame_count = 43;

        mgr.sync_main_viewport(&ctx);
        let main = mgr.main_viewport();
        assert_eq!(main.size, Vec2::new(0.0, 720.0));
        assert_eq!(main.framebuffer_scale, Vec2::ONE);
        assert_eq!(main.dpi_scale, 1.0);
        assert_eq!(main.last_frame_active, 43);
    }

    #[test]
    fn detach_clamps_negative_initial_size() {
        let mut mgr = ViewportManager::new();
        let id = mgr.detach_panel(DetachedPanelRequest {
            window_name: "Tiny".to_owned(),
            title: "Tiny".to_owned(),
            size: Vec2::new(-50.0, 300.0),
            pos: Vec2::new(10.0, 20.0),
        });

        let panel = mgr.panel_by_id(id).expect("panel should exist");
        assert_eq!(panel.size, Vec2::new(0.0, 300.0));
        let spawns = mgr.take_spawn_requests();
        assert_eq!(spawns[0].size, Vec2::new(0.0, 300.0));
        let vp = mgr.viewport_for_panel(id).expect("viewport should exist");
        assert_eq!(vp.size, Vec2::new(0.0, 300.0));
    }
}
