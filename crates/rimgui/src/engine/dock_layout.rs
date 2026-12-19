// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Ready-to-use game-engine editor docking layout built on top of
//! [`crate::port::dock_space`].
//!
//! Creates a classic 5-pane editor arrangement:
//! - **Viewport** (center / central node)
//! - **Hierarchy** (left)
//! - **Inspector** (right)
//! - **Asset Browser** (bottom-left)
//! - **Console** (bottom-right)
//!
//! All state lives inside [`EditorDockLayout`] with zero `unsafe`, zero global
//! statics, zero `Rc<RefCell<_>>`, and zero external dependencies.

use crate::context::Context;
use crate::port::dock_space::{
    DockContext, DockNodeFlags, DockNodeIdx, dock_builder_add_node, dock_builder_dock_window,
    dock_builder_finish, dock_builder_get_node, dock_builder_remove_node,
    dock_builder_set_node_pos, dock_builder_set_node_size, dock_builder_split_node,
    dock_context_merge_tab_hosts, dock_node_apply_rect_to_windows, dock_node_update_splitter_drag,
    find_node_for_window_id,
};
use crate::types::{Direction, Id, Rect, Vec2, hash_str};

/// Default name hashed to derive the root dockspace [`Id`].
pub const DEFAULT_DOCKSPACE_NAME: &str = "EditorDockSpace";

/// Default window name for the central viewport pane.
pub const PANEL_VIEWPORT: &str = "Viewport";

/// Default window name for the left scene-hierarchy pane.
pub const PANEL_HIERARCHY: &str = "Hierarchy";

/// Default window name for the right inspector pane.
pub const PANEL_INSPECTOR: &str = "Inspector";

/// Default window name for the bottom-left asset browser pane.
pub const PANEL_ASSET_BROWSER: &str = "Asset Browser";

/// Default window name for the bottom-right console pane.
pub const PANEL_CONSOLE: &str = "Console";

/// Dock node IDs for the standard 5-pane game-engine editor layout.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EditorDockIds {
    /// Root dockspace node ID.
    pub root: Id,
    /// Center viewport pane (receives `CENTRAL_NODE` flag).
    pub central: Id,
    /// Left hierarchy pane.
    pub left: Id,
    /// Right inspector pane.
    pub right: Id,
    /// Bottom-left asset browser pane.
    pub bottom: Id,
    /// Bottom-right console pane.
    pub bottom_right: Id,
}

impl EditorDockIds {
    /// Returns `true` when the layout has been initialized with a valid root ID.
    #[inline]
    pub const fn is_built(&self) -> bool {
        self.root.is_valid()
    }

    /// Returns all five leaf pane node IDs in deterministic order:
    /// `[central, left, right, bottom, bottom_right]`.
    #[inline]
    pub const fn leaf_ids(&self) -> [Id; 5] {
        [
            self.central,
            self.left,
            self.right,
            self.bottom,
            self.bottom_right,
        ]
    }
}

/// Fractional split ratios used when constructing the default editor layout.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EditorSplitRatios {
    /// Fraction of total height reserved for the bottom strip (Asset Browser + Console).
    pub bottom: f32,
    /// Fraction of total width reserved for the left panel (Hierarchy).
    pub left: f32,
    /// Fraction of remaining width (after left split) reserved for the right panel (Inspector).
    pub right: f32,
    /// Fraction of bottom strip width reserved for the bottom-right panel (Console).
    pub bottom_right: f32,
}

impl Default for EditorSplitRatios {
    #[inline]
    fn default() -> Self {
        Self {
            bottom: 0.28,
            left: 0.20,
            right: 0.25,
            bottom_right: 0.50,
        }
    }
}

/// Window titles docked into each pane of [`EditorDockLayout`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EditorPanelNames<'a> {
    pub viewport: &'a str,
    pub hierarchy: &'a str,
    pub inspector: &'a str,
    pub asset_browser: &'a str,
    pub console: &'a str,
}

impl Default for EditorPanelNames<'static> {
    #[inline]
    fn default() -> Self {
        Self {
            viewport: PANEL_VIEWPORT,
            hierarchy: PANEL_HIERARCHY,
            inspector: PANEL_INSPECTOR,
            asset_browser: PANEL_ASSET_BROWSER,
            console: PANEL_CONSOLE,
        }
    }
}

/// Owns a [`DockContext`] and manages a ready-to-use 5-pane game-engine editor
/// docking layout.
#[derive(Clone, Debug)]
pub struct EditorDockLayout {
    pub dock: DockContext,
    pub ids: EditorDockIds,
    root_id: Id,
}

impl Default for EditorDockLayout {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorDockLayout {
    /// Creates an unbuilt editor dock layout using [`DEFAULT_DOCKSPACE_NAME`].
    pub fn new() -> Self {
        Self::with_root_name(DEFAULT_DOCKSPACE_NAME)
    }

    /// Creates an unbuilt editor dock layout whose root node ID is derived from
    /// `root_name` (falling back to [`DEFAULT_DOCKSPACE_NAME`] if hashing yields
    /// [`Id::INVALID`]).
    pub fn with_root_name(root_name: &str) -> Self {
        let hashed = hash_str(root_name.as_bytes(), 0);
        let root_id = if hashed.is_valid() {
            hashed
        } else {
            hash_str(DEFAULT_DOCKSPACE_NAME.as_bytes(), 0)
        };
        Self {
            dock: DockContext::new(),
            ids: EditorDockIds::default(),
            root_id,
        }
    }

    /// Builds the default 5-pane game-engine editor layout covering `(pos, size)`
    /// and docks the configured panel windows into their respective panes.
    ///
    /// Layout structure:
    /// - Full-width bottom strip (`ratios.bottom`), split into **Asset Browser**
    ///   (bottom-left) and **Console** (bottom-right, `ratios.bottom_right`).
    /// - Top row split into **Hierarchy** (left, `ratios.left`), **Viewport**
    ///   (center / central node), and **Inspector** (right, `ratios.right` of
    ///   the remaining width after Hierarchy).
    ///
    /// Returns `true` if all splits succeeded and the layout is ready.
    pub fn build_default_layout(
        &mut self,
        ctx: &Context,
        pos: Vec2,
        size: Vec2,
        ratios: EditorSplitRatios,
        panels: EditorPanelNames<'_>,
    ) -> bool {
        if self.ids.root.is_valid() {
            dock_builder_remove_node(&mut self.dock, self.ids.root);
            self.ids = EditorDockIds::default();
        }

        let root = self.root_id;
        dock_builder_add_node(&mut self.dock, root, DockNodeFlags::DOCK_SPACE);
        dock_builder_set_node_pos(&mut self.dock, root, pos);
        dock_builder_set_node_size(&mut self.dock, root, size);

        // Split bottom strip (Asset Browser + Console) across full width.
        let Some((bottom_strip, top)) =
            dock_builder_split_node(&mut self.dock, root, Direction::Down, ratios.bottom)
        else {
            return false;
        };

        // Split Hierarchy off the left edge of the top row.
        let Some((left, mid_right)) =
            dock_builder_split_node(&mut self.dock, top, Direction::Left, ratios.left)
        else {
            return false;
        };

        // Split Inspector off the right edge of the remaining top space;
        // Viewport stays as the central node opposite Inspector.
        let Some((right, central)) =
            dock_builder_split_node(&mut self.dock, mid_right, Direction::Right, ratios.right)
        else {
            return false;
        };

        // Split bottom strip into Asset Browser (left) and Console (right).
        let Some((bottom_right, bottom)) = dock_builder_split_node(
            &mut self.dock,
            bottom_strip,
            Direction::Right,
            ratios.bottom_right,
        ) else {
            return false;
        };

        // Dock editor panels into their respective leaf nodes.
        let _ = dock_builder_dock_window(ctx, &mut self.dock, panels.viewport, central);
        let _ = dock_builder_dock_window(ctx, &mut self.dock, panels.hierarchy, left);
        let _ = dock_builder_dock_window(ctx, &mut self.dock, panels.inspector, right);
        let _ = dock_builder_dock_window(ctx, &mut self.dock, panels.asset_browser, bottom);
        let _ = dock_builder_dock_window(ctx, &mut self.dock, panels.console, bottom_right);

        dock_builder_finish(&mut self.dock, root);

        self.ids = EditorDockIds {
            root,
            central,
            left,
            right,
            bottom,
            bottom_right,
        };
        true
    }

    /// Updates root bounds, merges tab hosts, processes interactive splitter
    /// drags (when invoked inside a valid host window), recomputes descendant
    /// node rectangles, and applies each leaf pane's work rect to its docked
    /// windows using `tab_bar_h`.
    pub fn update_and_apply(&mut self, ctx: &mut Context, pos: Vec2, size: Vec2, tab_bar_h: f32) {
        if !self.ids.is_built() {
            return;
        }
        let Some(root_idx) = dock_builder_get_node(&self.dock, self.ids.root).map(|n| n.idx) else {
            return;
        };

        dock_builder_set_node_pos(&mut self.dock, self.ids.root, pos);
        dock_builder_set_node_size(&mut self.dock, self.ids.root, size);
        dock_builder_finish(&mut self.dock, self.ids.root);

        dock_context_merge_tab_hosts(ctx, &mut self.dock, root_idx);
        if ctx.current_window_idx.is_valid() {
            dock_node_update_splitter_drag(ctx, &mut self.dock, root_idx);
            dock_builder_finish(&mut self.dock, self.ids.root);
        }

        for leaf_id in self.ids.leaf_ids() {
            if let Some(node) = dock_builder_get_node(&self.dock, leaf_id) {
                dock_node_apply_rect_to_windows(ctx, node, tab_bar_h);
            }
        }
    }

    /// Removes the existing dock tree and rebuilds the default layout for
    /// `(pos, size)` with the provided ratios and panel names.
    pub fn reset_layout(
        &mut self,
        ctx: &Context,
        pos: Vec2,
        size: Vec2,
        ratios: EditorSplitRatios,
        panels: EditorPanelNames<'_>,
    ) -> bool {
        if self.ids.root.is_valid() {
            dock_builder_remove_node(&mut self.dock, self.ids.root);
            self.ids = EditorDockIds::default();
        }
        self.build_default_layout(ctx, pos, size, ratios, panels)
    }

    /// Returns the full outer rectangle for a dock node ID or a docked window
    /// ID, or `None` if no visible matching node exists.
    #[inline]
    pub fn window_rect_for(&self, id: Id) -> Option<Rect> {
        let node = dock_builder_get_node(&self.dock, id)
            .or_else(|| find_node_for_window_id(&self.dock, id))?;
        if node.is_visible {
            Some(node.rect())
        } else {
            None
        }
    }

    /// Returns the usable content rectangle (below any visible tab bar) for a
    /// dock node ID or a docked window ID.
    #[inline]
    pub fn work_rect_for(&self, id: Id, tab_bar_h: f32) -> Option<Rect> {
        let node = dock_builder_get_node(&self.dock, id)
            .or_else(|| find_node_for_window_id(&self.dock, id))?;
        if node.is_visible {
            Some(node.work_rect(tab_bar_h))
        } else {
            None
        }
    }

    /// Collects all active splitter divider rectangles into `out` without
    /// allocating once `out` has sufficient capacity.
    pub fn collect_splitter_rects(&self, out: &mut Vec<Rect>) {
        out.clear();
        if !self.ids.is_built() {
            return;
        }
        let Some(root_idx) = dock_builder_get_node(&self.dock, self.ids.root).map(|n| n.idx) else {
            return;
        };
        let thick = self.dock.splitter_thickness;
        let mut stack = [DockNodeIdx::INVALID; 64];
        let mut sp = 0usize;
        stack[sp] = root_idx;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let Some(node) = self.dock.node(idx) else {
                continue;
            };
            if let Some((_, _, splitter)) = node.calc_split_rects(thick) {
                out.push(splitter);
                for &child in &node.child_node_idx {
                    if child.is_valid() && sp < stack.len() {
                        stack[sp] = child;
                        sp += 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::port::dock_space::{dock_builder_get_central_node, dock_builder_get_node_mut};
    use crate::types::{Cond, WindowFlags};

    fn make_ctx(display_size: Vec2) -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = display_size;
        ctx
    }

    fn assert_partition_covers_rect(layout: &EditorDockLayout, target: Rect) {
        let leaf_ids = layout.ids.leaf_ids();
        let mut leaves = Vec::with_capacity(leaf_ids.len());
        for id in leaf_ids {
            let r = layout.window_rect_for(id).expect("leaf rect must exist");
            assert!(!r.is_empty(), "leaf rect must be non-empty: {r:?}");
            assert!(
                target.contains_rect(r),
                "leaf rect {r:?} must lie inside {target:?}"
            );
            leaves.push(r);
        }

        let mut splitters = Vec::new();
        layout.collect_splitter_rects(&mut splitters);
        assert_eq!(splitters.len(), 4, "5-pane tree has exactly 4 splitters");

        // Verify zero pairwise overlap across all leaves and splitters.
        let mut all = Vec::with_capacity(leaves.len() + splitters.len());
        all.extend_from_slice(&leaves);
        all.extend_from_slice(&splitters);
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert!(
                    !all[i].overlaps(all[j]),
                    "rects {i} ({:?}) and {j} ({:?}) overlap",
                    all[i],
                    all[j]
                );
            }
        }

        // Verify leaves + splitters cover 100% of the target display area.
        let covered_area: f32 = all.iter().map(|r| r.area()).sum();
        let expected_area = target.area();
        assert!(
            (covered_area - expected_area).abs() < 1e-2,
            "covered area {covered_area} != target area {expected_area}"
        );
    }

    #[test]
    fn default_layout_panes_are_non_overlapping_and_cover_display() {
        let display = Vec2::new(1280.0, 720.0);
        let ctx = make_ctx(display);
        let mut layout = EditorDockLayout::new();

        assert!(layout.build_default_layout(
            &ctx,
            Vec2::ZERO,
            display,
            EditorSplitRatios::default(),
            EditorPanelNames::default(),
        ));
        assert!(layout.ids.is_built());

        let leaf_ids = layout.ids.leaf_ids();
        for i in 0..leaf_ids.len() {
            assert!(leaf_ids[i].is_valid());
            for j in (i + 1)..leaf_ids.len() {
                assert_ne!(leaf_ids[i], leaf_ids[j]);
            }
        }

        let target = Rect::from_pos_size(Vec2::ZERO, display);
        assert_partition_covers_rect(&layout, target);

        // Verify spatial relationships match Viewport center, Hierarchy left,
        // Inspector right, Asset Browser bottom-left, Console bottom-right.
        let central = layout.window_rect_for(layout.ids.central).unwrap();
        let left = layout.window_rect_for(layout.ids.left).unwrap();
        let right = layout.window_rect_for(layout.ids.right).unwrap();
        let bottom = layout.window_rect_for(layout.ids.bottom).unwrap();
        let bottom_right = layout.window_rect_for(layout.ids.bottom_right).unwrap();

        assert!(left.max.x <= central.min.x);
        assert!(central.max.x <= right.min.x);
        assert!(central.max.y <= bottom.min.y);
        assert!(left.max.y <= bottom.min.y);
        assert!(right.max.y <= bottom_right.min.y);
        assert!(bottom.max.x <= bottom_right.min.x);

        // Central node metadata points at Viewport.
        let central_node = dock_builder_get_central_node(&layout.dock, layout.ids.root).unwrap();
        assert_eq!(central_node.id, layout.ids.central);

        // Lookup works by both node ID and hashed panel window ID.
        assert_eq!(
            layout.window_rect_for(hash_str(PANEL_VIEWPORT.as_bytes(), 0)),
            Some(central)
        );
        assert_eq!(
            layout.window_rect_for(hash_str(PANEL_HIERARCHY.as_bytes(), 0)),
            Some(left)
        );
        assert_eq!(
            layout.window_rect_for(hash_str(PANEL_INSPECTOR.as_bytes(), 0)),
            Some(right)
        );
        assert_eq!(
            layout.window_rect_for(hash_str(PANEL_ASSET_BROWSER.as_bytes(), 0)),
            Some(bottom)
        );
        assert_eq!(
            layout.window_rect_for(hash_str(PANEL_CONSOLE.as_bytes(), 0)),
            Some(bottom_right)
        );
        assert!(layout.window_rect_for(Id(0xDEAD_BEEF)).is_none());
    }

    #[test]
    fn update_and_apply_resizes_and_positions_docked_windows() {
        let initial = Vec2::new(1280.0, 720.0);
        let resized = Vec2::new(1600.0, 900.0);
        let origin = Vec2::new(0.0, 24.0);
        let tab_bar_h = 20.0;

        let mut ctx = make_ctx(resized);
        let panels = EditorPanelNames::default();
        let names = [
            panels.viewport,
            panels.hierarchy,
            panels.inspector,
            panels.asset_browser,
            panels.console,
        ];

        // Create all five panel windows before building so WindowIdx bindings exist.
        ctx.new_frame();
        for name in names {
            ctx.begin(name);
            ctx.end();
        }
        ctx.end_frame();

        let mut layout = EditorDockLayout::new();
        assert!(layout.build_default_layout(
            &ctx,
            Vec2::ZERO,
            initial,
            EditorSplitRatios::default(),
            panels,
        ));

        // Run update_and_apply inside a host window at the resized offset rect.
        let area_size = Vec2::new(resized.x, resized.y - origin.y);
        ctx.new_frame();
        ctx.set_next_window_pos(origin, Cond::ALWAYS);
        ctx.set_next_window_size(area_size, Cond::ALWAYS);
        assert!(ctx.begin_ex("EditorHost", None, WindowFlags::NO_TITLE_BAR));
        layout.update_and_apply(&mut ctx, origin, area_size, tab_bar_h);
        ctx.end();
        ctx.end_frame();

        assert_partition_covers_rect(&layout, Rect::from_pos_size(origin, area_size));

        // Every docked panel window received its leaf's work rect and stayed visible.
        let pairs = [
            (panels.viewport, layout.ids.central),
            (panels.hierarchy, layout.ids.left),
            (panels.inspector, layout.ids.right),
            (panels.asset_browser, layout.ids.bottom),
            (panels.console, layout.ids.bottom_right),
        ];
        for (name, node_id) in pairs {
            let widx = ctx.find_window_by_name(name).expect("panel window exists");
            let win = &ctx.windows[widx.as_usize()];
            let expected = layout.work_rect_for(node_id, tab_bar_h).unwrap();
            assert!(!win.hidden, "panel {name} should remain visible");
            assert!(
                (win.pos.x - expected.min.x).abs() < 1e-3
                    && (win.pos.y - expected.min.y).abs() < 1e-3,
                "panel {name} pos {:?} != {:?}",
                win.pos,
                expected.min
            );
            assert!(
                (win.size.x - expected.width()).abs() < 1e-3
                    && (win.size.y - expected.height()).abs() < 1e-3,
                "panel {name} size {:?} != {:?}",
                win.size,
                expected.size()
            );
        }
    }

    #[test]
    fn reset_layout_restores_default_split_rects() {
        let display = Vec2::new(1280.0, 720.0);
        let ctx = make_ctx(display);
        let mut layout = EditorDockLayout::new();
        let ratios = EditorSplitRatios::default();
        let panels = EditorPanelNames::default();

        assert!(layout.build_default_layout(&ctx, Vec2::ZERO, display, ratios, panels));
        let original_bottom = layout.window_rect_for(layout.ids.bottom).unwrap();

        // Mutate root split ratio away from default and recompute.
        if let Some(root) = dock_builder_get_node_mut(&mut layout.dock, layout.ids.root) {
            root.split_ratio = 0.40;
        }
        dock_builder_finish(&mut layout.dock, layout.ids.root);
        let mutated_bottom = layout.window_rect_for(layout.ids.bottom).unwrap();
        assert!(mutated_bottom.height() > original_bottom.height() + 50.0);

        // Reset restores the exact original layout geometry.
        assert!(layout.reset_layout(&ctx, Vec2::ZERO, display, ratios, panels));
        let restored_bottom = layout.window_rect_for(layout.ids.bottom).unwrap();
        assert!(
            (restored_bottom.min.y - original_bottom.min.y).abs() < 1e-3
                && (restored_bottom.height() - original_bottom.height()).abs() < 1e-3
        );
        assert_partition_covers_rect(&layout, Rect::from_pos_size(Vec2::ZERO, display));
    }

    #[test]
    fn update_before_build_is_safe_noop() {
        let mut ctx = make_ctx(Vec2::new(800.0, 600.0));
        let mut layout = EditorDockLayout::with_root_name("");
        assert!(!layout.ids.is_built());
        layout.update_and_apply(&mut ctx, Vec2::ZERO, Vec2::new(800.0, 600.0), 18.0);
        assert!(layout.window_rect_for(layout.ids.root).is_none());
        let mut splitters = Vec::new();
        layout.collect_splitter_rects(&mut splitters);
        assert!(splitters.is_empty());
    }
}
