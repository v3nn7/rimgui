// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Core docking tree manager (`DockSpace` / `DockNode`) supporting:
//! - Recursive split tree (`Left`, `Right`, `Top`, `Bottom`, `Center`)
//! - Multi-tab host lists per leaf node with active tab tracking
//! - 5-zone drag-hover hit-testing and drop preview rect calculation
//! - Node splitting, merging/collapsing, and window undocking
//! - Split ratio resizing with subtree minimum-size clamping
//!
//! This module is self-contained inside `rimgui` with zero external
//! dependencies, no `static mut`, no `Rc<RefCell<_>>`, and no raw pointers.

use std::collections::{BTreeMap, BTreeSet};

use crate::types::{Id, Rect, Vec2};

/// Unique identifier for a node within a [`DockSpace`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DockNodeId(pub u32);

impl DockNodeId {
    /// Sentinel value representing an invalid or absent dock node.
    pub const NONE: Self = Self(0);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// The five dock drop zones for drag-and-drop and node splitting.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DockZone {
    Left,
    Right,
    Top,
    Bottom,
    Center,
}

impl DockZone {
    /// Returns the split axis corresponding to this edge zone, or `None` for [`DockZone::Center`].
    #[inline]
    pub const fn split_axis(self) -> Option<SplitAxis> {
        match self {
            Self::Left | Self::Right => Some(SplitAxis::Horizontal),
            Self::Top | Self::Bottom => Some(SplitAxis::Vertical),
            Self::Center => None,
        }
    }

    /// Returns `true` if a new node placed in this zone becomes the `first` child (left or top).
    #[inline]
    pub const fn is_first_child(self) -> bool {
        matches!(self, Self::Left | Self::Top)
    }
}

/// Orientation of a split node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SplitAxis {
    /// Children are arranged left (`first`) and right (`second`).
    Horizontal,
    /// Children are arranged top (`first`) and bottom (`second`).
    Vertical,
}

/// Structural role of a [`DockNode`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum DockNodeKind {
    /// Leaf node that can host zero or more tabbed windows.
    Leaf,
    /// Internal split node dividing its rectangle between two child nodes.
    Split {
        axis: SplitAxis,
        /// Fraction in `[0.0, 1.0]` of available space allocated to `first`.
        ratio: f32,
        first: DockNodeId,
        second: DockNodeId,
    },
}

/// A single node in a [`DockSpace`] tree.
#[derive(Clone, Debug, PartialEq)]
pub struct DockNode {
    pub id: DockNodeId,
    pub parent: Option<DockNodeId>,
    pub rect: Rect,
    pub min_size: Vec2,
    pub kind: DockNodeKind,
    /// Ordered list of window IDs docked as tabs in this node (empty for split nodes).
    pub tabs: Vec<Id>,
    /// Currently selected tab window ID (guaranteed to be in `tabs` when `Some`).
    pub active_tab: Option<Id>,
}

impl DockNode {
    fn new_leaf(id: DockNodeId, parent: Option<DockNodeId>, min_size: Vec2) -> Self {
        Self {
            id,
            parent,
            rect: Rect::ZERO,
            min_size,
            kind: DockNodeKind::Leaf,
            tabs: Vec::new(),
            active_tab: None,
        }
    }

    #[inline]
    pub fn is_leaf(&self) -> bool {
        matches!(self.kind, DockNodeKind::Leaf)
    }

    #[inline]
    pub fn is_split(&self) -> bool {
        matches!(self.kind, DockNodeKind::Split { .. })
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.is_leaf() && self.tabs.is_empty()
    }

    #[inline]
    pub fn tab_count(&self) -> usize {
        self.tabs.len()
    }

    #[inline]
    pub fn has_tab(&self, window_id: Id) -> bool {
        self.tabs.contains(&window_id)
    }

    #[inline]
    pub fn active_tab_index(&self) -> Option<usize> {
        let active = self.active_tab?;
        self.tabs.iter().position(|&id| id == active)
    }
}

/// Result of a 5-zone drag-hover query over a [`DockSpace`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockDropPreview {
    pub target_node: DockNodeId,
    pub zone: DockZone,
    pub rect: Rect,
}

/// Geometry and ownership of a splitter divider bar between two child nodes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockSplitter {
    pub node_id: DockNodeId,
    pub axis: SplitAxis,
    pub rect: Rect,
}

/// Configuration parameters controlling [`DockSpace`] layout and drop zones.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockConfig {
    /// Default ratio allocated to the `first` child when splitting (clamped to `[0.0, 1.0]`).
    pub default_split_ratio: f32,
    /// Thickness in logical pixels of the divider bar between split children.
    pub splitter_thickness: f32,
    /// Minimum size assigned to newly created leaf nodes.
    pub default_min_size: Vec2,
    /// Normalized edge band thickness (`(0.0, 0.5)`) used to classify L/R/T/B drop zones.
    pub edge_zone_fraction: f32,
    /// Fraction of the target node rect covered by an edge drop preview (`(0.0, 1.0)`).
    pub preview_split_fraction: f32,
}

impl Default for DockConfig {
    fn default() -> Self {
        Self {
            default_split_ratio: 0.5,
            splitter_thickness: 4.0,
            default_min_size: Vec2::new(64.0, 64.0),
            edge_zone_fraction: 0.25,
            preview_split_fraction: 0.5,
        }
    }
}

/// Manages a complete docking split tree, tab lists, layout, and drag-hover previews.
#[derive(Clone, Debug)]
pub struct DockSpace {
    root: DockNodeId,
    bounds: Rect,
    config: DockConfig,
    nodes: BTreeMap<DockNodeId, DockNode>,
    window_to_node: BTreeMap<Id, DockNodeId>,
    next_id: u32,
}

impl DockSpace {
    /// Creates a new [`DockSpace`] spanning `bounds` with a single empty root leaf node.
    pub fn new(bounds: Rect) -> Self {
        Self::with_config(bounds, DockConfig::default())
    }

    /// Creates a new [`DockSpace`] spanning `bounds` with custom [`DockConfig`].
    pub fn with_config(bounds: Rect, config: DockConfig) -> Self {
        let root_id = DockNodeId(1);
        let mut root_node = DockNode::new_leaf(root_id, None, sanitize_min_size(config.default_min_size));
        root_node.rect = normalize_rect(bounds);

        let mut nodes = BTreeMap::new();
        nodes.insert(root_id, root_node);

        Self {
            root: root_id,
            bounds: normalize_rect(bounds),
            config: sanitize_config(config),
            nodes,
            window_to_node: BTreeMap::new(),
            next_id: 2,
        }
    }

    #[inline]
    pub fn root(&self) -> DockNodeId {
        self.root
    }

    #[inline]
    pub fn bounds(&self) -> Rect {
        self.bounds
    }

    #[inline]
    pub fn config(&self) -> &DockConfig {
        &self.config
    }

    /// Updates the root bounding rectangle and recomputes the entire layout.
    pub fn set_bounds(&mut self, bounds: Rect) {
        self.bounds = normalize_rect(bounds);
        self.layout();
    }

    /// Updates configuration and recomputes layout.
    pub fn set_config(&mut self, config: DockConfig) {
        self.config = sanitize_config(config);
        self.layout();
    }

    #[inline]
    pub fn node(&self, id: DockNodeId) -> Option<&DockNode> {
        self.nodes.get(&id)
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns all leaf node IDs in depth-first traversal order (`first` before `second`).
    pub fn leaf_ids(&self) -> Vec<DockNodeId> {
        let mut out = Vec::new();
        self.collect_leaves(self.root, &mut out);
        out
    }

    fn collect_leaves(&self, node_id: DockNodeId, out: &mut Vec<DockNodeId>) {
        let Some(node) = self.nodes.get(&node_id) else {
            return;
        };
        match node.kind {
            DockNodeKind::Leaf => out.push(node_id),
            DockNodeKind::Split { first, second, .. } => {
                self.collect_leaves(first, out);
                self.collect_leaves(second, out);
            }
        }
    }

    /// Returns the leaf node currently hosting `window_id`, if any.
    #[inline]
    pub fn find_window(&self, window_id: Id) -> Option<DockNodeId> {
        self.window_to_node.get(&window_id).copied()
    }

    /// Updates a node's intrinsic minimum size and recomputes layout.
    pub fn set_node_min_size(&mut self, node_id: DockNodeId, min_size: Vec2) -> bool {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return false;
        };
        node.min_size = sanitize_min_size(min_size);
        self.layout();
        true
    }

    /// Computes the effective minimum size required by `node_id` and its descendants.
    pub fn effective_min_size(&self, node_id: DockNodeId) -> Vec2 {
        let Some(node) = self.nodes.get(&node_id) else {
            return Vec2::ZERO;
        };
        match node.kind {
            DockNodeKind::Leaf => node.min_size,
            DockNodeKind::Split {
                axis,
                first,
                second,
                ..
            } => {
                let a = self.effective_min_size(first);
                let b = self.effective_min_size(second);
                let t = self.config.splitter_thickness;
                match axis {
                    SplitAxis::Horizontal => Vec2::new(a.x + b.x + t, a.y.max(b.y)),
                    SplitAxis::Vertical => Vec2::new(a.x.max(b.x), a.y + b.y + t),
                }
                .max(node.min_size)
            }
        }
    }

    /// Recomputes every node's `rect` top-down from `bounds`, enforcing min-size constraints.
    pub fn layout(&mut self) {
        self.layout_node(self.root, self.bounds);
    }

    fn layout_node(&mut self, node_id: DockNodeId, rect: Rect) {
        let rect = normalize_rect(rect);
        let kind = match self.nodes.get_mut(&node_id) {
            Some(node) => {
                node.rect = rect;
                node.kind
            }
            None => return,
        };

        if let DockNodeKind::Split {
            axis,
            ratio,
            first,
            second,
        } = kind
        {
            let clamped = self.clamp_ratio_for_rect(axis, ratio, first, second, rect);
            if let Some(node) = self.nodes.get_mut(&node_id) {
                node.kind = DockNodeKind::Split {
                    axis,
                    ratio: clamped,
                    first,
                    second,
                };
            }
            let (first_rect, second_rect) =
                split_rect(rect, axis, clamped, self.config.splitter_thickness);
            self.layout_node(first, first_rect);
            self.layout_node(second, second_rect);
        }
    }

    fn clamp_ratio_for_rect(
        &self,
        axis: SplitAxis,
        ratio: f32,
        first: DockNodeId,
        second: DockNodeId,
        rect: Rect,
    ) -> f32 {
        let ratio = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            self.config.default_split_ratio
        };

        let min_a = self.effective_min_size(first);
        let min_b = self.effective_min_size(second);
        let (total, min_first, min_second) = match axis {
            SplitAxis::Horizontal => (rect.width(), min_a.x, min_b.x),
            SplitAxis::Vertical => (rect.height(), min_a.y, min_b.y),
        };

        let available = (total - self.config.splitter_thickness).max(0.0);
        if available <= f32::EPSILON {
            let sum_min = min_first + min_second;
            return if sum_min > 0.0 {
                (min_first / sum_min).clamp(0.0, 1.0)
            } else {
                0.5
            };
        }

        if min_first + min_second > available {
            let sum_min = min_first + min_second;
            return if sum_min > 0.0 {
                (min_first / sum_min).clamp(0.0, 1.0)
            } else {
                0.5
            };
        }

        let min_ratio = (min_first / available).clamp(0.0, 1.0);
        let max_ratio = (1.0 - min_second / available).clamp(min_ratio, 1.0);
        ratio.clamp(min_ratio, max_ratio)
    }

    /// Returns all active splitter divider bars in the tree.
    pub fn splitters(&self) -> Vec<DockSplitter> {
        let mut out = Vec::new();
        self.collect_splitters(self.root, &mut out);
        out
    }

    fn collect_splitters(&self, node_id: DockNodeId, out: &mut Vec<DockSplitter>) {
        let Some(node) = self.nodes.get(&node_id) else {
            return;
        };
        if let DockNodeKind::Split {
            axis,
            ratio,
            first,
            second,
        } = node.kind
        {
            let rect = splitter_rect(node.rect, axis, ratio, self.config.splitter_thickness);
            out.push(DockSplitter {
                node_id,
                axis,
                rect,
            });
            self.collect_splitters(first, out);
            self.collect_splitters(second, out);
        }
    }

    /// Returns the splitter whose divider bar contains `pos`, if any.
    pub fn splitter_at(&self, pos: Vec2) -> Option<DockSplitter> {
        self.splitters()
            .into_iter()
            .find(|s| rect_contains_inclusive(s.rect, pos))
    }

    /// Splits `target` along `zone` with the given `ratio`.
    ///
    /// Returns `(kept_node, new_node)` where `kept_node` preserves `target`'s previous
    /// tabs (if leaf) or child subtree (if already split), and `new_node` is the newly
    /// created empty leaf node placed in `zone`.
    ///
    /// Returns `None` if `target` does not exist or `zone == DockZone::Center`.
    pub fn split_node(
        &mut self,
        target: DockNodeId,
        zone: DockZone,
        ratio: f32,
    ) -> Option<(DockNodeId, DockNodeId)> {
        let axis = zone.split_axis()?;
        let target_node = self.nodes.get(&target)?.clone();

        let kept_id = self.alloc_id();
        let new_id = self.alloc_id();

        let mut kept_node = DockNode::new_leaf(kept_id, Some(target), target_node.min_size);
        match target_node.kind {
            DockNodeKind::Leaf => {
                kept_node.tabs = target_node.tabs;
                kept_node.active_tab = target_node.active_tab;
                for &win_id in &kept_node.tabs {
                    self.window_to_node.insert(win_id, kept_id);
                }
            }
            DockNodeKind::Split {
                axis: old_axis,
                ratio: old_ratio,
                first: old_first,
                second: old_second,
            } => {
                kept_node.kind = DockNodeKind::Split {
                    axis: old_axis,
                    ratio: old_ratio,
                    first: old_first,
                    second: old_second,
                };
                if let Some(c) = self.nodes.get_mut(&old_first) {
                    c.parent = Some(kept_id);
                }
                if let Some(c) = self.nodes.get_mut(&old_second) {
                    c.parent = Some(kept_id);
                }
            }
        }

        let new_node = DockNode::new_leaf(new_id, Some(target), self.config.default_min_size);

        let (first, second, initial_ratio) = if zone.is_first_child() {
            (new_id, kept_id, ratio)
        } else {
            (kept_id, new_id, 1.0 - ratio)
        };

        self.nodes.insert(kept_id, kept_node);
        self.nodes.insert(new_id, new_node);

        if let Some(parent_node) = self.nodes.get_mut(&target) {
            parent_node.kind = DockNodeKind::Split {
                axis,
                ratio: initial_ratio.clamp(0.0, 1.0),
                first,
                second,
            };
            parent_node.tabs.clear();
            parent_node.active_tab = None;
        }

        self.layout();
        Some((kept_id, new_id))
    }

    /// Docks `window_id` into `target` in the specified `zone`.
    ///
    /// - If `window_id` is already docked elsewhere in this `DockSpace`, it is undocked first.
    /// - If `target` is an empty leaf, `window_id` is placed directly into `target` without splitting.
    /// - If `zone == DockZone::Center` and `target` is a leaf, `window_id` is appended as a tab and activated.
    /// - If `zone` is an edge zone (`Left`/`Right`/`Top`/`Bottom`), `target` is split and `window_id`
    ///   is docked into the new leaf node.
    ///
    /// Returns the leaf [`DockNodeId`] now hosting `window_id`.
    pub fn dock_window(
        &mut self,
        target: DockNodeId,
        window_id: Id,
        zone: DockZone,
    ) -> Option<DockNodeId> {
        if !self.nodes.contains_key(&target) {
            return None;
        }

        // Handle docking a window that is already inside this dock space.
        if let Some(existing_node) = self.find_window(window_id) {
            if existing_node == target && zone == DockZone::Center {
                self.set_active_tab(target, window_id);
                return Some(target);
            }
            let target_is_same_singleton = existing_node == target
                && self
                    .nodes
                    .get(&existing_node)
                    .is_some_and(|n| n.tab_count() == 1);
            if target_is_same_singleton {
                return Some(target);
            }
            self.undock_window(window_id);
            // If collapsing the old branch removed `target`, fall back to root.
            if !self.nodes.contains_key(&target) {
                return self.dock_window(self.root, window_id, zone);
            }
        }

        let target_is_empty_leaf = self
            .nodes
            .get(&target)
            .is_some_and(DockNode::is_empty);

        if target_is_empty_leaf || zone == DockZone::Center {
            let host_id = if self.nodes.get(&target).is_some_and(DockNode::is_leaf) {
                target
            } else {
                // Center-docking onto a split node places the tab into its first leaf descendant.
                self.first_leaf(target)?
            };
            if self.add_tab(host_id, window_id) {
                return Some(host_id);
            }
            return None;
        }

        let (_, new_leaf) = self.split_node(target, zone, self.config.default_split_ratio)?;
        if self.add_tab(new_leaf, window_id) {
            Some(new_leaf)
        } else {
            None
        }
    }

    fn first_leaf(&self, node_id: DockNodeId) -> Option<DockNodeId> {
        let mut current = node_id;
        loop {
            match self.nodes.get(&current)?.kind {
                DockNodeKind::Leaf => return Some(current),
                DockNodeKind::Split { first, .. } => current = first,
            }
        }
    }

    /// Appends `window_id` as a tab on a leaf node and marks it active.
    ///
    /// Returns `false` if `node_id` does not exist or is not a leaf node.
    pub fn add_tab(&mut self, node_id: DockNodeId, window_id: Id) -> bool {
        if let Some(prev) = self.window_to_node.get(&window_id).copied() {
            if prev == node_id {
                return self.set_active_tab(node_id, window_id);
            }
            self.undock_window(window_id);
            if !self.nodes.contains_key(&node_id) {
                return false;
            }
        }

        let Some(node) = self.nodes.get_mut(&node_id) else {
            return false;
        };
        if !node.is_leaf() {
            return false;
        }
        if !node.tabs.contains(&window_id) {
            node.tabs.push(window_id);
        }
        node.active_tab = Some(window_id);
        self.window_to_node.insert(window_id, node_id);
        true
    }

    /// Selects `window_id` as the active tab of `node_id`.
    pub fn set_active_tab(&mut self, node_id: DockNodeId, window_id: Id) -> bool {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return false;
        };
        if !node.is_leaf() || !node.tabs.contains(&window_id) {
            return false;
        }
        node.active_tab = Some(window_id);
        true
    }

    /// Reorders `window_id` to `new_index` within its host node's tab list.
    pub fn move_tab(&mut self, node_id: DockNodeId, window_id: Id, new_index: usize) -> bool {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return false;
        };
        if !node.is_leaf() {
            return false;
        }
        let Some(old_index) = node.tabs.iter().position(|&id| id == window_id) else {
            return false;
        };
        let clamped = new_index.min(node.tabs.len().saturating_sub(1));
        if old_index == clamped {
            return true;
        }
        let item = node.tabs.remove(old_index);
        node.tabs.insert(clamped, item);
        true
    }

    /// Removes `window_id` from its host leaf node.
    ///
    /// If the removed window was active, a neighboring tab is selected. If the host
    /// leaf becomes empty and is not the root, its parent split is collapsed so the
    /// sibling subtree takes its place.
    pub fn undock_window(&mut self, window_id: Id) -> bool {
        let Some(node_id) = self.window_to_node.remove(&window_id) else {
            return false;
        };

        let should_merge = if let Some(node) = self.nodes.get_mut(&node_id) {
            if let Some(pos) = node.tabs.iter().position(|&id| id == window_id) {
                node.tabs.remove(pos);
                if node.active_tab == Some(window_id) {
                    node.active_tab = if node.tabs.is_empty() {
                        None
                    } else {
                        let next_idx = pos.min(node.tabs.len() - 1);
                        Some(node.tabs[next_idx])
                    };
                }
            }
            node.tabs.is_empty() && node.parent.is_some()
        } else {
            return false;
        };

        if should_merge {
            self.merge_node(node_id);
        } else {
            self.layout();
        }
        true
    }

    /// Collapses an empty leaf node by removing both it and its parent split node,
    /// promoting the sibling node into the parent's slot.
    ///
    /// Returns the promoted sibling [`DockNodeId`], or `None` if `empty_node` is missing,
    /// is the root node, or still has tabs.
    pub fn merge_node(&mut self, empty_node: DockNodeId) -> Option<DockNodeId> {
        let (is_empty_leaf, parent_id) = {
            let node = self.nodes.get(&empty_node)?;
            (node.is_empty(), node.parent)
        };
        if !is_empty_leaf {
            return None;
        }
        let parent_id = parent_id?;

        let (grandparent_id, sibling_id) = match self.nodes.get(&parent_id)? {
            DockNode {
                parent,
                kind: DockNodeKind::Split { first, second, .. },
                ..
            } => {
                let sibling = if *first == empty_node {
                    *second
                } else if *second == empty_node {
                    *first
                } else {
                    return None;
                };
                (*parent, sibling)
            }
            _ => return None,
        };

        // Remove empty leaf and parent split node.
        self.nodes.remove(&empty_node);
        self.nodes.remove(&parent_id);

        // Re-parent promoted sibling into the grandparent (or root).
        if let Some(sibling) = self.nodes.get_mut(&sibling_id) {
            sibling.parent = grandparent_id;
        }

        match grandparent_id {
            None => {
                self.root = sibling_id;
            }
            Some(gp_id) => {
                if let Some(gp) = self.nodes.get_mut(&gp_id) {
                    if let DockNodeKind::Split {
                        ref mut first,
                        ref mut second,
                        ..
                    } = gp.kind
                    {
                        if *first == parent_id {
                            *first = sibling_id;
                        } else if *second == parent_id {
                            *second = sibling_id;
                        }
                    }
                }
            }
        }

        self.layout();
        Some(sibling_id)
    }

    /// Sets a split node's ratio, clamping against both children's effective minimum sizes,
    /// and recomputes layout. Returns the clamped ratio applied.
    pub fn set_split_ratio(&mut self, split_node_id: DockNodeId, ratio: f32) -> Option<f32> {
        let (axis, first, second, rect) = match self.nodes.get(&split_node_id)? {
            DockNode {
                rect,
                kind:
                    DockNodeKind::Split {
                        axis,
                        first,
                        second,
                        ..
                    },
                ..
            } => (*axis, *first, *second, *rect),
            _ => return None,
        };

        let clamped = self.clamp_ratio_for_rect(axis, ratio, first, second, rect);
        if let Some(node) = self.nodes.get_mut(&split_node_id) {
            node.kind = DockNodeKind::Split {
                axis,
                ratio: clamped,
                first,
                second,
            };
        }
        self.layout();
        Some(clamped)
    }

    /// Updates a split node's ratio so the splitter bar follows `cursor_pos`, clamped to min sizes.
    pub fn resize_split_at(&mut self, split_node_id: DockNodeId, cursor_pos: Vec2) -> Option<f32> {
        let (axis, rect) = match self.nodes.get(&split_node_id)? {
            DockNode {
                rect,
                kind: DockNodeKind::Split { axis, .. },
                ..
            } => (*axis, *rect),
            _ => return None,
        };

        let thickness = self.config.splitter_thickness;
        let desired_ratio = match axis {
            SplitAxis::Horizontal => {
                let avail = (rect.width() - thickness).max(0.0);
                if avail <= f32::EPSILON {
                    0.5
                } else {
                    (cursor_pos.x - rect.min.x - thickness * 0.5) / avail
                }
            }
            SplitAxis::Vertical => {
                let avail = (rect.height() - thickness).max(0.0);
                if avail <= f32::EPSILON {
                    0.5
                } else {
                    (cursor_pos.y - rect.min.y - thickness * 0.5) / avail
                }
            }
        };

        self.set_split_ratio(split_node_id, desired_ratio)
    }

    /// Finds the leaf node whose rectangle contains `pos`.
    pub fn hit_test_leaf(&self, pos: Vec2) -> Option<DockNodeId> {
        self.hit_test_leaf_in(self.root, pos)
    }

    fn hit_test_leaf_in(&self, node_id: DockNodeId, pos: Vec2) -> Option<DockNodeId> {
        let node = self.nodes.get(&node_id)?;
        if !rect_contains_inclusive(node.rect, pos) {
            return None;
        }
        match node.kind {
            DockNodeKind::Leaf => Some(node_id),
            DockNodeKind::Split { first, second, .. } => self
                .hit_test_leaf_in(first, pos)
                .or_else(|| self.hit_test_leaf_in(second, pos)),
        }
    }

    /// Classifies `pos` into one of the five [`DockZone`]s inside `rect`.
    ///
    /// Returns `None` if `pos` is outside `rect`. In corner regions where two edge bands
    /// overlap, the closer edge in normalized coordinates wins.
    pub fn compute_drop_zone(&self, rect: Rect, pos: Vec2) -> Option<DockZone> {
        let rect = normalize_rect(rect);
        if !rect_contains_inclusive(rect, pos) {
            return None;
        }
        let w = rect.width();
        let h = rect.height();
        if w <= f32::EPSILON || h <= f32::EPSILON {
            return Some(DockZone::Center);
        }

        let nx = ((pos.x - rect.min.x) / w).clamp(0.0, 1.0);
        let ny = ((pos.y - rect.min.y) / h).clamp(0.0, 1.0);
        let edge = self.config.edge_zone_fraction;

        let d_left = nx;
        let d_right = 1.0 - nx;
        let d_top = ny;
        let d_bottom = 1.0 - ny;

        let mut best: Option<(DockZone, f32)> = None;
        for (zone, dist) in [
            (DockZone::Left, d_left),
            (DockZone::Right, d_right),
            (DockZone::Top, d_top),
            (DockZone::Bottom, d_bottom),
        ] {
            if dist <= edge && best.is_none_or(|(_, best_dist)| dist < best_dist) {
                best = Some((zone, dist));
            }
        }

        Some(best.map_or(DockZone::Center, |(zone, _)| zone))
    }

    /// Computes the preview rectangle inside `target_rect` for a given [`DockZone`].
    pub fn drop_preview_rect(&self, target_rect: Rect, zone: DockZone) -> Rect {
        let r = normalize_rect(target_rect);
        let f = self.config.preview_split_fraction;
        match zone {
            DockZone::Center => r,
            DockZone::Left => Rect::from_coords(r.min.x, r.min.y, r.min.x + r.width() * f, r.max.y),
            DockZone::Right => {
                Rect::from_coords(r.max.x - r.width() * f, r.min.y, r.max.x, r.max.y)
            }
            DockZone::Top => Rect::from_coords(r.min.x, r.min.y, r.max.x, r.min.y + r.height() * f),
            DockZone::Bottom => {
                Rect::from_coords(r.min.x, r.max.y - r.height() * f, r.max.x, r.max.y)
            }
        }
    }

    /// Performs a full 5-zone drag-hover test at `pos`, returning the target leaf node,
    /// classified zone, and preview rectangle.
    pub fn drag_hover(&self, pos: Vec2) -> Option<DockDropPreview> {
        let target_node = self.hit_test_leaf(pos)?;
        let rect = self.nodes.get(&target_node)?.rect;
        let zone = self.compute_drop_zone(rect, pos)?;
        let preview_rect = self.drop_preview_rect(rect, zone);
        Some(DockDropPreview {
            target_node,
            zone,
            rect: preview_rect,
        })
    }

    /// Verifies structural invariants of the docking tree.
    pub fn validate(&self) -> Result<(), &'static str> {
        let root_node = self.nodes.get(&self.root).ok_or("missing root node")?;
        if root_node.parent.is_some() {
            return Err("root node must not have a parent");
        }

        let mut visited = BTreeSet::new();
        let mut indexed_windows = BTreeMap::new();
        self.validate_node(self.root, None, &mut visited, &mut indexed_windows)?;

        if visited.len() != self.nodes.len() {
            return Err("orphan node detected");
        }
        if indexed_windows != self.window_to_node {
            return Err("window_to_node index out of sync");
        }
        Ok(())
    }

    fn validate_node(
        &self,
        node_id: DockNodeId,
        expected_parent: Option<DockNodeId>,
        visited: &mut BTreeSet<DockNodeId>,
        indexed_windows: &mut BTreeMap<Id, DockNodeId>,
    ) -> Result<(), &'static str> {
        if !visited.insert(node_id) {
            return Err("cycle detected in dock tree");
        }
        let node = self.nodes.get(&node_id).ok_or("dangling child reference")?;
        if node.parent != expected_parent {
            return Err("parent pointer mismatch");
        }

        match node.kind {
            DockNodeKind::Leaf => {
                for &win_id in &node.tabs {
                    if indexed_windows.insert(win_id, node_id).is_some() {
                        return Err("duplicate window docked across nodes");
                    }
                }
                match node.active_tab {
                    Some(active) if !node.tabs.contains(&active) => {
                        return Err("active_tab is not in tabs list");
                    }
                    None if !node.tabs.is_empty() => {
                        return Err("non-empty leaf has no active_tab");
                    }
                    _ => {}
                }
            }
            DockNodeKind::Split {
                first,
                second,
                ratio,
                ..
            } => {
                if !node.tabs.is_empty() || node.active_tab.is_some() {
                    return Err("split node must not host tabs");
                }
                if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
                    return Err("split ratio out of [0.0, 1.0]");
                }
                if first == second {
                    return Err("split children must be distinct");
                }
                self.validate_node(first, Some(node_id), visited, indexed_windows)?;
                self.validate_node(second, Some(node_id), visited, indexed_windows)?;
            }
        }
        Ok(())
    }

    fn alloc_id(&mut self) -> DockNodeId {
        let id = DockNodeId(self.next_id);
        self.next_id = self.next_id.checked_add(1).expect("DockNodeId overflow");
        id
    }
}

#[inline]
fn normalize_rect(r: Rect) -> Rect {
    Rect::from_coords(
        r.min.x.min(r.max.x),
        r.min.y.min(r.max.y),
        r.min.x.max(r.max.x),
        r.min.y.max(r.max.y),
    )
}

#[inline]
fn sanitize_min_size(v: Vec2) -> Vec2 {
    Vec2::new(
        if v.x.is_finite() { v.x.max(0.0) } else { 0.0 },
        if v.y.is_finite() { v.y.max(0.0) } else { 0.0 },
    )
}

#[inline]
fn sanitize_config(mut config: DockConfig) -> DockConfig {
    config.default_split_ratio = if config.default_split_ratio.is_finite() {
        config.default_split_ratio.clamp(0.05, 0.95)
    } else {
        0.5
    };
    config.splitter_thickness = if config.splitter_thickness.is_finite() {
        config.splitter_thickness.max(0.0)
    } else {
        4.0
    };
    config.default_min_size = sanitize_min_size(config.default_min_size);
    config.edge_zone_fraction = if config.edge_zone_fraction.is_finite() {
        config.edge_zone_fraction.clamp(0.05, 0.49)
    } else {
        0.25
    };
    config.preview_split_fraction = if config.preview_split_fraction.is_finite() {
        config.preview_split_fraction.clamp(0.1, 0.9)
    } else {
        0.5
    };
    config
}

#[inline]
fn rect_contains_inclusive(r: Rect, p: Vec2) -> bool {
    p.x >= r.min.x && p.x <= r.max.x && p.y >= r.min.y && p.y <= r.max.y
}

fn split_rect(rect: Rect, axis: SplitAxis, ratio: f32, thickness: f32) -> (Rect, Rect) {
    match axis {
        SplitAxis::Horizontal => {
            let avail = (rect.width() - thickness).max(0.0);
            let first_w = avail * ratio;
            let gap = rect.width() - avail;
            let first = Rect::from_coords(rect.min.x, rect.min.y, rect.min.x + first_w, rect.max.y);
            let second = Rect::from_coords(
                rect.min.x + first_w + gap,
                rect.min.y,
                rect.max.x,
                rect.max.y,
            );
            (first, second)
        }
        SplitAxis::Vertical => {
            let avail = (rect.height() - thickness).max(0.0);
            let first_h = avail * ratio;
            let gap = rect.height() - avail;
            let first = Rect::from_coords(rect.min.x, rect.min.y, rect.max.x, rect.min.y + first_h);
            let second = Rect::from_coords(
                rect.min.x,
                rect.min.y + first_h + gap,
                rect.max.x,
                rect.max.y,
            );
            (first, second)
        }
    }
}

fn splitter_rect(rect: Rect, axis: SplitAxis, ratio: f32, thickness: f32) -> Rect {
    let (first, second) = split_rect(rect, axis, ratio, thickness);
    match axis {
        SplitAxis::Horizontal => Rect::from_coords(first.max.x, rect.min.y, second.min.x, rect.max.y),
        SplitAxis::Vertical => Rect::from_coords(rect.min.x, first.max.y, rect.max.x, second.min.y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    fn bounds_1000x600() -> Rect {
        Rect::from_coords(0.0, 0.0, 1000.0, 600.0)
    }

    #[test]
    fn new_dockspace_has_single_empty_root() {
        let ds = DockSpace::new(bounds_1000x600());
        assert_eq!(ds.node_count(), 1);
        assert_eq!(ds.leaf_ids(), vec![ds.root()]);
        let root = ds.node(ds.root()).unwrap();
        assert!(root.is_empty());
        assert_eq!(root.rect, bounds_1000x600());
        assert_eq!(ds.validate(), Ok(()));
    }

    #[test]
    fn dock_multiple_tabs_and_switch_active() {
        let mut ds = DockSpace::new(bounds_1000x600());
        let root = ds.root();

        let w1 = Id(10);
        let w2 = Id(20);
        let w3 = Id(30);

        assert_eq!(ds.dock_window(root, w1, DockZone::Center), Some(root));
        assert_eq!(ds.dock_window(root, w2, DockZone::Center), Some(root));
        assert_eq!(ds.dock_window(root, w3, DockZone::Left), ds.find_window(w3));

        // w3 was split into a new left leaf, w1 and w2 stay together as tabs.
        let left = ds.find_window(w3).unwrap();
        let right = ds.find_window(w1).unwrap();
        assert_ne!(left, right);
        assert_eq!(ds.find_window(w2), Some(right));

        let right_node = ds.node(right).unwrap();
        assert_eq!(right_node.tabs, vec![w1, w2]);
        assert_eq!(right_node.active_tab, Some(w2));
        assert_eq!(right_node.active_tab_index(), Some(1));

        assert!(ds.set_active_tab(right, w1));
        assert_eq!(ds.node(right).unwrap().active_tab, Some(w1));

        assert!(ds.move_tab(right, w2, 0));
        assert_eq!(ds.node(right).unwrap().tabs, vec![w2, w1]);

        assert_eq!(ds.validate(), Ok(()));
    }

    #[test]
    fn dock_into_empty_root_does_not_split() {
        let mut ds = DockSpace::new(bounds_1000x600());
        let root = ds.root();
        let w1 = Id(1);

        let hosted = ds.dock_window(root, w1, DockZone::Left).unwrap();
        assert_eq!(hosted, root);
        assert_eq!(ds.node_count(), 1);
        assert_eq!(ds.node(root).unwrap().tabs, vec![w1]);
        assert_eq!(ds.validate(), Ok(()));
    }

    #[test]
    fn split_all_four_directions_and_layout() {
        let mut ds = DockSpace::new(bounds_1000x600());
        let w_center = Id(1);
        let w_left = Id(2);
        let w_right = Id(3);
        let w_top = Id(4);
        let w_bottom = Id(5);

        let center = ds.dock_window(ds.root(), w_center, DockZone::Center).unwrap();
        let left = ds.dock_window(center, w_left, DockZone::Left).unwrap();
        let center = ds.find_window(w_center).unwrap();
        let right = ds.dock_window(center, w_right, DockZone::Right).unwrap();
        let center = ds.find_window(w_center).unwrap();
        let top = ds.dock_window(center, w_top, DockZone::Top).unwrap();
        let center = ds.find_window(w_center).unwrap();
        let bottom = ds.dock_window(center, w_bottom, DockZone::Bottom).unwrap();
        let center = ds.find_window(w_center).unwrap();

        let r_left = ds.node(left).unwrap().rect;
        let r_right = ds.node(right).unwrap().rect;
        let r_top = ds.node(top).unwrap().rect;
        let r_bottom = ds.node(bottom).unwrap().rect;
        let r_center = ds.node(center).unwrap().rect;

        assert!(r_left.max.x < r_center.min.x);
        assert!(r_center.max.x < r_right.min.x);
        assert!(r_top.max.y < r_center.min.y);
        assert!(r_center.max.y < r_bottom.min.y);
        assert_eq!(ds.leaf_ids().len(), 5);
        assert_eq!(ds.splitters().len(), 4);
        assert_eq!(ds.validate(), Ok(()));
    }

    #[test]
    fn ratio_resize_clamps_to_min_size() {
        let cfg = DockConfig {
            splitter_thickness: 4.0,
            default_min_size: Vec2::new(100.0, 80.0),
            ..DockConfig::default()
        };
        let mut ds = DockSpace::with_config(Rect::from_coords(0.0, 0.0, 504.0, 300.0), cfg);
        let w1 = Id(1);
        let w2 = Id(2);

        let root = ds.dock_window(ds.root(), w1, DockZone::Center).unwrap();
        let second = ds.dock_window(root, w2, DockZone::Right).unwrap();
        let first = ds.find_window(w1).unwrap();
        let split_id = ds.root();

        // Available width = 504 - 4 = 500; min_size.x = 100 => ratio clamped to [0.2, 0.8].
        let applied_low = ds.set_split_ratio(split_id, 0.02).unwrap();
        assert!(approx_eq(applied_low, 0.2));
        assert!(approx_eq(ds.node(first).unwrap().rect.width(), 100.0));

        let applied_high = ds.set_split_ratio(split_id, 0.99).unwrap();
        assert!(approx_eq(applied_high, 0.8));
        assert!(approx_eq(ds.node(second).unwrap().rect.width(), 100.0));

        // Dragging splitter bar to midpoint (252, 150) sets ratio to 0.5.
        let applied_mid = ds.resize_split_at(split_id, Vec2::new(252.0, 150.0)).unwrap();
        assert!(approx_eq(applied_mid, 0.5));
        assert!(approx_eq(ds.node(first).unwrap().rect.width(), 250.0));
        assert!(approx_eq(ds.node(second).unwrap().rect.width(), 250.0));

        // Splitter hit-test succeeds on the divider bar.
        let hit = ds.splitter_at(Vec2::new(252.0, 150.0)).unwrap();
        assert_eq!(hit.node_id, split_id);
        assert_eq!(hit.axis, SplitAxis::Horizontal);
        assert_eq!(ds.validate(), Ok(()));
    }

    #[test]
    fn undock_collapses_empty_branch_and_updates_active_tab() {
        let mut ds = DockSpace::new(bounds_1000x600());
        let w1 = Id(1);
        let w2 = Id(2);
        let w3 = Id(3);

        let n1 = ds.dock_window(ds.root(), w1, DockZone::Center).unwrap();
        ds.dock_window(n1, w2, DockZone::Center);
        let n_right = ds.dock_window(n1, w3, DockZone::Right).unwrap();
        let n_left = ds.find_window(w1).unwrap();

        assert_eq!(ds.node_count(), 3);

        // Undocking w3 empties the right branch and collapses the split back to n_left as root.
        assert!(ds.undock_window(w3));
        assert_eq!(ds.find_window(w3), None);
        assert_eq!(ds.node_count(), 1);
        assert_eq!(ds.root(), n_left);
        assert_eq!(ds.node(n_left).unwrap().rect, bounds_1000x600());
        assert_ne!(n_right, ds.root());

        // Undocking active tab w2 promotes w1.
        assert_eq!(ds.node(n_left).unwrap().active_tab, Some(w2));
        assert!(ds.undock_window(w2));
        assert_eq!(ds.node(n_left).unwrap().active_tab, Some(w1));

        // Undocking last window leaves root empty (still valid).
        assert!(ds.undock_window(w1));
        assert!(ds.node(ds.root()).unwrap().is_empty());
        assert_eq!(ds.validate(), Ok(()));
    }

    #[test]
    fn five_zone_drag_hover_and_preview_rects() {
        let ds = DockSpace::new(Rect::from_coords(100.0, 100.0, 500.0, 300.0));
        let root = ds.root();

        // Center
        let c = ds.drag_hover(Vec2::new(300.0, 200.0)).unwrap();
        assert_eq!(c.target_node, root);
        assert_eq!(c.zone, DockZone::Center);
        assert_eq!(c.rect, Rect::from_coords(100.0, 100.0, 500.0, 300.0));

        // Left
        let l = ds.drag_hover(Vec2::new(110.0, 200.0)).unwrap();
        assert_eq!(l.zone, DockZone::Left);
        assert_eq!(l.rect, Rect::from_coords(100.0, 100.0, 300.0, 300.0));

        // Right
        let r = ds.drag_hover(Vec2::new(490.0, 200.0)).unwrap();
        assert_eq!(r.zone, DockZone::Right);
        assert_eq!(r.rect, Rect::from_coords(300.0, 100.0, 500.0, 300.0));

        // Top
        let t = ds.drag_hover(Vec2::new(300.0, 110.0)).unwrap();
        assert_eq!(t.zone, DockZone::Top);
        assert_eq!(t.rect, Rect::from_coords(100.0, 100.0, 500.0, 200.0));

        // Bottom
        let b = ds.drag_hover(Vec2::new(300.0, 290.0)).unwrap();
        assert_eq!(b.zone, DockZone::Bottom);
        assert_eq!(b.rect, Rect::from_coords(100.0, 200.0, 500.0, 300.0));

        // Outside
        assert!(ds.drag_hover(Vec2::new(50.0, 200.0)).is_none());
    }

    #[test]
    fn redocking_window_moves_it_without_duplication() {
        let mut ds = DockSpace::new(bounds_1000x600());
        let w1 = Id(1);
        let w2 = Id(2);

        let a = ds.dock_window(ds.root(), w1, DockZone::Center).unwrap();
        let b = ds.dock_window(a, w2, DockZone::Right).unwrap();

        // Redock w1 onto b as a tab; node a collapses automatically.
        let dest = ds.dock_window(b, w1, DockZone::Center).unwrap();
        assert_eq!(dest, b);
        assert_eq!(ds.node_count(), 1);
        assert_eq!(ds.node(b).unwrap().tabs, vec![w2, w1]);
        assert_eq!(ds.validate(), Ok(()));
    }
}
