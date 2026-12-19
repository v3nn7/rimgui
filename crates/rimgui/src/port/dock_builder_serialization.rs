// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui docking INI persistence, tree validation, repair, cloning, and
//! structural diffing.
//!
//! Pure safe Rust 1:1 port of Dear ImGui's `DockSettingsHandler_*` INI format
//! (`[Docking][Data]` plus `DockId=`/`DockOrder=` entries in `[Window][Name]`
//! sections) together with deterministic tree validation, automated corruption
//! recovery, cycle-safe subtree cloning, and epsilon-aware structural diffing.
//!
//! # Example INI layout
//! ```ini
//! [Window][Inspector]
//! Pos=0,22
//! Size=280,400
//! Collapsed=0
//! DockId=0x00000003,0
//!
//! [Docking][Data]
//! DockSpace       ID=0x08BD597D Window=0x1BBC0F80 Pos=0,22 Size=1280,698 Split=X
//!   DockNode      ID=0x00000001 Parent=0x08BD597D SizeRef=280,698 Split=Y
//!     DockNode    ID=0x00000003 Parent=0x00000001 SizeRef=280,400 Selected=0x1234ABCD
//!     DockNode    ID=0x00000004 Parent=0x00000001 SizeRef=280,298 CentralNode=1 HiddenTabBar=1
//!   DockNode      ID=0x00000002 Parent=0x08BD597D SizeRef=1000,698 Selected=0x5678EF01
//! ```
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, zero
//! `Rc<RefCell<_>>`. Serialization writes through [`core::fmt::Write`] so
//! callers can target either [`String`] or [`crate::types::StackFmt`].

use core::fmt::Write as _;
use std::collections::{HashMap, HashSet};

use crate::port::docking_node::{DockAxis, DockNodeFlags};
use crate::types::{Id, Vec2, hash_str};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Dear ImGui INI section type for docking tree records.
pub const DOCKING_SECTION_TYPE: &str = "Docking";

/// Dear ImGui INI section name for docking tree records.
pub const DOCKING_SECTION_NAME: &str = "Data";

/// Dear ImGui INI section type for window records carrying `DockId=`.
pub const WINDOW_SECTION_TYPE: &str = "Window";

/// Default maximum allowed dock tree depth during validation and repair.
pub const DEFAULT_MAX_TREE_DEPTH: usize = 64;

/// Default maximum allowed node count accepted during validation and parsing.
pub const MAX_DOCK_NODES: usize = 16_384;

/// Default fallback size reference for nodes lacking valid geometry.
pub const DEFAULT_DOCK_NODE_SIZE: Vec2 = Vec2 { x: 400.0, y: 300.0 };

/// Default split ratio when child sizes are unavailable or invalid.
pub const DEFAULT_SPLIT_RATIO: f32 = 0.5;

/// Minimum allowed split ratio after sanitization.
pub const MIN_SPLIT_RATIO: f32 = 0.05;

/// Maximum allowed split ratio after sanitization.
pub const MAX_SPLIT_RATIO: f32 = 0.95;

/// Default indentation width (spaces) per tree level when serializing INI.
pub const INDENT_PER_DEPTH: usize = 2;

/// Default epsilon for floating-point comparisons in [`diff_dock_trees`].
pub const DEFAULT_DIFF_EPSILON: f32 = 1e-4;

// ---------------------------------------------------------------------------
// DockNodeRecord
// ---------------------------------------------------------------------------

/// Persisted representation of a single `DockSpace` or `DockNode` line in
/// `[Docking][Data]`.
#[derive(Clone, Debug, PartialEq)]
pub struct DockNodeRecord {
    /// Unique identifier for this node (`ID=0x...`).
    pub id: Id,
    /// Parent node identifier (`Parent=0x...`), or [`Id::INVALID`] for roots.
    pub parent_id: Id,
    /// Host window identifier for `DockSpace` roots (`Window=0x...`).
    pub window_id: Id,
    /// Child node IDs (`[left/top, right/bottom]`). Rebuilt from `parent_id`
    /// relationships via [`DockSettingsStore::recompute_child_links`].
    pub child_ids: [Id; 2],
    /// Split axis (`Split=X` or `Split=Y`), or [`DockAxis::None`] for leaves.
    pub split_axis: DockAxis,
    /// Optional explicit split ratio (`SplitRatio=0.2500`).
    pub split_ratio: Option<f32>,
    /// Root node position (`Pos=x,y`).
    pub pos: Vec2,
    /// Root node size (`Size=w,h`).
    pub size: Vec2,
    /// Child node preferred size reference (`SizeRef=w,h`).
    pub size_ref: Vec2,
    pub has_pos: bool,
    pub has_size: bool,
    pub has_size_ref: bool,
    /// Selected tab/window ID in this node (`Selected=0x...`).
    pub selected_tab_id: Id,
    /// Optional docking window class filter (`ClassId=0x...`).
    pub class_id: Id,
    /// Persisted dock node flags.
    pub flags: DockNodeFlags,
    /// Logical depth in the tree (`0` for root nodes).
    pub depth: u16,
    /// `true` when serialized as `DockSpace` rather than `DockNode`.
    pub is_dock_space: bool,
    /// `true` when marked `CentralNode=1`.
    pub is_central_node: bool,
    /// 1-based source line number when parsed from INI, or `0` if synthetic.
    pub line_index: usize,
}

impl Default for DockNodeRecord {
    #[inline]
    fn default() -> Self {
        Self::new(Id::INVALID)
    }
}

impl DockNodeRecord {
    /// Creates an empty node record with the given `id`.
    #[inline]
    pub const fn new(id: Id) -> Self {
        Self {
            id,
            parent_id: Id::INVALID,
            window_id: Id::INVALID,
            child_ids: [Id::INVALID, Id::INVALID],
            split_axis: DockAxis::None,
            split_ratio: None,
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            size_ref: Vec2::ZERO,
            has_pos: false,
            has_size: false,
            has_size_ref: false,
            selected_tab_id: Id::INVALID,
            class_id: Id::INVALID,
            flags: DockNodeFlags::NONE,
            depth: 0,
            is_dock_space: false,
            is_central_node: false,
            line_index: 0,
        }
    }

    /// Creates a root `DockSpace` record with position and size.
    pub fn dock_space(id: Id, window_id: Id, pos: Vec2, size: Vec2) -> Self {
        let mut rec = Self::new(id);
        rec.window_id = window_id;
        rec.pos = pos;
        rec.size = size;
        rec.has_pos = true;
        rec.has_size = size.x.is_finite() && size.y.is_finite() && size.x > 0.0 && size.y > 0.0;
        rec.is_dock_space = true;
        rec.flags.insert(DockNodeFlags::DOCK_SPACE);
        rec
    }

    /// Creates a child `DockNode` record attached to `parent_id`.
    pub fn child(id: Id, parent_id: Id, size_ref: Vec2) -> Self {
        let mut rec = Self::new(id);
        rec.parent_id = parent_id;
        rec.size_ref = size_ref;
        rec.has_size_ref = size_ref.x.is_finite()
            && size_ref.y.is_finite()
            && size_ref.x > 0.0
            && size_ref.y > 0.0;
        rec
    }

    /// Returns `true` when this node has no valid parent.
    #[inline]
    pub const fn is_root(&self) -> bool {
        !self.parent_id.is_valid()
    }

    /// Returns `true` when this node has a split axis (`X` or `Y`).
    #[inline]
    pub const fn is_split_node(&self) -> bool {
        !matches!(self.split_axis, DockAxis::None)
    }

    /// Returns `true` when either child slot holds a valid node ID.
    #[inline]
    pub const fn has_child_links(&self) -> bool {
        self.child_ids[0].is_valid() || self.child_ids[1].is_valid()
    }

    /// Returns `true` when this node is a leaf (no split axis and no children).
    #[inline]
    pub const fn is_leaf_node(&self) -> bool {
        !self.is_split_node() && !self.has_child_links()
    }

    /// Number of valid child slots (`0`, `1`, or `2`).
    #[inline]
    pub const fn child_count(&self) -> usize {
        (self.child_ids[0].is_valid() as usize) + (self.child_ids[1].is_valid() as usize)
    }

    /// Returns `true` when `size` is finite and strictly positive on both axes.
    #[inline]
    pub fn has_valid_size(&self) -> bool {
        self.has_size
            && self.size.x.is_finite()
            && self.size.y.is_finite()
            && self.size.x > 0.0
            && self.size.y > 0.0
    }

    /// Returns `true` when `size_ref` is finite and strictly positive on both axes.
    #[inline]
    pub fn has_valid_size_ref(&self) -> bool {
        self.has_size_ref
            && self.size_ref.x.is_finite()
            && self.size_ref.y.is_finite()
            && self.size_ref.x > 0.0
            && self.size_ref.y > 0.0
    }

    /// Synchronizes `is_dock_space` and `is_central_node` booleans from `flags`
    /// and ensures the matching flag bits are set in `flags`.
    #[inline]
    pub fn sync_flag_booleans(&mut self) {
        let dock_space = self.is_dock_space || self.flags.contains(DockNodeFlags::DOCK_SPACE);
        let central = self.is_central_node || self.flags.contains(DockNodeFlags::CENTRAL_NODE);
        self.is_dock_space = dock_space;
        self.is_central_node = central;
        self.flags.set(DockNodeFlags::DOCK_SPACE, dock_space);
        self.flags.set(DockNodeFlags::CENTRAL_NODE, central);
    }

    /// Returns `self.flags` with `DOCK_SPACE` and `CENTRAL_NODE` reflecting the
    /// boolean fields.
    #[inline]
    pub fn effective_flags(&self) -> DockNodeFlags {
        let mut f = self.flags;
        f.set(DockNodeFlags::DOCK_SPACE, self.is_dock_space);
        f.set(DockNodeFlags::CENTRAL_NODE, self.is_central_node);
        f
    }

    /// Computes the effective split ratio in `[MIN_SPLIT_RATIO, MAX_SPLIT_RATIO]`,
    /// preferring explicit `split_ratio`, then deriving from child `size_ref`s.
    pub fn effective_split_ratio(
        &self,
        child_0: Option<&DockNodeRecord>,
        child_1: Option<&DockNodeRecord>,
    ) -> f32 {
        if let Some(r) = self.split_ratio {
            if r.is_finite() {
                return r.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
            }
        }
        let (Some(c0), Some(c1)) = (child_0, child_1) else {
            return DEFAULT_SPLIT_RATIO;
        };
        let (s0, s1) = match self.split_axis {
            DockAxis::X => (c0.size_ref.x, c1.size_ref.x),
            DockAxis::Y => (c0.size_ref.y, c1.size_ref.y),
            DockAxis::None => return DEFAULT_SPLIT_RATIO,
        };
        if s0.is_finite() && s1.is_finite() && s0 > 0.0 && s1 > 0.0 {
            let total = s0 + s1;
            if total.is_finite() && total > 0.0 {
                return (s0 / total).clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO);
            }
        }
        DEFAULT_SPLIT_RATIO
    }

    /// Clears layout geometry fields while preserving node identity and flags.
    pub fn reset_layout(&mut self) {
        self.pos = Vec2::ZERO;
        self.size = Vec2::ZERO;
        self.size_ref = Vec2::ZERO;
        self.has_pos = false;
        self.has_size = false;
        self.has_size_ref = false;
        self.split_ratio = None;
    }

    /// Remaps node, parent, and child IDs using `map`, leaving unmapped IDs as
    /// [`Id::INVALID`].
    pub fn remap_ids(&mut self, map: &HashMap<Id, Id>) {
        if let Some(&new_id) = map.get(&self.id) {
            self.id = new_id;
        }
        self.parent_id = if self.parent_id.is_valid() {
            map.get(&self.parent_id).copied().unwrap_or(Id::INVALID)
        } else {
            Id::INVALID
        };
        for slot in &mut self.child_ids {
            *slot = if slot.is_valid() {
                map.get(slot).copied().unwrap_or(Id::INVALID)
            } else {
                Id::INVALID
            };
        }
    }
}

// ---------------------------------------------------------------------------
// DockWindowRecord
// ---------------------------------------------------------------------------

/// Persisted docking state for a single `[Window][Name]` INI section.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DockWindowRecord {
    pub name: String,
    pub window_id: Id,
    /// Target dock node ID (`DockId=0x...`), or [`Id::INVALID`] when floating.
    pub dock_id: Id,
    /// Tab bar ordering inside `dock_id` (`-1` if unspecified).
    pub dock_order: i16,
    pub has_dock_order: bool,
    pub pos: Vec2,
    pub size: Vec2,
    pub collapsed: bool,
    pub has_pos: bool,
    pub has_size: bool,
    pub has_collapsed: bool,
    pub viewport_id: Id,
    pub viewport_pos: Vec2,
    pub has_viewport_pos: bool,
    pub class_id: Id,
    /// Pending application to a live window after parsing.
    pub want_apply: bool,
    /// Marked for deletion on [`DockSettingsStore::compact_deleted_windows`].
    pub want_delete: bool,
}

impl DockWindowRecord {
    /// Creates an empty window record for `name`, hashing its [`Id`] with
    /// [`hash_str`] (seed `0`) so `###` overrides match Dear ImGui semantics.
    #[inline]
    pub fn new(name: &str) -> Self {
        Self::with_id(hash_str(name.as_bytes(), 0), name)
    }

    /// Creates an empty window record with an explicit [`Id`].
    #[inline]
    pub fn with_id(window_id: Id, name: &str) -> Self {
        Self {
            name: name.to_owned(),
            window_id,
            dock_id: Id::INVALID,
            dock_order: -1,
            has_dock_order: false,
            pos: Vec2::ZERO,
            size: Vec2::ZERO,
            collapsed: false,
            has_pos: false,
            has_size: false,
            has_collapsed: false,
            viewport_id: Id::INVALID,
            viewport_pos: Vec2::ZERO,
            has_viewport_pos: false,
            class_id: Id::INVALID,
            want_apply: false,
            want_delete: false,
        }
    }

    /// Creates a window record docked into `dock_id` at optional tab `order`.
    pub fn with_dock(name: &str, dock_id: Id, dock_order: Option<i16>) -> Self {
        let mut rec = Self::new(name);
        rec.set_dock(dock_id, dock_order);
        rec.want_apply = true;
        rec
    }

    /// Returns `true` when this window references a valid dock node.
    #[inline]
    pub const fn is_docked(&self) -> bool {
        self.dock_id.is_valid()
    }

    /// Returns `true` when no persisted layout or docking field is populated.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        !self.dock_id.is_valid()
            && !self.has_pos
            && !self.has_size
            && !self.has_collapsed
            && !self.viewport_id.is_valid()
            && !self.has_viewport_pos
            && !self.class_id.is_valid()
    }

    /// Assigns `dock_id` and optional tab `order`.
    #[inline]
    pub fn set_dock(&mut self, dock_id: Id, dock_order: Option<i16>) {
        self.dock_id = dock_id;
        match dock_order {
            Some(order) if dock_id.is_valid() => {
                self.dock_order = order;
                self.has_dock_order = true;
            }
            _ => {
                self.dock_order = -1;
                self.has_dock_order = false;
            }
        }
    }

    /// Detaches this window from any dock node.
    #[inline]
    pub fn clear_dock(&mut self) {
        self.dock_id = Id::INVALID;
        self.dock_order = -1;
        self.has_dock_order = false;
    }

    /// Resets all persisted properties while preserving `name` and `window_id`.
    pub fn reset_values(&mut self) {
        self.clear_dock();
        self.pos = Vec2::ZERO;
        self.size = Vec2::ZERO;
        self.collapsed = false;
        self.has_pos = false;
        self.has_size = false;
        self.has_collapsed = false;
        self.viewport_id = Id::INVALID;
        self.viewport_pos = Vec2::ZERO;
        self.has_viewport_pos = false;
        self.class_id = Id::INVALID;
        self.want_apply = false;
        self.want_delete = false;
    }
}

// ---------------------------------------------------------------------------
// DockSettingsStore
// ---------------------------------------------------------------------------

/// In-memory persistence store holding all dock node and docked window records.
#[derive(Clone, Debug)]
pub struct DockSettingsStore {
    pub nodes: Vec<DockNodeRecord>,
    pub windows: Vec<DockWindowRecord>,
    node_index: HashMap<Id, usize>,
    window_index: HashMap<Id, usize>,
    /// Preserved raw text of unrecognized INI sections (e.g. `[Table][...]`).
    pub unknown_sections: Vec<String>,
    pub dirty: bool,
    pub schema_version: u32,
}

impl Default for DockSettingsStore {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DockSettingsStore {
    /// Creates an empty store.
    #[inline]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            windows: Vec::new(),
            node_index: HashMap::new(),
            window_index: HashMap::new(),
            unknown_sections: Vec::new(),
            dirty: false,
            schema_version: 1,
        }
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn window_count(&self) -> usize {
        self.windows.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.windows.is_empty()
    }

    /// Clears all entries while retaining backing container capacity.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.windows.clear();
        self.node_index.clear();
        self.window_index.clear();
        self.unknown_sections.clear();
        self.dirty = false;
    }

    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Rebuilds the internal `Id -> index` lookup maps (keeping the first
    /// occurrence for any duplicate ID so lookups remain deterministic).
    pub fn rebuild_indices(&mut self) {
        self.node_index.clear();
        self.node_index.reserve(self.nodes.len());
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.id.is_valid() {
                self.node_index.entry(node.id).or_insert(idx);
            }
        }
        self.window_index.clear();
        self.window_index.reserve(self.windows.len());
        for (idx, win) in self.windows.iter().enumerate() {
            if win.window_id.is_valid() {
                self.window_index.entry(win.window_id).or_insert(idx);
            }
        }
    }

    #[inline]
    pub fn find_node_idx(&self, id: Id) -> Option<usize> {
        self.node_index.get(&id).copied()
    }

    #[inline]
    pub fn find_node(&self, id: Id) -> Option<&DockNodeRecord> {
        let idx = self.find_node_idx(id)?;
        self.nodes.get(idx)
    }

    #[inline]
    pub fn find_node_mut(&mut self, id: Id) -> Option<&mut DockNodeRecord> {
        let idx = self.find_node_idx(id)?;
        self.nodes.get_mut(idx)
    }

    /// Inserts or replaces a node record by `record.id`.
    pub fn upsert_node(&mut self, record: DockNodeRecord) {
        let id = record.id;
        let existing = if id.is_valid() {
            self.node_index.get(&id).copied()
        } else {
            None
        };
        if let Some(idx) = existing {
            self.nodes[idx] = record;
        } else {
            let idx = self.nodes.len();
            self.nodes.push(record);
            if id.is_valid() {
                self.node_index.insert(id, idx);
            }
        }
        self.dirty = true;
    }

    /// Removes the first node with `id`, rebuilding indices if removed.
    pub fn remove_node(&mut self, id: Id) -> Option<DockNodeRecord> {
        let idx = self.find_node_idx(id)?;
        let removed = self.nodes.remove(idx);
        self.rebuild_indices();
        self.dirty = true;
        Some(removed)
    }

    #[inline]
    pub fn find_window_idx(&self, id: Id) -> Option<usize> {
        self.window_index.get(&id).copied()
    }

    #[inline]
    pub fn find_window(&self, id: Id) -> Option<&DockWindowRecord> {
        let idx = self.find_window_idx(id)?;
        self.windows.get(idx)
    }

    #[inline]
    pub fn find_window_mut(&mut self, id: Id) -> Option<&mut DockWindowRecord> {
        let idx = self.find_window_idx(id)?;
        self.windows.get_mut(idx)
    }

    #[inline]
    pub fn find_window_by_name(&self, name: &str) -> Option<&DockWindowRecord> {
        self.find_window(hash_str(name.as_bytes(), 0))
    }

    /// Inserts or replaces a window record by `record.window_id`.
    pub fn upsert_window(&mut self, record: DockWindowRecord) {
        let id = record.window_id;
        let existing = if id.is_valid() {
            self.window_index.get(&id).copied()
        } else {
            None
        };
        if let Some(idx) = existing {
            self.windows[idx] = record;
        } else {
            let idx = self.windows.len();
            self.windows.push(record);
            if id.is_valid() {
                self.window_index.insert(id, idx);
            }
        }
        self.dirty = true;
    }

    /// Removes the window record with `id`, returning it if present.
    pub fn remove_window(&mut self, id: Id) -> Option<DockWindowRecord> {
        let idx = self.find_window_idx(id)?;
        let removed = self.windows.remove(idx);
        self.rebuild_indices();
        self.dirty = true;
        Some(removed)
    }

    /// Removes all windows marked `want_delete` and returns how many were dropped.
    pub fn compact_deleted_windows(&mut self) -> usize {
        let before = self.windows.len();
        self.windows.retain(|w| !w.want_delete);
        let removed = before - self.windows.len();
        if removed > 0 {
            self.rebuild_indices();
            self.dirty = true;
        }
        removed
    }

    /// Returns all root nodes (nodes with invalid `parent_id`).
    pub fn root_nodes(&self) -> Vec<&DockNodeRecord> {
        self.nodes.iter().filter(|n| n.is_root()).collect()
    }

    /// Returns all `DockSpace` nodes.
    pub fn dockspace_nodes(&self) -> Vec<&DockNodeRecord> {
        self.nodes.iter().filter(|n| n.is_dock_space).collect()
    }

    /// Returns all nodes marked as `CentralNode`.
    pub fn central_nodes(&self) -> Vec<&DockNodeRecord> {
        self.nodes.iter().filter(|n| n.is_central_node).collect()
    }

    /// Returns direct children of `parent_id` in stored order.
    pub fn children_of(&self, parent_id: Id) -> Vec<&DockNodeRecord> {
        if !parent_id.is_valid() {
            return Vec::new();
        }
        self.nodes
            .iter()
            .filter(|n| n.parent_id == parent_id)
            .collect()
    }

    /// Returns all windows docked into `dock_id`, sorted by `(dock_order, name)`.
    pub fn windows_in_node(&self, dock_id: Id) -> Vec<&DockWindowRecord> {
        if !dock_id.is_valid() {
            return Vec::new();
        }
        let mut list: Vec<&DockWindowRecord> = self
            .windows
            .iter()
            .filter(|w| w.dock_id == dock_id)
            .collect();
        list.sort_by(|a, b| {
            let oa = if a.has_dock_order && a.dock_order >= 0 {
                a.dock_order as i32
            } else {
                i32::MAX
            };
            let ob = if b.has_dock_order && b.dock_order >= 0 {
                b.dock_order as i32
            } else {
                i32::MAX
            };
            oa.cmp(&ob).then_with(|| a.name.cmp(&b.name))
        });
        list
    }

    /// Recomputes `child_ids` on every node strictly from `parent_id` links.
    /// Existing nodes keep their relative order for slots 0 and 1.
    pub fn recompute_child_links(&mut self) {
        self.rebuild_indices();
        for node in &mut self.nodes {
            node.child_ids = [Id::INVALID, Id::INVALID];
        }
        let pairs: Vec<(Id, Id)> = self
            .nodes
            .iter()
            .filter(|n| n.id.is_valid() && n.parent_id.is_valid())
            .map(|n| (n.parent_id, n.id))
            .collect();
        for (parent_id, child_id) in pairs {
            if let Some(&pidx) = self.node_index.get(&parent_id) {
                let slots = &mut self.nodes[pidx].child_ids;
                if !slots[0].is_valid() {
                    slots[0] = child_id;
                } else if !slots[1].is_valid() && slots[0] != child_id {
                    slots[1] = child_id;
                }
            }
        }
    }

    /// Recomputes `depth` on every node with cycle protection.
    pub fn recompute_depths(&mut self) {
        self.rebuild_indices();
        let len = self.nodes.len();
        let mut depths = vec![0u16; len];
        let mut seen = HashSet::new();
        for i in 0..len {
            seen.clear();
            let mut cur_idx = i;
            let mut d = 0u16;
            loop {
                let cur_id = self.nodes[cur_idx].id;
                if cur_id.is_valid() && !seen.insert(cur_id) {
                    break;
                }
                let parent_id = self.nodes[cur_idx].parent_id;
                if !parent_id.is_valid() {
                    break;
                }
                let Some(&pidx) = self.node_index.get(&parent_id) else {
                    break;
                };
                if pidx == cur_idx {
                    break;
                }
                d = d.saturating_add(1);
                if d as usize >= DEFAULT_MAX_TREE_DEPTH.saturating_mul(2) {
                    break;
                }
                cur_idx = pidx;
            }
            depths[i] = d;
        }
        for (i, d) in depths.into_iter().enumerate() {
            self.nodes[i].depth = d;
        }
    }

    /// Collects `root_id` and all reachable descendants in pre-order (cycle-safe).
    pub fn subtree_ids(&self, root_id: Id) -> Vec<Id> {
        let mut result = Vec::new();
        if !root_id.is_valid() || self.find_node(root_id).is_none() {
            return result;
        }
        let mut visited = HashSet::new();
        let mut stack = vec![root_id];
        while let Some(id) = stack.pop() {
            if !id.is_valid() || !visited.insert(id) {
                continue;
            }
            let Some(node) = self.find_node(id) else {
                continue;
            };
            result.push(id);
            let mut children = Vec::new();
            for slot in node.child_ids {
                if slot.is_valid() && self.find_node(slot).is_some() {
                    children.push(slot);
                }
            }
            // Include any additional nodes pointing to `id` via `parent_id`.
            for candidate in &self.nodes {
                if candidate.parent_id == id
                    && candidate.id.is_valid()
                    && !children.contains(&candidate.id)
                {
                    children.push(candidate.id);
                }
            }
            for child_id in children.into_iter().rev() {
                stack.push(child_id);
            }
        }
        result
    }

    /// Returns a deterministic non-zero [`Id`] not currently used by any node.
    pub fn next_unused_node_id(&self, hint: u32) -> Id {
        let mut candidate = if hint == 0 { 1 } else { hint };
        loop {
            let id = Id(candidate);
            if id.is_valid() && !self.node_index.contains_key(&id) {
                return id;
            }
            candidate = candidate.wrapping_add(1);
            if candidate == 0 {
                candidate = 1;
            }
        }
    }

    /// Convenience wrapper around [`parse_dock_settings`] that replaces store state.
    pub fn load_from_str(&mut self, ini: &str) -> usize {
        *self = parse_dock_settings(ini);
        self.nodes.len() + self.windows.len()
    }

    /// Serializes this store into `out` (cleared first).
    pub fn save_to_string(&self, out: &mut String) {
        out.clear();
        let _ = write_dock_settings(out, self, &DockSerializeOptions::default());
    }

    /// Serializes this store into a freshly allocated INI [`String`].
    pub fn to_ini_string(&self) -> String {
        serialize_dock_settings(self)
    }

    /// Convenience wrapper around [`validate_dock_tree`].
    pub fn validate(&self) -> DockValidationReport {
        validate_dock_tree(self)
    }

    /// Convenience wrapper around [`repair_dock_tree`].
    pub fn repair(&mut self) -> DockRepairReport {
        repair_dock_tree(self)
    }

    /// Convenience wrapper around [`clone_dock_subtree`].
    pub fn clone_subtree(&self, root_id: Id, id_seed: u32) -> Option<ClonedSubtree> {
        clone_dock_subtree(self, root_id, id_seed)
    }

    /// Convenience wrapper around [`diff_dock_trees`].
    pub fn diff(&self, other: &DockSettingsStore) -> DockTreeDiff {
        diff_dock_trees(self, other)
    }
}

// ---------------------------------------------------------------------------
// Parsing diagnostics & reports
// ---------------------------------------------------------------------------

/// Severity level for INI parse diagnostics.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DockParseSeverity {
    Warning,
    Error,
}

/// Diagnostic emitted while parsing docking INI text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockParseDiagnostic {
    pub severity: DockParseSeverity,
    /// 1-based line number in the input string.
    pub line: usize,
    pub message: String,
}

/// Summary counters produced during INI parsing.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DockParseStats {
    pub lines_processed: usize,
    pub nodes_parsed: usize,
    pub windows_parsed: usize,
    pub unknown_sections_skipped: usize,
    pub malformed_lines_skipped: usize,
    pub duplicate_node_ids: usize,
    pub duplicate_window_ids: usize,
}

/// Full result returned by [`parse_dock_settings_with_diagnostics`].
#[derive(Clone, Debug)]
pub struct DockParseReport {
    pub store: DockSettingsStore,
    pub diagnostics: Vec<DockParseDiagnostic>,
    pub stats: DockParseStats,
}

impl DockParseReport {
    #[inline]
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == DockParseSeverity::Error)
    }

    #[inline]
    pub fn has_warnings(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == DockParseSeverity::Warning)
    }
}

// ---------------------------------------------------------------------------
// Low-level INI parsing helpers
// ---------------------------------------------------------------------------

/// Parses a Dear ImGui INI section header (`[Type][Name]`).
///
/// Mirrors `ImIniSettings::ReadOpen`: splits on the first `][` and strips the
/// trailing `]`, so window titles containing brackets remain intact.
pub fn parse_ini_header(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let sep = inner.find("][")?;
    let sec_type = &inner[..sep];
    let sec_name = &inner[sep + 2..];
    if sec_type.is_empty() || sec_name.is_empty() {
        return None;
    }
    Some((sec_type, sec_name))
}

/// Parses a hexadecimal (`0x...`/`0X...`) or decimal `u32` identifier into [`Id`].
pub fn parse_hex_id(text: &str) -> Option<Id> {
    let s = text.trim();
    if s.is_empty() {
        return None;
    }
    let value = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() {
            return None;
        }
        u32::from_str_radix(hex, 16).ok()?
    } else {
        s.parse::<u32>().ok()?
    };
    Some(Id(value))
}

/// Parses an `x,y` finite floating-point pair into [`Vec2`].
pub fn parse_vec2_pair(text: &str) -> Option<Vec2> {
    let s = text.trim();
    let comma = s.find(',')?;
    let x_str = s[..comma].trim();
    let y_str = s[comma + 1..].trim();
    let x = x_str.parse::<f32>().ok()?;
    let y = y_str.parse::<f32>().ok()?;
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some(Vec2::new(x, y))
}

/// Parses a boolean flag (`0`/`1`, non-zero integer, or `true`/`false`).
pub fn parse_bool_flag(text: &str) -> Option<bool> {
    let s = text.trim();
    if s.eq_ignore_ascii_case("true") {
        return Some(true);
    }
    if s.eq_ignore_ascii_case("false") {
        return Some(false);
    }
    let v = s.parse::<i32>().ok()?;
    Some(v != 0)
}

/// Parses a signed 16-bit integer (used for `DockOrder`).
pub fn parse_i16_value(text: &str) -> Option<i16> {
    text.trim().parse::<i16>().ok()
}

/// Parses a finite `f32` value (used for `SplitRatio`).
pub fn parse_f32_value(text: &str) -> Option<f32> {
    let v = text.trim().parse::<f32>().ok()?;
    if v.is_finite() { Some(v) } else { None }
}

/// Parses a split axis value (`X`, `Y`, `0`, `1`, or `None`).
pub fn parse_split_axis(text: &str) -> Option<DockAxis> {
    let s = text.trim();
    if s.eq_ignore_ascii_case("x") || s == "0" {
        Some(DockAxis::X)
    } else if s.eq_ignore_ascii_case("y") || s == "1" {
        Some(DockAxis::Y)
    } else if s.eq_ignore_ascii_case("none") || s == "-1" {
        Some(DockAxis::None)
    } else {
        None
    }
}

/// Parses a `DockId=` value which in Dear ImGui may be either `0xID` or
/// `0xID,order`.
pub fn parse_dock_id_and_order(text: &str) -> Option<(Id, Option<i16>)> {
    let s = text.trim();
    if let Some(comma) = s.find(',') {
        let id = parse_hex_id(&s[..comma])?;
        let order = parse_i16_value(&s[comma + 1..])?;
        Some((id, Some(order)))
    } else {
        let id = parse_hex_id(s)?;
        Some((id, None))
    }
}

/// Counts leading indentation columns (`space` = 1, `tab` = 2) on a line.
fn count_leading_indent(line: &str) -> usize {
    let mut count = 0usize;
    for b in line.bytes() {
        match b {
            b' ' => count += 1,
            b'\t' => count += INDENT_PER_DEPTH,
            _ => break,
        }
    }
    count
}

/// Parses a single `DockSpace ...` or `DockNode ...` line into a [`DockNodeRecord`].
///
/// Unrecognized keys are silently ignored (matching Dear ImGui's forward
/// compatibility guarantees), while malformed values for known keys emit
/// diagnostics in `warnings`.
pub fn parse_dock_node_line(
    line: &str,
    line_index: usize,
    warnings: &mut Vec<DockParseDiagnostic>,
) -> Option<DockNodeRecord> {
    let indent = count_leading_indent(line);
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
        return None;
    }

    let mut parts = trimmed.split_ascii_whitespace();
    let keyword = parts.next()?;
    let is_dock_space = if keyword.eq_ignore_ascii_case("DockSpace") {
        true
    } else if keyword.eq_ignore_ascii_case("DockNode") {
        false
    } else {
        warnings.push(DockParseDiagnostic {
            severity: DockParseSeverity::Warning,
            line: line_index,
            message: format!("unrecognized docking entry keyword '{keyword}'"),
        });
        return None;
    };

    let mut rec = DockNodeRecord::new(Id::INVALID);
    rec.is_dock_space = is_dock_space;
    if is_dock_space {
        rec.flags.insert(DockNodeFlags::DOCK_SPACE);
    }
    rec.depth = (indent / INDENT_PER_DEPTH).min(u16::MAX as usize) as u16;
    rec.line_index = line_index;

    for token in parts {
        let Some(eq) = token.find('=') else {
            warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("ignoring malformed token '{token}' without '='"),
            });
            continue;
        };
        let key = &token[..eq];
        let val = &token[eq + 1..];

        match key {
            "ID" => match parse_hex_id(val) {
                Some(id) => rec.id = id,
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Error,
                    line: line_index,
                    message: format!("invalid node ID '{val}'"),
                }),
            },
            "Parent" => match parse_hex_id(val) {
                Some(id) => rec.parent_id = id,
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid Parent ID '{val}'"),
                }),
            },
            "Window" => match parse_hex_id(val) {
                Some(id) => rec.window_id = id,
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid Window ID '{val}'"),
                }),
            },
            "Selected" => match parse_hex_id(val) {
                Some(id) => rec.selected_tab_id = id,
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid Selected ID '{val}'"),
                }),
            },
            "ClassId" => match parse_hex_id(val) {
                Some(id) => rec.class_id = id,
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid ClassId '{val}'"),
                }),
            },
            "Pos" => match parse_vec2_pair(val) {
                Some(v) => {
                    rec.pos = v;
                    rec.has_pos = true;
                }
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid Pos '{val}'"),
                }),
            },
            "Size" => match parse_vec2_pair(val) {
                Some(v) if v.x > 0.0 && v.y > 0.0 => {
                    rec.size = v;
                    rec.has_size = true;
                }
                _ => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid Size '{val}'"),
                }),
            },
            "SizeRef" => match parse_vec2_pair(val) {
                Some(v) if v.x > 0.0 && v.y > 0.0 => {
                    rec.size_ref = v;
                    rec.has_size_ref = true;
                }
                _ => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid SizeRef '{val}'"),
                }),
            },
            "Split" => match parse_split_axis(val) {
                Some(axis) => rec.split_axis = axis,
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid Split axis '{val}'"),
                }),
            },
            "SplitRatio" => match parse_f32_value(val) {
                Some(r) => rec.split_ratio = Some(r),
                None => warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid SplitRatio '{val}'"),
                }),
            },
            "CentralNode" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.is_central_node = b;
                    rec.flags.set(DockNodeFlags::CENTRAL_NODE, b);
                }
            }
            "NoTabBar" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_TAB_BAR, b);
                }
            }
            "HiddenTabBar" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::HIDDEN_TAB_BAR, b);
                }
            }
            "NoWindowMenuButton" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_WINDOW_MENU_BUTTON, b);
                }
            }
            "NoCloseButton" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_CLOSE_BUTTON, b);
                }
            }
            "NoResize" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_RESIZE, b);
                }
            }
            "NoResizeX" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_RESIZE_X, b);
                }
            }
            "NoResizeY" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_RESIZE_Y, b);
                }
            }
            "NoSplit" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_DOCKING_SPLIT, b);
                }
            }
            "AutoHideTabBar" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::AUTO_HIDE_TAB_BAR, b);
                }
            }
            "NoUndocking" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_UNDOCKING, b);
                }
            }
            "PassthruCentralNode" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::PASSTHRU_CENTRAL_NODE, b);
                }
            }
            "KeepAliveOnly" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::KEEP_ALIVE_ONLY, b);
                }
            }
            "NoDockingOverCentralNode" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_DOCKING_OVER_CENTRAL_NODE, b);
                }
            }
            "NoDockingOverMe" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_DOCKING_OVER_ME, b);
                }
            }
            "NoDockingOverOther" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_DOCKING_OVER_OTHER, b);
                }
            }
            "NoDockingOverEmpty" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_DOCKING_OVER_EMPTY, b);
                }
            }
            "NoDockingSplitOther" => {
                if let Some(b) = parse_bool_flag(val) {
                    rec.flags.set(DockNodeFlags::NO_DOCKING_SPLIT_OTHER, b);
                }
            }
            _ => {
                // Unknown keys are ignored for forward compatibility.
            }
        }
    }

    if !rec.id.is_valid() {
        warnings.push(DockParseDiagnostic {
            severity: DockParseSeverity::Error,
            line: line_index,
            message: "dock node entry is missing a valid non-zero ID".to_owned(),
        });
        return None;
    }

    rec.sync_flag_booleans();
    Some(rec)
}

/// Applies a single `key=value` line inside a `[Window][Name]` section to `win`.
fn parse_window_property_line(
    win: &mut DockWindowRecord,
    line: &str,
    line_index: usize,
    warnings: &mut Vec<DockParseDiagnostic>,
) {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
        return;
    }
    let Some(eq) = trimmed.find('=') else {
        warnings.push(DockParseDiagnostic {
            severity: DockParseSeverity::Warning,
            line: line_index,
            message: format!("ignoring malformed window property '{trimmed}'"),
        });
        return;
    };
    let key = trimmed[..eq].trim();
    let val = trimmed[eq + 1..].trim();

    match key {
        "Pos" => match parse_vec2_pair(val) {
            Some(v) => {
                win.pos = v;
                win.has_pos = true;
            }
            None => warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("invalid window Pos '{val}'"),
            }),
        },
        "Size" => match parse_vec2_pair(val) {
            Some(v) if v.x > 0.0 && v.y > 0.0 => {
                win.size = v;
                win.has_size = true;
            }
            _ => warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("invalid window Size '{val}'"),
            }),
        },
        "Collapsed" => {
            if let Some(b) = parse_bool_flag(val) {
                win.collapsed = b;
                win.has_collapsed = true;
            } else {
                warnings.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_index,
                    message: format!("invalid window Collapsed '{val}'"),
                });
            }
        }
        "DockId" => match parse_dock_id_and_order(val) {
            Some((id, order)) => {
                win.dock_id = id;
                if let Some(o) = order {
                    win.dock_order = o;
                    win.has_dock_order = true;
                }
            }
            None => warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("invalid window DockId '{val}'"),
            }),
        },
        "DockOrder" => match parse_i16_value(val) {
            Some(o) => {
                win.dock_order = o;
                win.has_dock_order = true;
            }
            None => warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("invalid window DockOrder '{val}'"),
            }),
        },
        "ViewportId" => match parse_hex_id(val) {
            Some(id) => win.viewport_id = id,
            None => warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("invalid window ViewportId '{val}'"),
            }),
        },
        "ViewportPos" => match parse_vec2_pair(val) {
            Some(v) => {
                win.viewport_pos = v;
                win.has_viewport_pos = true;
            }
            None => warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("invalid window ViewportPos '{val}'"),
            }),
        },
        "ClassId" => match parse_hex_id(val) {
            Some(id) => win.class_id = id,
            None => warnings.push(DockParseDiagnostic {
                severity: DockParseSeverity::Warning,
                line: line_index,
                message: format!("invalid window ClassId '{val}'"),
            }),
        },
        _ => {
            // Unknown keys ignored for forward compatibility.
        }
    }
}

/// Active INI section while streaming lines in [`parse_dock_settings_with_diagnostics`].
enum ActiveSection {
    None,
    Docking,
    Window(usize),
    Unknown(usize),
}

/// Parses docking INI text into a [`DockSettingsStore`], recovering leniently
/// from malformed lines, CRLF endings, comments, and unknown sections.
pub fn parse_dock_settings(ini: &str) -> DockSettingsStore {
    parse_dock_settings_with_diagnostics(ini).store
}

/// Parses docking INI text and returns both the reconstructed store and all
/// diagnostics/statistics gathered during parsing.
pub fn parse_dock_settings_with_diagnostics(ini: &str) -> DockParseReport {
    let mut store = DockSettingsStore::new();
    let mut diagnostics = Vec::new();
    let mut stats = DockParseStats::default();
    let mut section = ActiveSection::None;

    for (idx, raw_line) in ini.lines().enumerate() {
        let line_no = idx + 1;
        stats.lines_processed += 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim();

        if trimmed.is_empty() {
            if let ActiveSection::Unknown(ui) = section {
                if !store.unknown_sections[ui].is_empty() {
                    store.unknown_sections[ui].push('\n');
                }
            }
            continue;
        }
        if trimmed.starts_with(';') || trimmed.starts_with('#') {
            continue;
        }

        if let Some((sec_type, sec_name)) = parse_ini_header(trimmed) {
            if sec_type == DOCKING_SECTION_TYPE && sec_name == DOCKING_SECTION_NAME {
                section = ActiveSection::Docking;
            } else if sec_type == WINDOW_SECTION_TYPE {
                let win_id = hash_str(sec_name.as_bytes(), 0);
                if let Some(&existing_idx) = store.window_index.get(&win_id) {
                    stats.duplicate_window_ids += 1;
                    diagnostics.push(DockParseDiagnostic {
                        severity: DockParseSeverity::Warning,
                        line: line_no,
                        message: format!(
                            "duplicate window section '{sec_name}' (0x{:08X}); replacing previous entry",
                            win_id.raw()
                        ),
                    });
                    let existing = &mut store.windows[existing_idx];
                    existing.name.clear();
                    existing.name.push_str(sec_name);
                    existing.reset_values();
                    existing.want_apply = true;
                    section = ActiveSection::Window(existing_idx);
                } else {
                    let mut win = DockWindowRecord::with_id(win_id, sec_name);
                    win.want_apply = true;
                    let widx = store.windows.len();
                    store.windows.push(win);
                    store.window_index.insert(win_id, widx);
                    stats.windows_parsed += 1;
                    section = ActiveSection::Window(widx);
                }
            } else {
                stats.unknown_sections_skipped += 1;
                let mut block = String::from(trimmed);
                block.push('\n');
                let ui = store.unknown_sections.len();
                store.unknown_sections.push(block);
                section = ActiveSection::Unknown(ui);
            }
            continue;
        }

        match section {
            ActiveSection::None => {
                stats.malformed_lines_skipped += 1;
                diagnostics.push(DockParseDiagnostic {
                    severity: DockParseSeverity::Warning,
                    line: line_no,
                    message: format!("line outside any INI section ignored: '{trimmed}'"),
                });
            }
            ActiveSection::Docking => {
                if store.nodes.len() >= MAX_DOCK_NODES {
                    stats.malformed_lines_skipped += 1;
                    diagnostics.push(DockParseDiagnostic {
                        severity: DockParseSeverity::Error,
                        line: line_no,
                        message: format!("exceeded MAX_DOCK_NODES ({MAX_DOCK_NODES})"),
                    });
                    continue;
                }
                match parse_dock_node_line(line, line_no, &mut diagnostics) {
                    Some(node) => {
                        let node_id = node.id;
                        if store.node_index.contains_key(&node_id) {
                            stats.duplicate_node_ids += 1;
                            diagnostics.push(DockParseDiagnostic {
                                severity: DockParseSeverity::Warning,
                                line: line_no,
                                message: format!("duplicate dock node ID 0x{:08X}", node_id.raw()),
                            });
                        }
                        let nidx = store.nodes.len();
                        store.nodes.push(node);
                        store.node_index.entry(node_id).or_insert(nidx);
                        stats.nodes_parsed += 1;
                    }
                    None => {
                        stats.malformed_lines_skipped += 1;
                    }
                }
            }
            ActiveSection::Window(widx) => {
                if let Some(win) = store.windows.get_mut(widx) {
                    parse_window_property_line(win, trimmed, line_no, &mut diagnostics);
                }
            }
            ActiveSection::Unknown(ui) => {
                if let Some(block) = store.unknown_sections.get_mut(ui) {
                    block.push_str(line);
                    block.push('\n');
                }
            }
        }
    }

    store.recompute_child_links();
    store.dirty = false;

    DockParseReport {
        store,
        diagnostics,
        stats,
    }
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------

/// Options controlling how [`serialize_dock_settings_with_options`] and
/// [`write_dock_settings`] format INI output.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DockSerializeOptions {
    /// Emit `[Window][Name]` sections before `[Docking][Data]`.
    pub include_windows: bool,
    /// Emit extended docking flags (`NoSplit`, `AutoHideTabBar`, etc.).
    pub include_extended_flags: bool,
    /// Emit explicit `SplitRatio=` when present on a node.
    pub include_split_ratio: bool,
    /// Spaces per tree indentation level inside `[Docking][Data]`.
    pub indent_width: usize,
    /// Sort window sections alphabetically by name instead of store order.
    pub sort_windows_by_name: bool,
    /// Pad `DockSpace` / `DockNode` keywords to align `ID=` columns.
    pub align_columns: bool,
    /// Re-emit preserved unknown INI sections.
    pub include_unknown_sections: bool,
    /// Use `\r\n` instead of `\n`.
    pub crlf: bool,
    /// Ensure output ends with a blank/newline separator cleanly.
    pub emit_trailing_newline: bool,
}

impl Default for DockSerializeOptions {
    #[inline]
    fn default() -> Self {
        Self {
            include_windows: true,
            include_extended_flags: true,
            include_split_ratio: true,
            indent_width: INDENT_PER_DEPTH,
            sort_windows_by_name: false,
            align_columns: true,
            include_unknown_sections: false,
            crlf: false,
            emit_trailing_newline: true,
        }
    }
}

impl DockSerializeOptions {
    /// Strict Dear ImGui-compatible subset (no extended flags or `SplitRatio=`).
    #[inline]
    pub const fn dear_imgui_strict() -> Self {
        Self {
            include_windows: true,
            include_extended_flags: false,
            include_split_ratio: false,
            indent_width: INDENT_PER_DEPTH,
            sort_windows_by_name: false,
            align_columns: true,
            include_unknown_sections: false,
            crlf: false,
            emit_trailing_newline: true,
        }
    }
}

#[inline]
fn line_ending(opts: &DockSerializeOptions) -> &'static str {
    if opts.crlf { "\r\n" } else { "\n" }
}

/// Formats a rounded integer-like coordinate cleanly (matching Dear ImGui's `%d`).
#[inline]
fn fmt_coord(v: f32) -> i32 {
    if v.is_finite() { v.round() as i32 } else { 0 }
}

/// Writes a single `[Window][Name]` section to `out`.
pub fn write_dock_window_record(
    out: &mut impl core::fmt::Write,
    win: &DockWindowRecord,
    opts: &DockSerializeOptions,
) -> core::fmt::Result {
    let nl = line_ending(opts);
    write!(out, "[{WINDOW_SECTION_TYPE}][{}]{nl}", win.name)?;
    if win.has_pos {
        write!(out, "Pos={},{}{nl}", fmt_coord(win.pos.x), fmt_coord(win.pos.y))?;
    }
    if win.has_size && win.size.x.is_finite() && win.size.y.is_finite() && win.size.x > 0.0 && win.size.y > 0.0 {
        write!(
            out,
            "Size={},{}{nl}",
            fmt_coord(win.size.x),
            fmt_coord(win.size.y)
        )?;
    }
    if win.has_collapsed {
        write!(out, "Collapsed={}{nl}", u8::from(win.collapsed))?;
    }
    if win.dock_id.is_valid() {
        if win.has_dock_order && win.dock_order >= 0 {
            write!(out, "DockId=0x{:08X},{}{nl}", win.dock_id.raw(), win.dock_order)?;
        } else {
            write!(out, "DockId=0x{:08X}{nl}", win.dock_id.raw())?;
        }
    }
    if win.viewport_id.is_valid() {
        write!(out, "ViewportId=0x{:08X}{nl}", win.viewport_id.raw())?;
    }
    if win.has_viewport_pos {
        write!(
            out,
            "ViewportPos={},{}{nl}",
            fmt_coord(win.viewport_pos.x),
            fmt_coord(win.viewport_pos.y)
        )?;
    }
    if win.class_id.is_valid() {
        write!(out, "ClassId=0x{:08X}{nl}", win.class_id.raw())?;
    }
    Ok(())
}

/// Writes a single indented `DockSpace` or `DockNode` line to `out`.
pub fn write_dock_node_record(
    out: &mut impl core::fmt::Write,
    node: &DockNodeRecord,
    depth: usize,
    opts: &DockSerializeOptions,
) -> core::fmt::Result {
    let nl = line_ending(opts);
    let indent = depth.saturating_mul(opts.indent_width);
    for _ in 0..indent {
        out.write_char(' ')?;
    }
    let keyword = if node.is_dock_space {
        "DockSpace"
    } else {
        "DockNode"
    };
    if opts.align_columns {
        let target_col = 16usize;
        let used = indent + keyword.len();
        out.write_str(keyword)?;
        let spaces = target_col.saturating_sub(used).max(1);
        for _ in 0..spaces {
            out.write_char(' ')?;
        }
    } else {
        out.write_str(keyword)?;
        out.write_char(' ')?;
    }

    write!(out, "ID=0x{:08X}", node.id.raw())?;
    if node.parent_id.is_valid() {
        write!(out, " Parent=0x{:08X}", node.parent_id.raw())?;
    }
    if node.window_id.is_valid() {
        write!(out, " Window=0x{:08X}", node.window_id.raw())?;
    }
    if node.has_pos && node.pos.x.is_finite() && node.pos.y.is_finite() {
        write!(out, " Pos={},{}", fmt_coord(node.pos.x), fmt_coord(node.pos.y))?;
    }
    if node.has_size && node.size.x.is_finite() && node.size.y.is_finite() && node.size.x > 0.0 && node.size.y > 0.0 {
        write!(
            out,
            " Size={},{}",
            fmt_coord(node.size.x),
            fmt_coord(node.size.y)
        )?;
    }
    if node.has_size_ref
        && node.size_ref.x.is_finite()
        && node.size_ref.y.is_finite()
        && node.size_ref.x > 0.0
        && node.size_ref.y > 0.0
    {
        write!(
            out,
            " SizeRef={},{}",
            fmt_coord(node.size_ref.x),
            fmt_coord(node.size_ref.y)
        )?;
    }
    match node.split_axis {
        DockAxis::X => out.write_str(" Split=X")?,
        DockAxis::Y => out.write_str(" Split=Y")?,
        DockAxis::None => {}
    }
    if opts.include_split_ratio {
        if let Some(ratio) = node.split_ratio {
            if ratio.is_finite() {
                write!(out, " SplitRatio={ratio:.4}")?;
            }
        }
    }
    let flags = node.effective_flags();
    if flags.contains(DockNodeFlags::CENTRAL_NODE) {
        out.write_str(" CentralNode=1")?;
    }
    if flags.contains(DockNodeFlags::NO_TAB_BAR) {
        out.write_str(" NoTabBar=1")?;
    }
    if flags.contains(DockNodeFlags::HIDDEN_TAB_BAR) {
        out.write_str(" HiddenTabBar=1")?;
    }
    if flags.contains(DockNodeFlags::NO_WINDOW_MENU_BUTTON) {
        out.write_str(" NoWindowMenuButton=1")?;
    }
    if flags.contains(DockNodeFlags::NO_CLOSE_BUTTON) {
        out.write_str(" NoCloseButton=1")?;
    }
    if flags.contains(DockNodeFlags::NO_RESIZE) {
        out.write_str(" NoResize=1")?;
    }
    if flags.contains(DockNodeFlags::NO_RESIZE_X) {
        out.write_str(" NoResizeX=1")?;
    }
    if flags.contains(DockNodeFlags::NO_RESIZE_Y) {
        out.write_str(" NoResizeY=1")?;
    }
    if opts.include_extended_flags {
        if flags.contains(DockNodeFlags::NO_DOCKING_SPLIT) {
            out.write_str(" NoSplit=1")?;
        }
        if flags.contains(DockNodeFlags::AUTO_HIDE_TAB_BAR) {
            out.write_str(" AutoHideTabBar=1")?;
        }
        if flags.contains(DockNodeFlags::NO_UNDOCKING) {
            out.write_str(" NoUndocking=1")?;
        }
        if flags.contains(DockNodeFlags::PASSTHRU_CENTRAL_NODE) {
            out.write_str(" PassthruCentralNode=1")?;
        }
        if flags.contains(DockNodeFlags::KEEP_ALIVE_ONLY) {
            out.write_str(" KeepAliveOnly=1")?;
        }
        if flags.contains(DockNodeFlags::NO_DOCKING_OVER_CENTRAL_NODE) {
            out.write_str(" NoDockingOverCentralNode=1")?;
        }
        if flags.contains(DockNodeFlags::NO_DOCKING_OVER_ME) {
            out.write_str(" NoDockingOverMe=1")?;
        }
        if flags.contains(DockNodeFlags::NO_DOCKING_OVER_OTHER) {
            out.write_str(" NoDockingOverOther=1")?;
        }
        if flags.contains(DockNodeFlags::NO_DOCKING_OVER_EMPTY) {
            out.write_str(" NoDockingOverEmpty=1")?;
        }
        if flags.contains(DockNodeFlags::NO_DOCKING_SPLIT_OTHER) {
            out.write_str(" NoDockingSplitOther=1")?;
        }
    }
    if node.selected_tab_id.is_valid() {
        write!(out, " Selected=0x{:08X}", node.selected_tab_id.raw())?;
    }
    if node.class_id.is_valid() {
        write!(out, " ClassId=0x{:08X}", node.class_id.raw())?;
    }
    out.write_str(nl)
}

/// Recursively writes a node and its descendants in depth-first slot order,
/// guarded by `visited` so cyclic stores always terminate cleanly.
fn write_node_subtree(
    out: &mut impl core::fmt::Write,
    store: &DockSettingsStore,
    node_idx: usize,
    depth: usize,
    opts: &DockSerializeOptions,
    visited: &mut [bool],
) -> core::fmt::Result {
    if visited[node_idx] || depth > DEFAULT_MAX_TREE_DEPTH.saturating_mul(2) {
        return Ok(());
    }
    visited[node_idx] = true;
    let node = &store.nodes[node_idx];
    write_dock_node_record(out, node, depth, opts)?;

    // Collect children in slot order first, then any extra nodes referencing this parent.
    let mut children: Vec<usize> = Vec::new();
    for slot in node.child_ids {
        if slot.is_valid() {
            if let Some(cidx) = store.find_node_idx(slot) {
                if !visited[cidx] && !children.contains(&cidx) {
                    children.push(cidx);
                }
            }
        }
    }
    for (cidx, cand) in store.nodes.iter().enumerate() {
        if cand.parent_id == node.id && !visited[cidx] && !children.contains(&cidx) {
            children.push(cidx);
        }
    }
    for cidx in children {
        write_node_subtree(out, store, cidx, depth + 1, opts, visited)?;
    }
    Ok(())
}

/// Writes the complete docking INI document into `out`.
pub fn write_dock_settings(
    out: &mut impl core::fmt::Write,
    store: &DockSettingsStore,
    opts: &DockSerializeOptions,
) -> core::fmt::Result {
    let nl = line_ending(opts);
    let mut wrote_any = false;

    if opts.include_unknown_sections {
        for block in &store.unknown_sections {
            if wrote_any {
                out.write_str(nl)?;
            }
            out.write_str(block.trim_end_matches(['\r', '\n']))?;
            if opts.emit_trailing_newline {
                out.write_str(nl)?;
            }
            wrote_any = true;
        }
    }

    if opts.include_windows && !store.windows.is_empty() {
        let mut order: Vec<usize> = (0..store.windows.len()).collect();
        if opts.sort_windows_by_name {
            order.sort_by(|&a, &b| store.windows[a].name.cmp(&store.windows[b].name));
        }
        for widx in order {
            let win = &store.windows[widx];
            if win.want_delete {
                continue;
            }
            if wrote_any {
                out.write_str(nl)?;
            }
            write_dock_window_record(out, win, opts)?;
            wrote_any = true;
        }
    }

    if !store.nodes.is_empty() {
        if wrote_any {
            out.write_str(nl)?;
        }
        write!(out, "[{DOCKING_SECTION_TYPE}][{DOCKING_SECTION_NAME}]{nl}")?;
        let mut visited = vec![false; store.nodes.len()];
        // First emit root nodes in stored order.
        for i in 0..store.nodes.len() {
            if store.nodes[i].is_root() && !visited[i] {
                write_node_subtree(out, store, i, 0, opts, &mut visited)?;
            }
        }
        // Emit any remaining orphan/cyclic nodes so no data is silently lost.
        for i in 0..store.nodes.len() {
            if !visited[i] {
                write_node_subtree(out, store, i, 0, opts, &mut visited)?;
            }
        }
    }

    Ok(())
}

/// Serializes `store` into an INI [`String`] using default options.
pub fn serialize_dock_settings(store: &DockSettingsStore) -> String {
    serialize_dock_settings_with_options(store, &DockSerializeOptions::default())
}

/// Serializes `store` into an INI [`String`] with explicit options.
pub fn serialize_dock_settings_with_options(
    store: &DockSettingsStore,
    opts: &DockSerializeOptions,
) -> String {
    let mut out = String::new();
    let _ = write_dock_settings(&mut out, store, opts);
    out
}

// ---------------------------------------------------------------------------
// Tree validation
// ---------------------------------------------------------------------------

/// Severity level for structural validation issues.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DockIssueSeverity {
    Warning,
    Error,
}

/// Classification of dock tree validation issues.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DockIssueKind {
    InvalidNodeId,
    DuplicateNodeId,
    MissingParent,
    SelfParent,
    ParentCycle,
    MissingChild,
    ChildParentMismatch,
    DuplicateChildLink,
    TooManyChildren,
    SplitAxisWithMissingChildren,
    ChildrenWithNoSplitAxis,
    InvalidSplitRatio,
    InvalidPos,
    InvalidSize,
    InvalidSizeRef,
    MultipleCentralNodes,
    InvalidSelectedTab,
    DanglingWindowDockId,
    DuplicateWindowId,
    DuplicateWindowOrder,
    NegativeWindowOrder,
    ExcessiveDepth,
    DockSpaceWithParent,
    FlagMismatch,
    WindowInSplitNode,
    InvalidNodeCount,
}

/// Single diagnostic produced by [`validate_dock_tree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockValidationIssue {
    pub severity: DockIssueSeverity,
    pub kind: DockIssueKind,
    pub node_id: Id,
    pub window_id: Id,
    pub message: String,
}

/// Aggregated report returned by [`validate_dock_tree`].
#[derive(Clone, Debug, Default)]
pub struct DockValidationReport {
    pub issues: Vec<DockValidationIssue>,
    pub node_count: usize,
    pub window_count: usize,
    pub root_count: usize,
    pub max_depth: usize,
}

impl DockValidationReport {
    #[inline]
    pub fn error_count(&self) -> usize {
        self.issues
            .iter()
            .filter(|i| i.severity == DockIssueSeverity::Error)
            .count()
    }

    #[inline]
    pub fn warning_count(&self) -> usize {
        self.issues
            .iter()
            .filter(|i| i.severity == DockIssueSeverity::Warning)
            .count()
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.error_count() == 0
    }

    #[inline]
    pub fn has_kind(&self, kind: DockIssueKind) -> bool {
        self.issues.iter().any(|i| i.kind == kind)
    }

    pub fn errors(&self) -> Vec<&DockValidationIssue> {
        self.issues
            .iter()
            .filter(|i| i.severity == DockIssueSeverity::Error)
            .collect()
    }

    pub fn warnings(&self) -> Vec<&DockValidationIssue> {
        self.issues
            .iter()
            .filter(|i| i.severity == DockIssueSeverity::Warning)
            .collect()
    }
}

/// Validates structural, geometric, and referential invariants of `store`.
pub fn validate_dock_tree(store: &DockSettingsStore) -> DockValidationReport {
    validate_dock_tree_with_limits(store, DEFAULT_MAX_TREE_DEPTH, MAX_DOCK_NODES)
}

/// Validates `store` with caller-supplied depth and node-count limits.
pub fn validate_dock_tree_with_limits(
    store: &DockSettingsStore,
    max_depth: usize,
    max_nodes: usize,
) -> DockValidationReport {
    let mut report = DockValidationReport {
        issues: Vec::new(),
        node_count: store.nodes.len(),
        window_count: store.windows.len(),
        root_count: 0,
        max_depth: 0,
    };

    if store.nodes.len() > max_nodes {
        report.issues.push(DockValidationIssue {
            severity: DockIssueSeverity::Error,
            kind: DockIssueKind::InvalidNodeCount,
            node_id: Id::INVALID,
            window_id: Id::INVALID,
            message: format!("node count {} exceeds limit {max_nodes}", store.nodes.len()),
        });
    }

    // Build first-seen lookup maps independent of potentially stale store indices.
    let mut first_node_idx: HashMap<Id, usize> = HashMap::new();
    for (idx, node) in store.nodes.iter().enumerate() {
        if !node.id.is_valid() {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::InvalidNodeId,
                node_id: node.id,
                window_id: Id::INVALID,
                message: format!("node at index {idx} has invalid ID 0"),
            });
            continue;
        }
        if let Some(&prev) = first_node_idx.get(&node.id) {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::DuplicateNodeId,
                node_id: node.id,
                window_id: Id::INVALID,
                message: format!(
                    "duplicate node ID 0x{:08X} at indices {prev} and {idx}",
                    node.id.raw()
                ),
            });
        } else {
            first_node_idx.insert(node.id, idx);
        }
    }

    // Count children declared via parent_id.
    let mut children_by_parent: HashMap<Id, Vec<Id>> = HashMap::new();
    for node in &store.nodes {
        if node.parent_id.is_valid() && node.id.is_valid() {
            children_by_parent
                .entry(node.parent_id)
                .or_default()
                .push(node.id);
        }
    }

    let mut reported_cycles: HashSet<Id> = HashSet::new();
    let mut central_per_root: HashMap<Id, usize> = HashMap::new();

    for node in &store.nodes {
        let id = node.id;

        if node.is_root() {
            report.root_count += 1;
        }

        if node.is_dock_space && node.parent_id.is_valid() {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::DockSpaceWithParent,
                node_id: id,
                window_id: Id::INVALID,
                message: format!(
                    "DockSpace 0x{:08X} should not have parent 0x{:08X}",
                    id.raw(),
                    node.parent_id.raw()
                ),
            });
        }

        if node.is_dock_space != node.flags.contains(DockNodeFlags::DOCK_SPACE)
            || node.is_central_node != node.flags.contains(DockNodeFlags::CENTRAL_NODE)
        {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Warning,
                kind: DockIssueKind::FlagMismatch,
                node_id: id,
                window_id: Id::INVALID,
                message: format!("node 0x{:08X} boolean fields disagree with flags", id.raw()),
            });
        }

        // Parent pointer checks.
        if node.parent_id.is_valid() {
            if node.parent_id == id {
                report.issues.push(DockValidationIssue {
                    severity: DockIssueSeverity::Error,
                    kind: DockIssueKind::SelfParent,
                    node_id: id,
                    window_id: Id::INVALID,
                    message: format!("node 0x{:08X} references itself as parent", id.raw()),
                });
            } else if !first_node_idx.contains_key(&node.parent_id) {
                report.issues.push(DockValidationIssue {
                    severity: DockIssueSeverity::Error,
                    kind: DockIssueKind::MissingParent,
                    node_id: id,
                    window_id: Id::INVALID,
                    message: format!(
                        "node 0x{:08X} references missing parent 0x{:08X}",
                        id.raw(),
                        node.parent_id.raw()
                    ),
                });
            }
        }

        // Cycle & depth walk along parent pointers.
        if id.is_valid() {
            let mut visited = HashSet::new();
            let mut cur = id;
            let mut depth = 0usize;
            let mut found_cycle = false;
            let mut root = id;
            loop {
                if !visited.insert(cur) {
                    found_cycle = true;
                    break;
                }
                let Some(&cidx) = first_node_idx.get(&cur) else {
                    break;
                };
                let parent = store.nodes[cidx].parent_id;
                if !parent.is_valid() {
                    root = cur;
                    break;
                }
                if parent == cur {
                    found_cycle = true;
                    break;
                }
                if !first_node_idx.contains_key(&parent) {
                    root = cur;
                    break;
                }
                depth += 1;
                if depth > max_depth.saturating_add(16) {
                    break;
                }
                cur = parent;
            }
            if found_cycle {
                if reported_cycles.insert(id) {
                    report.issues.push(DockValidationIssue {
                        severity: DockIssueSeverity::Error,
                        kind: DockIssueKind::ParentCycle,
                        node_id: id,
                        window_id: Id::INVALID,
                        message: format!("parent cycle detected involving node 0x{:08X}", id.raw()),
                    });
                }
            } else {
                if depth > report.max_depth {
                    report.max_depth = depth;
                }
                if depth > max_depth {
                    report.issues.push(DockValidationIssue {
                        severity: DockIssueSeverity::Error,
                        kind: DockIssueKind::ExcessiveDepth,
                        node_id: id,
                        window_id: Id::INVALID,
                        message: format!(
                            "node 0x{:08X} depth {depth} exceeds maximum {max_depth}",
                            id.raw()
                        ),
                    });
                }
                if node.is_central_node {
                    let count = central_per_root.entry(root).or_insert(0);
                    *count += 1;
                    if *count > 1 {
                        report.issues.push(DockValidationIssue {
                            severity: DockIssueSeverity::Error,
                            kind: DockIssueKind::MultipleCentralNodes,
                            node_id: id,
                            window_id: Id::INVALID,
                            message: format!(
                                "multiple central nodes under root 0x{:08X} (extra: 0x{:08X})",
                                root.raw(),
                                id.raw()
                            ),
                        });
                    }
                }
            }
        }

        // Child slot checks.
        if node.child_ids[0].is_valid()
            && node.child_ids[1].is_valid()
            && node.child_ids[0] == node.child_ids[1]
        {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::DuplicateChildLink,
                node_id: id,
                window_id: Id::INVALID,
                message: format!(
                    "node 0x{:08X} lists child 0x{:08X} in both slots",
                    id.raw(),
                    node.child_ids[0].raw()
                ),
            });
        }

        for slot in node.child_ids {
            if !slot.is_valid() {
                continue;
            }
            if let Some(&cidx) = first_node_idx.get(&slot) {
                let child = &store.nodes[cidx];
                if child.parent_id != id {
                    report.issues.push(DockValidationIssue {
                        severity: DockIssueSeverity::Error,
                        kind: DockIssueKind::ChildParentMismatch,
                        node_id: id,
                        window_id: Id::INVALID,
                        message: format!(
                            "node 0x{:08X} lists child 0x{:08X} whose parent is 0x{:08X}",
                            id.raw(),
                            slot.raw(),
                            child.parent_id.raw()
                        ),
                    });
                }
            } else {
                report.issues.push(DockValidationIssue {
                    severity: DockIssueSeverity::Error,
                    kind: DockIssueKind::MissingChild,
                    node_id: id,
                    window_id: Id::INVALID,
                    message: format!(
                        "node 0x{:08X} references missing child 0x{:08X}",
                        id.raw(),
                        slot.raw()
                    ),
                });
            }
        }

        let declared_children = children_by_parent.get(&id).map(Vec::as_slice).unwrap_or(&[]);
        if declared_children.len() > 2 {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::TooManyChildren,
                node_id: id,
                window_id: Id::INVALID,
                message: format!(
                    "node 0x{:08X} has {} children (maximum is 2)",
                    id.raw(),
                    declared_children.len()
                ),
            });
        }

        let child_cnt = node.child_count().max(declared_children.len());
        if node.is_split_node() && child_cnt < 2 {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::SplitAxisWithMissingChildren,
                node_id: id,
                window_id: Id::INVALID,
                message: format!(
                    "split node 0x{:08X} has axis {:?} but only {child_cnt} children",
                    id.raw(),
                    node.split_axis
                ),
            });
        }
        if !node.is_split_node() && child_cnt > 0 {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::ChildrenWithNoSplitAxis,
                node_id: id,
                window_id: Id::INVALID,
                message: format!(
                    "node 0x{:08X} has {child_cnt} children but Split axis is None",
                    id.raw()
                ),
            });
        }

        // Geometry checks.
        if let Some(ratio) = node.split_ratio
            && (!ratio.is_finite() || !(MIN_SPLIT_RATIO..=MAX_SPLIT_RATIO).contains(&ratio))
        {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::InvalidSplitRatio,
                node_id: id,
                window_id: Id::INVALID,
                message: format!("node 0x{:08X} has invalid split ratio {ratio}", id.raw()),
            });
        }
        if node.has_pos && (!node.pos.x.is_finite() || !node.pos.y.is_finite()) {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::InvalidPos,
                node_id: id,
                window_id: Id::INVALID,
                message: format!("node 0x{:08X} has non-finite Pos", id.raw()),
            });
        }
        if node.has_size
            && (!node.size.x.is_finite()
                || !node.size.y.is_finite()
                || node.size.x <= 0.0
                || node.size.y <= 0.0)
        {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::InvalidSize,
                node_id: id,
                window_id: Id::INVALID,
                message: format!("node 0x{:08X} has invalid Size", id.raw()),
            });
        }
        if node.has_size_ref
            && (!node.size_ref.x.is_finite()
                || !node.size_ref.y.is_finite()
                || node.size_ref.x <= 0.0
                || node.size_ref.y <= 0.0)
        {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::InvalidSizeRef,
                node_id: id,
                window_id: Id::INVALID,
                message: format!("node 0x{:08X} has invalid SizeRef", id.raw()),
            });
        }
    }

    // Window validation.
    let mut seen_win_ids: HashSet<Id> = HashSet::new();
    let mut orders_by_node: HashMap<Id, HashSet<i16>> = HashMap::new();
    let mut windows_by_node: HashMap<Id, HashSet<Id>> = HashMap::new();

    for win in &store.windows {
        if win.window_id.is_valid() && !seen_win_ids.insert(win.window_id) {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Error,
                kind: DockIssueKind::DuplicateWindowId,
                node_id: win.dock_id,
                window_id: win.window_id,
                message: format!(
                    "duplicate window ID 0x{:08X} ('{}')",
                    win.window_id.raw(),
                    win.name
                ),
            });
        }

        if win.dock_id.is_valid() {
            if let Some(&nidx) = first_node_idx.get(&win.dock_id) {
                windows_by_node
                    .entry(win.dock_id)
                    .or_default()
                    .insert(win.window_id);
                if store.nodes[nidx].is_split_node() {
                    report.issues.push(DockValidationIssue {
                        severity: DockIssueSeverity::Warning,
                        kind: DockIssueKind::WindowInSplitNode,
                        node_id: win.dock_id,
                        window_id: win.window_id,
                        message: format!(
                            "window '{}' is docked into split node 0x{:08X}",
                            win.name,
                            win.dock_id.raw()
                        ),
                    });
                }
            } else {
                report.issues.push(DockValidationIssue {
                    severity: DockIssueSeverity::Error,
                    kind: DockIssueKind::DanglingWindowDockId,
                    node_id: win.dock_id,
                    window_id: win.window_id,
                    message: format!(
                        "window '{}' references missing dock node 0x{:08X}",
                        win.name,
                        win.dock_id.raw()
                    ),
                });
            }

            if win.has_dock_order {
                if win.dock_order < 0 {
                    report.issues.push(DockValidationIssue {
                        severity: DockIssueSeverity::Warning,
                        kind: DockIssueKind::NegativeWindowOrder,
                        node_id: win.dock_id,
                        window_id: win.window_id,
                        message: format!(
                            "window '{}' has negative DockOrder {}",
                            win.name, win.dock_order
                        ),
                    });
                } else if !orders_by_node
                    .entry(win.dock_id)
                    .or_default()
                    .insert(win.dock_order)
                {
                    report.issues.push(DockValidationIssue {
                        severity: DockIssueSeverity::Warning,
                        kind: DockIssueKind::DuplicateWindowOrder,
                        node_id: win.dock_id,
                        window_id: win.window_id,
                        message: format!(
                            "duplicate DockOrder {} in node 0x{:08X}",
                            win.dock_order,
                            win.dock_id.raw()
                        ),
                    });
                }
            }
        }
    }

    // Selected tab consistency warning.
    for node in &store.nodes {
        if node.selected_tab_id.is_valid()
            && !store.windows.is_empty()
            && !seen_win_ids.contains(&node.selected_tab_id)
        {
            report.issues.push(DockValidationIssue {
                severity: DockIssueSeverity::Warning,
                kind: DockIssueKind::InvalidSelectedTab,
                node_id: node.id,
                window_id: node.selected_tab_id,
                message: format!(
                    "node 0x{:08X} selects unknown tab/window 0x{:08X}",
                    node.id.raw(),
                    node.selected_tab_id.raw()
                ),
            });
        }
    }

    report
}

// ---------------------------------------------------------------------------
// Tree repair
// ---------------------------------------------------------------------------

/// Options controlling automated repair behavior in
/// [`repair_dock_tree_with_options`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockRepairOptions {
    pub max_depth: usize,
    pub max_nodes: usize,
    /// When a split node has children without a split axis, infer `DockAxis::X`.
    pub infer_missing_split_axis: bool,
    /// Reassign windows docked into internal split nodes onto the first leaf.
    pub relocate_windows_from_splits: bool,
    /// Renumber window `dock_order` densely `0..n` when duplicates or negatives exist.
    pub normalize_window_orders: bool,
    /// Fallback `SizeRef` written when repairing invalid `size_ref` values.
    pub default_size_ref: Vec2,
}

impl Default for DockRepairOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_TREE_DEPTH,
            max_nodes: MAX_DOCK_NODES,
            infer_missing_split_axis: true,
            relocate_windows_from_splits: true,
            normalize_window_orders: true,
            default_size_ref: DEFAULT_DOCK_NODE_SIZE,
        }
    }
}

/// Classification of an individual repair mutation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DockRepairKind {
    ReassignedNodeId,
    RemovedDuplicateNode,
    ClearedSelfParent,
    DetachedMissingParent,
    BrokeParentCycle,
    DetachedExcessChild,
    ClearedDockSpaceParent,
    ClearedDanglingSplitAxis,
    InferredSplitAxis,
    SanitizedSplitRatio,
    SanitizedPos,
    SanitizedSize,
    SanitizedSizeRef,
    ClearedExtraCentralNode,
    FixedSelectedTab,
    UndockedDanglingWindow,
    RelocatedWindowFromSplitNode,
    RemovedDuplicateWindow,
    NormalizedWindowOrders,
    SyncedNodeFlags,
    PrunedExcessiveDepth,
    TruncatedExcessNodes,
}

/// Single action recorded by [`repair_dock_tree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockRepairAction {
    pub kind: DockRepairKind,
    pub node_id: Id,
    pub window_id: Id,
    pub detail: String,
}

/// Summary of mutations performed by [`repair_dock_tree`].
#[derive(Clone, Debug, Default)]
pub struct DockRepairReport {
    pub actions: Vec<DockRepairAction>,
    pub before_errors: usize,
    pub after_errors: usize,
}

impl DockRepairReport {
    #[inline]
    pub fn action_count(&self) -> usize {
        self.actions.len()
    }

    #[inline]
    pub fn changed(&self) -> bool {
        !self.actions.is_empty()
    }

    #[inline]
    pub fn has_action(&self, kind: DockRepairKind) -> bool {
        self.actions.iter().any(|a| a.kind == kind)
    }
}

/// Finds the first reachable leaf node under `start_id` (cycle-safe).
fn find_first_leaf_id(store: &DockSettingsStore, start_id: Id) -> Option<Id> {
    let mut visited = HashSet::new();
    let mut stack = vec![start_id];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = store.find_node(id) else {
            continue;
        };
        if !node.is_split_node() {
            return Some(id);
        }
        for slot in node.child_ids.into_iter().rev() {
            if slot.is_valid() {
                stack.push(slot);
            }
        }
    }
    None
}

/// Repairs structural, geometric, and referential corruption in `store` so that
/// [`validate_dock_tree`] subsequently reports zero errors.
///
/// The repair pass is idempotent: calling it twice on the same store performs
/// zero additional mutations on the second call.
pub fn repair_dock_tree(store: &mut DockSettingsStore) -> DockRepairReport {
    repair_dock_tree_with_options(store, &DockRepairOptions::default())
}

/// Repairs `store` with explicit [`DockRepairOptions`].
pub fn repair_dock_tree_with_options(
    store: &mut DockSettingsStore,
    opts: &DockRepairOptions,
) -> DockRepairReport {
    let before_errors = validate_dock_tree_with_limits(store, opts.max_depth, opts.max_nodes)
        .error_count();
    let mut actions = Vec::new();

    // 1. Truncate excess nodes if store exceeds hard limit.
    if store.nodes.len() > opts.max_nodes {
        let dropped = store.nodes.len() - opts.max_nodes;
        store.nodes.truncate(opts.max_nodes);
        actions.push(DockRepairAction {
            kind: DockRepairKind::TruncatedExcessNodes,
            node_id: Id::INVALID,
            window_id: Id::INVALID,
            detail: format!("truncated {dropped} excess nodes"),
        });
    }

    // 2. Deduplicate nodes and assign IDs to any node with Id::INVALID.
    let mut seen_nodes: HashSet<Id> = HashSet::new();
    for n in &store.nodes {
        if n.id.is_valid() {
            seen_nodes.insert(n.id);
        }
    }
    let mut next_hint = 1u32;
    let mut kept_nodes = Vec::with_capacity(store.nodes.len());
    let mut kept_ids: HashSet<Id> = HashSet::new();
    for mut node in core::mem::take(&mut store.nodes) {
        if !node.id.is_valid() {
            while !Id(next_hint).is_valid() || seen_nodes.contains(&Id(next_hint)) {
                next_hint = next_hint.wrapping_add(1);
            }
            let new_id = Id(next_hint);
            seen_nodes.insert(new_id);
            node.id = new_id;
            actions.push(DockRepairAction {
                kind: DockRepairKind::ReassignedNodeId,
                node_id: new_id,
                window_id: Id::INVALID,
                detail: format!("assigned ID 0x{:08X} to invalid node", new_id.raw()),
            });
        }
        if !kept_ids.insert(node.id) {
            actions.push(DockRepairAction {
                kind: DockRepairKind::RemovedDuplicateNode,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!("removed duplicate node 0x{:08X}", node.id.raw()),
            });
            continue;
        }
        kept_nodes.push(node);
    }
    store.nodes = kept_nodes;
    store.rebuild_indices();

    // 3. Flag sync, DockSpace parent clearing, self-parent and missing-parent repair.
    let valid_ids: HashSet<Id> = store.nodes.iter().map(|n| n.id).collect();
    for node in &mut store.nodes {
        if node.is_dock_space != node.flags.contains(DockNodeFlags::DOCK_SPACE)
            || node.is_central_node != node.flags.contains(DockNodeFlags::CENTRAL_NODE)
        {
            node.sync_flag_booleans();
            actions.push(DockRepairAction {
                kind: DockRepairKind::SyncedNodeFlags,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!("synced flags on node 0x{:08X}", node.id.raw()),
            });
        }
        if node.is_dock_space && node.parent_id.is_valid() {
            let old_p = node.parent_id;
            node.parent_id = Id::INVALID;
            actions.push(DockRepairAction {
                kind: DockRepairKind::ClearedDockSpaceParent,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!(
                    "cleared parent 0x{:08X} from DockSpace 0x{:08X}",
                    old_p.raw(),
                    node.id.raw()
                ),
            });
        }
        if node.parent_id.is_valid() && node.parent_id == node.id {
            node.parent_id = Id::INVALID;
            actions.push(DockRepairAction {
                kind: DockRepairKind::ClearedSelfParent,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!("cleared self-parent on 0x{:08X}", node.id.raw()),
            });
        } else if node.parent_id.is_valid() && !valid_ids.contains(&node.parent_id) {
            let missing = node.parent_id;
            node.parent_id = Id::INVALID;
            actions.push(DockRepairAction {
                kind: DockRepairKind::DetachedMissingParent,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!(
                    "detached 0x{:08X} from missing parent 0x{:08X}",
                    node.id.raw(),
                    missing.raw()
                ),
            });
        }
    }

    // 4. Break parent cycles deterministically.
    for i in 0..store.nodes.len() {
        let mut visited = HashSet::new();
        let mut cur_idx = i;
        loop {
            let cur_id = store.nodes[cur_idx].id;
            visited.insert(cur_id);
            let parent_id = store.nodes[cur_idx].parent_id;
            if !parent_id.is_valid() {
                break;
            }
            if visited.contains(&parent_id) {
                store.nodes[cur_idx].parent_id = Id::INVALID;
                actions.push(DockRepairAction {
                    kind: DockRepairKind::BrokeParentCycle,
                    node_id: cur_id,
                    window_id: Id::INVALID,
                    detail: format!(
                        "broke parent cycle at node 0x{:08X} -> 0x{:08X}",
                        cur_id.raw(),
                        parent_id.raw()
                    ),
                });
                break;
            }
            let Some(&pidx) = store.node_index.get(&parent_id) else {
                break;
            };
            cur_idx = pidx;
        }
    }

    // 5. Enforce max depth by detaching nodes whose parent chain exceeds `max_depth`.
    for i in 0..store.nodes.len() {
        let mut depth = 0usize;
        let mut cur_idx = i;
        while store.nodes[cur_idx].parent_id.is_valid() {
            let pid = store.nodes[cur_idx].parent_id;
            let Some(&pidx) = store.node_index.get(&pid) else {
                break;
            };
            depth += 1;
            if depth > opts.max_depth {
                let node_id = store.nodes[i].id;
                store.nodes[i].parent_id = Id::INVALID;
                actions.push(DockRepairAction {
                    kind: DockRepairKind::PrunedExcessiveDepth,
                    node_id,
                    window_id: Id::INVALID,
                    detail: format!(
                        "detached node 0x{:08X} exceeding max depth {}",
                        node_id.raw(),
                        opts.max_depth
                    ),
                });
                break;
            }
            cur_idx = pidx;
        }
    }

    // 6. Enforce at most 2 children per parent.
    let mut child_counts: HashMap<Id, usize> = HashMap::new();
    for node in &mut store.nodes {
        if !node.parent_id.is_valid() {
            continue;
        }
        let count = child_counts.entry(node.parent_id).or_insert(0);
        if *count >= 2 {
            let old_p = node.parent_id;
            node.parent_id = Id::INVALID;
            actions.push(DockRepairAction {
                kind: DockRepairKind::DetachedExcessChild,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!(
                    "detached excess child 0x{:08X} from parent 0x{:08X}",
                    node.id.raw(),
                    old_p.raw()
                ),
            });
        } else {
            *count += 1;
        }
    }

    // 7. Rebuild child links strictly from repaired parent_id pointers.
    store.recompute_child_links();

    // 8. Repair split axis / child count mismatches and geometry values.
    for node in &mut store.nodes {
        let count = node.child_count();
        if node.is_split_node() && count < 2 {
            let old_axis = node.split_axis;
            node.split_axis = DockAxis::None;
            node.split_ratio = None;
            actions.push(DockRepairAction {
                kind: DockRepairKind::ClearedDanglingSplitAxis,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!(
                    "cleared split axis {:?} on node 0x{:08X} with {count} children",
                    old_axis,
                    node.id.raw()
                ),
            });
        } else if !node.is_split_node() && count > 0 {
            if opts.infer_missing_split_axis && count == 2 {
                node.split_axis = DockAxis::X;
                actions.push(DockRepairAction {
                    kind: DockRepairKind::InferredSplitAxis,
                    node_id: node.id,
                    window_id: Id::INVALID,
                    detail: format!("inferred Split=X on node 0x{:08X}", node.id.raw()),
                });
            } else {
                // Single child without split axis: detach child to root on next step.
                node.split_axis = DockAxis::None;
            }
        }

        if let Some(ratio) = node.split_ratio {
            let fixed = if ratio.is_finite() {
                ratio.clamp(MIN_SPLIT_RATIO, MAX_SPLIT_RATIO)
            } else {
                DEFAULT_SPLIT_RATIO
            };
            if (fixed - ratio).abs() > f32::EPSILON || !ratio.is_finite() {
                node.split_ratio = Some(fixed);
                actions.push(DockRepairAction {
                    kind: DockRepairKind::SanitizedSplitRatio,
                    node_id: node.id,
                    window_id: Id::INVALID,
                    detail: format!("clamped split ratio on 0x{:08X} to {fixed:.4}", node.id.raw()),
                });
            }
        }

        if node.has_pos && (!node.pos.x.is_finite() || !node.pos.y.is_finite()) {
            node.pos = Vec2::ZERO;
            node.has_pos = false;
            actions.push(DockRepairAction {
                kind: DockRepairKind::SanitizedPos,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!("cleared non-finite Pos on 0x{:08X}", node.id.raw()),
            });
        }

        if node.has_size
            && (!node.size.x.is_finite()
                || !node.size.y.is_finite()
                || node.size.x <= 0.0
                || node.size.y <= 0.0)
        {
            node.size = Vec2::ZERO;
            node.has_size = false;
            actions.push(DockRepairAction {
                kind: DockRepairKind::SanitizedSize,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!("cleared invalid Size on 0x{:08X}", node.id.raw()),
            });
        }

        if node.has_size_ref
            && (!node.size_ref.x.is_finite()
                || !node.size_ref.y.is_finite()
                || node.size_ref.x <= 0.0
                || node.size_ref.y <= 0.0)
        {
            node.size_ref = opts.default_size_ref;
            actions.push(DockRepairAction {
                kind: DockRepairKind::SanitizedSizeRef,
                node_id: node.id,
                window_id: Id::INVALID,
                detail: format!("reset invalid SizeRef on 0x{:08X}", node.id.raw()),
            });
        }
    }

    // Detach lone child of any node that still has 1 child and Split=None.
    let single_child_parents: HashSet<Id> = store
        .nodes
        .iter()
        .filter(|n| !n.is_split_node() && n.child_count() == 1)
        .map(|n| n.id)
        .collect();
    if !single_child_parents.is_empty() {
        for node in &mut store.nodes {
            if single_child_parents.contains(&node.parent_id) {
                let old_p = node.parent_id;
                node.parent_id = Id::INVALID;
                actions.push(DockRepairAction {
                    kind: DockRepairKind::DetachedExcessChild,
                    node_id: node.id,
                    window_id: Id::INVALID,
                    detail: format!(
                        "detached lone child 0x{:08X} from non-split parent 0x{:08X}",
                        node.id.raw(),
                        old_p.raw()
                    ),
                });
            }
        }
        store.recompute_child_links();
    }

    // 9. Keep at most one CentralNode per root.
    let mut roots_with_central: HashSet<Id> = HashSet::new();
    for i in 0..store.nodes.len() {
        if !store.nodes[i].is_central_node {
            continue;
        }
        let mut root_id = store.nodes[i].id;
        let mut cur_idx = i;
        while store.nodes[cur_idx].parent_id.is_valid() {
            let pid = store.nodes[cur_idx].parent_id;
            let Some(&pidx) = store.node_index.get(&pid) else {
                break;
            };
            root_id = pid;
            cur_idx = pidx;
        }
        if !roots_with_central.insert(root_id) {
            let nid = store.nodes[i].id;
            store.nodes[i].is_central_node = false;
            store.nodes[i].flags.remove(DockNodeFlags::CENTRAL_NODE);
            actions.push(DockRepairAction {
                kind: DockRepairKind::ClearedExtraCentralNode,
                node_id: nid,
                window_id: Id::INVALID,
                detail: format!(
                    "cleared extra CentralNode flag on 0x{:08X} under root 0x{:08X}",
                    nid.raw(),
                    root_id.raw()
                ),
            });
        }
    }

    // 10. Deduplicate windows and repair dangling or split-node DockIds.
    let mut seen_wins: HashSet<Id> = HashSet::new();
    let mut kept_wins = Vec::with_capacity(store.windows.len());
    for win in core::mem::take(&mut store.windows) {
        if win.window_id.is_valid() && !seen_wins.insert(win.window_id) {
            actions.push(DockRepairAction {
                kind: DockRepairKind::RemovedDuplicateWindow,
                node_id: win.dock_id,
                window_id: win.window_id,
                detail: format!("removed duplicate window '{}'", win.name),
            });
            continue;
        }
        kept_wins.push(win);
    }
    store.windows = kept_wins;
    store.rebuild_indices();

    let node_is_split: HashMap<Id, bool> = store
        .nodes
        .iter()
        .map(|n| (n.id, n.is_split_node()))
        .collect();
    let mut relocations: Vec<(usize, Id)> = Vec::new();
    for (widx, win) in store.windows.iter_mut().enumerate() {
        if !win.dock_id.is_valid() {
            continue;
        }
        match node_is_split.get(&win.dock_id).copied() {
            None => {
                let bad_id = win.dock_id;
                win.clear_dock();
                actions.push(DockRepairAction {
                    kind: DockRepairKind::UndockedDanglingWindow,
                    node_id: bad_id,
                    window_id: win.window_id,
                    detail: format!(
                        "undocked '{}' from missing node 0x{:08X}",
                        win.name,
                        bad_id.raw()
                    ),
                });
            }
            Some(true) if opts.relocate_windows_from_splits => {
                relocations.push((widx, win.dock_id));
            }
            _ => {}
        }
    }
    for (widx, split_id) in relocations {
        if let Some(leaf_id) = find_first_leaf_id(store, split_id) {
            let win = &mut store.windows[widx];
            win.dock_id = leaf_id;
            actions.push(DockRepairAction {
                kind: DockRepairKind::RelocatedWindowFromSplitNode,
                node_id: leaf_id,
                window_id: win.window_id,
                detail: format!(
                    "relocated '{}' from split 0x{:08X} to leaf 0x{:08X}",
                    win.name,
                    split_id.raw(),
                    leaf_id.raw()
                ),
            });
        } else {
            let win = &mut store.windows[widx];
            win.clear_dock();
            actions.push(DockRepairAction {
                kind: DockRepairKind::UndockedDanglingWindow,
                node_id: split_id,
                window_id: win.window_id,
                detail: format!(
                    "undocked '{}' from childless split 0x{:08X}",
                    win.name,
                    split_id.raw()
                ),
            });
        }
    }

    // 11. Normalize duplicate or negative DockOrders per node.
    if opts.normalize_window_orders {
        let mut by_node: HashMap<Id, Vec<usize>> = HashMap::new();
        for (widx, win) in store.windows.iter().enumerate() {
            if win.dock_id.is_valid() {
                by_node.entry(win.dock_id).or_default().push(widx);
            }
        }
        let mut node_ids: Vec<Id> = by_node.keys().copied().collect();
        node_ids.sort_by_key(|id| id.raw());
        for nid in node_ids {
            let indices = &by_node[&nid];
            let mut seen_orders = HashSet::new();
            let mut needs_norm = false;
            for &widx in indices {
                let win = &store.windows[widx];
                if win.has_dock_order
                    && (win.dock_order < 0 || !seen_orders.insert(win.dock_order))
                {
                    needs_norm = true;
                    break;
                }
            }
            if !needs_norm {
                continue;
            }
            let mut sorted = indices.clone();
            sorted.sort_by(|&a, &b| {
                let wa = &store.windows[a];
                let wb = &store.windows[b];
                let oa = if wa.has_dock_order && wa.dock_order >= 0 {
                    wa.dock_order as i32
                } else {
                    i32::MAX
                };
                let ob = if wb.has_dock_order && wb.dock_order >= 0 {
                    wb.dock_order as i32
                } else {
                    i32::MAX
                };
                oa.cmp(&ob).then_with(|| wa.name.cmp(&wb.name))
            });
            for (pos, widx) in sorted.into_iter().enumerate() {
                let win = &mut store.windows[widx];
                win.dock_order = pos.min(i16::MAX as usize) as i16;
                win.has_dock_order = true;
            }
            actions.push(DockRepairAction {
                kind: DockRepairKind::NormalizedWindowOrders,
                node_id: nid,
                window_id: Id::INVALID,
                detail: format!("renumbered tab orders on node 0x{:08X}", nid.raw()),
            });
        }
    }

    // 12. Clear invalid selected_tab_id when windows are tracked.
    if !store.windows.is_empty() {
        let valid_wins: HashSet<Id> = store.windows.iter().map(|w| w.window_id).collect();
        for node in &mut store.nodes {
            if node.selected_tab_id.is_valid() && !valid_wins.contains(&node.selected_tab_id) {
                let bad_sel = node.selected_tab_id;
                node.selected_tab_id = Id::INVALID;
                actions.push(DockRepairAction {
                    kind: DockRepairKind::FixedSelectedTab,
                    node_id: node.id,
                    window_id: bad_sel,
                    detail: format!(
                        "cleared unknown Selected 0x{:08X} on node 0x{:08X}",
                        bad_sel.raw(),
                        node.id.raw()
                    ),
                });
            }
        }
    }

    // 13. Finalize depths & dirty flag.
    store.recompute_depths();
    if !actions.is_empty() {
        store.dirty = true;
    }

    let after_errors = validate_dock_tree_with_limits(store, opts.max_depth, opts.max_nodes)
        .error_count();

    DockRepairReport {
        actions,
        before_errors,
        after_errors,
    }
}

// ---------------------------------------------------------------------------
// Subtree cloning
// ---------------------------------------------------------------------------

/// Result of cloning a dock subtree with fresh deterministic node IDs.
#[derive(Clone, Debug)]
pub struct ClonedSubtree {
    pub root_id: Id,
    pub nodes: Vec<DockNodeRecord>,
    pub windows: Vec<DockWindowRecord>,
    /// Mapping from original node ID to cloned node ID.
    pub id_map: HashMap<Id, Id>,
}

/// Generates a deterministic non-colliding remapped node ID.
fn derive_cloned_id(original: Id, seed: u32, used: &mut HashSet<Id>) -> Id {
    let mut salt = seed;
    loop {
        let mut buf = [0u8; 8];
        buf[..4].copy_from_slice(&original.raw().to_le_bytes());
        buf[4..].copy_from_slice(&salt.to_le_bytes());
        let candidate = hash_str(&buf, salt);
        if candidate.is_valid() && used.insert(candidate) {
            return candidate;
        }
        salt = salt.wrapping_add(1);
    }
}

/// Clones the subtree rooted at `root_id`, remapping all node IDs deterministically
/// with `id_seed` and avoiding collisions with IDs already present in `store`.
pub fn clone_dock_subtree(
    store: &DockSettingsStore,
    root_id: Id,
    id_seed: u32,
) -> Option<ClonedSubtree> {
    clone_dock_subtree_with_options(store, root_id, id_seed, true, " (Copy)")
}

/// Clones a subtree with explicit control over whether docked windows are copied
/// and what suffix is appended to cloned window names.
pub fn clone_dock_subtree_with_options(
    store: &DockSettingsStore,
    root_id: Id,
    id_seed: u32,
    include_windows: bool,
    window_name_suffix: &str,
) -> Option<ClonedSubtree> {
    let ids = store.subtree_ids(root_id);
    if ids.is_empty() {
        return None;
    }

    let mut used: HashSet<Id> = store.nodes.iter().map(|n| n.id).collect();
    let mut id_map: HashMap<Id, Id> = HashMap::with_capacity(ids.len());
    for &orig in &ids {
        let mapped = derive_cloned_id(orig, id_seed, &mut used);
        id_map.insert(orig, mapped);
    }

    let mut nodes = Vec::with_capacity(ids.len());
    for &orig in &ids {
        let Some(src) = store.find_node(orig) else {
            continue;
        };
        let mut cloned = src.clone();
        cloned.remap_ids(&id_map);
        // The cloned subtree root is always detached from the original parent.
        if orig == root_id {
            cloned.parent_id = Id::INVALID;
            cloned.depth = 0;
        }
        cloned.line_index = 0;
        nodes.push(cloned);
    }

    let mut windows = Vec::new();
    let mut win_id_map: HashMap<Id, Id> = HashMap::new();
    if include_windows {
        for win in &store.windows {
            if let Some(&new_dock_id) = id_map.get(&win.dock_id) {
                let mut cloned_win = win.clone();
                cloned_win.name.push_str(window_name_suffix);
                let new_win_id = hash_str(cloned_win.name.as_bytes(), 0);
                win_id_map.insert(win.window_id, new_win_id);
                cloned_win.window_id = new_win_id;
                cloned_win.dock_id = new_dock_id;
                cloned_win.want_apply = true;
                cloned_win.want_delete = false;
                windows.push(cloned_win);
            }
        }
        // Remap selected_tab_id to cloned window IDs when applicable.
        for node in &mut nodes {
            if node.selected_tab_id.is_valid() {
                node.selected_tab_id = win_id_map
                    .get(&node.selected_tab_id)
                    .copied()
                    .unwrap_or(Id::INVALID);
            }
        }
    } else {
        for node in &mut nodes {
            node.selected_tab_id = Id::INVALID;
        }
    }

    let new_root = id_map.get(&root_id).copied()?;
    Some(ClonedSubtree {
        root_id: new_root,
        nodes,
        windows,
        id_map,
    })
}

/// Inserts a previously cloned subtree into `store` and updates topology maps.
pub fn insert_cloned_subtree(store: &mut DockSettingsStore, subtree: &ClonedSubtree) {
    for node in &subtree.nodes {
        store.upsert_node(node.clone());
    }
    for win in &subtree.windows {
        store.upsert_window(win.clone());
    }
    store.recompute_child_links();
    store.recompute_depths();
}

// ---------------------------------------------------------------------------
// Structural diffing
// ---------------------------------------------------------------------------

/// Node fields tracked by [`diff_dock_trees`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DockNodeFieldDiff {
    ParentId,
    WindowId,
    Children,
    SplitAxis,
    SplitRatio,
    Pos,
    Size,
    SizeRef,
    SelectedTabId,
    ClassId,
    Flags,
    IsDockSpace,
    IsCentralNode,
    Depth,
}

/// Window fields tracked by [`diff_dock_trees`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DockWindowFieldDiff {
    Name,
    DockId,
    DockOrder,
    Pos,
    Size,
    Collapsed,
    ViewportId,
    ViewportPos,
    ClassId,
}

/// Set of changed fields on a node present in both compared trees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockNodeChange {
    pub id: Id,
    pub changed_fields: Vec<DockNodeFieldDiff>,
}

/// Set of changed fields on a window present in both compared trees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockWindowChange {
    pub window_id: Id,
    pub name: String,
    pub changed_fields: Vec<DockWindowFieldDiff>,
}

/// Complete structural diff between two [`DockSettingsStore`] snapshots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DockTreeDiff {
    pub added_nodes: Vec<Id>,
    pub removed_nodes: Vec<Id>,
    pub modified_nodes: Vec<DockNodeChange>,
    pub added_windows: Vec<Id>,
    pub removed_windows: Vec<Id>,
    pub modified_windows: Vec<DockWindowChange>,
}

impl DockTreeDiff {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.added_nodes.is_empty()
            && self.removed_nodes.is_empty()
            && self.modified_nodes.is_empty()
            && self.added_windows.is_empty()
            && self.removed_windows.is_empty()
            && self.modified_windows.is_empty()
    }

    #[inline]
    pub fn node_changes_count(&self) -> usize {
        self.added_nodes.len() + self.removed_nodes.len() + self.modified_nodes.len()
    }

    #[inline]
    pub fn window_changes_count(&self) -> usize {
        self.added_windows.len() + self.removed_windows.len() + self.modified_windows.len()
    }

    #[inline]
    pub fn total_changes(&self) -> usize {
        self.node_changes_count() + self.window_changes_count()
    }

    /// Formats a human-readable summary of all detected differences.
    pub fn format_summary(&self) -> String {
        if self.is_empty() {
            return "No differences".to_owned();
        }
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Nodes: +{} -{} ~{} | Windows: +{} -{} ~{}",
            self.added_nodes.len(),
            self.removed_nodes.len(),
            self.modified_nodes.len(),
            self.added_windows.len(),
            self.removed_windows.len(),
            self.modified_windows.len(),
        );
        for id in &self.added_nodes {
            let _ = writeln!(out, "  + node 0x{:08X}", id.raw());
        }
        for id in &self.removed_nodes {
            let _ = writeln!(out, "  - node 0x{:08X}", id.raw());
        }
        for ch in &self.modified_nodes {
            let _ = writeln!(out, "  ~ node 0x{:08X}: {:?}", ch.id.raw(), ch.changed_fields);
        }
        for id in &self.added_windows {
            let _ = writeln!(out, "  + window 0x{:08X}", id.raw());
        }
        for id in &self.removed_windows {
            let _ = writeln!(out, "  - window 0x{:08X}", id.raw());
        }
        for ch in &self.modified_windows {
            let _ = writeln!(
                out,
                "  ~ window '{}' (0x{:08X}): {:?}",
                ch.name,
                ch.window_id.raw(),
                ch.changed_fields
            );
        }
        out
    }
}

#[inline]
fn f32_eq(a: f32, b: f32, eps: f32) -> bool {
    if a.is_nan() && b.is_nan() {
        true
    } else if a.is_finite() && b.is_finite() {
        (a - b).abs() <= eps
    } else {
        a == b
    }
}

#[inline]
fn opt_vec2_eq(has_a: bool, a: Vec2, has_b: bool, b: Vec2, eps: f32) -> bool {
    if has_a != has_b {
        return false;
    }
    if !has_a {
        return true;
    }
    f32_eq(a.x, b.x, eps) && f32_eq(a.y, b.y, eps)
}

#[inline]
fn opt_f32_eq(a: Option<f32>, b: Option<f32>, eps: f32) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => f32_eq(x, y, eps),
        _ => false,
    }
}

/// Computes a deterministic structural diff between `before` and `after` using
/// [`DEFAULT_DIFF_EPSILON`].
pub fn diff_dock_trees(before: &DockSettingsStore, after: &DockSettingsStore) -> DockTreeDiff {
    diff_dock_trees_with_epsilon(before, after, DEFAULT_DIFF_EPSILON)
}

/// Computes a deterministic structural diff between `before` and `after` with
/// a custom floating-point tolerance.
pub fn diff_dock_trees_with_epsilon(
    before: &DockSettingsStore,
    after: &DockSettingsStore,
    float_epsilon: f32,
) -> DockTreeDiff {
    let eps = if float_epsilon.is_finite() {
        float_epsilon.max(0.0)
    } else {
        DEFAULT_DIFF_EPSILON
    };

    let mut diff = DockTreeDiff::default();

    // Node comparison.
    let mut before_nodes: HashMap<Id, &DockNodeRecord> = HashMap::new();
    for n in &before.nodes {
        if n.id.is_valid() {
            before_nodes.entry(n.id).or_insert(n);
        }
    }
    let mut after_nodes: HashMap<Id, &DockNodeRecord> = HashMap::new();
    for n in &after.nodes {
        if n.id.is_valid() {
            after_nodes.entry(n.id).or_insert(n);
        }
    }

    for (&id, &a) in &before_nodes {
        match after_nodes.get(&id) {
            None => diff.removed_nodes.push(id),
            Some(&b) => {
                let mut changed = Vec::new();
                if a.parent_id != b.parent_id {
                    changed.push(DockNodeFieldDiff::ParentId);
                }
                if a.window_id != b.window_id {
                    changed.push(DockNodeFieldDiff::WindowId);
                }
                if a.child_ids != b.child_ids {
                    changed.push(DockNodeFieldDiff::Children);
                }
                if a.split_axis != b.split_axis {
                    changed.push(DockNodeFieldDiff::SplitAxis);
                }
                if !opt_f32_eq(a.split_ratio, b.split_ratio, eps) {
                    changed.push(DockNodeFieldDiff::SplitRatio);
                }
                if !opt_vec2_eq(a.has_pos, a.pos, b.has_pos, b.pos, eps) {
                    changed.push(DockNodeFieldDiff::Pos);
                }
                if !opt_vec2_eq(a.has_size, a.size, b.has_size, b.size, eps) {
                    changed.push(DockNodeFieldDiff::Size);
                }
                if !opt_vec2_eq(a.has_size_ref, a.size_ref, b.has_size_ref, b.size_ref, eps) {
                    changed.push(DockNodeFieldDiff::SizeRef);
                }
                if a.selected_tab_id != b.selected_tab_id {
                    changed.push(DockNodeFieldDiff::SelectedTabId);
                }
                if a.class_id != b.class_id {
                    changed.push(DockNodeFieldDiff::ClassId);
                }
                if a.effective_flags() != b.effective_flags() {
                    changed.push(DockNodeFieldDiff::Flags);
                }
                if a.is_dock_space != b.is_dock_space {
                    changed.push(DockNodeFieldDiff::IsDockSpace);
                }
                if a.is_central_node != b.is_central_node {
                    changed.push(DockNodeFieldDiff::IsCentralNode);
                }
                if a.depth != b.depth {
                    changed.push(DockNodeFieldDiff::Depth);
                }
                if !changed.is_empty() {
                    diff.modified_nodes.push(DockNodeChange {
                        id,
                        changed_fields: changed,
                    });
                }
            }
        }
    }
    for &id in after_nodes.keys() {
        if !before_nodes.contains_key(&id) {
            diff.added_nodes.push(id);
        }
    }

    // Window comparison.
    let mut before_wins: HashMap<Id, &DockWindowRecord> = HashMap::new();
    for w in &before.windows {
        if w.window_id.is_valid() {
            before_wins.entry(w.window_id).or_insert(w);
        }
    }
    let mut after_wins: HashMap<Id, &DockWindowRecord> = HashMap::new();
    for w in &after.windows {
        if w.window_id.is_valid() {
            after_wins.entry(w.window_id).or_insert(w);
        }
    }

    for (&id, &a) in &before_wins {
        match after_wins.get(&id) {
            None => diff.removed_windows.push(id),
            Some(&b) => {
                let mut changed = Vec::new();
                if a.name != b.name {
                    changed.push(DockWindowFieldDiff::Name);
                }
                if a.dock_id != b.dock_id {
                    changed.push(DockWindowFieldDiff::DockId);
                }
                if a.has_dock_order != b.has_dock_order
                    || (a.has_dock_order && a.dock_order != b.dock_order)
                {
                    changed.push(DockWindowFieldDiff::DockOrder);
                }
                if !opt_vec2_eq(a.has_pos, a.pos, b.has_pos, b.pos, eps) {
                    changed.push(DockWindowFieldDiff::Pos);
                }
                if !opt_vec2_eq(a.has_size, a.size, b.has_size, b.size, eps) {
                    changed.push(DockWindowFieldDiff::Size);
                }
                if a.has_collapsed != b.has_collapsed
                    || (a.has_collapsed && a.collapsed != b.collapsed)
                {
                    changed.push(DockWindowFieldDiff::Collapsed);
                }
                if a.viewport_id != b.viewport_id {
                    changed.push(DockWindowFieldDiff::ViewportId);
                }
                if !opt_vec2_eq(
                    a.has_viewport_pos,
                    a.viewport_pos,
                    b.has_viewport_pos,
                    b.viewport_pos,
                    eps,
                ) {
                    changed.push(DockWindowFieldDiff::ViewportPos);
                }
                if a.class_id != b.class_id {
                    changed.push(DockWindowFieldDiff::ClassId);
                }
                if !changed.is_empty() {
                    diff.modified_windows.push(DockWindowChange {
                        window_id: id,
                        name: b.name.clone(),
                        changed_fields: changed,
                    });
                }
            }
        }
    }
    for &id in after_wins.keys() {
        if !before_wins.contains_key(&id) {
            diff.added_windows.push(id);
        }
    }

    diff.added_nodes.sort_by_key(|id| id.raw());
    diff.removed_nodes.sort_by_key(|id| id.raw());
    diff.modified_nodes.sort_by_key(|c| c.id.raw());
    diff.added_windows.sort_by_key(|id| id.raw());
    diff.removed_windows.sort_by_key(|id| id.raw());
    diff.modified_windows.sort_by_key(|c| c.window_id.raw());

    diff
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::StackFmt;

    fn sample_ide_store() -> DockSettingsStore {
        let mut store = DockSettingsStore::new();
        let root_id = Id(0x08BD_597D);
        let left_id = Id(0x0000_0001);
        let right_id = Id(0x0000_0002);
        let left_top = Id(0x0000_0003);
        let left_bot = Id(0x0000_0004);

        let mut root = DockNodeRecord::dock_space(
            root_id,
            Id(0x1BBC_0F80),
            Vec2::new(0.0, 22.0),
            Vec2::new(1280.0, 698.0),
        );
        root.split_axis = DockAxis::X;
        root.split_ratio = Some(0.25);

        let mut left = DockNodeRecord::child(left_id, root_id, Vec2::new(320.0, 698.0));
        left.split_axis = DockAxis::Y;
        left.flags.insert(DockNodeFlags::NO_CLOSE_BUTTON);

        let mut w_hier = DockWindowRecord::with_dock("Hierarchy", left_top, Some(0));
        w_hier.pos = Vec2::new(0.0, 22.0);
        w_hier.size = Vec2::new(320.0, 350.0);
        w_hier.has_pos = true;
        w_hier.has_size = true;
        w_hier.has_collapsed = true;

        let mut w_insp = DockWindowRecord::with_dock("Inspector", left_top, Some(1));
        w_insp.pos = Vec2::new(0.0, 22.0);
        w_insp.size = Vec2::new(320.0, 350.0);
        w_insp.has_pos = true;
        w_insp.has_size = true;
        w_insp.has_collapsed = true;

        let mut w_assets = DockWindowRecord::with_dock("Assets", left_bot, Some(0));
        w_assets.has_collapsed = true;
        w_assets.collapsed = false;

        let mut w_scene = DockWindowRecord::with_dock("Scene", right_id, Some(0));
        w_scene.has_pos = true;
        w_scene.pos = Vec2::new(322.0, 22.0);
        w_scene.has_size = true;
        w_scene.size = Vec2::new(958.0, 698.0);
        w_scene.has_collapsed = true;

        let mut node_lt = DockNodeRecord::child(left_top, left_id, Vec2::new(320.0, 350.0));
        node_lt.selected_tab_id = w_insp.window_id;
        node_lt.flags.insert(DockNodeFlags::AUTO_HIDE_TAB_BAR);

        let mut node_lb = DockNodeRecord::child(left_bot, left_id, Vec2::new(320.0, 348.0));
        node_lb.selected_tab_id = w_assets.window_id;
        node_lb.flags.insert(DockNodeFlags::NO_WINDOW_MENU_BUTTON);

        let mut node_right = DockNodeRecord::child(right_id, root_id, Vec2::new(960.0, 698.0));
        node_right.is_central_node = true;
        node_right.flags.insert(DockNodeFlags::CENTRAL_NODE);
        node_right.flags.insert(DockNodeFlags::HIDDEN_TAB_BAR);
        node_right.selected_tab_id = w_scene.window_id;

        store.upsert_node(root);
        store.upsert_node(left);
        store.upsert_node(node_lt);
        store.upsert_node(node_lb);
        store.upsert_node(node_right);

        store.upsert_window(w_hier);
        store.upsert_window(w_insp);
        store.upsert_window(w_assets);
        store.upsert_window(w_scene);

        store.recompute_child_links();
        store.recompute_depths();
        store
    }

    #[test]
    fn primitive_parsers_cover_valid_and_invalid_inputs() {
        assert_eq!(parse_ini_header("[Docking][Data]"), Some(("Docking", "Data")));
        assert_eq!(
            parse_ini_header("[Window][Editor [Main]]\r"),
            Some(("Window", "Editor [Main]"))
        );
        assert_eq!(parse_ini_header("[Window][A###B]"), Some(("Window", "A###B")));
        assert_eq!(parse_ini_header("[Window][]"), None);
        assert_eq!(parse_ini_header("[][Name]"), None);
        assert_eq!(parse_ini_header("no brackets"), None);

        assert_eq!(parse_hex_id("0x08BD597D"), Some(Id(0x08BD_597D)));
        assert_eq!(parse_hex_id("0XFF"), Some(Id(0xFF)));
        assert_eq!(parse_hex_id("42"), Some(Id(42)));
        assert_eq!(parse_hex_id("0x"), None);
        assert_eq!(parse_hex_id("xyz"), None);

        assert_eq!(parse_vec2_pair("120, 340"), Some(Vec2::new(120.0, 340.0)));
        assert_eq!(parse_vec2_pair("-5.5,10.25"), Some(Vec2::new(-5.5, 10.25)));
        assert_eq!(parse_vec2_pair("NaN,10"), None);
        assert_eq!(parse_vec2_pair("10"), None);

        assert_eq!(parse_bool_flag("1"), Some(true));
        assert_eq!(parse_bool_flag("0"), Some(false));
        assert_eq!(parse_bool_flag("true"), Some(true));
        assert_eq!(parse_bool_flag("FALSE"), Some(false));
        assert_eq!(parse_bool_flag("maybe"), None);

        assert_eq!(parse_split_axis("X"), Some(DockAxis::X));
        assert_eq!(parse_split_axis("y"), Some(DockAxis::Y));
        assert_eq!(parse_split_axis("0"), Some(DockAxis::X));
        assert_eq!(parse_split_axis("1"), Some(DockAxis::Y));
        assert_eq!(parse_split_axis("None"), Some(DockAxis::None));
        assert_eq!(parse_split_axis("Z"), None);

        assert_eq!(
            parse_dock_id_and_order("0x00000003,2"),
            Some((Id(3), Some(2)))
        );
        assert_eq!(parse_dock_id_and_order("0x00000003"), Some((Id(3), None)));
        assert_eq!(parse_dock_id_and_order("0x00000003,bad"), None);
    }

    #[test]
    fn full_ide_layout_roundtrips_cleanly() {
        let original = sample_ide_store();
        assert!(original.validate().is_valid());

        let ini = serialize_dock_settings(&original);
        assert!(ini.contains("[Docking][Data]"));
        assert!(ini.contains("DockSpace"));
        assert!(ini.contains("CentralNode=1"));
        assert!(ini.contains("AutoHideTabBar=1"));

        let report = parse_dock_settings_with_diagnostics(&ini);
        assert!(!report.has_errors());
        assert!(!report.has_warnings());
        let mut parsed = report.store;
        parsed.recompute_depths();

        assert!(parsed.validate().is_valid());
        let diff = diff_dock_trees(&original, &parsed);
        assert!(diff.is_empty(), "unexpected diff:\n{}", diff.format_summary());

        let reserialized = serialize_dock_settings(&parsed);
        assert_eq!(ini, reserialized);
    }

    #[test]
    fn strict_dear_imgui_format_omits_extended_fields() {
        let store = sample_ide_store();
        let strict = serialize_dock_settings_with_options(
            &store,
            &DockSerializeOptions::dear_imgui_strict(),
        );
        assert!(!strict.contains("AutoHideTabBar="));
        assert!(!strict.contains("SplitRatio="));
        assert!(strict.contains("CentralNode=1"));
        assert!(strict.contains("HiddenTabBar=1"));
        assert!(strict.contains("NoWindowMenuButton=1"));
        assert!(strict.contains("NoCloseButton=1"));

        let reparsed = parse_dock_settings(&strict);
        assert!(reparsed.validate().is_valid());
        assert_eq!(reparsed.node_count(), store.node_count());
        assert_eq!(reparsed.window_count(), store.window_count());
    }

    #[test]
    fn stack_fmt_zero_alloc_serialization() {
        let node = DockNodeRecord::dock_space(
            Id(0x1122_3344),
            Id(0x5566_7788),
            Vec2::new(10.0, 20.0),
            Vec2::new(800.0, 600.0),
        );
        let mut buf = StackFmt::<256>::new();
        write_dock_node_record(&mut buf, &node, 0, &DockSerializeOptions::default()).unwrap();
        assert!(buf.as_str().starts_with("DockSpace"));
        assert!(buf.as_str().contains("ID=0x11223344"));
        assert!(buf.as_str().contains("Window=0x55667788"));
        assert!(buf.as_str().contains("Pos=10,20"));
        assert!(buf.as_str().contains("Size=800,600"));
    }

    #[test]
    fn crlf_comments_unknown_sections_and_preservation() {
        let ini = concat!(
            "; header comment\r\n",
            "[Table][0xDEADBEEF,3]\r\n",
            "Column 0  Width=120\r\n",
            "\r\n",
            "[Window][Tool]\r\n",
            "Pos=10,20\r\n",
            "Size=200,300\r\n",
            "DockId=0x00000001\r\n",
            "DockOrder=2\r\n",
            "UnknownFutureKey=hello\r\n",
            "\r\n",
            "[Docking][Data]\r\n",
            "DockNode ID=0x00000001 SizeRef=200,300 UnknownFlag=1\r\n",
        );
        let report = parse_dock_settings_with_diagnostics(ini);
        assert_eq!(report.stats.unknown_sections_skipped, 1);
        assert_eq!(report.stats.nodes_parsed, 1);
        assert_eq!(report.stats.windows_parsed, 1);
        assert!(!report.has_errors());

        let win = report.store.find_window_by_name("Tool").unwrap();
        assert_eq!(win.dock_id, Id(1));
        assert_eq!(win.dock_order, 2);
        assert!(win.has_dock_order);

        let mut opts = DockSerializeOptions::default();
        opts.include_unknown_sections = true;
        opts.crlf = true;
        let out = serialize_dock_settings_with_options(&report.store, &opts);
        assert!(out.contains("[Table][0xDEADBEEF,3]"));
        assert!(out.contains("\r\n"));
    }

    #[test]
    fn parser_survives_malformed_and_corrupted_ini_lines() {
        let corrupt = "\
OrphanLine=123
[Docking][Data]
NotAKeyword ID=0x1
DockNode NoEqualsHere ID=0xBAD
DockNode Parent=0x1
DockNode ID=0x00000001 Pos=nan,inf Size=-10,5 Split=Q SplitRatio=nope
DockNode ID=0x00000001 Parent=0x00000001
[Window][Broken]
Pos=abc,def
Size=-20,10
Collapsed=huh
DockId=0xZZZZ
DockOrder=999999
";
        let report = parse_dock_settings_with_diagnostics(corrupt);
        assert!(report.has_errors());
        assert!(report.has_warnings());
        assert!(report.stats.malformed_lines_skipped >= 3);
        assert_eq!(report.stats.duplicate_node_ids, 1);

        let mut store = report.store;
        let repair = repair_dock_tree(&mut store);
        assert!(repair.changed());
        assert_eq!(repair.after_errors, 0);
        assert!(store.validate().is_valid());
    }

    #[test]
    fn validates_and_repairs_parent_cycles_and_self_parent() {
        let mut store = DockSettingsStore::new();
        let mut a = DockNodeRecord::child(Id(1), Id(2), Vec2::new(100.0, 100.0));
        a.split_axis = DockAxis::X;
        let mut b = DockNodeRecord::child(Id(2), Id(1), Vec2::new(100.0, 100.0));
        b.split_axis = DockAxis::X;
        let c = DockNodeRecord::child(Id(3), Id(3), Vec2::new(100.0, 100.0));

        store.nodes.push(a);
        store.nodes.push(b);
        store.nodes.push(c);
        store.rebuild_indices();

        let report = validate_dock_tree(&store);
        assert!(report.has_kind(DockIssueKind::ParentCycle));
        assert!(report.has_kind(DockIssueKind::SelfParent));
        assert!(!report.is_valid());

        let repair = repair_dock_tree(&mut store);
        assert!(repair.has_action(DockRepairKind::BrokeParentCycle));
        assert!(repair.has_action(DockRepairKind::ClearedSelfParent));
        assert_eq!(repair.after_errors, 0);
        assert!(validate_dock_tree(&store).is_valid());

        // Idempotent second pass.
        let second = repair_dock_tree(&mut store);
        assert!(!second.changed());
    }

    #[test]
    fn validates_and_repairs_invalid_ids_duplicates_and_excess_children() {
        let mut store = DockSettingsStore::new();
        let root = DockNodeRecord::dock_space(
            Id(10),
            Id(99),
            Vec2::ZERO,
            Vec2::new(800.0, 600.0),
        );
        let c1 = DockNodeRecord::child(Id(11), Id(10), Vec2::new(200.0, 600.0));
        let c2 = DockNodeRecord::child(Id(12), Id(10), Vec2::new(200.0, 600.0));
        let c3 = DockNodeRecord::child(Id(13), Id(10), Vec2::new(200.0, 600.0));
        let dup = DockNodeRecord::child(Id(11), Id(10), Vec2::new(200.0, 600.0));
        let zero = DockNodeRecord::new(Id::INVALID);

        store.nodes.extend([root, c1, c2, c3, dup, zero]);
        store.rebuild_indices();

        let v = validate_dock_tree(&store);
        assert!(v.has_kind(DockIssueKind::InvalidNodeId));
        assert!(v.has_kind(DockIssueKind::DuplicateNodeId));
        assert!(v.has_kind(DockIssueKind::TooManyChildren));
        assert!(v.has_kind(DockIssueKind::ChildrenWithNoSplitAxis));

        let r = repair_dock_tree(&mut store);
        assert!(r.has_action(DockRepairKind::ReassignedNodeId));
        assert!(r.has_action(DockRepairKind::RemovedDuplicateNode));
        assert!(r.has_action(DockRepairKind::DetachedExcessChild));
        assert!(r.has_action(DockRepairKind::InferredSplitAxis));
        assert_eq!(r.after_errors, 0);
        assert!(validate_dock_tree(&store).is_valid());
    }

    #[test]
    fn validates_and_repairs_geometry_flags_central_and_windows() {
        let mut store = DockSettingsStore::new();
        let mut root = DockNodeRecord::dock_space(
            Id(1),
            Id(100),
            Vec2::new(f32::NAN, 10.0),
            Vec2::new(-50.0, 400.0),
        );
        root.has_size = true; // force invalid size to be validated and repaired
        root.split_axis = DockAxis::X;
        root.split_ratio = Some(2.5);
        root.is_dock_space = true;
        root.flags = DockNodeFlags::NONE; // intentional mismatch

        let mut c1 = DockNodeRecord::child(Id(2), Id(1), Vec2::new(0.0, f32::INFINITY));
        c1.has_size_ref = true; // force invalid size_ref to be validated and repaired
        c1.is_central_node = true;
        c1.flags.insert(DockNodeFlags::CENTRAL_NODE);
        c1.selected_tab_id = Id(0xDEAD_BEEF);

        let mut c2 = DockNodeRecord::child(Id(3), Id(1), Vec2::new(200.0, 400.0));
        c2.is_central_node = true;
        c2.flags.insert(DockNodeFlags::CENTRAL_NODE);

        let w_split = DockWindowRecord::with_dock("InSplit", Id(1), Some(0));
        let w_dangling = DockWindowRecord::with_dock("Ghost", Id(777), Some(0));
        let w_dup1 = DockWindowRecord::with_dock("TabA", Id(2), Some(1));
        let w_dup2 = DockWindowRecord::with_dock("TabB", Id(2), Some(1));
        let w_neg = DockWindowRecord::with_dock("TabC", Id(2), Some(-3));
        let w_same_id = w_dup1.clone();

        store.nodes.extend([root, c1, c2]);
        store
            .windows
            .extend([w_split, w_dangling, w_dup1, w_dup2, w_neg, w_same_id]);
        store.recompute_child_links();

        let v = validate_dock_tree(&store);
        assert!(v.has_kind(DockIssueKind::InvalidPos));
        assert!(v.has_kind(DockIssueKind::InvalidSize));
        assert!(v.has_kind(DockIssueKind::InvalidSizeRef));
        assert!(v.has_kind(DockIssueKind::InvalidSplitRatio));
        assert!(v.has_kind(DockIssueKind::MultipleCentralNodes));
        assert!(v.has_kind(DockIssueKind::DanglingWindowDockId));
        assert!(v.has_kind(DockIssueKind::DuplicateWindowId));
        assert!(v.has_kind(DockIssueKind::DuplicateWindowOrder));
        assert!(v.has_kind(DockIssueKind::NegativeWindowOrder));
        assert!(v.has_kind(DockIssueKind::WindowInSplitNode));
        assert!(v.has_kind(DockIssueKind::InvalidSelectedTab));
        assert!(v.has_kind(DockIssueKind::FlagMismatch));

        let r = repair_dock_tree(&mut store);
        assert_eq!(r.after_errors, 0);
        assert!(r.has_action(DockRepairKind::SanitizedPos));
        assert!(r.has_action(DockRepairKind::SanitizedSize));
        assert!(r.has_action(DockRepairKind::SanitizedSizeRef));
        assert!(r.has_action(DockRepairKind::SanitizedSplitRatio));
        assert!(r.has_action(DockRepairKind::ClearedExtraCentralNode));
        assert!(r.has_action(DockRepairKind::UndockedDanglingWindow));
        assert!(r.has_action(DockRepairKind::RemovedDuplicateWindow));
        assert!(r.has_action(DockRepairKind::RelocatedWindowFromSplitNode));
        assert!(r.has_action(DockRepairKind::NormalizedWindowOrders));
        assert!(r.has_action(DockRepairKind::FixedSelectedTab));
        assert!(r.has_action(DockRepairKind::SyncedNodeFlags));

        let post = validate_dock_tree(&store);
        assert!(post.is_valid());
        assert_eq!(post.warning_count(), 0);

        let tabs = store.windows_in_node(Id(2));
        let orders: Vec<i16> = tabs.iter().map(|w| w.dock_order).collect();
        assert_eq!(orders, (0..tabs.len() as i16).collect::<Vec<_>>());
    }

    #[test]
    fn repair_enforces_max_depth_limit() {
        let mut store = DockSettingsStore::new();
        let mut prev = Id(1);
        store.upsert_node(DockNodeRecord::dock_space(
            prev,
            Id(10),
            Vec2::ZERO,
            Vec2::new(600.0, 400.0),
        ));
        for id in 2..=12u32 {
            let mut n = DockNodeRecord::child(Id(id), prev, Vec2::new(100.0, 100.0));
            if id < 12 {
                n.split_axis = DockAxis::X;
            }
            store.upsert_node(n);
            prev = Id(id);
        }
        store.recompute_child_links();

        let opts = DockRepairOptions {
            max_depth: 4,
            ..DockRepairOptions::default()
        };
        let v = validate_dock_tree_with_limits(&store, opts.max_depth, opts.max_nodes);
        assert!(v.has_kind(DockIssueKind::ExcessiveDepth));

        let r = repair_dock_tree_with_options(&mut store, &opts);
        assert!(r.has_action(DockRepairKind::PrunedExcessiveDepth));
        assert_eq!(r.after_errors, 0);
        let post = validate_dock_tree_with_limits(&store, opts.max_depth, opts.max_nodes);
        assert!(post.is_valid());
        assert!(post.max_depth <= opts.max_depth);
    }

    #[test]
    fn clone_dock_subtree_remaps_ids_and_windows_deterministically() {
        let mut store = sample_ide_store();
        let cloned = clone_dock_subtree(&store, Id(0x0000_0001), 42).unwrap();
        assert_eq!(cloned.nodes.len(), 3);
        assert_eq!(cloned.windows.len(), 3);
        assert!(cloned.root_id.is_valid());
        assert_ne!(cloned.root_id, Id(0x0000_0001));
        for node in &cloned.nodes {
            assert!(store.find_node(node.id).is_none());
        }
        // Determinism check.
        let cloned_again = clone_dock_subtree(&store, Id(0x0000_0001), 42).unwrap();
        assert_eq!(cloned.root_id, cloned_again.root_id);
        assert_eq!(cloned.id_map, cloned_again.id_map);

        let before_nodes = store.node_count();
        let before_wins = store.window_count();
        insert_cloned_subtree(&mut store, &cloned);
        assert_eq!(store.node_count(), before_nodes + 3);
        assert_eq!(store.window_count(), before_wins + 3);
        assert!(store.validate().is_valid());

        // Missing root returns None.
        assert!(clone_dock_subtree(&store, Id(0x9999_9999), 1).is_none());
    }

    #[test]
    fn diff_dock_trees_detects_all_change_categories_and_respects_epsilon() {
        let before = sample_ide_store();
        let mut after = before.clone();

        // Identical trees yield empty diff.
        assert!(diff_dock_trees(&before, &after).is_empty());

        // Tiny sub-epsilon perturbation is ignored.
        after.find_node_mut(Id(0x08BD_597D)).unwrap().split_ratio = Some(0.25 + 1e-6);
        assert!(diff_dock_trees_with_epsilon(&before, &after, 1e-4).is_empty());

        // Real modifications across nodes and windows.
        after.find_node_mut(Id(0x08BD_597D)).unwrap().split_ratio = Some(0.4);
        after.find_node_mut(Id(0x0000_0003)).unwrap().size_ref = Vec2::new(320.0, 500.0);
        after.remove_node(Id(0x0000_0004));
        after.upsert_node(DockNodeRecord::dock_space(
            Id(0xABCD_0001),
            Id(0x1234),
            Vec2::ZERO,
            Vec2::new(400.0, 300.0),
        ));
        after.find_window_mut(hash_str(b"Scene", 0)).unwrap().collapsed = true;
        after.remove_window(hash_str(b"Assets", 0));
        after.upsert_window(DockWindowRecord::with_dock("Console", Id(0x0000_0002), Some(1)));

        let diff = diff_dock_trees(&before, &after);
        assert!(!diff.is_empty());
        assert_eq!(diff.added_nodes, vec![Id(0xABCD_0001)]);
        assert_eq!(diff.removed_nodes, vec![Id(0x0000_0004)]);
        assert_eq!(diff.removed_windows, vec![hash_str(b"Assets", 0)]);
        assert_eq!(diff.added_windows, vec![hash_str(b"Console", 0)]);
        assert!(
            diff.modified_nodes
                .iter()
                .any(|c| c.id == Id(0x08BD_597D)
                    && c.changed_fields.contains(&DockNodeFieldDiff::SplitRatio))
        );
        assert!(
            diff.modified_nodes
                .iter()
                .any(|c| c.id == Id(0x0000_0003)
                    && c.changed_fields.contains(&DockNodeFieldDiff::SizeRef))
        );
        assert!(
            diff.modified_windows
                .iter()
                .any(|c| c.window_id == hash_str(b"Scene", 0)
                    && c.changed_fields.contains(&DockWindowFieldDiff::Collapsed))
        );

        let summary = diff.format_summary();
        assert!(summary.contains("Nodes: +1 -1"));
        assert!(summary.contains("Windows: +1 -1"));
        assert!(summary.contains("0xABCD0001"));
    }

    #[test]
    fn effective_split_ratio_prefers_explicit_then_child_size_refs() {
        let mut parent = DockNodeRecord::new(Id(1));
        parent.split_axis = DockAxis::X;
        let c0 = DockNodeRecord::child(Id(2), Id(1), Vec2::new(200.0, 400.0));
        let c1 = DockNodeRecord::child(Id(3), Id(1), Vec2::new(600.0, 400.0));

        assert!((parent.effective_split_ratio(Some(&c0), Some(&c1)) - 0.25).abs() < 1e-4);
        parent.split_ratio = Some(0.75);
        assert!((parent.effective_split_ratio(Some(&c0), Some(&c1)) - 0.75).abs() < 1e-4);
        parent.split_ratio = Some(0.001);
        assert!((parent.effective_split_ratio(Some(&c0), Some(&c1)) - MIN_SPLIT_RATIO).abs() < 1e-4);
        parent.split_ratio = Some(f32::NAN);
        assert!((parent.effective_split_ratio(Some(&c0), Some(&c1)) - 0.25).abs() < 1e-4);
        assert!((parent.effective_split_ratio(None, None) - DEFAULT_SPLIT_RATIO).abs() < 1e-4);
    }

    #[test]
    fn store_compact_remove_and_next_unused_id() {
        let mut store = sample_ide_store();
        let initial_wins = store.window_count();
        store
            .find_window_mut(hash_str(b"Assets", 0))
            .unwrap()
            .want_delete = true;
        assert_eq!(store.compact_deleted_windows(), 1);
        assert_eq!(store.window_count(), initial_wins - 1);
        assert!(store.find_window_by_name("Assets").is_none());

        let next = store.next_unused_node_id(1);
        assert!(next.is_valid());
        assert!(store.find_node(next).is_none());
        assert_eq!(next, Id(5)); // 1..=4 are occupied in sample_ide_store
    }

    #[test]
    fn subtree_ids_handles_cycles_without_infinite_loop() {
        let mut store = DockSettingsStore::new();
        let mut a = DockNodeRecord::child(Id(1), Id(2), Vec2::new(100.0, 100.0));
        a.split_axis = DockAxis::X;
        let mut b = DockNodeRecord::child(Id(2), Id(1), Vec2::new(100.0, 100.0));
        b.split_axis = DockAxis::X;
        store.nodes.extend([a, b]);
        store.recompute_child_links();

        let ids = store.subtree_ids(Id(1));
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&Id(1)));
        assert!(ids.contains(&Id(2)));
    }

    #[test]
    fn duplicate_window_section_resets_previous_fields() {
        let ini = "\
[Window][Console]
Pos=10,20
Size=400,200
Collapsed=1
DockId=0x00000005,3

[Window][Console]
Pos=50,60
";
        let report = parse_dock_settings_with_diagnostics(ini);
        assert_eq!(report.stats.duplicate_window_ids, 1);
        assert_eq!(report.store.window_count(), 1);
        let w = report.store.find_window_by_name("Console").unwrap();
        assert_eq!(w.pos, Vec2::new(50.0, 60.0));
        assert!(w.has_pos);
        assert!(!w.has_size);
        assert!(!w.has_collapsed);
        assert!(!w.is_docked());
    }

    #[test]
    fn serialize_emits_orphan_nodes_for_lossless_recovery() {
        let mut store = DockSettingsStore::new();
        let mut orphan_a = DockNodeRecord::child(Id(10), Id(99), Vec2::new(100.0, 100.0));
        orphan_a.split_axis = DockAxis::X;
        let orphan_b = DockNodeRecord::child(Id(11), Id(10), Vec2::new(50.0, 100.0));
        store.nodes.extend([orphan_a, orphan_b]);
        store.recompute_child_links();

        let ini = serialize_dock_settings(&store);
        assert!(ini.contains("ID=0x0000000A"));
        assert!(ini.contains("ID=0x0000000B"));

        let reparsed = parse_dock_settings(&ini);
        assert_eq!(reparsed.node_count(), 2);
        assert!(reparsed.find_node(Id(10)).is_some());
        assert!(reparsed.find_node(Id(11)).is_some());
    }
}
