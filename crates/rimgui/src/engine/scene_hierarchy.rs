// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Flat-arena game-engine Scene Hierarchy tree model and interactive UI panel.
//!
//! Pure safe Rust with zero external dependencies. Nodes live in a contiguous
//! `Vec<EntityNode>` indexed by `parent: Option<usize>` while exposing stable
//! [`EntityId`] handles for selection, reparenting, removal, and drag-and-drop.

use core::fmt::Write as _;

use crate::context::Context;
use crate::port::drag_drop::{
    DragDropContext, DragDropFlags, accept_drag_drop_payload, begin_drag_drop_source_ex,
    begin_drag_drop_target, begin_drag_drop_target_custom, end_drag_drop_source,
    end_drag_drop_target, set_drag_drop_payload,
};
use crate::port::text_filter::str_istr;
use crate::port::tree_flags::{TreeNodeFlags, tree_node_with_int_id_ex};
use crate::tabs_menus::menu_item;
use crate::types::{Col, Cond, MouseButton, Rect, StackFmt, Vec2, im_col32};
use crate::widgets::{
    button, button_ex, input_text_hint, separator, text, text_disabled, tree_pop,
};

/// Drag-and-drop payload type tag carrying a little-endian `u32` [`EntityId`].
pub const ENTITY_DRAG_PAYLOAD_TYPE: &str = "RIMGUI_ENTITY";

/// Built-in mesh/object kind constants for [`EntityNode::mesh_kind`].
pub const MESH_KIND_NONE: u8 = 0;
pub const MESH_KIND_CUBE: u8 = 1;
pub const MESH_KIND_SPHERE: u8 = 2;
pub const MESH_KIND_PLANE: u8 = 3;
pub const MESH_KIND_CAMERA: u8 = 4;
pub const MESH_KIND_LIGHT: u8 = 5;
pub const MESH_KIND_PARTICLES: u8 = 6;

/// Stable entity handle independent of arena compaction or reparenting.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EntityId(pub u32);

impl EntityId {
    /// Sentinel value representing no entity.
    pub const INVALID: Self = Self(0);

    /// Returns `true` if this handle is non-zero.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Single node inside a flat-arena [`SceneTree`].
#[derive(Clone, Debug, PartialEq)]
pub struct EntityNode {
    pub id: EntityId,
    pub name: String,
    pub parent: Option<usize>,
    pub visible: bool,
    pub expanded: bool,
    pub position: [f32; 3],
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
    pub color: [f32; 4],
    pub mesh_kind: u8,
}

impl EntityNode {
    /// Creates a visible, expanded entity with identity transform and white tint.
    #[inline]
    pub fn new(id: EntityId, name: impl Into<String>, parent: Option<usize>) -> Self {
        Self {
            id,
            name: name.into(),
            parent,
            visible: true,
            expanded: true,
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
            mesh_kind: MESH_KIND_NONE,
        }
    }
}

/// Returns a short display tag for an entity's [`EntityNode::mesh_kind`].
#[inline]
pub const fn mesh_kind_tag(mesh_kind: u8) -> &'static str {
    match mesh_kind {
        MESH_KIND_CUBE => "[Cube]",
        MESH_KIND_SPHERE => "[Sph]",
        MESH_KIND_PLANE => "[Pln]",
        MESH_KIND_CAMERA => "[Cam]",
        MESH_KIND_LIGHT => "[Lgt]",
        MESH_KIND_PARTICLES => "[Ptc]",
        _ => "[Obj]",
    }
}

/// Flat-arena scene graph backing the Scene Hierarchy editor panel.
#[derive(Clone, Debug)]
pub struct SceneTree {
    pub nodes: Vec<EntityNode>,
    pub selected_id: Option<EntityId>,
    pub search_filter: String,
    next_id: u32,
}

impl Default for SceneTree {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneTree {
    /// Creates an empty scene tree.
    #[inline]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            selected_id: None,
            search_filter: String::new(),
            next_id: 1,
        }
    }

    /// Creates a sample game-engine scene populated with Camera, Sun Light,
    /// Ground Plane, Hero Cube, Orbiting Satellite (child of Hero Cube), and
    /// Particle Emitter.
    pub fn new_sample() -> Self {
        let mut tree = Self::new();

        let cam_id = tree.add_entity_with_mesh("Camera", None, MESH_KIND_CAMERA);
        if let Some(n) = tree.get_mut(cam_id) {
            n.position = [0.0, 2.5, 6.5];
            n.rotation = [-15.0, 0.0, 0.0];
            n.color = [0.75, 0.85, 1.0, 1.0];
        }

        let sun_id = tree.add_entity_with_mesh("Sun Light", None, MESH_KIND_LIGHT);
        if let Some(n) = tree.get_mut(sun_id) {
            n.position = [4.0, 6.0, 3.0];
            n.rotation = [-45.0, 35.0, 0.0];
            n.color = [1.0, 0.95, 0.8, 1.0];
        }

        let ground_id = tree.add_entity_with_mesh("Ground Plane", None, MESH_KIND_PLANE);
        if let Some(n) = tree.get_mut(ground_id) {
            n.position = [0.0, 0.0, 0.0];
            n.scale = [10.0, 1.0, 10.0];
            n.color = [0.28, 0.31, 0.36, 1.0];
        }

        let hero_id = tree.add_entity_with_mesh("Hero Cube", None, MESH_KIND_CUBE);
        if let Some(n) = tree.get_mut(hero_id) {
            n.position = [0.0, 1.0, 0.0];
            n.rotation = [0.0, 25.0, 0.0];
            n.color = [0.35, 0.65, 1.0, 1.0];
        }

        let sat_id =
            tree.add_entity_with_mesh("Orbiting Satellite", Some(hero_id), MESH_KIND_SPHERE);
        if let Some(n) = tree.get_mut(sat_id) {
            n.position = [2.2, 0.6, 0.0];
            n.scale = [0.35, 0.35, 0.35];
            n.color = [1.0, 0.55, 0.25, 1.0];
        }

        let particles_id =
            tree.add_entity_with_mesh("Particle Emitter", None, MESH_KIND_PARTICLES);
        if let Some(n) = tree.get_mut(particles_id) {
            n.position = [-2.0, 1.5, -1.0];
            n.color = [0.95, 0.4, 0.85, 1.0];
        }

        tree.selected_id = Some(hero_id);
        tree
    }

    /// Returns the arena index for `id`, if present.
    #[inline]
    pub fn find_index(&self, id: EntityId) -> Option<usize> {
        self.nodes.iter().position(|n| n.id == id)
    }

    /// Returns an immutable reference to the entity with `id`.
    #[inline]
    pub fn get(&self, id: EntityId) -> Option<&EntityNode> {
        self.find_index(id).map(|i| &self.nodes[i])
    }

    /// Returns a mutable reference to the entity with `id`.
    #[inline]
    pub fn get_mut(&mut self, id: EntityId) -> Option<&mut EntityNode> {
        self.find_index(id).map(|i| &mut self.nodes[i])
    }

    /// Returns the currently selected entity, if any.
    #[inline]
    pub fn selected(&self) -> Option<&EntityNode> {
        let id = self.selected_id?;
        self.get(id)
    }

    /// Returns a mutable reference to the currently selected entity, if any.
    #[inline]
    pub fn selected_mut(&mut self) -> Option<&mut EntityNode> {
        let id = self.selected_id?;
        self.get_mut(id)
    }

    /// Allocates the next non-zero [`EntityId`].
    #[inline]
    fn alloc_id(&mut self) -> EntityId {
        let id = EntityId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    /// Adds a new entity to the arena, optionally parented to `parent`.
    ///
    /// If `parent` is `Some(pid)` and `pid` exists, that parent is expanded
    /// automatically. If `pid` does not exist, the new node is attached at root.
    pub fn add_entity(&mut self, name: impl Into<String>, parent: Option<EntityId>) -> EntityId {
        self.add_entity_with_mesh(name, parent, MESH_KIND_NONE)
    }

    /// Adds a new entity with an explicit [`EntityNode::mesh_kind`].
    pub fn add_entity_with_mesh(
        &mut self,
        name: impl Into<String>,
        parent: Option<EntityId>,
        mesh_kind: u8,
    ) -> EntityId {
        let parent_idx = parent.and_then(|pid| self.find_index(pid));
        if let Some(pidx) = parent_idx {
            self.nodes[pidx].expanded = true;
        }
        let id = self.alloc_id();
        let mut node = EntityNode::new(id, name, parent_idx);
        node.mesh_kind = mesh_kind;
        self.nodes.push(node);
        id
    }

    /// Duplicates a single entity (without children) under the same parent and selects it.
    pub fn duplicate_entity(&mut self, entity_id: EntityId) -> Option<EntityId> {
        let src_idx = self.find_index(entity_id)?;
        let mut copy = self.nodes[src_idx].clone();
        let id = self.alloc_id();
        copy.id = id;
        copy.name.push_str(" Copy");
        self.nodes.push(copy);
        self.selected_id = Some(id);
        Some(id)
    }

    /// Returns `true` if `candidate_idx` is strictly a descendant of `ancestor_idx`.
    ///
    /// Bounded by `self.nodes.len()` so corrupted parent links can never loop forever.
    pub fn is_descendant(&self, candidate_idx: usize, ancestor_idx: usize) -> bool {
        let len = self.nodes.len();
        if candidate_idx >= len || ancestor_idx >= len {
            return false;
        }
        let mut cur = self.nodes[candidate_idx].parent;
        let mut steps = 0usize;
        while let Some(pidx) = cur {
            if pidx == ancestor_idx {
                return true;
            }
            if pidx >= len || steps >= len {
                break;
            }
            cur = self.nodes[pidx].parent;
            steps += 1;
        }
        false
    }

    /// Reparents `entity_id` under `new_parent` (or root when `None`).
    ///
    /// Rejects unknown entities, self-parenting, and cycles (moving an ancestor
    /// beneath any of its descendants). Returns `true` on success.
    pub fn reparent_entity(&mut self, entity_id: EntityId, new_parent: Option<EntityId>) -> bool {
        let Some(child_idx) = self.find_index(entity_id) else {
            return false;
        };
        let new_parent_idx = match new_parent {
            None => None,
            Some(pid) => {
                let Some(pidx) = self.find_index(pid) else {
                    return false;
                };
                if pidx == child_idx || self.is_descendant(pidx, child_idx) {
                    return false;
                }
                Some(pidx)
            }
        };

        self.nodes[child_idx].parent = new_parent_idx;
        if let Some(pidx) = new_parent_idx {
            self.nodes[pidx].expanded = true;
        }
        true
    }

    /// Removes `entity_id` and its entire descendant subtree, compacting the
    /// arena and remapping all surviving `parent` indices.
    ///
    /// Clears [`Self::selected_id`] if the selected entity belonged to the
    /// removed subtree. Returns the number of removed nodes.
    pub fn remove_entity(&mut self, entity_id: EntityId) -> usize {
        let Some(root_idx) = self.find_index(entity_id) else {
            return 0;
        };
        let len = self.nodes.len();
        let mut to_remove = vec![false; len];
        to_remove[root_idx] = true;

        // Fixed-point descendant sweep handles arbitrary arena ordering safely.
        loop {
            let mut marked_any = false;
            for i in 0..len {
                if !to_remove[i] {
                    if let Some(p) = self.nodes[i].parent {
                        if p < len && to_remove[p] {
                            to_remove[i] = true;
                            marked_any = true;
                        }
                    }
                }
            }
            if !marked_any {
                break;
            }
        }

        let mut remap: Vec<Option<usize>> = Vec::with_capacity(len);
        let mut new_nodes: Vec<EntityNode> = Vec::with_capacity(len);
        let mut removed = 0usize;
        let selected = self.selected_id;
        let mut clear_selection = false;

        for (old_idx, node) in self.nodes.drain(..).enumerate() {
            if to_remove[old_idx] {
                remap.push(None);
                removed += 1;
                if selected == Some(node.id) {
                    clear_selection = true;
                }
            } else {
                let new_idx = new_nodes.len();
                remap.push(Some(new_idx));
                new_nodes.push(node);
            }
        }

        for node in &mut new_nodes {
            node.parent = node
                .parent
                .and_then(|old_p| remap.get(old_p).copied().flatten());
        }

        self.nodes = new_nodes;
        if clear_selection {
            self.selected_id = None;
        }
        removed
    }

    /// Returns `true` if `idx` currently has at least one child node.
    #[inline]
    pub fn has_children(&self, idx: usize) -> bool {
        self.nodes.iter().any(|n| n.parent == Some(idx))
    }

    /// Returns the arena indices of direct children of `parent_idx`.
    pub fn children_of(&self, parent_idx: Option<usize>) -> Vec<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| if n.parent == parent_idx { Some(i) } else { None })
            .collect()
    }

    /// Computes a visibility mask under `self.search_filter`.
    ///
    /// A node is kept when its name matches (ASCII case-insensitive) or when
    /// any descendant matches so parent context stays visible in the tree.
    pub fn compute_visible_mask(&self) -> Vec<bool> {
        let len = self.nodes.len();
        let needle = self.search_filter.trim().as_bytes();
        if needle.is_empty() {
            return vec![true; len];
        }

        let mut visible = vec![false; len];
        for (i, node) in self.nodes.iter().enumerate() {
            if str_istr(node.name.as_bytes(), needle).is_some() {
                visible[i] = true;
            }
        }

        // Propagate matches upward to ancestors (cycle-safe fixed-point).
        loop {
            let mut changed = false;
            for i in 0..len {
                if visible[i] {
                    if let Some(p) = self.nodes[i].parent {
                        if p < len && !visible[p] {
                            visible[p] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        visible
    }
}

/// Deferred structural mutations collected while traversing the hierarchy UI.
#[derive(Default)]
struct HierarchyActions {
    pending_reparent: Option<(EntityId, Option<EntityId>)>,
    pending_remove: Option<EntityId>,
    pending_add_child: Option<EntityId>,
    pending_duplicate: Option<EntityId>,
}

#[inline]
fn entity_would_cycle(tree: &SceneTree, child_id: EntityId, new_parent: Option<EntityId>) -> bool {
    let Some(pid) = new_parent else {
        return false;
    };
    if child_id == pid {
        return true;
    }
    let (Some(child_idx), Some(parent_idx)) = (tree.find_index(child_id), tree.find_index(pid))
    else {
        return true;
    };
    tree.is_descendant(parent_idx, child_idx)
}

#[inline]
fn color_array_to_u32(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (c[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (c[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (c[3].clamp(0.0, 1.0) * 255.0).round() as u8;
    im_col32(r, g, b, a)
}

/// Renders the interactive Scene Hierarchy panel (toolbar, search filter,
/// collapsible entity tree, visibility toggles, context menu, and drag-and-drop
/// reparenting).
pub fn render_hierarchy_ui(
    ctx: &mut Context,
    tree: &mut SceneTree,
    dd_ctx: &mut DragDropContext,
) {
    // Toolbar row: "+ Add" button and search filter input.
    if button(ctx, "+ Add##SceneAdd") {
        let mut name_buf = StackFmt::<32>::new();
        let _ = write!(&mut name_buf, "Entity {}", tree.next_id);
        let id = tree.add_entity(name_buf.as_str(), None);
        tree.selected_id = Some(id);
    }

    ctx.same_line();
    let clear_reserve = if tree.search_filter.is_empty() {
        0.0
    } else {
        26.0
    };
    let search_w = (ctx.get_content_region_avail().x - clear_reserve - 4.0).max(40.0);
    ctx.set_next_item_width(search_w);
    input_text_hint(
        ctx,
        "##HierarchySearch",
        "Search...",
        &mut tree.search_filter,
        128,
    );
    if !tree.search_filter.is_empty() {
        ctx.same_line_ex(0.0, 4.0);
        if button(ctx, "X##ClearHierarchySearch") {
            tree.search_filter.clear();
        }
    }

    separator(ctx);

    let filtering = !tree.search_filter.trim().is_empty();
    let visible_mask = tree.compute_visible_mask();
    let roots: Vec<usize> = tree
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            if n.parent.is_none() && visible_mask[i] {
                Some(i)
            } else {
                None
            }
        })
        .collect();

    let mut actions = HierarchyActions::default();

    if roots.is_empty() {
        if filtering {
            text_disabled(ctx, "No matching entities");
        } else {
            text_disabled(ctx, "Scene is empty");
        }
    } else {
        let max_depth = tree.nodes.len();
        for root_idx in roots {
            render_entity_node(
                ctx,
                tree,
                dd_ctx,
                root_idx,
                &visible_mask,
                filtering,
                0,
                max_depth,
                &mut actions,
            );
        }
    }

    // Empty-space drop target below the tree unparents dragged entities to root.
    let (drop_pos, drop_w, drop_h, drop_id) = {
        let avail = ctx.get_content_region_avail();
        let win = ctx.current_window();
        (
            win.dc.cursor_pos,
            avail.x.max(40.0),
            avail.y.max(24.0),
            win.get_id_str("##HierarchyRootDrop"),
        )
    };
    let drop_bb = Rect::from_pos_size(drop_pos, Vec2::new(drop_w, drop_h));
    if begin_drag_drop_target_custom(dd_ctx, ctx, drop_bb, drop_id) {
        if let Some(payload) = accept_drag_drop_payload(dd_ctx, ctx, Some(ENTITY_DRAG_PAYLOAD_TYPE))
            && let Some(raw_id) = payload.read_u32_le()
        {
            actions.pending_reparent = Some((EntityId(raw_id), None));
        }
        end_drag_drop_target(dd_ctx);
    }

    // Apply deferred structural edits safely after traversal.
    if let Some((dragged_id, new_parent)) = actions.pending_reparent {
        tree.reparent_entity(dragged_id, new_parent);
    }
    if let Some(parent_id) = actions.pending_add_child {
        let mut name_buf = StackFmt::<32>::new();
        let _ = write!(&mut name_buf, "Entity {}", tree.next_id);
        let child_id = tree.add_entity(name_buf.as_str(), Some(parent_id));
        tree.selected_id = Some(child_id);
    }
    if let Some(dup_id) = actions.pending_duplicate {
        let _ = tree.duplicate_entity(dup_id);
    }
    if let Some(rem_id) = actions.pending_remove {
        tree.remove_entity(rem_id);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_entity_node(
    ctx: &mut Context,
    tree: &mut SceneTree,
    dd_ctx: &mut DragDropContext,
    idx: usize,
    visible_mask: &[bool],
    filtering: bool,
    depth: usize,
    max_depth: usize,
    actions: &mut HierarchyActions,
) {
    if idx >= tree.nodes.len() || depth > max_depth {
        return;
    }

    let (id, name, visible, expanded, color, mesh_kind) = {
        let n = &tree.nodes[idx];
        (
            n.id,
            n.name.clone(),
            n.visible,
            n.expanded,
            n.color,
            n.mesh_kind,
        )
    };
    let children: Vec<usize> = tree
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            if n.parent == Some(idx) && visible_mask[i] {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    let has_children = !children.is_empty();
    let is_selected = tree.selected_id == Some(id);

    ctx.push_id_int(id.0 as i32);

    let mut flags = TreeNodeFlags::OPEN_ON_ARROW
        | TreeNodeFlags::OPEN_ON_DOUBLE_CLICK
        | TreeNodeFlags::SPAN_AVAIL_WIDTH
        | TreeNodeFlags::FRAME_PADDING
        | TreeNodeFlags::ALLOW_OVERLAP;
    if is_selected {
        flags |= TreeNodeFlags::SELECTED;
    }
    if !has_children {
        flags |= TreeNodeFlags::LEAF | TreeNodeFlags::NO_TREE_PUSH_ON_OPEN;
    }

    if has_children {
        ctx.set_next_item_open(if filtering { true } else { expanded }, Cond::ALWAYS);
    }

    let mut label_buf = StackFmt::<128>::new();
    let _ = write!(&mut label_buf, "{} {}", mesh_kind_tag(mesh_kind), name);

    if !visible {
        let dim = ctx.style.color(Col::TextDisabled);
        ctx.push_style_color(Col::Text, dim);
    }
    let open = tree_node_with_int_id_ex(ctx, id.0 as i32, flags, label_buf.as_str());
    if !visible {
        ctx.pop_style_color(1);
    }

    let row_bb = ctx.last_item_data.rect;

    if has_children && !filtering && ctx.is_item_toggled_open() {
        tree.nodes[idx].expanded = open;
    }
    if ctx.is_item_clicked(MouseButton::Left) {
        tree.selected_id = Some(id);
    }

    // Drag source: carries little-endian EntityId(u32).
    if begin_drag_drop_source_ex(dd_ctx, ctx, DragDropFlags::NONE) {
        set_drag_drop_payload(dd_ctx, ctx, ENTITY_DRAG_PAYLOAD_TYPE, &id.0.to_le_bytes());
        text(ctx, label_buf.as_str());
        end_drag_drop_source(dd_ctx, ctx);
    }

    // Drop target: reparents the dragged entity beneath this node (cycle-safe).
    if begin_drag_drop_target(dd_ctx, ctx) {
        if let Some(payload) = accept_drag_drop_payload(dd_ctx, ctx, Some(ENTITY_DRAG_PAYLOAD_TYPE))
            && let Some(raw_id) = payload.read_u32_le()
        {
            let dragged_id = EntityId(raw_id);
            if !entity_would_cycle(tree, dragged_id, Some(id)) {
                actions.pending_reparent = Some((dragged_id, Some(id)));
            }
        }
        end_drag_drop_target(dd_ctx);
    }

    // Right-click context menu bound directly to the tree node ID.
    if ctx.begin_popup_context_item(None) {
        tree.selected_id = Some(id);
        if menu_item(ctx, "Add Child", false) {
            actions.pending_add_child = Some(id);
        }
        if menu_item(ctx, "Duplicate", false) {
            actions.pending_duplicate = Some(id);
        }
        if tree.nodes[idx].parent.is_some() && menu_item(ctx, "Unparent to Root", false) {
            actions.pending_reparent = Some((id, None));
        }
        separator(ctx);
        if menu_item(ctx, "Delete", false) {
            actions.pending_remove = Some(id);
        }
        ctx.end_popup();
    }

    // Color swatch dot + trailing visibility toggle aligned to the row's right edge.
    let btn_w = 24.0_f32;
    let row_w = row_bb.width();
    if row_w > btn_w + 42.0 {
        let swatch_center = Vec2::new(row_bb.max.x - btn_w - 10.0, row_bb.center().y);
        let swatch_col = color_array_to_u32([
            color[0],
            color[1],
            color[2],
            if visible { color[3] } else { color[3] * 0.35 },
        ]);
        let dl_idx = ctx.current_window().draw_list_idx;
        ctx.draw_lists[dl_idx].add_circle_filled(swatch_center, 4.0, swatch_col);

        let (win_work_min_x, scroll_x) = {
            let win = ctx.current_window();
            (win.work_rect.min.x, win.scroll.x)
        };
        let offset = (row_bb.max.x - btn_w - win_work_min_x + scroll_x).max(0.0);
        ctx.same_line_ex(offset, 0.0);
        let vis_label = if visible { "O##vis" } else { "-##vis" };
        if button_ex(ctx, vis_label, Vec2::new(btn_w, row_bb.height().max(1.0))) {
            tree.nodes[idx].visible = !tree.nodes[idx].visible;
        }
    }

    if has_children && open {
        for child_idx in children {
            render_entity_node(
                ctx,
                tree,
                dd_ctx,
                child_idx,
                visible_mask,
                filtering,
                depth + 1,
                max_depth,
                actions,
            );
        }
        tree_pop(ctx);
    }

    ctx.pop_id();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::port::drag_drop::drag_drop_new_frame;

    #[test]
    fn new_sample_contains_expected_hierarchy() {
        let mut tree = SceneTree::new_sample();
        assert_eq!(tree.nodes.len(), 6);

        let names: Vec<&str> = tree.nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "Camera",
                "Sun Light",
                "Ground Plane",
                "Hero Cube",
                "Orbiting Satellite",
                "Particle Emitter",
            ]
        );

        let hero_idx = tree
            .nodes
            .iter()
            .position(|n| n.name == "Hero Cube")
            .expect("Hero Cube missing");
        let sat_idx = tree
            .nodes
            .iter()
            .position(|n| n.name == "Orbiting Satellite")
            .expect("Orbiting Satellite missing");
        assert_eq!(tree.nodes[sat_idx].parent, Some(hero_idx));
        assert_eq!(tree.selected_id, Some(tree.nodes[hero_idx].id));

        let selected = tree.selected_mut().expect("Hero Cube should be selected");
        selected.position = [1.0, 2.0, 3.0];
        assert_eq!(tree.nodes[hero_idx].position, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn add_and_reparent_entity_updates_parent_and_expands() {
        let mut tree = SceneTree::new();
        let a = tree.add_entity("A", None);
        let b = tree.add_entity("B", None);
        let c = tree.add_entity("C", Some(a));

        let a_idx = tree.find_index(a).unwrap();
        let b_idx = tree.find_index(b).unwrap();
        let c_idx = tree.find_index(c).unwrap();
        assert_eq!(tree.nodes[c_idx].parent, Some(a_idx));

        tree.nodes[b_idx].expanded = false;
        assert!(tree.reparent_entity(c, Some(b)));
        assert_eq!(tree.nodes[c_idx].parent, Some(b_idx));
        assert!(tree.nodes[b_idx].expanded);

        assert!(tree.reparent_entity(c, None));
        assert_eq!(tree.nodes[c_idx].parent, None);
    }

    #[test]
    fn reparent_prevents_self_and_descendant_cycles() {
        let mut tree = SceneTree::new();
        let a = tree.add_entity("A", None);
        let b = tree.add_entity("B", Some(a));
        let c = tree.add_entity("C", Some(b));

        let a_idx = tree.find_index(a).unwrap();
        let b_idx = tree.find_index(b).unwrap();

        assert!(!tree.reparent_entity(a, Some(a)));
        assert!(!tree.reparent_entity(a, Some(b)));
        assert!(!tree.reparent_entity(a, Some(c)));
        assert!(!tree.reparent_entity(b, Some(c)));
        assert!(!tree.reparent_entity(EntityId(999), Some(a)));
        assert!(!tree.reparent_entity(a, Some(EntityId(999))));

        assert_eq!(tree.get(a).unwrap().parent, None);
        assert_eq!(tree.get(b).unwrap().parent, Some(a_idx));
        assert_eq!(tree.get(c).unwrap().parent, Some(b_idx));
    }

    #[test]
    fn remove_entity_removes_subtree_and_remaps_parent_indices() {
        let mut tree = SceneTree::new();
        let root1 = tree.add_entity("Root1", None);
        let child1 = tree.add_entity("Child1", Some(root1));
        let _grandchild1 = tree.add_entity("GrandChild1", Some(child1));
        let root2 = tree.add_entity("Root2", None);
        let child2 = tree.add_entity("Child2", Some(root2));

        tree.selected_id = Some(child1);
        assert_eq!(tree.remove_entity(root1), 3);
        assert_eq!(tree.selected_id, None);
        assert_eq!(tree.nodes.len(), 2);

        let root2_idx = tree.find_index(root2).unwrap();
        let child2_idx = tree.find_index(child2).unwrap();
        assert_eq!(root2_idx, 0);
        assert_eq!(tree.nodes[child2_idx].parent, Some(0));
        assert_eq!(tree.remove_entity(EntityId(999)), 0);
    }

    #[test]
    fn remove_parent_after_child_in_arena_still_removes_descendants() {
        let mut tree = SceneTree::new();
        let a = tree.add_entity("A", None);
        let b = tree.add_entity("B", None);
        assert!(tree.reparent_entity(a, Some(b)));
        // A sits at index 0 before its parent B at index 1.
        assert_eq!(tree.remove_entity(b), 2);
        assert!(tree.nodes.is_empty());
    }

    #[test]
    fn search_filter_keeps_ancestors_of_matching_descendants() {
        let mut tree = SceneTree::new_sample();
        tree.search_filter = "orbit".to_string();
        let mask = tree.compute_visible_mask();

        let expected: Vec<&str> = tree
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| if mask[i] { Some(n.name.as_str()) } else { None })
            .collect();
        assert_eq!(expected, vec!["Hero Cube", "Orbiting Satellite"]);
    }

    #[test]
    fn render_hierarchy_ui_smoke_test() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut tree = SceneTree::new_sample();
        let mut dd = DragDropContext::new();

        for _ in 0..2 {
            ctx.new_frame();
            drag_drop_new_frame(&mut dd, &ctx);
            ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(300.0, 400.0), Cond::ALWAYS);
            ctx.begin("Hierarchy");
            render_hierarchy_ui(&mut ctx, &mut tree, &mut dd);
            ctx.end();
            ctx.end_frame();
        }

        assert_eq!(tree.nodes.len(), 6);
        assert!(!ctx.draw_lists.is_empty());
        assert!(ctx.draw_lists.iter().any(|dl| !dl.vtx_buffer.is_empty()));
    }
}
