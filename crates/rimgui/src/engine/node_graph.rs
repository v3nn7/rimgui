// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Lightweight visual shader/material Node Graph editor widget.
//!
//! Renders a pannable grid canvas with rounded nodes, typed colored input and
//! output pins, and cubic Bezier wires using [`DrawList`] and
//! [`crate::port::path_bezier::add_bezier_cubic`].

use crate::context::Context;
use crate::draw::DrawList;
use crate::port::path_bezier::add_bezier_cubic;
use crate::types::{
    DrawFlags, HoveredFlags, Key, MouseButton, Rect, Vec2, im_col32, im_col32_a, im_col32_b,
    im_col32_g, im_col32_r,
};

const NODE_WIDTH: f32 = 176.0;
const NODE_HEADER_HEIGHT: f32 = 26.0;
const NODE_PIN_ROW_HEIGHT: f32 = 22.0;
const NODE_BODY_PAD_Y: f32 = 8.0;
const NODE_ROUNDING: f32 = 6.0;
const NODE_PAD_X: f32 = 12.0;

const PIN_RADIUS: f32 = 5.0;
const PIN_HIT_RADIUS: f32 = 9.0;

const GRID_STEP_MINOR: f32 = 24.0;
const GRID_STEP_MAJOR: f32 = 120.0;

const COL_BG: u32 = im_col32(22, 24, 28, 255);
const COL_GRID_MINOR: u32 = im_col32(255, 255, 255, 10);
const COL_GRID_MAJOR: u32 = im_col32(255, 255, 255, 24);
const COL_CANVAS_BORDER: u32 = im_col32(60, 64, 72, 255);
const COL_NODE_SHADOW: u32 = im_col32(0, 0, 0, 96);
const COL_NODE_BODY: u32 = im_col32(38, 41, 48, 245);
const COL_NODE_BORDER: u32 = im_col32(72, 76, 86, 255);
const COL_NODE_BORDER_SELECTED: u32 = im_col32(255, 190, 74, 255);
const COL_NODE_TEXT: u32 = im_col32(236, 238, 242, 255);
const COL_PIN_TEXT: u32 = im_col32(198, 204, 214, 255);
const COL_PIN_HOLE: u32 = im_col32(24, 26, 30, 255);
const COL_PIN_HOVER_RING: u32 = im_col32(255, 255, 255, 220);
const COL_WIRE_SHADOW: u32 = im_col32(0, 0, 0, 110);

/// Shader/material data type carried by a node pin.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PinKind {
    Float,
    Vec3,
    Color,
    Texture,
}

impl PinKind {
    /// Returns the display RGBA color associated with this pin type.
    #[inline]
    pub const fn color(self) -> u32 {
        match self {
            Self::Float => im_col32(130, 214, 152, 255),
            Self::Vec3 => im_col32(114, 168, 242, 255),
            Self::Color => im_col32(242, 196, 92, 255),
            Self::Texture => im_col32(226, 126, 168, 255),
        }
    }

    /// Returns a short type name suitable for tooltips or inspectors.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Float => "Float",
            Self::Vec3 => "Vec3",
            Self::Color => "Color",
            Self::Texture => "Texture",
        }
    }
}

/// Definition of a single input or output socket on a [`GraphNode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinDef {
    pub id: u32,
    pub name: String,
    pub kind: PinKind,
    pub is_output: bool,
}

impl PinDef {
    #[inline]
    pub fn new(id: u32, name: impl Into<String>, kind: PinKind, is_output: bool) -> Self {
        Self {
            id,
            name: name.into(),
            kind,
            is_output,
        }
    }

    #[inline]
    pub fn input(id: u32, name: impl Into<String>, kind: PinKind) -> Self {
        Self::new(id, name, kind, false)
    }

    #[inline]
    pub fn output(id: u32, name: impl Into<String>, kind: PinKind) -> Self {
        Self::new(id, name, kind, true)
    }
}

/// A node in the shader/material graph.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphNode {
    pub id: u32,
    pub title: String,
    pub pos: Vec2,
    pub color: u32,
    pub inputs: Vec<PinDef>,
    pub outputs: Vec<PinDef>,
}

impl GraphNode {
    /// Looks up a pin by `pin_id` across both inputs and outputs.
    pub fn find_pin(&self, pin_id: u32) -> Option<&PinDef> {
        self.inputs
            .iter()
            .chain(self.outputs.iter())
            .find(|p| p.id == pin_id)
    }

    /// Returns the row index and direction of `pin_id`, if present on this node.
    fn pin_slot(&self, pin_id: u32) -> Option<(usize, bool, &PinDef)> {
        if let Some((idx, pin)) = self.inputs.iter().enumerate().find(|(_, p)| p.id == pin_id) {
            return Some((idx, false, pin));
        }
        if let Some((idx, pin)) = self
            .outputs
            .iter()
            .enumerate()
            .find(|(_, p)| p.id == pin_id)
        {
            return Some((idx, true, pin));
        }
        None
    }
}

/// A directed connection from an output pin to an input pin.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphLink {
    pub from_node: u32,
    pub from_pin: u32,
    pub to_node: u32,
    pub to_pin: u32,
}

/// Reason a candidate link failed validation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LinkError {
    MissingNode,
    MissingPin,
    SelfLink,
    SameDirection,
    DuplicateLink,
}

/// Persistent editor state for a visual shader/material node graph.
#[derive(Clone, Debug)]
pub struct NodeGraphState {
    pub nodes: Vec<GraphNode>,
    pub links: Vec<GraphLink>,
    pub pan: Vec2,
    pub selected_node: Option<u32>,
    pub dragging_node: Option<u32>,
    pub drag_offset: Vec2,
    pub dragging_pin: Option<(u32, u32)>,
    pub panning: bool,
    pub next_node_id: u32,
    pub next_pin_id: u32,
}

impl Default for NodeGraphState {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeGraphState {
    /// Creates an empty node graph.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            links: Vec::new(),
            pan: Vec2::ZERO,
            selected_node: None,
            dragging_node: None,
            drag_offset: Vec2::ZERO,
            dragging_pin: None,
            panning: false,
            next_node_id: 1,
            next_pin_id: 1,
        }
    }

    /// Creates a sample PBR material shader graph ready for editing.
    pub fn new_sample_material_graph() -> Self {
        let mut graph = Self::new();

        let albedo_tex_out = graph.alloc_pin_id();
        let albedo_alpha_out = graph.alloc_pin_id();
        let albedo_node = graph.add_node(
            "Albedo Map",
            Vec2::new(40.0, 60.0),
            im_col32(124, 62, 86, 255),
            Vec::new(),
            vec![
                PinDef::output(albedo_tex_out, "Color", PinKind::Color),
                PinDef::output(albedo_alpha_out, "Alpha", PinKind::Float),
            ],
        );

        let tint_out = graph.alloc_pin_id();
        let tint_node = graph.add_node(
            "Tint Color",
            Vec2::new(40.0, 200.0),
            im_col32(128, 98, 44, 255),
            Vec::new(),
            vec![PinDef::output(tint_out, "RGB", PinKind::Color)],
        );

        let rough_val_out = graph.alloc_pin_id();
        let rough_node = graph.add_node(
            "Roughness",
            Vec2::new(260.0, 240.0),
            im_col32(52, 108, 72, 255),
            Vec::new(),
            vec![PinDef::output(rough_val_out, "Value", PinKind::Float)],
        );

        let normal_tex_out = graph.alloc_pin_id();
        let normal_node = graph.add_node(
            "Normal Map",
            Vec2::new(260.0, 350.0),
            im_col32(54, 84, 132, 255),
            Vec::new(),
            vec![PinDef::output(normal_tex_out, "Normal", PinKind::Vec3)],
        );

        let mul_in_a = graph.alloc_pin_id();
        let mul_in_b = graph.alloc_pin_id();
        let mul_out = graph.alloc_pin_id();
        let mul_node = graph.add_node(
            "Multiply",
            Vec2::new(260.0, 90.0),
            im_col32(84, 72, 128, 255),
            vec![
                PinDef::input(mul_in_a, "A", PinKind::Color),
                PinDef::input(mul_in_b, "B", PinKind::Color),
            ],
            vec![PinDef::output(mul_out, "Result", PinKind::Color)],
        );

        let out_albedo = graph.alloc_pin_id();
        let out_rough = graph.alloc_pin_id();
        let out_normal = graph.alloc_pin_id();
        let out_tex = graph.alloc_pin_id();
        let surface_node = graph.add_node(
            "PBR Surface",
            Vec2::new(500.0, 140.0),
            im_col32(56, 112, 124, 255),
            vec![
                PinDef::input(out_albedo, "Albedo", PinKind::Color),
                PinDef::input(out_rough, "Roughness", PinKind::Float),
                PinDef::input(out_normal, "Normal", PinKind::Vec3),
                PinDef::input(out_tex, "Detail", PinKind::Texture),
            ],
            Vec::new(),
        );

        let _ = graph.try_add_link(albedo_node, albedo_tex_out, mul_node, mul_in_a);
        let _ = graph.try_add_link(tint_node, tint_out, mul_node, mul_in_b);
        let _ = graph.try_add_link(mul_node, mul_out, surface_node, out_albedo);
        let _ = graph.try_add_link(rough_node, rough_val_out, surface_node, out_rough);
        let _ = graph.try_add_link(normal_node, normal_tex_out, surface_node, out_normal);

        graph.selected_node = Some(surface_node);
        graph
    }

    /// Allocates a unique node ID.
    #[inline]
    pub fn alloc_node_id(&mut self) -> u32 {
        let id = self.next_node_id;
        self.next_node_id = self.next_node_id.wrapping_add(1).max(1);
        id
    }

    /// Allocates a unique pin ID.
    #[inline]
    pub fn alloc_pin_id(&mut self) -> u32 {
        let id = self.next_pin_id;
        self.next_pin_id = self.next_pin_id.wrapping_add(1).max(1);
        id
    }

    /// Inserts a new node and returns its assigned ID.
    pub fn add_node(
        &mut self,
        title: impl Into<String>,
        pos: Vec2,
        color: u32,
        inputs: Vec<PinDef>,
        outputs: Vec<PinDef>,
    ) -> u32 {
        let id = self.alloc_node_id();
        self.nodes.push(GraphNode {
            id,
            title: title.into(),
            pos,
            color,
            inputs,
            outputs,
        });
        id
    }

    /// Returns a reference to the node with `node_id`.
    #[inline]
    pub fn find_node(&self, node_id: u32) -> Option<&GraphNode> {
        self.nodes.iter().find(|n| n.id == node_id)
    }

    /// Returns a mutable reference to the node with `node_id`.
    #[inline]
    pub fn find_node_mut(&mut self, node_id: u32) -> Option<&mut GraphNode> {
        self.nodes.iter_mut().find(|n| n.id == node_id)
    }

    /// Returns a reference to the pin `(node_id, pin_id)`.
    #[inline]
    pub fn find_pin(&self, node_id: u32, pin_id: u32) -> Option<&PinDef> {
        self.find_node(node_id).and_then(|n| n.find_pin(pin_id))
    }

    /// Validates a candidate connection and normalizes its direction so
    /// `from_*` is always the output pin and `to_*` is always the input pin.
    pub fn validate_link(
        &self,
        from_node: u32,
        from_pin: u32,
        to_node: u32,
        to_pin: u32,
    ) -> Result<GraphLink, LinkError> {
        if from_node == to_node {
            return Err(LinkError::SelfLink);
        }

        let node_a = self.find_node(from_node).ok_or(LinkError::MissingNode)?;
        let node_b = self.find_node(to_node).ok_or(LinkError::MissingNode)?;
        let pin_a = node_a.find_pin(from_pin).ok_or(LinkError::MissingPin)?;
        let pin_b = node_b.find_pin(to_pin).ok_or(LinkError::MissingPin)?;

        if pin_a.is_output == pin_b.is_output {
            return Err(LinkError::SameDirection);
        }

        let link = if pin_a.is_output {
            GraphLink {
                from_node,
                from_pin,
                to_node,
                to_pin,
            }
        } else {
            GraphLink {
                from_node: to_node,
                from_pin: to_pin,
                to_node: from_node,
                to_pin: from_pin,
            }
        };

        if self.links.contains(&link) {
            return Err(LinkError::DuplicateLink);
        }

        Ok(link)
    }

    /// Validates and adds a link. Existing links driving the same input pin are
    /// replaced so each input has at most one source.
    pub fn try_add_link(
        &mut self,
        from_node: u32,
        from_pin: u32,
        to_node: u32,
        to_pin: u32,
    ) -> Result<GraphLink, LinkError> {
        let link = self.validate_link(from_node, from_pin, to_node, to_pin)?;
        self.links
            .retain(|existing| !(existing.to_node == link.to_node && existing.to_pin == link.to_pin));
        self.links.push(link);
        Ok(link)
    }

    /// Removes the exact matching link, returning `true` if one was removed.
    pub fn remove_link(
        &mut self,
        from_node: u32,
        from_pin: u32,
        to_node: u32,
        to_pin: u32,
    ) -> bool {
        let before = self.links.len();
        self.links.retain(|l| {
            !(l.from_node == from_node
                && l.from_pin == from_pin
                && l.to_node == to_node
                && l.to_pin == to_pin)
        });
        self.links.len() != before
    }

    /// Removes a node and cascades removal of every link attached to it.
    pub fn remove_node(&mut self, node_id: u32) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|n| n.id != node_id);
        if self.nodes.len() == before {
            return false;
        }
        self.links
            .retain(|l| l.from_node != node_id && l.to_node != node_id);
        if self.selected_node == Some(node_id) {
            self.selected_node = None;
        }
        if self.dragging_node == Some(node_id) {
            self.dragging_node = None;
        }
        if let Some((drag_node, _)) = self.dragging_pin
            && drag_node == node_id
        {
            self.dragging_pin = None;
        }
        true
    }

    /// Clears all nodes, links, and active interaction state.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.links.clear();
        self.selected_node = None;
        self.dragging_node = None;
        self.dragging_pin = None;
        self.panning = false;
    }

    /// Returns `true` if any link references `(node_id, pin_id)`.
    fn is_pin_connected(&self, node_id: u32, pin_id: u32) -> bool {
        self.links.iter().any(|l| {
            (l.from_node == node_id && l.from_pin == pin_id)
                || (l.to_node == node_id && l.to_pin == pin_id)
        })
    }
}

// ---------------------------------------------------------------------------
// Geometry & color helpers
// ---------------------------------------------------------------------------

#[inline]
fn node_rect(origin: Vec2, pan: Vec2, node: &GraphNode) -> Rect {
    let min = origin + pan + node.pos;
    let rows = node.inputs.len().max(node.outputs.len());
    let height = NODE_HEADER_HEIGHT + NODE_BODY_PAD_Y * 2.0 + rows as f32 * NODE_PIN_ROW_HEIGHT;
    Rect::from_pos_size(min, Vec2::new(NODE_WIDTH, height))
}

#[inline]
fn pin_pos_in_rect(rect: Rect, row_idx: usize, is_output: bool) -> Vec2 {
    let x = if is_output { rect.max.x } else { rect.min.x };
    let y = rect.min.y
        + NODE_HEADER_HEIGHT
        + NODE_BODY_PAD_Y
        + (row_idx as f32 + 0.5) * NODE_PIN_ROW_HEIGHT;
    Vec2::new(x, y)
}

fn find_pin_pos(
    state: &NodeGraphState,
    origin: Vec2,
    node_id: u32,
    pin_id: u32,
) -> Option<(Vec2, bool, PinKind)> {
    let node = state.find_node(node_id)?;
    let (row_idx, is_output, pin) = node.pin_slot(pin_id)?;
    let rect = node_rect(origin, state.pan, node);
    Some((pin_pos_in_rect(rect, row_idx, is_output), is_output, pin.kind))
}

fn hit_test_pin(state: &NodeGraphState, origin: Vec2, mouse_pos: Vec2) -> Option<(u32, u32)> {
    let hit_r2 = PIN_HIT_RADIUS * PIN_HIT_RADIUS;
    for node in state.nodes.iter().rev() {
        let rect = node_rect(origin, state.pan, node);
        for (idx, pin) in node.inputs.iter().enumerate() {
            let p = pin_pos_in_rect(rect, idx, false);
            if (mouse_pos - p).length_sqr() <= hit_r2 {
                return Some((node.id, pin.id));
            }
        }
        for (idx, pin) in node.outputs.iter().enumerate() {
            let p = pin_pos_in_rect(rect, idx, true);
            if (mouse_pos - p).length_sqr() <= hit_r2 {
                return Some((node.id, pin.id));
            }
        }
    }
    None
}

fn hit_test_node(state: &NodeGraphState, origin: Vec2, mouse_pos: Vec2) -> Option<(u32, Vec2)> {
    for node in state.nodes.iter().rev() {
        let rect = node_rect(origin, state.pan, node);
        if rect.contains(mouse_pos) {
            return Some((node.id, mouse_pos - rect.min));
        }
    }
    None
}

#[inline]
fn with_alpha(col: u32, alpha: u8) -> u32 {
    im_col32(im_col32_r(col), im_col32_g(col), im_col32_b(col), alpha)
}

#[inline]
fn scale_rgb(col: u32, factor: f32) -> u32 {
    let ch = |v: u8| ((v as f32 * factor).clamp(0.0, 255.0)) as u8;
    im_col32(
        ch(im_col32_r(col)),
        ch(im_col32_g(col)),
        ch(im_col32_b(col)),
        im_col32_a(col),
    )
}

fn draw_wire(
    draw_list: &mut DrawList,
    p_start: Vec2,
    p_end: Vec2,
    col: u32,
    thickness: f32,
    start_is_output: bool,
) {
    let dir = if start_is_output { 1.0 } else { -1.0 };
    let dx = (p_end.x - p_start.x).abs().max(48.0);
    let tangent = (dx * 0.5).clamp(40.0, 160.0);
    let c1 = Vec2::new(p_start.x + dir * tangent, p_start.y);
    let c2 = Vec2::new(p_end.x - dir * tangent, p_end.y);

    add_bezier_cubic(
        draw_list,
        p_start + Vec2::new(0.0, 1.5),
        c1 + Vec2::new(0.0, 1.5),
        c2 + Vec2::new(0.0, 1.5),
        p_end + Vec2::new(0.0, 1.5),
        COL_WIRE_SHADOW,
        thickness + 1.5,
    );
    add_bezier_cubic(draw_list, p_start, c1, c2, p_end, col, thickness);
}

fn draw_grid(draw_list: &mut DrawList, rect: Rect, pan: Vec2) {
    let off_minor_x = pan.x.rem_euclid(GRID_STEP_MINOR);
    let off_minor_y = pan.y.rem_euclid(GRID_STEP_MINOR);

    let mut x = rect.min.x + off_minor_x;
    while x < rect.max.x {
        draw_list.add_line(
            Vec2::new(x, rect.min.y),
            Vec2::new(x, rect.max.y),
            COL_GRID_MINOR,
            1.0,
        );
        x += GRID_STEP_MINOR;
    }
    let mut y = rect.min.y + off_minor_y;
    while y < rect.max.y {
        draw_list.add_line(
            Vec2::new(rect.min.x, y),
            Vec2::new(rect.max.x, y),
            COL_GRID_MINOR,
            1.0,
        );
        y += GRID_STEP_MINOR;
    }

    let off_major_x = pan.x.rem_euclid(GRID_STEP_MAJOR);
    let off_major_y = pan.y.rem_euclid(GRID_STEP_MAJOR);

    let mut x = rect.min.x + off_major_x;
    while x < rect.max.x {
        draw_list.add_line(
            Vec2::new(x, rect.min.y),
            Vec2::new(x, rect.max.y),
            COL_GRID_MAJOR,
            1.0,
        );
        x += GRID_STEP_MAJOR;
    }
    let mut y = rect.min.y + off_major_y;
    while y < rect.max.y {
        draw_list.add_line(
            Vec2::new(rect.min.x, y),
            Vec2::new(rect.max.x, y),
            COL_GRID_MAJOR,
            1.0,
        );
        y += GRID_STEP_MAJOR;
    }
}

// ---------------------------------------------------------------------------
// Public widget entry point
// ---------------------------------------------------------------------------

/// Draws and updates an interactive shader/material node graph editor inside
/// the current window using the available content region.
pub fn draw_node_graph(ctx: &mut Context, state: &mut NodeGraphState) {
    let origin = ctx.get_cursor_screen_pos();
    let avail = ctx.get_content_region_avail();
    let canvas_size = Vec2::new(avail.x.max(120.0), avail.y.max(120.0));
    let canvas_rect = Rect::from_pos_size(origin, canvas_size);

    let canvas_id = ctx.get_id_str("##node_graph_canvas");
    ctx.item_size(canvas_size, 0.0);
    if !ctx.item_add(canvas_rect, canvas_id) {
        return;
    }

    let mouse_pos = ctx.io.mouse_pos;
    let mouse_delta = ctx.io.mouse_delta;
    let left_idx = MouseButton::Left.index();
    let middle_idx = MouseButton::Middle.index();
    let left_clicked = ctx.io.mouse_clicked[left_idx];
    let left_down = ctx.io.mouse_down[left_idx];
    let left_released = ctx.io.mouse_released[left_idx];
    let middle_clicked = ctx.io.mouse_clicked[middle_idx];
    let middle_down = ctx.io.mouse_down[middle_idx];
    let del_idx = Key::Delete.index();
    let delete_pressed = ctx.io.keys_down[del_idx] && !ctx.io.keys_down_prev[del_idx];

    let canvas_hovered =
        canvas_rect.contains(mouse_pos) && ctx.is_window_hovered(HoveredFlags::NONE);
    let hovered_pin = if canvas_hovered {
        hit_test_pin(state, origin, mouse_pos)
    } else {
        None
    };

    // Handle panning via middle mouse drag on the canvas.
    if canvas_hovered && middle_clicked {
        state.panning = true;
    }
    if state.panning {
        if middle_down {
            state.pan += mouse_delta;
        } else {
            state.panning = false;
        }
    }

    // Handle left-click initiation (pins take priority over node bodies).
    if canvas_hovered && left_clicked {
        if let Some(pin) = hovered_pin {
            state.dragging_pin = Some(pin);
            state.dragging_node = None;
        } else if let Some((node_id, offset)) = hit_test_node(state, origin, mouse_pos) {
            state.selected_node = Some(node_id);
            state.dragging_node = Some(node_id);
            state.drag_offset = offset;
            // Raise selected node to the end of the draw list.
            if let Some(idx) = state.nodes.iter().position(|n| n.id == node_id) {
                let node = state.nodes.remove(idx);
                state.nodes.push(node);
            }
        } else {
            state.selected_node = None;
            state.dragging_node = None;
            state.dragging_pin = None;
        }
    }

    // Active node drag update.
    if let Some(node_id) = state.dragging_node {
        if left_down {
            let new_pos = mouse_pos - origin - state.pan - state.drag_offset;
            if let Some(node) = state.find_node_mut(node_id) {
                node.pos = new_pos;
            }
        } else {
            state.dragging_node = None;
        }
    }

    // Active wire drag release.
    if let Some((start_node, start_pin)) = state.dragging_pin {
        if left_released || !left_down {
            if let Some((end_node, end_pin)) = hovered_pin {
                let _ = state.try_add_link(start_node, start_pin, end_node, end_pin);
            }
            state.dragging_pin = None;
        }
    }

    // Delete selected node on Delete key when not dragging.
    if delete_pressed
        && state.dragging_node.is_none()
        && state.dragging_pin.is_none()
        && let Some(selected) = state.selected_node
    {
        state.remove_node(selected);
    }

    // Render using disjoint borrows of `ctx.fonts` and `ctx.draw_lists`.
    let dl_idx = ctx.current_window().draw_list_idx;
    let fonts = &ctx.fonts;
    let dl = &mut ctx.draw_lists[dl_idx];

    dl.push_clip_rect(canvas_rect.min, canvas_rect.max, true);

    // 1. Background and grid.
    dl.add_rect_filled(canvas_rect.min, canvas_rect.max, COL_BG);
    draw_grid(dl, canvas_rect, state.pan);

    // 2. Existing links as cubic Bezier wires.
    for link in &state.links {
        if let (Some((p_from, _, kind)), Some((p_to, _, _))) = (
            find_pin_pos(state, origin, link.from_node, link.from_pin),
            find_pin_pos(state, origin, link.to_node, link.to_pin),
        ) {
            draw_wire(dl, p_from, p_to, kind.color(), 2.5, true);
        }
    }

    // 3. Preview wire while dragging from a pin.
    if let Some((drag_node, drag_pin)) = state.dragging_pin
        && let Some((p_start, is_output, kind)) = find_pin_pos(state, origin, drag_node, drag_pin)
    {
        let preview_col = with_alpha(kind.color(), 200);
        draw_wire(dl, p_start, mouse_pos, preview_col, 2.25, is_output);
    }

    // 4. Nodes and pins.
    let font_h = fonts.font_size;
    for node in &state.nodes {
        let rect = node_rect(origin, state.pan, node);
        let selected = state.selected_node == Some(node.id);
        let header_max = Vec2::new(rect.max.x, rect.min.y + NODE_HEADER_HEIGHT);

        // Soft drop shadow.
        dl.add_rect_filled_ex(
            rect.min + Vec2::new(3.0, 4.0),
            rect.max + Vec2::new(3.0, 4.0),
            COL_NODE_SHADOW,
            NODE_ROUNDING,
            DrawFlags::ROUND_CORNERS_ALL,
        );

        // Body.
        dl.add_rect_filled_ex(
            rect.min,
            rect.max,
            COL_NODE_BODY,
            NODE_ROUNDING,
            DrawFlags::ROUND_CORNERS_ALL,
        );

        // Colored header bar.
        let header_col = if selected {
            scale_rgb(node.color, 1.18)
        } else {
            node.color
        };
        dl.add_rect_filled_ex(
            rect.min,
            header_max,
            header_col,
            NODE_ROUNDING,
            DrawFlags::ROUND_CORNERS_TOP,
        );
        dl.add_line(
            Vec2::new(rect.min.x, header_max.y),
            Vec2::new(rect.max.x, header_max.y),
            im_col32(0, 0, 0, 90),
            1.0,
        );

        // Title text.
        let title_pos = Vec2::new(
            rect.min.x + NODE_PAD_X,
            rect.min.y + (NODE_HEADER_HEIGHT - font_h) * 0.5,
        );
        dl.add_text_with_atlas(fonts, title_pos.floor(), COL_NODE_TEXT, &node.title);

        // Input pins (left edge).
        for (idx, pin) in node.inputs.iter().enumerate() {
            let p = pin_pos_in_rect(rect, idx, false);
            let is_hovered = hovered_pin == Some((node.id, pin.id));
            let is_drag_src = state.dragging_pin == Some((node.id, pin.id));
            let connected = state.is_pin_connected(node.id, pin.id);
            let col = pin.kind.color();

            dl.add_circle_filled(p, PIN_RADIUS, col);
            if !connected && !is_drag_src {
                dl.add_circle_filled(p, PIN_RADIUS - 2.0, COL_PIN_HOLE);
            }
            if is_hovered || is_drag_src {
                dl.add_circle_ex(p, PIN_RADIUS + 2.0, COL_PIN_HOVER_RING, 12, 1.5);
            }

            let label_pos = Vec2::new(rect.min.x + NODE_PAD_X, p.y - font_h * 0.5);
            dl.add_text_with_atlas(fonts, label_pos.floor(), COL_PIN_TEXT, &pin.name);
        }

        // Output pins (right edge).
        for (idx, pin) in node.outputs.iter().enumerate() {
            let p = pin_pos_in_rect(rect, idx, true);
            let is_hovered = hovered_pin == Some((node.id, pin.id));
            let is_drag_src = state.dragging_pin == Some((node.id, pin.id));
            let connected = state.is_pin_connected(node.id, pin.id);
            let col = pin.kind.color();

            dl.add_circle_filled(p, PIN_RADIUS, col);
            if !connected && !is_drag_src {
                dl.add_circle_filled(p, PIN_RADIUS - 2.0, COL_PIN_HOLE);
            }
            if is_hovered || is_drag_src {
                dl.add_circle_ex(p, PIN_RADIUS + 2.0, COL_PIN_HOVER_RING, 12, 1.5);
            }

            let label_w = fonts.calc_text_size(&pin.name).x;
            let label_pos = Vec2::new(rect.max.x - NODE_PAD_X - label_w, p.y - font_h * 0.5);
            dl.add_text_with_atlas(fonts, label_pos.floor(), COL_PIN_TEXT, &pin.name);
        }

        // Outer border.
        let (border_col, border_thickness) = if selected {
            (COL_NODE_BORDER_SELECTED, 2.0)
        } else {
            (COL_NODE_BORDER, 1.0)
        };
        dl.add_rect_ex(
            rect.min,
            rect.max,
            border_col,
            NODE_ROUNDING,
            DrawFlags::ROUND_CORNERS_ALL,
            border_thickness,
        );
    }

    // 5. Canvas border.
    dl.add_rect(canvas_rect.min, canvas_rect.max, COL_CANVAS_BORDER);
    dl.pop_clip_rect();
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_two_node_graph() -> (NodeGraphState, u32, u32, u32, u32, u32, u32) {
        let mut g = NodeGraphState::new();
        let a_in = g.alloc_pin_id();
        let a_out = g.alloc_pin_id();
        let a = g.add_node(
            "A",
            Vec2::new(0.0, 0.0),
            im_col32(80, 80, 120, 255),
            vec![PinDef::input(a_in, "In", PinKind::Float)],
            vec![PinDef::output(a_out, "Out", PinKind::Float)],
        );

        let b_in = g.alloc_pin_id();
        let b_out = g.alloc_pin_id();
        let b = g.add_node(
            "B",
            Vec2::new(220.0, 0.0),
            im_col32(80, 120, 80, 255),
            vec![PinDef::input(b_in, "In", PinKind::Float)],
            vec![PinDef::output(b_out, "Out", PinKind::Float)],
        );
        (g, a, a_in, a_out, b, b_in, b_out)
    }

    #[test]
    fn link_validation_rejects_self_links() {
        let (mut g, a, a_in, a_out, _, _, _) = make_two_node_graph();
        assert_eq!(
            g.validate_link(a, a_out, a, a_in),
            Err(LinkError::SelfLink)
        );
        assert_eq!(
            g.try_add_link(a, a_out, a, a_in),
            Err(LinkError::SelfLink)
        );
        assert!(g.links.is_empty());
    }

    #[test]
    fn link_validation_rejects_same_direction() {
        let (g, a, a_in, a_out, b, b_in, b_out) = make_two_node_graph();
        assert_eq!(
            g.validate_link(a, a_out, b, b_out),
            Err(LinkError::SameDirection)
        );
        assert_eq!(
            g.validate_link(a, a_in, b, b_in),
            Err(LinkError::SameDirection)
        );
        assert!(g.links.is_empty());
    }

    #[test]
    fn link_validation_rejects_missing_nodes_and_pins() {
        let (g, a, _, a_out, b, b_in, _) = make_two_node_graph();
        assert_eq!(
            g.validate_link(999, a_out, b, b_in),
            Err(LinkError::MissingNode)
        );
        assert_eq!(
            g.validate_link(a, 999, b, b_in),
            Err(LinkError::MissingPin)
        );
    }

    #[test]
    fn link_normalizes_direction_and_replaces_existing_input_driver() {
        let (mut g, a, _, a_out, b, b_in, _) = make_two_node_graph();
        let c_out = g.alloc_pin_id();
        let c = g.add_node(
            "C",
            Vec2::new(0.0, 120.0),
            im_col32(120, 80, 80, 255),
            Vec::new(),
            vec![PinDef::output(c_out, "Out", PinKind::Float)],
        );

        // Dragging from input -> output normalizes to output -> input.
        let link = g.try_add_link(b, b_in, a, a_out).expect("valid reverse link");
        assert_eq!(
            link,
            GraphLink {
                from_node: a,
                from_pin: a_out,
                to_node: b,
                to_pin: b_in,
            }
        );
        assert_eq!(
            g.try_add_link(a, a_out, b, b_in),
            Err(LinkError::DuplicateLink)
        );

        // Connecting a new output to the same input replaces the previous link.
        let replacement = g.try_add_link(c, c_out, b, b_in).expect("replacement link");
        assert_eq!(g.links.len(), 1);
        assert_eq!(g.links[0], replacement);
    }

    #[test]
    fn remove_node_cascades_attached_links_and_clears_state() {
        let mut g = NodeGraphState::new_sample_material_graph();
        let initial_nodes = g.nodes.len();
        let initial_links = g.links.len();
        assert!(initial_nodes >= 5);
        assert!(initial_links >= 5);

        let mul_id = g
            .nodes
            .iter()
            .find(|n| n.title == "Multiply")
            .expect("Multiply node present")
            .id;
        let attached = g
            .links
            .iter()
            .filter(|l| l.from_node == mul_id || l.to_node == mul_id)
            .count();
        assert_eq!(attached, 3);

        g.selected_node = Some(mul_id);
        g.dragging_node = Some(mul_id);
        g.dragging_pin = Some((mul_id, g.find_node(mul_id).unwrap().outputs[0].id));

        assert!(g.remove_node(mul_id));
        assert!(!g.remove_node(mul_id));
        assert_eq!(g.nodes.len(), initial_nodes - 1);
        assert_eq!(g.links.len(), initial_links - attached);
        assert!(g.links.iter().all(|l| l.from_node != mul_id && l.to_node != mul_id));
        assert_eq!(g.selected_node, None);
        assert_eq!(g.dragging_node, None);
        assert_eq!(g.dragging_pin, None);
    }

    #[test]
    fn draw_node_graph_emits_geometry() {
        let mut ctx = Context::new();
        let mut state = NodeGraphState::new_sample_material_graph();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.new_frame();
        if ctx.begin("Shader Graph") {
            draw_node_graph(&mut ctx, &mut state);
        }
        ctx.end();
        ctx.end_frame();

        let data = ctx.render();
        assert!(data.valid);
        assert!(!data.vertices.is_empty());
        assert!(!data.indices.is_empty());
        assert!(!data.commands.is_empty());
    }
}
