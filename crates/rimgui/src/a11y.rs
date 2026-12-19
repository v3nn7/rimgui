// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! AccessKit-compatible accessibility tree snapshot model for Dear ImGui.
//!
//! This module provides a zero-dependency, pure-Rust representation of an
//! accessibility tree captured during an immediate-mode UI frame. It is
//! designed for reuse across frames via [`A11yTreeBuilder::clear`], which
//! recycles node buffers and retains `String`/`Vec`/`HashMap` capacities to
//! achieve zero steady-state allocations.

use std::collections::HashMap;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

// ---------------------------------------------------------------------------
// A11yNodeId
// ---------------------------------------------------------------------------

/// Stable identifier for a node in an accessibility tree snapshot.
///
/// Matches Dear ImGui's integer IDs while remaining wide enough to map cleanly
/// to platform accessibility IDs (e.g. AccessKit `NodeId`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct A11yNodeId(pub u64);

impl A11yNodeId {
    /// Reserved sentinel ID representing an invalid / unset node.
    pub const NONE: Self = Self(0);
    /// Conventional ID for the implicit root window/document node.
    pub const ROOT: Self = Self(1);

    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn from_u32(id: u32) -> Self {
        Self(id as u64)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

impl From<u32> for A11yNodeId {
    #[inline]
    fn from(id: u32) -> Self {
        Self(id as u64)
    }
}

impl From<u64> for A11yNodeId {
    #[inline]
    fn from(id: u64) -> Self {
        Self(id)
    }
}

// ---------------------------------------------------------------------------
// A11yBounds
// ---------------------------------------------------------------------------

/// Axis-aligned bounding rectangle in logical screen coordinates.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct A11yBounds {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
}

impl A11yBounds {
    pub const EMPTY: Self = Self {
        min_x: 0.0,
        min_y: 0.0,
        max_x: 0.0,
        max_y: 0.0,
    };

    #[inline]
    pub const fn new(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    #[inline]
    pub const fn from_min_max(min: [f32; 2], max: [f32; 2]) -> Self {
        Self {
            min_x: min[0],
            min_y: min[1],
            max_x: max[0],
            max_y: max[1],
        }
    }

    #[inline]
    pub const fn from_pos_size(pos: [f32; 2], size: [f32; 2]) -> Self {
        Self {
            min_x: pos[0],
            min_y: pos[1],
            max_x: pos[0] + size[0],
            max_y: pos[1] + size[1],
        }
    }

    #[inline]
    pub fn width(self) -> f32 {
        (self.max_x - self.min_x).max(0.0)
    }

    #[inline]
    pub fn height(self) -> f32 {
        (self.max_y - self.min_y).max(0.0)
    }

    #[inline]
    pub fn is_valid(self) -> bool {
        self.max_x >= self.min_x && self.max_y >= self.min_y
    }

    #[inline]
    pub fn contains(self, x: f32, y: f32) -> bool {
        x >= self.min_x && x <= self.max_x && y >= self.min_y && y <= self.max_y
    }
}

// ---------------------------------------------------------------------------
// A11yRole
// ---------------------------------------------------------------------------

/// Semantic role for an accessibility node, modeled after AccessKit roles.
#[repr(u16)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum A11yRole {
    #[default]
    Unknown = 0,
    Window,
    Dialog,
    Group,
    Region,
    Label,
    Button,
    CheckBox,
    RadioButton,
    Slider,
    TextInput,
    MultilineTextInput,
    ComboBox,
    ListBox,
    ListBoxOption,
    TabList,
    Tab,
    TabPanel,
    Table,
    Row,
    ColumnHeader,
    RowHeader,
    Cell,
    MenuBar,
    Menu,
    MenuItem,
    ScrollBar,
    ProgressIndicator,
    Tree,
    TreeItem,
    Separator,
    Tooltip,
}

impl A11yRole {
    /// Returns the AccessKit / ARIA-style canonical name for this role.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Window => "window",
            Self::Dialog => "dialog",
            Self::Group => "group",
            Self::Region => "region",
            Self::Label => "label",
            Self::Button => "button",
            Self::CheckBox => "checkBox",
            Self::RadioButton => "radioButton",
            Self::Slider => "slider",
            Self::TextInput => "textInput",
            Self::MultilineTextInput => "multilineTextInput",
            Self::ComboBox => "comboBox",
            Self::ListBox => "listBox",
            Self::ListBoxOption => "listBoxOption",
            Self::TabList => "tabList",
            Self::Tab => "tab",
            Self::TabPanel => "tabPanel",
            Self::Table => "table",
            Self::Row => "row",
            Self::ColumnHeader => "columnHeader",
            Self::RowHeader => "rowHeader",
            Self::Cell => "cell",
            Self::MenuBar => "menuBar",
            Self::Menu => "menu",
            Self::MenuItem => "menuItem",
            Self::ScrollBar => "scrollBar",
            Self::ProgressIndicator => "progressIndicator",
            Self::Tree => "tree",
            Self::TreeItem => "treeItem",
            Self::Separator => "separator",
            Self::Tooltip => "tooltip",
        }
    }
}

// ---------------------------------------------------------------------------
// A11yState
// ---------------------------------------------------------------------------

/// Bitflag set describing the interactive state of an accessibility node.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct A11yState(pub u32);

impl A11yState {
    pub const NONE: Self = Self(0);
    pub const DISABLED: Self = Self(1 << 0);
    pub const FOCUSED: Self = Self(1 << 1);
    pub const HOVERED: Self = Self(1 << 2);
    pub const ACTIVE: Self = Self(1 << 3);
    pub const CHECKED: Self = Self(1 << 4);
    pub const SELECTED: Self = Self(1 << 5);
    pub const EXPANDED: Self = Self(1 << 6);
    pub const COLLAPSED: Self = Self(1 << 7);
    pub const READ_ONLY: Self = Self(1 << 8);
    pub const MULTILINE: Self = Self(1 << 9);
    pub const MODAL: Self = Self(1 << 10);
    pub const HIDDEN: Self = Self(1 << 11);
    pub const REQUIRED: Self = Self(1 << 12);
    pub const INDETERMINATE: Self = Self(1 << 13);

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
    pub fn set(&mut self, flag: Self, value: bool) {
        if value {
            self.insert(flag);
        } else {
            self.remove(flag);
        }
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for A11yState {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for A11yState {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for A11yState {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for A11yState {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

// ---------------------------------------------------------------------------
// A11yNode
// ---------------------------------------------------------------------------

/// A single node within an accessibility tree snapshot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct A11yNode {
    pub id: A11yNodeId,
    pub role: A11yRole,
    pub parent: Option<A11yNodeId>,
    pub bounds: A11yBounds,
    pub label: String,
    pub value: String,
    pub description: String,
    pub numeric_value: Option<f64>,
    pub numeric_min: Option<f64>,
    pub numeric_max: Option<f64>,
    pub numeric_step: Option<f64>,
    pub state: A11yState,
    pub row_index: Option<u32>,
    pub col_index: Option<u32>,
    pub row_count: Option<u32>,
    pub col_count: Option<u32>,
    pub children: Vec<A11yNodeId>,
}

impl A11yNode {
    /// Resets all node fields while preserving heap capacities of `String`
    /// and `Vec` buffers for reuse across frames.
    #[inline]
    pub fn clear(&mut self) {
        self.id = A11yNodeId::NONE;
        self.role = A11yRole::Unknown;
        self.parent = None;
        self.bounds = A11yBounds::EMPTY;
        self.label.clear();
        self.value.clear();
        self.description.clear();
        self.numeric_value = None;
        self.numeric_min = None;
        self.numeric_max = None;
        self.numeric_step = None;
        self.state = A11yState::NONE;
        self.row_index = None;
        self.col_index = None;
        self.row_count = None;
        self.col_count = None;
        self.children.clear();
    }

    #[inline]
    pub const fn is_focused(&self) -> bool {
        self.state.contains(A11yState::FOCUSED)
    }

    #[inline]
    pub const fn is_disabled(&self) -> bool {
        self.state.contains(A11yState::DISABLED)
    }

    #[inline]
    pub const fn is_checked(&self) -> bool {
        self.state.contains(A11yState::CHECKED)
    }

    #[inline]
    pub const fn is_selected(&self) -> bool {
        self.state.contains(A11yState::SELECTED)
    }

    #[inline]
    pub const fn is_hidden(&self) -> bool {
        self.state.contains(A11yState::HIDDEN)
    }

    #[inline]
    pub fn has_children(&self) -> bool {
        !self.children.is_empty()
    }
}

// ---------------------------------------------------------------------------
// A11yTreeBuilder
// ---------------------------------------------------------------------------

/// Frame-reusable builder that captures an AccessKit-compatible accessibility
/// tree snapshot for Dear ImGui widgets and containers.
///
/// Call [`Self::clear`] at the beginning of each frame to recycle all node
/// buffers without freeing their heap allocations.
#[derive(Clone, Debug, Default)]
pub struct A11yTreeBuilder {
    nodes: Vec<A11yNode>,
    pool: Vec<A11yNode>,
    id_to_index: HashMap<A11yNodeId, usize>,
    parent_stack: Vec<A11yNodeId>,
    root_id: Option<A11yNodeId>,
    focused_id: Option<A11yNodeId>,
    frame_index: u64,
    next_synthetic_id: u64,
}

impl A11yTreeBuilder {
    /// Creates an empty builder with no pre-allocated capacity.
    #[inline]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            pool: Vec::new(),
            id_to_index: HashMap::new(),
            parent_stack: Vec::new(),
            root_id: None,
            focused_id: None,
            frame_index: 0,
            next_synthetic_id: 1,
        }
    }

    /// Creates a builder pre-sized for `capacity` nodes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(capacity),
            pool: Vec::new(),
            id_to_index: HashMap::with_capacity(capacity),
            parent_stack: Vec::with_capacity(16),
            root_id: None,
            focused_id: None,
            frame_index: 0,
            next_synthetic_id: 1,
        }
    }

    /// Clears the current frame snapshot while retaining all internal buffer
    /// capacities (`nodes`, `pool`, `id_to_index`, `parent_stack`, and every
    /// recycled node's `String` / `Vec` allocations).
    pub fn clear(&mut self) {
        for mut node in self.nodes.drain(..) {
            node.clear();
            self.pool.push(node);
        }
        self.id_to_index.clear();
        self.parent_stack.clear();
        self.root_id = None;
        self.focused_id = None;
        self.next_synthetic_id = 1;
    }

    /// Starts a new frame snapshot, clearing previous frame data while reusing
    /// allocated memory, and creating the root node.
    pub fn begin_frame(&mut self, root_label: &str, root_bounds: A11yBounds) -> A11yNodeId {
        self.clear();
        self.frame_index = self.frame_index.wrapping_add(1);
        let root_id = A11yNodeId::ROOT;
        self.next_synthetic_id = root_id.raw().saturating_add(1);
        let id = self.insert_node_raw(
            root_id,
            A11yRole::Window,
            None,
            root_bounds,
            root_label,
            A11yState::NONE,
        );
        self.root_id = Some(id);
        self.parent_stack.push(id);
        id
    }

    /// Ends the current frame snapshot, returning the root node ID if present.
    #[inline]
    pub fn end_frame(&mut self) -> Option<A11yNodeId> {
        self.parent_stack.clear();
        self.root_id
    }

    /// Allocates a synthetic non-zero node ID that does not collide with
    /// existing nodes in the current frame.
    pub fn next_id(&mut self) -> A11yNodeId {
        loop {
            let candidate = A11yNodeId::new(self.next_synthetic_id.max(1));
            self.next_synthetic_id = self.next_synthetic_id.wrapping_add(1).max(1);
            if !self.id_to_index.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Queries
    // -----------------------------------------------------------------------

    #[inline]
    pub fn nodes(&self) -> &[A11yNode] {
        &self.nodes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn root_id(&self) -> Option<A11yNodeId> {
        self.root_id
    }

    #[inline]
    pub fn root(&self) -> Option<&A11yNode> {
        self.root_id.and_then(|id| self.get(id))
    }

    #[inline]
    pub fn focused_id(&self) -> Option<A11yNodeId> {
        self.focused_id
    }

    #[inline]
    pub fn focused_node(&self) -> Option<&A11yNode> {
        self.focused_id.and_then(|id| self.get(id))
    }

    #[inline]
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    #[inline]
    pub fn current_parent(&self) -> Option<A11yNodeId> {
        self.parent_stack.last().copied()
    }

    #[inline]
    pub fn parent_stack_depth(&self) -> usize {
        self.parent_stack.len()
    }

    #[inline]
    pub fn pooled_count(&self) -> usize {
        self.pool.len()
    }

    #[inline]
    pub fn get(&self, id: A11yNodeId) -> Option<&A11yNode> {
        self.id_to_index.get(&id).map(|&idx| &self.nodes[idx])
    }

    #[inline]
    pub fn get_mut(&mut self, id: A11yNodeId) -> Option<&mut A11yNode> {
        self.id_to_index.get(&id).map(|&idx| &mut self.nodes[idx])
    }

    #[inline]
    pub fn children_of(&self, id: A11yNodeId) -> &[A11yNodeId] {
        self.get(id).map(|n| n.children.as_slice()).unwrap_or(&[])
    }

    // -----------------------------------------------------------------------
    // Focus & metadata mutators
    // -----------------------------------------------------------------------

    /// Moves keyboard focus to `id`, clearing `A11yState::FOCUSED` on any
    /// previously focused node. Returns `true` if `id` exists in the tree.
    pub fn set_focus(&mut self, id: A11yNodeId) -> bool {
        if !self.id_to_index.contains_key(&id) {
            return false;
        }
        if let Some(prev_id) = self.focused_id.take()
            && prev_id != id
            && let Some(prev) = self.get_mut(prev_id)
        {
            prev.state.remove(A11yState::FOCUSED);
        }
        if let Some(node) = self.get_mut(id) {
            node.state.insert(A11yState::FOCUSED);
        }
        self.focused_id = Some(id);
        true
    }

    /// Sets the textual value of an existing node, reusing its `String` buffer.
    pub fn set_value(&mut self, id: A11yNodeId, value: &str) -> bool {
        if let Some(node) = self.get_mut(id) {
            node.value.clear();
            node.value.push_str(value);
            true
        } else {
            false
        }
    }

    /// Sets the accessible description of an existing node, reusing its buffer.
    pub fn set_description(&mut self, id: A11yNodeId, description: &str) -> bool {
        if let Some(node) = self.get_mut(id) {
            node.description.clear();
            node.description.push_str(description);
            true
        } else {
            false
        }
    }

    /// Sets numeric range metadata on an existing node (sliders, progress bars).
    pub fn set_numeric_range(
        &mut self,
        id: A11yNodeId,
        value: f64,
        min: f64,
        max: f64,
        step: Option<f64>,
    ) -> bool {
        if let Some(node) = self.get_mut(id) {
            node.numeric_value = Some(value);
            node.numeric_min = Some(min);
            node.numeric_max = Some(max);
            node.numeric_step = step;
            true
        } else {
            false
        }
    }

    /// Replaces the state flags of an existing node, keeping `focused_id` in sync.
    pub fn set_state(&mut self, id: A11yNodeId, state: A11yState) -> bool {
        if !self.id_to_index.contains_key(&id) {
            return false;
        }
        let is_focused = state.contains(A11yState::FOCUSED);
        if is_focused {
            if let Some(prev_id) = self.focused_id
                && prev_id != id
                && let Some(prev) = self.get_mut(prev_id)
            {
                prev.state.remove(A11yState::FOCUSED);
            }
            self.focused_id = Some(id);
        } else if self.focused_id == Some(id) {
            self.focused_id = None;
        }
        if let Some(node) = self.get_mut(id) {
            node.state = state;
        }
        true
    }

    // -----------------------------------------------------------------------
    // Generic node & container operations
    // -----------------------------------------------------------------------

    /// Adds a leaf node under the current parent on `parent_stack`.
    pub fn add_node(
        &mut self,
        id: A11yNodeId,
        role: A11yRole,
        label: &str,
        bounds: A11yBounds,
        state: A11yState,
    ) -> A11yNodeId {
        let parent = self.current_parent();
        self.insert_node_raw(id, role, parent, bounds, label, state)
    }

    /// Adds a container node under the current parent and pushes it onto the
    /// parent stack so subsequent nodes become its children.
    pub fn push_container(
        &mut self,
        id: A11yNodeId,
        role: A11yRole,
        label: &str,
        bounds: A11yBounds,
        state: A11yState,
    ) -> A11yNodeId {
        let node_id = self.add_node(id, role, label, bounds, state);
        self.parent_stack.push(node_id);
        node_id
    }

    /// Pops the most recently pushed container from the parent stack.
    #[inline]
    pub fn pop_container(&mut self) -> Option<A11yNodeId> {
        self.parent_stack.pop()
    }

    // -----------------------------------------------------------------------
    // Typed Dear ImGui widget helpers
    // -----------------------------------------------------------------------

    /// Begins a window container node (`A11yRole::Window`).
    pub fn begin_window(
        &mut self,
        id: A11yNodeId,
        title: &str,
        bounds: A11yBounds,
        focused: bool,
    ) -> A11yNodeId {
        let state = if focused {
            A11yState::FOCUSED
        } else {
            A11yState::NONE
        };
        let node_id = self.push_container(id, A11yRole::Window, title, bounds, state);
        if self.root_id.is_none() {
            self.root_id = Some(node_id);
        }
        node_id
    }

    /// Ends the current window container.
    #[inline]
    pub fn end_window(&mut self) -> Option<A11yNodeId> {
        self.pop_container()
    }

    /// Adds a clickable button node (`A11yRole::Button`).
    pub fn add_button(
        &mut self,
        id: A11yNodeId,
        label: &str,
        bounds: A11yBounds,
        state: A11yState,
    ) -> A11yNodeId {
        self.add_node(id, A11yRole::Button, label, bounds, state)
    }

    /// Adds a checkbox node (`A11yRole::CheckBox`).
    pub fn add_checkbox(
        &mut self,
        id: A11yNodeId,
        label: &str,
        bounds: A11yBounds,
        checked: bool,
        mut state: A11yState,
    ) -> A11yNodeId {
        state.set(A11yState::CHECKED, checked);
        self.add_node(id, A11yRole::CheckBox, label, bounds, state)
    }

    /// Adds a numeric slider node (`A11yRole::Slider`) with range metadata and
    /// optional formatted textual value.
    #[allow(clippy::too_many_arguments)]
    pub fn add_slider(
        &mut self,
        id: A11yNodeId,
        label: &str,
        bounds: A11yBounds,
        value: f64,
        min: f64,
        max: f64,
        step: Option<f64>,
        formatted_value: &str,
        state: A11yState,
    ) -> A11yNodeId {
        let node_id = self.add_node(id, A11yRole::Slider, label, bounds, state);
        if let Some(node) = self.get_mut(node_id) {
            node.numeric_value = Some(value);
            node.numeric_min = Some(min);
            node.numeric_max = Some(max);
            node.numeric_step = step;
            node.value.clear();
            node.value.push_str(formatted_value);
        }
        node_id
    }

    /// Adds a single-line or multi-line text input node (`A11yRole::TextInput`
    /// or `A11yRole::MultilineTextInput`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_text_input(
        &mut self,
        id: A11yNodeId,
        label: &str,
        bounds: A11yBounds,
        text: &str,
        multiline: bool,
        read_only: bool,
        mut state: A11yState,
    ) -> A11yNodeId {
        state.set(A11yState::MULTILINE, multiline);
        state.set(A11yState::READ_ONLY, read_only);
        let role = if multiline {
            A11yRole::MultilineTextInput
        } else {
            A11yRole::TextInput
        };
        let node_id = self.add_node(id, role, label, bounds, state);
        if let Some(node) = self.get_mut(node_id) {
            node.value.clear();
            node.value.push_str(text);
        }
        node_id
    }

    /// Begins a tab bar container (`A11yRole::TabList`).
    pub fn begin_tab_bar(
        &mut self,
        id: A11yNodeId,
        label: &str,
        bounds: A11yBounds,
        state: A11yState,
    ) -> A11yNodeId {
        self.push_container(id, A11yRole::TabList, label, bounds, state)
    }

    /// Ends the current tab bar container.
    #[inline]
    pub fn end_tab_bar(&mut self) -> Option<A11yNodeId> {
        self.pop_container()
    }

    /// Adds a tab item node (`A11yRole::Tab`).
    pub fn add_tab(
        &mut self,
        id: A11yNodeId,
        label: &str,
        bounds: A11yBounds,
        selected: bool,
        mut state: A11yState,
    ) -> A11yNodeId {
        state.set(A11yState::SELECTED, selected);
        self.add_node(id, A11yRole::Tab, label, bounds, state)
    }

    /// Begins a table container (`A11yRole::Table`) with row/column counts.
    pub fn begin_table(
        &mut self,
        id: A11yNodeId,
        label: &str,
        bounds: A11yBounds,
        row_count: u32,
        col_count: u32,
        state: A11yState,
    ) -> A11yNodeId {
        let node_id = self.push_container(id, A11yRole::Table, label, bounds, state);
        if let Some(node) = self.get_mut(node_id) {
            node.row_count = Some(row_count);
            node.col_count = Some(col_count);
        }
        node_id
    }

    /// Ends the current table container.
    #[inline]
    pub fn end_table(&mut self) -> Option<A11yNodeId> {
        self.pop_container()
    }

    /// Begins a table row container (`A11yRole::Row`).
    pub fn begin_table_row(
        &mut self,
        id: A11yNodeId,
        row_index: u32,
        bounds: A11yBounds,
        state: A11yState,
    ) -> A11yNodeId {
        let node_id = self.push_container(id, A11yRole::Row, "", bounds, state);
        if let Some(node) = self.get_mut(node_id) {
            node.row_index = Some(row_index);
        }
        node_id
    }

    /// Ends the current table row container.
    #[inline]
    pub fn end_table_row(&mut self) -> Option<A11yNodeId> {
        self.pop_container()
    }

    /// Adds a table column header node (`A11yRole::ColumnHeader`).
    pub fn add_table_header(
        &mut self,
        id: A11yNodeId,
        col_index: u32,
        label: &str,
        bounds: A11yBounds,
        state: A11yState,
    ) -> A11yNodeId {
        let node_id = self.add_node(id, A11yRole::ColumnHeader, label, bounds, state);
        if let Some(node) = self.get_mut(node_id) {
            node.col_index = Some(col_index);
        }
        node_id
    }

    /// Adds a table cell node (`A11yRole::Cell`) with row/column indices and value.
    #[allow(clippy::too_many_arguments)]
    pub fn add_table_cell(
        &mut self,
        id: A11yNodeId,
        row_index: u32,
        col_index: u32,
        label: &str,
        value: &str,
        bounds: A11yBounds,
        state: A11yState,
    ) -> A11yNodeId {
        let node_id = self.add_node(id, A11yRole::Cell, label, bounds, state);
        if let Some(node) = self.get_mut(node_id) {
            node.row_index = Some(row_index);
            node.col_index = Some(col_index);
            node.value.clear();
            node.value.push_str(value);
        }
        node_id
    }

    // -----------------------------------------------------------------------
    // Validation
    // -----------------------------------------------------------------------

    /// Verifies structural invariants of the snapshot tree:
    /// - If non-empty, `root_id` points to an existing node.
    /// - Every child ID exists and has its `parent` pointing back to its parent.
    /// - No parent lists the same child ID twice.
    /// - If `focused_id` is set, it points to an existing node with `FOCUSED`.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.nodes.is_empty() {
            let root = self.root_id.ok_or("non-empty tree missing root_id")?;
            if !self.id_to_index.contains_key(&root) {
                return Err("root_id does not exist in tree");
            }
        }

        for node in &self.nodes {
            if !node.id.is_valid() {
                return Err("node has invalid zero ID");
            }
            if let Some(parent_id) = node.parent {
                let parent = self.get(parent_id).ok_or("node parent does not exist")?;
                if !parent.children.contains(&node.id) {
                    return Err("parent missing back-link to child");
                }
            }
            for (i, &child_id) in node.children.iter().enumerate() {
                let child = self.get(child_id).ok_or("child node does not exist")?;
                if child.parent != Some(node.id) {
                    return Err("child parent pointer mismatch");
                }
                if node.children[i + 1..].contains(&child_id) {
                    return Err("duplicate child ID in parent");
                }
            }
        }

        if let Some(focus_id) = self.focused_id {
            let node = self.get(focus_id).ok_or("focused_id does not exist")?;
            if !node.is_focused() {
                return Err("focused_id node missing FOCUSED state flag");
            }
        }

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn insert_node_raw(
        &mut self,
        id: A11yNodeId,
        role: A11yRole,
        parent: Option<A11yNodeId>,
        bounds: A11yBounds,
        label: &str,
        state: A11yState,
    ) -> A11yNodeId {
        let resolved_id = if id.is_valid() { id } else { self.next_id() };

        // If this ID was already emitted in the current frame, update in place
        // without creating duplicate parent-child links.
        if let Some(&existing_idx) = self.id_to_index.get(&resolved_id) {
            let existing = &mut self.nodes[existing_idx];
            existing.role = role;
            existing.bounds = bounds;
            existing.label.clear();
            existing.label.push_str(label);
            existing.state = state;
            if state.contains(A11yState::FOCUSED) {
                self.sync_focus(resolved_id);
            } else if self.focused_id == Some(resolved_id) {
                self.focused_id = None;
            }
            return resolved_id;
        }

        let mut node = self.pool.pop().unwrap_or_default();
        node.id = resolved_id;
        node.role = role;
        node.parent = parent;
        node.bounds = bounds;
        node.label.push_str(label);
        node.state = state;

        let idx = self.nodes.len();
        self.nodes.push(node);
        self.id_to_index.insert(resolved_id, idx);

        if let Some(parent_id) = parent
            && let Some(&parent_idx) = self.id_to_index.get(&parent_id)
        {
            self.nodes[parent_idx].children.push(resolved_id);
        }

        if self.root_id.is_none() && parent.is_none() {
            self.root_id = Some(resolved_id);
        }

        if state.contains(A11yState::FOCUSED) {
            self.sync_focus(resolved_id);
        }

        resolved_id
    }

    fn sync_focus(&mut self, new_focus: A11yNodeId) {
        if let Some(prev_id) = self.focused_id
            && prev_id != new_focus
            && let Some(&prev_idx) = self.id_to_index.get(&prev_id)
        {
            self.nodes[prev_idx].state.remove(A11yState::FOCUSED);
        }
        self.focused_id = Some(new_focus);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sample_frame(builder: &mut A11yTreeBuilder) {
        builder.begin_frame("Viewport", A11yBounds::from_pos_size([0.0, 0.0], [1280.0, 720.0]));

        let win_id = builder.begin_window(
            A11yNodeId::from_u32(100),
            "Settings",
            A11yBounds::from_pos_size([10.0, 20.0], [400.0, 500.0]),
            true,
        );
        assert_eq!(win_id, A11yNodeId::from_u32(100));

        builder.add_button(
            A11yNodeId::from_u32(101),
            "Apply",
            A11yBounds::from_pos_size([20.0, 50.0], [80.0, 24.0]),
            A11yState::HOVERED,
        );

        builder.add_checkbox(
            A11yNodeId::from_u32(102),
            "Enable VSync",
            A11yBounds::from_pos_size([20.0, 80.0], [140.0, 20.0]),
            true,
            A11yState::NONE,
        );

        builder.add_slider(
            A11yNodeId::from_u32(103),
            "Volume",
            A11yBounds::from_pos_size([20.0, 110.0], [200.0, 20.0]),
            0.75,
            0.0,
            1.0,
            Some(0.01),
            "75%",
            A11yState::ACTIVE,
        );

        builder.add_text_input(
            A11yNodeId::from_u32(104),
            "Username",
            A11yBounds::from_pos_size([20.0, 140.0], [200.0, 24.0]),
            "v3nn7",
            false,
            false,
            A11yState::FOCUSED,
        );

        builder.begin_tab_bar(
            A11yNodeId::from_u32(110),
            "MainTabs",
            A11yBounds::from_pos_size([20.0, 180.0], [360.0, 24.0]),
            A11yState::NONE,
        );
        builder.add_tab(
            A11yNodeId::from_u32(111),
            "General",
            A11yBounds::from_pos_size([20.0, 180.0], [90.0, 24.0]),
            true,
            A11yState::NONE,
        );
        builder.add_tab(
            A11yNodeId::from_u32(112),
            "Audio",
            A11yBounds::from_pos_size([112.0, 180.0], [90.0, 24.0]),
            false,
            A11yState::NONE,
        );
        builder.end_tab_bar();

        builder.begin_table(
            A11yNodeId::from_u32(120),
            "KeyBindings",
            A11yBounds::from_pos_size([20.0, 220.0], [360.0, 120.0]),
            2,
            2,
            A11yState::NONE,
        );
        builder.begin_table_row(
            A11yNodeId::from_u32(121),
            0,
            A11yBounds::from_pos_size([20.0, 220.0], [360.0, 24.0]),
            A11yState::NONE,
        );
        builder.add_table_header(
            A11yNodeId::from_u32(122),
            0,
            "Action",
            A11yBounds::from_pos_size([20.0, 220.0], [180.0, 24.0]),
            A11yState::NONE,
        );
        builder.add_table_header(
            A11yNodeId::from_u32(123),
            1,
            "Key",
            A11yBounds::from_pos_size([200.0, 220.0], [180.0, 24.0]),
            A11yState::NONE,
        );
        builder.end_table_row();
        builder.begin_table_row(
            A11yNodeId::from_u32(124),
            1,
            A11yBounds::from_pos_size([20.0, 244.0], [360.0, 24.0]),
            A11yState::NONE,
        );
        builder.add_table_cell(
            A11yNodeId::from_u32(125),
            1,
            0,
            "Action",
            "Save",
            A11yBounds::from_pos_size([20.0, 244.0], [180.0, 24.0]),
            A11yState::NONE,
        );
        builder.add_table_cell(
            A11yNodeId::from_u32(126),
            1,
            1,
            "Key",
            "Ctrl+S",
            A11yBounds::from_pos_size([200.0, 244.0], [180.0, 24.0]),
            A11yState::NONE,
        );
        builder.end_table_row();
        builder.end_table();

        builder.end_window();
        builder.end_frame();
    }

    #[test]
    fn builds_complete_widget_hierarchy_and_validates() {
        let mut builder = A11yTreeBuilder::with_capacity(32);
        build_sample_frame(&mut builder);

        assert_eq!(builder.validate(), Ok(()));
        assert_eq!(builder.frame_index(), 1);
        assert_eq!(builder.len(), 16);
        assert_eq!(builder.parent_stack_depth(), 0);

        let root = builder.root().unwrap();
        assert_eq!(root.role, A11yRole::Window);
        assert_eq!(root.label, "Viewport");
        assert_eq!(root.children, [A11yNodeId::from_u32(100)]);

        let win = builder.get(A11yNodeId::from_u32(100)).unwrap();
        assert_eq!(win.label, "Settings");
        assert_eq!(win.parent, Some(A11yNodeId::ROOT));
        assert_eq!(win.children.len(), 6);
        // Focus moved from window to the text input.
        assert!(!win.is_focused());

        let btn = builder.get(A11yNodeId::from_u32(101)).unwrap();
        assert_eq!(btn.role, A11yRole::Button);
        assert_eq!(btn.label, "Apply");
        assert!(btn.state.contains(A11yState::HOVERED));
        assert_eq!(btn.bounds.width(), 80.0);
        assert_eq!(btn.bounds.height(), 24.0);

        let cb = builder.get(A11yNodeId::from_u32(102)).unwrap();
        assert_eq!(cb.role, A11yRole::CheckBox);
        assert!(cb.is_checked());

        let slider = builder.get(A11yNodeId::from_u32(103)).unwrap();
        assert_eq!(slider.role, A11yRole::Slider);
        assert_eq!(slider.value, "75%");
        assert_eq!(slider.numeric_value, Some(0.75));
        assert_eq!(slider.numeric_min, Some(0.0));
        assert_eq!(slider.numeric_max, Some(1.0));
        assert_eq!(slider.numeric_step, Some(0.01));

        let input = builder.get(A11yNodeId::from_u32(104)).unwrap();
        assert_eq!(input.role, A11yRole::TextInput);
        assert_eq!(input.value, "v3nn7");
        assert!(input.is_focused());
        assert_eq!(builder.focused_id(), Some(input.id));

        let tab_bar = builder.get(A11yNodeId::from_u32(110)).unwrap();
        assert_eq!(tab_bar.role, A11yRole::TabList);
        assert_eq!(tab_bar.children.len(), 2);
        assert!(builder.get(A11yNodeId::from_u32(111)).unwrap().is_selected());
        assert!(!builder.get(A11yNodeId::from_u32(112)).unwrap().is_selected());

        let table = builder.get(A11yNodeId::from_u32(120)).unwrap();
        assert_eq!(table.role, A11yRole::Table);
        assert_eq!(table.row_count, Some(2));
        assert_eq!(table.col_count, Some(2));
        assert_eq!(table.children.len(), 2);

        let cell = builder.get(A11yNodeId::from_u32(126)).unwrap();
        assert_eq!(cell.role, A11yRole::Cell);
        assert_eq!(cell.row_index, Some(1));
        assert_eq!(cell.col_index, Some(1));
        assert_eq!(cell.value, "Ctrl+S");
    }

    #[test]
    fn clear_reuses_buffers_and_preserves_capacities() {
        let mut builder = A11yTreeBuilder::new();
        build_sample_frame(&mut builder);
        let nodes_cap_1 = builder.nodes.capacity();
        let node_count = builder.len();

        builder.clear();
        assert!(builder.is_empty());
        assert_eq!(builder.root_id(), None);
        assert_eq!(builder.focused_id(), None);
        assert_eq!(builder.pooled_count(), node_count);
        assert_eq!(builder.nodes.capacity(), nodes_cap_1);

        // Record capacities of the recycled pool entries.
        let pool_label_caps: Vec<usize> = builder.pool.iter().map(|n| n.label.capacity()).collect();
        let pool_value_caps: Vec<usize> = builder.pool.iter().map(|n| n.value.capacity()).collect();
        let pool_child_caps: Vec<usize> =
            builder.pool.iter().map(|n| n.children.capacity()).collect();

        // Rebuild the same frame; pool must be fully drained without shrinking capacities.
        build_sample_frame(&mut builder);
        assert_eq!(builder.validate(), Ok(()));
        assert_eq!(builder.len(), node_count);
        assert_eq!(builder.pooled_count(), 0);
        assert_eq!(builder.nodes.capacity(), nodes_cap_1);
        assert!(pool_label_caps.iter().zip(builder.nodes.iter().rev()).all(|(&cap, n)| n.label.capacity() >= cap));
        assert!(pool_value_caps.iter().zip(builder.nodes.iter().rev()).all(|(&cap, n)| n.value.capacity() >= cap));
        assert!(pool_child_caps.iter().zip(builder.nodes.iter().rev()).all(|(&cap, n)| n.children.capacity() >= cap));
    }

    #[test]
    fn focus_switching_and_duplicate_id_update() {
        let mut builder = A11yTreeBuilder::new();
        builder.begin_frame("Root", A11yBounds::from_pos_size([0.0, 0.0], [800.0, 600.0]));

        let a = builder.add_button(
            A11yNodeId::from_u32(10),
            "First",
            A11yBounds::from_pos_size([0.0, 0.0], [50.0, 20.0]),
            A11yState::FOCUSED,
        );
        let b = builder.add_button(
            A11yNodeId::from_u32(20),
            "Second",
            A11yBounds::from_pos_size([60.0, 0.0], [50.0, 20.0]),
            A11yState::NONE,
        );
        assert_eq!(builder.focused_id(), Some(a));

        assert!(builder.set_focus(b));
        assert_eq!(builder.focused_id(), Some(b));
        assert!(!builder.get(a).unwrap().is_focused());
        assert!(builder.get(b).unwrap().is_focused());

        // Re-emitting an existing ID updates in place without duplicating children.
        builder.add_button(
            b,
            "Second Updated",
            A11yBounds::from_pos_size([60.0, 0.0], [90.0, 20.0]),
            A11yState::FOCUSED | A11yState::DISABLED,
        );
        assert_eq!(builder.len(), 3);
        assert_eq!(builder.children_of(A11yNodeId::ROOT).len(), 2);
        let updated = builder.get(b).unwrap();
        assert_eq!(updated.label, "Second Updated");
        assert!(updated.is_disabled());
        assert_eq!(builder.validate(), Ok(()));
    }

    #[test]
    fn multiline_text_input_and_synthetic_ids() {
        let mut builder = A11yTreeBuilder::new();
        builder.begin_frame("Root", A11yBounds::EMPTY);

        let id = builder.add_text_input(
            A11yNodeId::NONE,
            "Notes",
            A11yBounds::from_pos_size([0.0, 0.0], [200.0, 100.0]),
            "line 1\nline 2",
            true,
            true,
            A11yState::NONE,
        );
        assert!(id.is_valid());
        let node = builder.get(id).unwrap();
        assert_eq!(node.role, A11yRole::MultilineTextInput);
        assert_eq!(node.role.as_str(), "multilineTextInput");
        assert!(node.state.contains(A11yState::MULTILINE));
        assert!(node.state.contains(A11yState::READ_ONLY));
        assert_eq!(node.value, "line 1\nline 2");
        assert_eq!(builder.validate(), Ok(()));
    }
}
