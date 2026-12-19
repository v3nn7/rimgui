// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure-core game-engine Inspector panel model and renderer.

use core::fmt::Write as _;

use crate::context::Context;
use crate::types::{StackFmt, im_col32};
use crate::widgets::{
    button, checkbox, collapsing_header_ex, color_edit4, drag_float, drag_float3, drag_int,
    input_text, separator, text_colored, text_disabled,
};

const MAX_NAME_LEN: usize = 128;
const MAX_ASSET_LEN: usize = 128;
const DIRTY_INDICATOR_COL: u32 = im_col32(255, 196, 64, 255);

/// Editable typed field belonging to an [`InspectorComponent`].
#[derive(Clone, Debug, PartialEq)]
pub enum InspectorField {
    Bool {
        label: String,
        value: bool,
    },
    Int {
        label: String,
        value: i32,
        speed: f32,
        min: i32,
        max: i32,
    },
    Float {
        label: String,
        value: f32,
        speed: f32,
        min: f32,
        max: f32,
    },
    Vec3 {
        label: String,
        value: [f32; 3],
        speed: f32,
        min: f32,
        max: f32,
    },
    ColorRgba {
        label: String,
        value: [f32; 4],
    },
    AssetSlot {
        label: String,
        asset_type: String,
        value: String,
    },
    Text {
        label: String,
        value: String,
        max_len: usize,
    },
}

impl InspectorField {
    #[inline]
    pub fn bool(label: impl Into<String>, value: bool) -> Self {
        Self::Bool {
            label: label.into(),
            value,
        }
    }

    #[inline]
    pub fn int(label: impl Into<String>, value: i32, min: i32, max: i32) -> Self {
        Self::Int {
            label: label.into(),
            value,
            speed: 1.0,
            min,
            max,
        }
    }

    #[inline]
    pub fn float(
        label: impl Into<String>,
        value: f32,
        speed: f32,
        min: f32,
        max: f32,
    ) -> Self {
        Self::Float {
            label: label.into(),
            value,
            speed,
            min,
            max,
        }
    }

    #[inline]
    pub fn vec3(
        label: impl Into<String>,
        value: [f32; 3],
        speed: f32,
        min: f32,
        max: f32,
    ) -> Self {
        Self::Vec3 {
            label: label.into(),
            value,
            speed,
            min,
            max,
        }
    }

    #[inline]
    pub fn color_rgba(label: impl Into<String>, value: [f32; 4]) -> Self {
        Self::ColorRgba {
            label: label.into(),
            value,
        }
    }

    #[inline]
    pub fn asset_slot(
        label: impl Into<String>,
        asset_type: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        Self::AssetSlot {
            label: label.into(),
            asset_type: asset_type.into(),
            value: value.into(),
        }
    }

    #[inline]
    pub fn text(label: impl Into<String>, value: impl Into<String>, max_len: usize) -> Self {
        Self::Text {
            label: label.into(),
            value: value.into(),
            max_len,
        }
    }

    /// Returns the display label for this field.
    pub fn label(&self) -> &str {
        match self {
            Self::Bool { label, .. }
            | Self::Int { label, .. }
            | Self::Float { label, .. }
            | Self::Vec3 { label, .. }
            | Self::ColorRgba { label, .. }
            | Self::AssetSlot { label, .. }
            | Self::Text { label, .. } => label,
        }
    }
}

/// Collapsible component section rendered inside the inspector panel.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectorComponent {
    pub name: String,
    pub enabled: bool,
    pub default_open: bool,
    pub fields: Vec<InspectorField>,
}

impl InspectorComponent {
    pub fn new(name: impl Into<String>, default_open: bool, fields: Vec<InspectorField>) -> Self {
        Self {
            name: name.into(),
            enabled: true,
            default_open,
            fields,
        }
    }

    #[inline]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    #[inline]
    pub fn push_field(&mut self, field: InspectorField) {
        self.fields.push(field);
    }

    pub fn field(&self, label: &str) -> Option<&InspectorField> {
        self.fields.iter().find(|f| f.label() == label)
    }

    pub fn field_mut(&mut self, label: &str) -> Option<&mut InspectorField> {
        self.fields.iter_mut().find(|f| f.label() == label)
    }
}

/// Persistent editor state for the selected entity's inspector panel.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectorState {
    pub selected_entity_name: String,
    pub position: [f32; 3],
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
    pub tint_rgba: [f32; 4],
    pub assigned_material: String,
    pub assigned_shader: String,
    pub cast_shadows: bool,
    pub is_dirty: bool,
    pub components: Vec<InspectorComponent>,
}

impl Default for InspectorState {
    fn default() -> Self {
        Self::new()
    }
}

impl InspectorState {
    /// Creates a clean default inspector state for an identity-scaled entity.
    pub fn new() -> Self {
        Self {
            selected_entity_name: String::from("Hero Cube"),
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            tint_rgba: [1.0, 1.0, 1.0, 1.0],
            assigned_material: String::from("StandardPBR"),
            assigned_shader: String::from("pbr_lit.wgsl"),
            cast_shadows: true,
            is_dirty: false,
            components: Vec::new(),
        }
    }

    /// Creates a pre-populated inspector state demonstrating every [`InspectorField`] variant.
    pub fn new_sample() -> Self {
        let mut state = Self::new();
        state.position = [0.0, 0.5, 0.0];
        state.tint_rgba = [0.85, 0.90, 1.0, 1.0];
        state.components.push(InspectorComponent::new(
            "Surface",
            true,
            vec![
                InspectorField::bool("Double Sided", false),
                InspectorField::int("Render Layer", 0, 0, 31),
                InspectorField::float("Roughness", 0.45, 0.01, 0.0, 1.0),
                InspectorField::color_rgba("Emission", [0.0, 0.0, 0.0, 1.0]),
                InspectorField::asset_slot("Albedo Map", "Texture", "textures/hero_albedo.png"),
            ],
        ));
        state.components.push(InspectorComponent::new(
            "Physics Body",
            false,
            vec![
                InspectorField::bool("Simulate", true),
                InspectorField::float("Mass", 2.5, 0.1, 0.01, 1000.0),
                InspectorField::vec3("Velocity", [0.0, 0.0, 0.0], 0.05, -100.0, 100.0),
                InspectorField::text("Tag", "dynamic", 64),
            ],
        ));
        state
    }

    /// Replaces core entity properties and clears the dirty flag.
    pub fn set_entity(
        &mut self,
        name: impl Into<String>,
        position: [f32; 3],
        rotation: [f32; 3],
        scale: [f32; 3],
        tint_rgba: [f32; 4],
    ) {
        self.selected_entity_name = name.into();
        self.position = position;
        self.rotation = rotation;
        self.scale = scale;
        self.tint_rgba = tint_rgba;
        self.is_dirty = false;
    }

    /// Appends a custom component section to the inspector.
    #[inline]
    pub fn add_component(&mut self, component: InspectorComponent) {
        self.components.push(component);
    }

    /// Resets position, rotation, and scale to the identity transform and marks dirty.
    pub fn reset_transform(&mut self) {
        self.position = [0.0, 0.0, 0.0];
        self.rotation = [0.0, 0.0, 0.0];
        self.scale = [1.0, 1.0, 1.0];
        self.is_dirty = true;
    }

    /// Resets tint, material/shader assignments, and shadow casting, marking dirty.
    pub fn reset_material(&mut self) {
        self.tint_rgba = [1.0, 1.0, 1.0, 1.0];
        self.assigned_material.clear();
        self.assigned_shader.clear();
        self.cast_shadows = true;
        self.is_dirty = true;
    }

    /// Restores the inspector state to [`Self::new`] defaults with `is_dirty = false`.
    pub fn reset_to_defaults(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub fn mark_dirty(&mut self) {
        self.is_dirty = true;
    }

    #[inline]
    pub fn clear_dirty(&mut self) {
        self.is_dirty = false;
    }
}

/// Renders a single [`InspectorField`] and returns `true` if its value was edited.
pub fn draw_inspector_field(ctx: &mut Context, field: &mut InspectorField) -> bool {
    match field {
        InspectorField::Bool { label, value } => checkbox(ctx, label, value),
        InspectorField::Int {
            label,
            value,
            speed,
            min,
            max,
        } => drag_int(ctx, label, value, *speed, *min, *max),
        InspectorField::Float {
            label,
            value,
            speed,
            min,
            max,
        } => drag_float(ctx, label, value, *speed, *min, *max),
        InspectorField::Vec3 {
            label,
            value,
            speed,
            min,
            max,
        } => drag_float3(ctx, label, value, *speed, *min, *max),
        InspectorField::ColorRgba { label, value } => color_edit4(ctx, label, value),
        InspectorField::AssetSlot {
            label,
            asset_type,
            value,
        } => {
            let mut changed = input_text(ctx, label, value, MAX_ASSET_LEN);
            let mut badge = StackFmt::<64>::new();
            let _ = write!(&mut badge, "[{}]", asset_type);
            text_disabled(ctx, badge.as_str());
            if !value.is_empty() {
                ctx.same_line();
                if button(ctx, "Clear") {
                    value.clear();
                    changed = true;
                }
            }
            changed
        }
        InspectorField::Text {
            label,
            value,
            max_len,
        } => input_text(ctx, label, value, *max_len),
    }
}

/// Draws the entity inspector panel inside the current window.
///
/// Returns `true` if any property or component field was modified during this
/// frame. When edits occur, `state.is_dirty` is automatically set to `true`.
pub fn draw_inspector_panel(ctx: &mut Context, state: &mut InspectorState) -> bool {
    let mut changed = false;

    text_disabled(ctx, "Selected Entity");
    if input_text(ctx, "Entity Name", &mut state.selected_entity_name, MAX_NAME_LEN) {
        changed = true;
    }
    if state.selected_entity_name.is_empty() {
        text_disabled(ctx, "(unnamed)");
    }

    if state.is_dirty || changed {
        text_colored(ctx, DIRTY_INDICATOR_COL, "Status: Modified");
    } else {
        text_disabled(ctx, "Status: Clean");
    }

    separator(ctx);

    if collapsing_header_ex(ctx, "Transform", true) {
        if drag_float3(ctx, "Position", &mut state.position, 0.05, 0.0, 0.0) {
            changed = true;
        }
        if drag_float3(ctx, "Rotation", &mut state.rotation, 0.5, -360.0, 360.0) {
            changed = true;
        }
        if drag_float3(ctx, "Scale", &mut state.scale, 0.01, 0.001, 100.0) {
            changed = true;
        }
        if button(ctx, "Reset Transform") {
            state.reset_transform();
            changed = true;
        }
    }

    separator(ctx);

    if collapsing_header_ex(ctx, "Material & Shading", true) {
        if color_edit4(ctx, "Tint", &mut state.tint_rgba) {
            changed = true;
        }
        if input_text(ctx, "Material", &mut state.assigned_material, MAX_ASSET_LEN) {
            changed = true;
        }
        if input_text(ctx, "Shader", &mut state.assigned_shader, MAX_ASSET_LEN) {
            changed = true;
        }
        if checkbox(ctx, "Cast Shadows", &mut state.cast_shadows) {
            changed = true;
        }
        if button(ctx, "Reset Material") {
            state.reset_material();
            changed = true;
        }
    }

    for (comp_idx, comp) in state.components.iter_mut().enumerate() {
        separator(ctx);
        ctx.push_id_int(comp_idx as i32);
        if collapsing_header_ex(ctx, comp.name.as_str(), comp.default_open) {
            if checkbox(ctx, "Enabled", &mut comp.enabled) {
                changed = true;
            }
            ctx.begin_disabled(!comp.enabled);
            for (field_idx, field) in comp.fields.iter_mut().enumerate() {
                ctx.push_id_int(field_idx as i32);
                if draw_inspector_field(ctx, field) {
                    changed = true;
                }
                ctx.pop_id();
            }
            ctx.end_disabled();
        }
        ctx.pop_id();
    }

    if changed {
        state.is_dirty = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, Key, Vec2};

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn default_and_new_state_is_clean() {
        let state = InspectorState::default();
        assert_eq!(state, InspectorState::new());
        assert_eq!(state.selected_entity_name, "Hero Cube");
        assert_eq!(state.position, [0.0, 0.0, 0.0]);
        assert_eq!(state.rotation, [0.0, 0.0, 0.0]);
        assert_eq!(state.scale, [1.0, 1.0, 1.0]);
        assert_eq!(state.tint_rgba, [1.0, 1.0, 1.0, 1.0]);
        assert!(state.cast_shadows);
        assert!(!state.is_dirty);
        assert!(state.components.is_empty());
    }

    #[test]
    fn reset_transform_and_material_mark_dirty() {
        let mut state = InspectorState::new();
        state.position = [3.0, -2.0, 5.5];
        state.rotation = [15.0, 45.0, 90.0];
        state.scale = [2.0, 0.5, 4.0];

        state.reset_transform();
        assert!(state.is_dirty);
        assert_eq!(state.position, [0.0, 0.0, 0.0]);
        assert_eq!(state.rotation, [0.0, 0.0, 0.0]);
        assert_eq!(state.scale, [1.0, 1.0, 1.0]);

        state.clear_dirty();
        assert!(!state.is_dirty);

        state.tint_rgba = [0.2, 0.4, 0.6, 0.8];
        state.cast_shadows = false;
        state.reset_material();
        assert!(state.is_dirty);
        assert_eq!(state.tint_rgba, [1.0, 1.0, 1.0, 1.0]);
        assert!(state.assigned_material.is_empty());
        assert!(state.assigned_shader.is_empty());
        assert!(state.cast_shadows);

        state.reset_to_defaults();
        assert!(!state.is_dirty);
        assert_eq!(state.assigned_material, "StandardPBR");
        assert_eq!(state.assigned_shader, "pbr_lit.wgsl");
    }

    #[test]
    fn set_entity_clears_dirty_and_updates_core_fields() {
        let mut state = InspectorState::new();
        state.mark_dirty();
        state.set_entity(
            "Sun Light",
            [10.0, 20.0, 30.0],
            [-45.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.95, 0.85, 1.0],
        );
        assert!(!state.is_dirty);
        assert_eq!(state.selected_entity_name, "Sun Light");
        assert!(approx_eq(state.position[1], 20.0));
        assert!(approx_eq(state.rotation[0], -45.0));
        assert!(approx_eq(state.tint_rgba[2], 0.85));
    }

    #[test]
    fn component_and_field_variants_roundtrip() {
        let mut comp = InspectorComponent::new(
            "Custom",
            true,
            vec![
                InspectorField::bool("Flag", true),
                InspectorField::int("Layer", 2, 0, 10),
                InspectorField::float("Speed", 1.5, 0.1, 0.0, 10.0),
                InspectorField::vec3("Offset", [1.0, 2.0, 3.0], 0.05, -5.0, 5.0),
                InspectorField::color_rgba("Color", [0.1, 0.2, 0.3, 1.0]),
                InspectorField::asset_slot("Mesh", "Mesh", "meshes/cube.glb"),
                InspectorField::text("Note", "hello", 32),
            ],
        )
        .with_enabled(false);

        assert!(!comp.enabled);
        assert_eq!(comp.fields.len(), 7);
        assert_eq!(comp.field("Mesh").map(InspectorField::label), Some("Mesh"));
        assert!(comp.field("Missing").is_none());

        if let Some(InspectorField::Float { value, .. }) = comp.field_mut("Speed") {
            *value = 3.25;
        } else {
            panic!("expected Float field");
        }
        assert_eq!(
            comp.field("Speed"),
            Some(&InspectorField::float("Speed", 3.25, 0.1, 0.0, 10.0))
        );

        comp.push_field(InspectorField::bool("Extra", false));
        assert_eq!(comp.fields.len(), 8);
    }

    #[test]
    fn draw_inspector_panel_renders_sample_without_mutation() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 720.0);
        let mut state = InspectorState::new_sample();

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 680.0), Cond::ALWAYS);
        ctx.begin("Inspector");
        let changed = draw_inspector_panel(&mut ctx, &mut state);
        ctx.end();
        ctx.end_frame();

        assert!(!changed);
        assert!(!state.is_dirty);
        assert!(ctx.draw_lists.iter().any(|dl| !dl.vtx_buffer.is_empty()));
    }

    #[test]
    fn draw_inspector_panel_editing_entity_name_sets_dirty() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 720.0);
        let mut state = InspectorState::new();

        // Warm up window focus.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 680.0), Cond::ALWAYS);
        ctx.begin("Inspector");
        assert!(!draw_inspector_panel(&mut ctx, &mut state));
        ctx.end();
        ctx.end_frame();

        // Tab focuses the first interactive item: Entity Name input_text.
        ctx.add_key_event(Key::Tab, true);
        ctx.new_frame();
        ctx.begin("Inspector");
        assert!(!draw_inspector_panel(&mut ctx, &mut state));
        ctx.end();
        ctx.end_frame();

        // Enter activates Entity Name and selects all text.
        ctx.add_key_event(Key::Tab, false);
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        ctx.begin("Inspector");
        assert!(!draw_inspector_panel(&mut ctx, &mut state));
        ctx.end();
        ctx.end_frame();

        // Typing replaces selection, returns true, and marks state dirty.
        ctx.add_key_event(Key::Enter, false);
        ctx.add_input_character('X');
        ctx.new_frame();
        ctx.begin("Inspector");
        let changed = draw_inspector_panel(&mut ctx, &mut state);
        ctx.end();
        ctx.end_frame();

        assert!(changed);
        assert!(state.is_dirty);
        assert_eq!(state.selected_entity_name, "X");
    }
}
