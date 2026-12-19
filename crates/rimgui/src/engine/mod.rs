// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Game-engine UI toolkit & editor widget modules built on pure core `rimgui`.
//!
//! Zero external dependencies, zero unsafe, zero per-frame heap allocations
//! after warmup.

pub mod anchoring;
pub mod animation;
pub mod asset_browser;
pub mod camera_controller;
pub mod command_palette;
pub mod dock_layout;
pub mod drag_drop_editor;
pub mod font_stack;
pub mod gizmo_math;
pub mod hud_overlay;
pub mod icon_gen;
pub mod image_widgets;
pub mod ini_persistence;
pub mod inspector;
pub mod node_graph;
pub mod profiler_panel;
pub mod scene_hierarchy;
pub mod shortcut_bar;
pub mod theme_presets;
pub mod timeline;
pub mod toolbar;
pub mod undo_stack;
pub mod viewport_manager;
