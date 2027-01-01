// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Interactive 3D Game-Engine Editor demo showcasing all 9 RimGui UI features:
//! 1. Docking (`EditorDockLayout`) around a central 3D viewport
//! 2. Drag & Drop (`DragDropContext` + typed entity/asset payloads)
//! 3. INI layout persistence (`IniPersistence` + atomic `rimgui.ini`)
//! 4. Render-to-texture 3D viewport (`OffscreenViewport` displayed via `image`)
//! 5. Multi-viewport OS window detaching (`ViewportManager`)
//! 6. Procedural SDF icon atlas (`image` / `image_button`)
//! 7. Resolution anchoring & non-compounding DPI/UI scaling (`Anchor`, `DpiScaler`)
//! 8. Multi-size shared TTF atlas (`MultiFontRegistry` with Polish diacritics)
//! 9. Frame-rate-independent animations (`animate_float`, `ThemeAnimator`, `ToastQueue`)

use std::fmt::Write as _;

use rimgui::engine::anchoring::{Anchor, anchor_point};
use rimgui::engine::animation::animate_float;
use rimgui::engine::asset_browser::{AssetBrowserState, AssetKind, draw_asset_browser};
use rimgui::engine::camera_controller::OrbitCamera;
use rimgui::engine::dock_layout::{EditorDockLayout, EditorPanelNames, EditorSplitRatios};
use rimgui::engine::drag_drop_editor::{accept_asset_drop, begin_asset_drag_source};
use rimgui::engine::font_stack::{FontSlotId, MultiFontRegistry};
use rimgui::engine::gizmo_math::{Mat4, Vec3, project_to_viewport};
use rimgui::engine::hud_overlay::{ToastLevel, ToastQueue, draw_fps_badge, draw_stat_bar};
use rimgui::engine::icon_gen::{EditorIcon, IconAtlas, generate_editor_icon_atlas};
use rimgui::engine::image_widgets::{image, image_button_ex};
use rimgui::engine::ini_persistence::IniPersistence;
use rimgui::engine::inspector::{InspectorState, draw_inspector_panel};
use rimgui::engine::profiler_panel::{FrameSample, ProfilerState, draw_profiler_panel};
use rimgui::engine::scene_hierarchy::{SceneTree, render_hierarchy_ui};
use rimgui::engine::shortcut_bar::{DEFAULT_STATUS_BAR_HEIGHT, StatusBarState, draw_status_bar};
use rimgui::engine::theme_presets::{EditorTheme, ThemeAnimator};
use rimgui::engine::toolbar::{EditorToolbarState, PlayState};
use rimgui::engine::viewport_manager::{DetachedPanelRequest, ViewportManager};
use rimgui::port::drag_drop::{DragDropContext, begin_drag_drop_target, drag_drop_new_frame, end_drag_drop_target};
use rimgui::{
    Col, Cond, Context, DemoWindowState, MetricsWindowState, MouseButton, Rect, StackFmt, Vec2,
    WindowFlags, begin_menu, begin_menu_bar, button, end_menu, end_menu_bar, im_col32, menu_item,
    separator, show_demo_window, show_metrics_window, slider_float, text, text_disabled,
};

pub const TEX_ID_FONTS: u64 = 1;
pub const TEX_ID_ICONS: u64 = 2;
pub const TEX_ID_VIEWPORT: u64 = 3;

pub const PANEL_VIEWPORT: &str = "3D Viewport";
pub const PANEL_HIERARCHY: &str = "Scene Hierarchy";
pub const PANEL_INSPECTOR: &str = "Inspector";
pub const PANEL_ASSETS: &str = "Asset Browser";
pub const PANEL_CONSOLE: &str = "Console & Profiler";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DockPanel {
    Viewport,
    Hierarchy,
    Inspector,
    Assets,
    Console,
}

impl DockPanel {
    pub fn title(self) -> &'static str {
        match self {
            DockPanel::Viewport => PANEL_VIEWPORT,
            DockPanel::Hierarchy => PANEL_HIERARCHY,
            DockPanel::Inspector => PANEL_INSPECTOR,
            DockPanel::Assets => PANEL_ASSETS,
            DockPanel::Console => PANEL_CONSOLE,
        }
    }
}

pub struct EditorState {
    pub dock: EditorDockLayout,
    pub dock_ratios: EditorSplitRatios,
    /// Maps slot `[0=Center, 1=Left, 2=Right, 3=BottomLeft, 4=BottomRight]` to panel.
    pub dock_slots: [DockPanel; 5],
    pub active_splitter: Option<usize>,
    pub dragging_panel: Option<DockPanel>,
    pub dock_area_rect: Rect,
    pub drag_drop: DragDropContext,
    pub ini: IniPersistence,
    pub viewports: ViewportManager,
    pub fonts: MultiFontRegistry,
    pub font_small: FontSlotId,
    pub font_body: FontSlotId,
    pub font_heading: FontSlotId,
    pub icon_atlas: IconAtlas,
    pub camera: OrbitCamera,
    pub scene: SceneTree,
    pub inspector: InspectorState,
    pub assets: AssetBrowserState,
    pub toolbar: EditorToolbarState,
    pub profiler: ProfilerState,
    pub status_bar: StatusBarState,
    pub toasts: ToastQueue,
    pub theme: EditorTheme,
    pub theme_anim: ThemeAnimator,
    pub console_logs: Vec<String>,
    pub show_demo: bool,
    pub demo_state: DemoWindowState,
    pub show_metrics: bool,
    pub metrics_state: MetricsWindowState,
    pub cube_angle: f32,
    pub cube_tint: [f32; 4],
    pub viewport_pixel_size: (u32, u32),
    pub ui_scale_request: Option<f32>,
    pub active_ui_scale: f32,
    pub theme_anim_active: bool,
    pub active_gizmo_axis: Option<usize>,
    pub save_ini_requested: bool,
    pub layout_initialized: bool,
    pub show_profiler_tab: bool,
    pub last_dropped_asset: String,
    pub frame_fps: f32,
    pub frame_ms: f32,
    pub hud_pulse: f32,
}

impl EditorState {
    pub fn new() -> Self {
        let icon_atlas = generate_editor_icon_atlas(TEX_ID_ICONS, 32);
        let mut assets = AssetBrowserState::new_sample();
        // Give sample assets crisp icon texture IDs so Asset Browser renders textured thumbs.
        for a in &mut assets.entries {
            let icon = match a.kind {
                AssetKind::Scene => EditorIcon::Folder,
                AssetKind::Mesh => EditorIcon::Mesh,
                AssetKind::Texture => EditorIcon::Texture,
                AssetKind::Material => EditorIcon::Light,
                AssetKind::Shader => EditorIcon::File,
                AssetKind::Audio => EditorIcon::Play,
            };
            let (uv0, uv1) = icon_atlas.uv_rect(icon);
            a.set_thumbnail(TEX_ID_ICONS, uv0, uv1);
        }
        let mut camera = OrbitCamera::default();
        camera.auto_rotate = true;
        camera.distance = 4.6;
        camera.pitch = 0.42;
        camera.yaw = 0.65;

        let mut inspector = InspectorState::default();
        inspector.selected_entity_name = String::from("Hero Cube");
        inspector.position = [0.0, 0.75, 0.0];
        inspector.tint_rgba = [0.28, 0.66, 0.98, 1.0];
        inspector.assigned_material = String::from("mat_hero_blue.mat");

        let mut theme_anim = ThemeAnimator::new(EditorTheme::GodotSlate);
        theme_anim.set_target(EditorTheme::GodotSlate);

        let mut state = Self {
            dock: EditorDockLayout::with_root_name("##EditorDockRoot"),
            dock_ratios: EditorSplitRatios::default(),
            dock_slots: [
                DockPanel::Viewport,
                DockPanel::Hierarchy,
                DockPanel::Inspector,
                DockPanel::Assets,
                DockPanel::Console,
            ],
            active_splitter: None,
            dragging_panel: None,
            dock_area_rect: Rect::ZERO,
            drag_drop: DragDropContext::new(),
            ini: IniPersistence::new(),
            viewports: ViewportManager::new(),
            fonts: MultiFontRegistry::new(),
            font_small: FontSlotId::DEFAULT,
            font_body: FontSlotId::DEFAULT,
            font_heading: FontSlotId::DEFAULT,
            icon_atlas,
            camera,
            scene: SceneTree::new_sample(),
            inspector,
            assets,
            toolbar: EditorToolbarState::default(),
            profiler: ProfilerState::new(),
            status_bar: StatusBarState::default(),
            toasts: ToastQueue::new(5),
            theme: EditorTheme::GodotSlate,
            theme_anim,
            console_logs: vec![
                String::from("[Info] RimGui 3D Editor ready — zażółć gęślą jaźń!"),
                String::from("[Tip] Drag inside 3D Viewport to orbit, wheel to zoom."),
                String::from("[Tip] Drag any asset onto 3D Viewport or Inspector."),
                String::from("[Tip] Click 'Detach' on Inspector to open a 2nd OS window."),
            ],
            show_demo: false,
            demo_state: DemoWindowState::new(),
            show_metrics: false,
            metrics_state: MetricsWindowState::default(),
            cube_angle: 0.0,
            cube_tint: [0.28, 0.66, 0.98, 1.0],
            viewport_pixel_size: (640, 420),
            ui_scale_request: None,
            active_ui_scale: 1.0,
            theme_anim_active: false,
            active_gizmo_axis: None,
            save_ini_requested: false,
            layout_initialized: false,
            show_profiler_tab: false,
            last_dropped_asset: String::new(),
            frame_fps: 60.0,
            frame_ms: 16.6,
            hud_pulse: 0.0,
        };
        state.toasts.push("RimGui 3D Editor ready (9/9 features)", ToastLevel::Success, 4.0);
        state
    }

    pub fn log(&mut self, msg: impl Into<String>) {
        let s = msg.into();
        if self.console_logs.len() >= 64 {
            self.console_logs.remove(0);
        }
        self.console_logs.push(s);
    }

    pub fn panel_names() -> EditorPanelNames<'static> {
        EditorPanelNames {
            viewport: PANEL_VIEWPORT,
            hierarchy: PANEL_HIERARCHY,
            inspector: PANEL_INSPECTOR,
            asset_browser: PANEL_ASSETS,
            console: PANEL_CONSOLE,
        }
    }

    pub fn compute_scene_matrices(&self) -> ([f32; 16], [f32; 16]) {
        let (w, h) = self.viewport_pixel_size;
        let aspect = (w.max(1) as f32) / (h.max(1) as f32);
        let eye = self.camera.eye_position();
        let proj = Mat4::perspective_rh(52.0_f32.to_radians(), aspect, 0.1, 100.0);
        let view = Mat4::look_at_rh(
            Vec3::new(eye[0], eye[1], eye[2]),
            Vec3::new(self.camera.target[0], self.camera.target[1], self.camera.target[2]),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let view_proj = proj * view;

        let pos = self.inspector.position;
        let rot = self.inspector.rotation;
        let scl = self.inspector.scale;
        let model = Mat4::from_translation(Vec3::new(pos[0], pos[1], pos[2]))
            * Mat4::from_rotation_xyz(
                rot[0].to_radians(),
                rot[1].to_radians() + self.cube_angle,
                rot[2].to_radians(),
            )
            * Mat4::from_scale(Vec3::new(scl[0].max(0.1), scl[1].max(0.1), scl[2].max(0.1)));
        (view_proj.0, model.0)
    }

    pub fn tick(&mut self, dt: f32) {
        let dt = dt.clamp(1e-5, 0.1);
        self.frame_ms = dt * 1000.0;
        self.frame_fps = if dt > 0.0 { 1.0 / dt } else { 60.0 };
        self.hud_pulse = (self.hud_pulse + dt * 2.0).rem_euclid(core::f32::consts::TAU);
        self.camera.update(dt);
        if self.toolbar.play_state == PlayState::Playing {
            self.cube_angle =
                (self.cube_angle + dt * self.toolbar.time_scale.max(0.1) * 1.1)
                    .rem_euclid(core::f32::consts::TAU);
        } else {
            self.cube_angle = (self.cube_angle + dt * 0.35).rem_euclid(core::f32::consts::TAU);
        }
        self.toasts.tick(dt);
        self.profiler.push_sample(FrameSample {
            total_ms: self.frame_ms,
            ui_ms: self.frame_ms * 0.35,
            scene_ms: self.frame_ms * 0.45,
            gpu_ms: self.frame_ms * 0.20,
            draw_calls: 18,
            vertices: 1200,
        });
    }

    fn apply_asset_to_cube(&mut self, asset_name: &str) {
        self.inspector.assigned_material.clear();
        self.inspector.assigned_material.push_str(asset_name);
        self.last_dropped_asset.clear();
        self.last_dropped_asset.push_str(asset_name);

        let lower = asset_name.to_ascii_lowercase();
        let tint = if lower.contains("red") || lower.contains("fire") || lower.contains("lava") {
            [0.95, 0.34, 0.28, 1.0]
        } else if lower.contains("green") || lower.contains("grass") || lower.contains("leaf") {
            [0.32, 0.85, 0.46, 1.0]
        } else if lower.contains("gold") || lower.contains("amber") || lower.contains("sand") {
            [0.98, 0.76, 0.26, 1.0]
        } else if lower.contains("purple") || lower.contains("shader") || lower.contains("sky") {
            [0.68, 0.44, 0.96, 1.0]
        } else {
            let h = rimgui::hash_str(asset_name.as_bytes(), 0).raw();
            let r = 0.35 + ((h & 0xFF) as f32 / 255.0) * 0.6;
            let g = 0.35 + (((h >> 8) & 0xFF) as f32 / 255.0) * 0.6;
            let b = 0.35 + (((h >> 16) & 0xFF) as f32 / 255.0) * 0.6;
            [r, g, b, 1.0]
        };
        self.inspector.tint_rgba = tint;
        self.cube_tint = tint;
        self.log(format!("[DnD] Applied asset '{asset_name}' to Hero Cube."));
        self.toasts.push(format!("Applied: {asset_name}"), ToastLevel::Info, 2.8);
    }

    pub fn build_main_ui(&mut self, ctx: &mut Context) {
        drag_drop_new_frame(&mut self.drag_drop, ctx);
        if self.theme_anim_active {
            if !self.theme_anim.update(&mut ctx.style, ctx.io.delta_time) {
                self.theme_anim_active = false;
            }
        }
        self.viewports.sync_main_viewport(ctx);

        let display = ctx.io.display_size;
        let menu_h = ctx.get_frame_height();
        let top_h = (menu_h + menu_h + ctx.style.window_padding.y * 2.0 + 10.0).ceil();
        let dock_pos = Vec2::new(0.0, top_h);
        let dock_size = Vec2::new(
            display.x.max(320.0),
            (display.y - dock_pos.y - DEFAULT_STATUS_BAR_HEIGHT).max(200.0),
        );
        self.dock_area_rect = Rect::from_pos_size(dock_pos, dock_size);

        if !self.layout_initialized {
            self.dock.build_default_layout(
                ctx,
                dock_pos,
                dock_size,
                self.dock_ratios,
                Self::panel_names(),
            );
            self.layout_initialized = true;
        }
        self.dock.update_and_apply(ctx, dock_pos, dock_size, 0.0);

        self.draw_top_chrome(ctx, display.x, top_h);

        // Render all 5 panels in their currently assigned dock slots!
        for slot_idx in 0..5 {
            let panel = self.dock_slots[slot_idx];
            if panel == DockPanel::Inspector && self.viewports.is_detached(PANEL_INSPECTOR) {
                continue;
            }
            let node_id = self.dock_slot_node_id(slot_idx);
            self.apply_dock_pane_rect(ctx, node_id);
            match panel {
                DockPanel::Hierarchy => self.draw_hierarchy_panel(ctx),
                DockPanel::Viewport => self.draw_viewport_panel(ctx),
                DockPanel::Inspector => self.draw_inspector_window(ctx, false),
                DockPanel::Assets => self.draw_asset_browser_panel(ctx),
                DockPanel::Console => self.draw_console_panel(ctx),
            }
        }

        // Interactive dock splitters & title-bar drag-to-swap overlays.
        self.update_dock_splitters_and_swap(ctx);

        if self.show_demo {
            show_demo_window(ctx, &mut self.show_demo, &mut self.demo_state);
        }
        if self.show_metrics {
            show_metrics_window(ctx, &mut self.show_metrics, &mut self.metrics_state);
        }

        // Bottom Status Bar (anchored at bottom edge).
        let bar_rect = Rect::from_coords(
            0.0,
            (display.y - DEFAULT_STATUS_BAR_HEIGHT).max(0.0),
            display.x,
            display.y,
        );
        self.status_bar.fps = self.frame_fps;
        self.status_bar.entity_count = self.scene.nodes.len();
        self.status_bar.active_theme = self.theme.name();
        self.status_bar.set_status(
            if self.toolbar.play_state == PlayState::Playing {
                "Playing"
            } else {
                "Ready"
            },
            if self.toolbar.play_state == PlayState::Playing {
                im_col32(80, 220, 120, 255)
            } else {
                im_col32(130, 185, 255, 255)
            },
        );
        draw_status_bar(ctx, &self.status_bar, bar_rect);

        // Floating toast notifications anchored bottom-right above status bar.
        let toast_area = Rect::from_coords(
            0.0,
            dock_pos.y,
            display.x,
            (display.y - DEFAULT_STATUS_BAR_HEIGHT).max(dock_pos.y + 1.0),
        );
        self.toasts.draw(&mut ctx.foreground_draw_list, &ctx.fonts, toast_area);
    }

    pub fn build_detached_inspector_ui(&mut self, ctx: &mut Context) {
        self.draw_inspector_window(ctx, true);
    }

    fn dock_slot_node_id(&self, slot_idx: usize) -> rimgui::Id {
        match slot_idx {
            0 => self.dock.ids.central,
            1 => self.dock.ids.left,
            2 => self.dock.ids.right,
            3 => self.dock.ids.bottom,
            _ => self.dock.ids.bottom_right,
        }
    }

    fn apply_dock_pane_rect(&self, ctx: &mut Context, node_id: rimgui::Id) {
        if let Some(raw) = self.dock.window_rect_for(node_id) {
            // Add a sleek 3px gutter around every dock pane so cards read cleanly
            // against the recessed editor background (Blender / UE5 style).
            let gap = 3.0_f32;
            let x0 = (raw.min.x + gap).floor();
            let y0 = (raw.min.y + gap).floor();
            let x1 = (raw.max.x - gap).max(x0 + 64.0).floor();
            let y1 = (raw.max.y - gap).max(y0 + 48.0).floor();
            ctx.set_next_window_pos(Vec2::new(x0, y0), Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(x1 - x0, y1 - y0), Cond::ALWAYS);
        }
    }

    fn update_dock_splitters_and_swap(&mut self, ctx: &mut Context) {
        let area = self.dock_area_rect;
        if area.is_empty() {
            return;
        }
        let mouse = ctx.io.mouse_pos;
        let mouse_down = ctx.io.mouse_down[MouseButton::Left.index()];
        let mouse_clicked = ctx.io.mouse_clicked[MouseButton::Left.index()];
        let title_h = ctx.get_frame_height();

        // 1) Interactive draggable split dividers (resize any dock pane).
        let split_y = area.max.y - area.height() * self.dock_ratios.bottom;
        let left_x = area.min.x + area.width() * self.dock_ratios.left;
        let rem_w = (area.max.x - left_x).max(1.0);
        let right_x = area.max.x - rem_w * self.dock_ratios.right;
        let bot_split_x = area.max.x - area.width() * self.dock_ratios.bottom_right;

        let half = 5.0_f32;
        let splitters: [(usize, Rect, bool); 4] = [
            // 0: horizontal top/bottom split
            (0, Rect::from_coords(area.min.x, split_y - half, area.max.x, split_y + half), false),
            // 1: vertical left/center split
            (1, Rect::from_coords(left_x - half, area.min.y, left_x + half, split_y), true),
            // 2: vertical center/right split
            (2, Rect::from_coords(right_x - half, area.min.y, right_x + half, split_y), true),
            // 3: vertical bottom-left/bottom-right split
            (3, Rect::from_coords(bot_split_x - half, split_y, bot_split_x + half, area.max.y), true),
        ];

        let mut hovered_splitter: Option<usize> = None;
        if self.dragging_panel.is_none() && self.active_gizmo_axis.is_none() {
            for &(idx, r, _) in &splitters {
                if r.contains(mouse) {
                    hovered_splitter = Some(idx);
                    break;
                }
            }
        }
        if mouse_clicked && hovered_splitter.is_some() {
            self.active_splitter = hovered_splitter;
        }
        if !mouse_down {
            self.active_splitter = None;
        }

        if let Some(active) = self.active_splitter {
            let mut changed = true;
            match active {
                0 => {
                    self.dock_ratios.bottom =
                        ((area.max.y - mouse.y) / area.height().max(1.0)).clamp(0.14, 0.58);
                }
                1 => {
                    self.dock_ratios.left =
                        ((mouse.x - area.min.x) / area.width().max(1.0)).clamp(0.10, 0.45);
                }
                2 => {
                    let rw = (area.max.x - left_x).max(1.0);
                    self.dock_ratios.right =
                        ((area.max.x - mouse.x) / rw).clamp(0.12, 0.55);
                }
                3 => {
                    self.dock_ratios.bottom_right =
                        ((area.max.x - mouse.x) / area.width().max(1.0)).clamp(0.15, 0.80);
                }
                _ => changed = false,
            }
            if changed {
                self.layout_initialized = false;
            }
        }

        // Draw polished card accent overlines on every docked pane.
        let title_accent = ctx.get_color_u32(Col::TabSelectedOverline);
        let title_accent_dim = im_col32(
            (title_accent & 0xFF) as u8,
            ((title_accent >> 8) & 0xFF) as u8,
            ((title_accent >> 16) & 0xFF) as u8,
            150,
        );
        for slot_idx in 0..5 {
            let panel = self.dock_slots[slot_idx];
            if panel == DockPanel::Inspector && self.viewports.is_detached(PANEL_INSPECTOR) {
                continue;
            }
            let node_id = self.dock_slot_node_id(slot_idx);
            if let Some(raw) = self.dock.window_rect_for(node_id) {
                let gap = 3.0_f32;
                let x0 = (raw.min.x + gap).floor();
                let y0 = (raw.min.y + gap).floor();
                let x1 = (raw.max.x - gap).max(x0 + 64.0).floor();
                let y1 = (raw.max.y - gap).max(y0 + 48.0).floor();
                let card_rect = Rect::from_coords(x0, y0, x1, y1);
                let is_hot = card_rect.contains(mouse);
                let bar_col = if is_hot { title_accent } else { title_accent_dim };
                // Subtle top accent line inset cleanly from rounded corners.
                let inset = 6.0_f32;
                if x1 - x0 > inset * 2.0 + 4.0 {
                    ctx.foreground_draw_list.add_rect_filled_ex(
                        Vec2::new(x0 + inset, y0),
                        Vec2::new(x1 - inset, y0 + 2.0),
                        bar_col,
                        1.0,
                        rimgui::DrawFlags::ROUND_CORNERS_ALL,
                    );
                }
                // Crisp outer focus border on hovered pane.
                if is_hot && self.dragging_panel.is_none() {
                    ctx.foreground_draw_list.add_rect_ex(
                        card_rect.min,
                        card_rect.max,
                        im_col32(105, 170, 250, 95),
                        ctx.style.window_rounding,
                        rimgui::DrawFlags::ROUND_CORNERS_ALL,
                        1.0,
                    );
                }
            }
        }

        // Draw subtle splitter grip pills at all times, glowing bright when hovered/dragged.
        let show_split = self.active_splitter.or(hovered_splitter);
        for &(idx, r, vertical) in &splitters {
            let is_hot = show_split == Some(idx);
            let is_active = self.active_splitter == Some(idx);
            if is_hot {
                ctx.mouse_cursor = if vertical {
                    rimgui::MouseCursor::ResizeEW
                } else {
                    rimgui::MouseCursor::ResizeNS
                };
            }
            let c = r.center();
            let line_col = if is_active {
                im_col32(95, 175, 255, 240)
            } else if is_hot {
                im_col32(95, 175, 255, 175)
            } else {
                im_col32(140, 155, 180, 48)
            };
            let pill_half = if is_hot { 24.0 } else { 14.0 };
            let pill_thick = if is_active { 2.0 } else { 1.5 };
            if is_hot {
                let draw_r = if vertical {
                    Rect::from_coords(c.x - 1.5, r.min.y + 4.0, c.x + 1.5, r.max.y - 4.0)
                } else {
                    Rect::from_coords(r.min.x + 4.0, c.y - 1.5, r.max.x - 4.0, c.y + 1.5)
                };
                ctx.foreground_draw_list.add_rect_filled_ex(
                    draw_r.min,
                    draw_r.max,
                    im_col32(95, 175, 255, if is_active { 130 } else { 70 }),
                    2.0,
                    rimgui::DrawFlags::ROUND_CORNERS_ALL,
                );
            }
            let grip_r = if vertical {
                Rect::from_coords(c.x - pill_thick, c.y - pill_half, c.x + pill_thick, c.y + pill_half)
            } else {
                Rect::from_coords(c.x - pill_half, c.y - pill_thick, c.x + pill_half, c.y + pill_thick)
            };
            ctx.foreground_draw_list.add_rect_filled_ex(
                grip_r.min,
                grip_r.max,
                line_col,
                2.0,
                rimgui::DrawFlags::ROUND_CORNERS_ALL,
            );
        }

        // 2) Drag any panel title bar onto another dock slot to swap them!
        if self.active_splitter.is_none() && self.active_gizmo_axis.is_none() {
            if self.dragging_panel.is_none() && mouse_clicked {
                for slot_idx in 0..5 {
                    let panel = self.dock_slots[slot_idx];
                    if panel == DockPanel::Inspector && self.viewports.is_detached(PANEL_INSPECTOR) {
                        continue;
                    }
                    let node_id = self.dock_slot_node_id(slot_idx);
                    if let Some(rect) = self.dock.window_rect_for(node_id) {
                        let title_r = Rect::from_coords(rect.min.x, rect.min.y, rect.max.x, rect.min.y + title_h);
                        if title_r.contains(mouse) {
                            self.dragging_panel = Some(panel);
                            break;
                        }
                    }
                }
            }
            if let Some(dragged) = self.dragging_panel {
                ctx.mouse_cursor = rimgui::MouseCursor::ResizeAll;
                let mut target_slot: Option<usize> = None;
                for slot_idx in 0..5 {
                    let node_id = self.dock_slot_node_id(slot_idx);
                    if let Some(rect) = self.dock.window_rect_for(node_id)
                        && rect.contains(mouse)
                    {
                        target_slot = Some(slot_idx);
                        let gap = 3.0_f32;
                        let card = Rect::from_coords(
                            rect.min.x + gap,
                            rect.min.y + gap,
                            rect.max.x - gap,
                            rect.max.y - gap,
                        );
                        let is_same = self.dock_slots[slot_idx] == dragged;
                        let fill_col = if is_same {
                            im_col32(120, 130, 150, 40)
                        } else {
                            im_col32(65, 150, 250, 58)
                        };
                        let border_col = if is_same {
                            im_col32(170, 180, 200, 160)
                        } else {
                            im_col32(105, 190, 255, 235)
                        };
                        ctx.foreground_draw_list.add_rect_filled_ex(
                            card.min,
                            card.max,
                            fill_col,
                            ctx.style.window_rounding,
                            rimgui::DrawFlags::ROUND_CORNERS_ALL,
                        );
                        ctx.foreground_draw_list.add_rect_ex(
                            card.min,
                            card.max,
                            border_col,
                            ctx.style.window_rounding,
                            rimgui::DrawFlags::ROUND_CORNERS_ALL,
                            2.5,
                        );
                        let mut lbl_buf = StackFmt::<96>::new();
                        if is_same {
                            let _ = write!(&mut lbl_buf, "Keep {}", dragged.title());
                        } else {
                            let _ = write!(&mut lbl_buf, "Swap with {}", self.dock_slots[slot_idx].title());
                        }
                        let lbl = lbl_buf.as_str();
                        let tsz = ctx.fonts.calc_text_size(lbl);
                        let c = card.center();
                        let pill = Rect::from_pos_size(
                            Vec2::new(c.x - tsz.x * 0.5 - 14.0, c.y - tsz.y * 0.5 - 7.0),
                            Vec2::new(tsz.x + 28.0, tsz.y + 14.0),
                        );
                        ctx.foreground_draw_list.add_rect_filled_ex(
                            pill.min,
                            pill.max,
                            im_col32(20, 26, 36, 235),
                            6.0,
                            rimgui::DrawFlags::ROUND_CORNERS_ALL,
                        );
                        ctx.foreground_draw_list.add_rect_ex(
                            pill.min,
                            pill.max,
                            border_col,
                            6.0,
                            rimgui::DrawFlags::ROUND_CORNERS_ALL,
                            1.5,
                        );
                        ctx.foreground_draw_list.add_text_with_atlas(
                            &ctx.fonts,
                            Vec2::new(c.x - tsz.x * 0.5, c.y - tsz.y * 0.5),
                            im_col32(245, 250, 255, 255),
                            lbl,
                        );
                        break;
                    }
                }
                if !mouse_down {
                    if let Some(dst_idx) = target_slot
                        && let Some(src_idx) = self.dock_slots.iter().position(|&p| p == dragged)
                        && src_idx != dst_idx
                    {
                        let other = self.dock_slots[dst_idx];
                        self.dock_slots.swap(src_idx, dst_idx);
                        self.toasts.push(
                            format!("Swapped {} <-> {}", dragged.title(), other.title()),
                            ToastLevel::Info,
                            2.4,
                        );
                        self.log(format!("[Dock] Swapped {} <-> {}", dragged.title(), other.title()));
                    }
                    self.dragging_panel = None;
                }
            }
        }
    }

    fn draw_top_chrome(&mut self, ctx: &mut Context, display_w: f32, top_h: f32) {
        let flags = WindowFlags::NO_TITLE_BAR
            | WindowFlags::NO_RESIZE
            | WindowFlags::NO_MOVE
            | WindowFlags::NO_COLLAPSE
            | WindowFlags::NO_SCROLLBAR
            | WindowFlags::NO_SAVED_SETTINGS
            | WindowFlags::MENU_BAR;
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(display_w, top_h), Cond::ALWAYS);

        if ctx.begin_ex("##TopChrome", None, flags) {
            if begin_menu_bar(ctx) {
                if begin_menu(ctx, "File") {
                    if menu_item(ctx, "Save Layout (rimgui.ini)", false) {
                        self.save_ini_requested = true;
                        self.toasts.push("Saved rimgui.ini", ToastLevel::Success, 2.5);
                        self.log("[INI] Layout saved to rimgui.ini");
                    }
                    if menu_item(ctx, "Reset Dock Layout", false) {
                        self.layout_initialized = false;
                        self.toasts.push("Dock layout reset", ToastLevel::Info, 2.2);
                    }
                    end_menu(ctx);
                }
                if begin_menu(ctx, "View") {
                    if menu_item(ctx, "RimGui Demo Window", self.show_demo) {
                        self.show_demo = !self.show_demo;
                    }
                    if menu_item(ctx, "Metrics / Debugger", self.show_metrics) {
                        self.show_metrics = !self.show_metrics;
                    }
                    if menu_item(ctx, "Profiler Tab", self.show_profiler_tab) {
                        self.show_profiler_tab = !self.show_profiler_tab;
                    }
                    end_menu(ctx);
                }
                if begin_menu(ctx, "Layout") {
                    if menu_item(ctx, "Default Layout", false) {
                        self.dock_ratios = EditorSplitRatios::default();
                        self.dock_slots = [
                            DockPanel::Viewport,
                            DockPanel::Hierarchy,
                            DockPanel::Inspector,
                            DockPanel::Assets,
                            DockPanel::Console,
                        ];
                        self.layout_initialized = false;
                        self.toasts.push("Layout: Default", ToastLevel::Info, 2.0);
                    }
                    if menu_item(ctx, "Swap Left <-> Right", false) {
                        self.dock_slots.swap(1, 2);
                        self.toasts.push("Swapped Left <-> Right", ToastLevel::Info, 2.0);
                    }
                    if menu_item(ctx, "Swap Bottom Panels", false) {
                        self.dock_slots.swap(3, 4);
                        self.toasts.push("Swapped Bottom Panels", ToastLevel::Info, 2.0);
                    }
                    if menu_item(ctx, "Wide Bottom Strip", false) {
                        self.dock_ratios = EditorSplitRatios {
                            bottom: 0.38,
                            left: 0.17,
                            right: 0.22,
                            bottom_right: 0.45,
                        };
                        self.layout_initialized = false;
                        self.toasts.push("Layout: Wide Bottom", ToastLevel::Info, 2.0);
                    }
                    if menu_item(ctx, "Viewport Focus", false) {
                        self.dock_ratios = EditorSplitRatios {
                            bottom: 0.18,
                            left: 0.13,
                            right: 0.16,
                            bottom_right: 0.50,
                        };
                        self.layout_initialized = false;
                        self.toasts.push("Layout: Viewport Focus", ToastLevel::Info, 2.0);
                    }
                    end_menu(ctx);
                }
                if begin_menu(ctx, "Theme") {
                    for t in [
                        EditorTheme::GodotSlate,
                        EditorTheme::UnrealDark,
                        EditorTheme::UnityCharcoal,
                        EditorTheme::CyberAmber,
                        EditorTheme::DearDark,
                        EditorTheme::DearLight,
                    ] {
                        if menu_item(ctx, t.name(), self.theme == t) {
                            self.theme = t;
                            self.theme_anim.set_target(t);
                            self.theme_anim_active = true;
                            self.toasts.push(format!("Theme: {}", t.name()), ToastLevel::Info, 2.0);
                        }
                    }
                    end_menu(ctx);
                }
                if begin_menu(ctx, "Window") {
                    let detached = self.viewports.is_detached(PANEL_INSPECTOR);
                    if menu_item(
                        ctx,
                        if detached {
                            "Reattach Inspector"
                        } else {
                            "Detach Inspector (OS Window)"
                        },
                        detached,
                    ) {
                        self.toggle_detach_inspector();
                    }
                    end_menu(ctx);
                }
                end_menu_bar(ctx);
            }

            // Icon toolbar row using procedural SDF icon atlas + image_button!
            let (uv0_play, uv1_play) = self.icon_atlas.uv_rect(EditorIcon::Play);
            let (uv0_pause, uv1_pause) = self.icon_atlas.uv_rect(EditorIcon::Pause);
            let (uv0_stop, uv1_stop) = self.icon_atlas.uv_rect(EditorIcon::Stop);
            let (uv0_det, uv1_det) = self.icon_atlas.uv_rect(EditorIcon::Detach);

            let active_col = im_col32(70, 175, 110, 255);
            let idle_col = ctx.get_color_u32(Col::Button);
            let white = im_col32(255, 255, 255, 255);
            let icon_sz = Vec2::splat(20.0);

            let play_bg = if self.toolbar.play_state == PlayState::Playing {
                active_col
            } else {
                idle_col
            };
            if image_button_ex(ctx, "##BtnPlay", TEX_ID_ICONS, icon_sz, uv0_play, uv1_play, play_bg, white) {
                self.toolbar.play();
                self.toasts.push("Simulation Playing", ToastLevel::Success, 1.8);
            }
            ctx.same_line();
            let pause_bg = if self.toolbar.play_state == PlayState::Paused {
                im_col32(215, 165, 55, 255)
            } else {
                idle_col
            };
            if image_button_ex(ctx, "##BtnPause", TEX_ID_ICONS, icon_sz, uv0_pause, uv1_pause, pause_bg, white) {
                self.toolbar.toggle_pause();
            }
            ctx.same_line();
            if image_button_ex(ctx, "##BtnStop", TEX_ID_ICONS, icon_sz, uv0_stop, uv1_stop, idle_col, white) {
                self.toolbar.stop();
                self.cube_angle = 0.0;
            }
            ctx.same_line_ex(0.0, 14.0);
            if image_button_ex(ctx, "##BtnDetach", TEX_ID_ICONS, icon_sz, uv0_det, uv1_det, idle_col, white) {
                self.toggle_detach_inspector();
            }
            ctx.same_line();
            let detached = self.viewports.is_detached(PANEL_INSPECTOR);
            if button(ctx, if detached { "Reattach Inspector" } else { "Detach Inspector" }) {
                self.toggle_detach_inspector();
            }

            ctx.same_line_ex(0.0, 16.0);
            ctx.set_next_item_width(110.0);
            let _ = slider_float(ctx, "UI Scale", &mut self.toolbar.ui_scale, 0.75, 1.5);
            // Apply UI Scale only after drag finishes so toolbar spacing changes
            // never shift the slider horizontally under the cursor (zero jitter).
            if ctx.is_item_deactivated_after_edit() {
                self.ui_scale_request = Some(self.toolbar.ui_scale);
            }

            // Smooth animated hover/play indicator bar right inside the toolbar!
            ctx.same_line_ex(0.0, 16.0);
            let target = if self.toolbar.play_state == PlayState::Playing { 1.0 } else { 0.0 };
            let anim_id = ctx.get_id_str("##PlayAnim");
            let t = animate_float(ctx, anim_id, target, 6.0);
            let p = ctx.get_cursor_screen_pos();
            let pulse = 0.5 + 0.5 * self.hud_pulse.sin();
            let bar_r = Rect::from_pos_size(Vec2::new(p.x, p.y + 4.0), Vec2::new(72.0, 14.0));
            let dl_idx = ctx.current_window().draw_list_idx;
            draw_stat_bar(
                &mut ctx.draw_lists[dl_idx],
                bar_r,
                (0.25 + 0.75 * t * (0.65 + 0.35 * pulse)).clamp(0.0, 1.0),
                im_col32(32, 36, 44, 255),
                im_col32(72, 195, 128, 255),
                im_col32(75, 85, 100, 255),
                3.0,
            );
            ctx.dummy(Vec2::new(76.0, 20.0));
        }
        ctx.end();
    }

    pub fn toggle_detach_inspector(&mut self) {
        if self.viewports.is_detached(PANEL_INSPECTOR) {
            self.viewports.reattach_panel(PANEL_INSPECTOR);
            self.log("[Viewport] Reattached Inspector to main dock.");
            self.toasts.push("Inspector reattached", ToastLevel::Info, 2.0);
        } else {
            self.viewports.detach_panel(DetachedPanelRequest {
                window_name: String::from(PANEL_INSPECTOR),
                title: String::from("RimGui — Inspector (OS Window)"),
                pos: Vec2::new(960.0, 120.0),
                size: Vec2::new(360.0, 520.0),
            });
            self.log("[Viewport] Detached Inspector into separate OS window.");
            self.toasts.push("Detached Inspector (OS Window)", ToastLevel::Success, 2.6);
        }
    }

    fn draw_hierarchy_panel(&mut self, ctx: &mut Context) {
        let flags = WindowFlags::NO_COLLAPSE | WindowFlags::NO_MOVE | WindowFlags::NO_RESIZE;
        if ctx.begin_ex(PANEL_HIERARCHY, None, flags) {
            self.fonts.push_font(ctx, self.font_heading);
            text(ctx, "Scene");
            self.fonts.pop_font(ctx);
            separator(ctx);

            let prev_sel = self.scene.selected_id;
            render_hierarchy_ui(ctx, &mut self.scene, &mut self.drag_drop);
            if self.scene.selected_id != prev_sel
                && let Some(node) = self.scene.selected()
            {
                self.inspector.selected_entity_name = node.name.clone();
                self.inspector.position = node.position;
                self.inspector.rotation = node.rotation;
                self.inspector.scale = node.scale;
                self.inspector.tint_rgba = node.color;
                self.cube_tint = node.color;
            }
        }
        ctx.end();
    }

    fn draw_viewport_panel(&mut self, ctx: &mut Context) {
        let flags = WindowFlags::NO_COLLAPSE
            | WindowFlags::NO_MOVE
            | WindowFlags::NO_RESIZE
            | WindowFlags::NO_SCROLLBAR;
        if ctx.begin_ex(PANEL_VIEWPORT, None, flags) {
            let avail = ctx.get_content_region_avail();
            let img_w = avail.x.max(64.0).floor();
            let img_h = avail.y.max(64.0).floor();
            self.viewport_pixel_size = (img_w as u32, img_h as u32);

            let img_pos = ctx.get_cursor_screen_pos();
            let img_rect = Rect::from_pos_size(img_pos, Vec2::new(img_w, img_h));

            // Render real offscreen wgpu 3D scene texture!
            image(ctx, TEX_ID_VIEWPORT, Vec2::new(img_w, img_h));

            // Drag & Drop target on the entire 3D Viewport!
            if begin_drag_drop_target(&mut self.drag_drop, ctx) {
                if let Some(asset_path) = accept_asset_drop(&mut self.drag_drop, ctx) {
                    let owned = asset_path.to_owned();
                    self.apply_asset_to_cube(&owned);
                }
                end_drag_drop_target(&mut self.drag_drop);
            }

            // Orbit camera & interactive 3D translate gizmo inside 3D Viewport.
            let hovered = ctx.hovered_window_idx == ctx.current_window_idx
                && img_rect.contains(ctx.io.mouse_pos);
            let (vp_arr, _) = self.compute_scene_matrices();
            let vp = Mat4(vp_arr);
            let cube_origin = Vec3::new(
                self.inspector.position[0],
                self.inspector.position[1],
                self.inspector.position[2],
            );
            const AXIS_LEN: f32 = 1.35;
            let axes: [(usize, Vec3, u32, &str); 3] = [
                (0, Vec3::new(1.0, 0.0, 0.0), im_col32(240, 75, 75, 255), "X"),
                (1, Vec3::new(0.0, 1.0, 0.0), im_col32(80, 225, 105, 255), "Y"),
                (2, Vec3::new(0.0, 0.0, 1.0), im_col32(75, 150, 250, 255), "Z"),
            ];
            let p_origin = project_to_viewport(&vp, cube_origin, img_rect);
            let mut hovered_axis: Option<usize> = None;
            let mut axis_tips: [Option<Vec2>; 3] = [None; 3];
            if let Some(o) = p_origin {
                let mut best_dist = 14.0_f32;
                for &(axis_idx, dir, _, _) in &axes {
                    let tip_world = cube_origin + dir * AXIS_LEN;
                    if let Some(t) = project_to_viewport(&vp, tip_world, img_rect) {
                        axis_tips[axis_idx] = Some(t);
                        if hovered && self.active_gizmo_axis.is_none() {
                            let d = point_to_seg_dist(ctx.io.mouse_pos, o, t);
                            if d < best_dist {
                                best_dist = d;
                                hovered_axis = Some(axis_idx);
                            }
                        }
                    }
                }
            }

            if hovered_axis.is_some() || self.active_gizmo_axis.is_some() {
                ctx.mouse_cursor = rimgui::MouseCursor::Hand;
            }
            if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] && hovered_axis.is_some() {
                self.active_gizmo_axis = hovered_axis;
            }
            if !ctx.io.mouse_down[MouseButton::Left.index()] {
                self.active_gizmo_axis = None;
            }

            if let Some(axis_idx) = self.active_gizmo_axis {
                if let (Some(o), Some(t)) = (p_origin, axis_tips[axis_idx]) {
                    let screen_vec = t - o;
                    let len_sq = screen_vec.length_sqr();
                    if len_sq > 1.0 {
                        let d = ctx.io.mouse_delta;
                        let world_delta = ((d.x * screen_vec.x + d.y * screen_vec.y) / len_sq) * AXIS_LEN;
                        self.inspector.position[axis_idx] =
                            (self.inspector.position[axis_idx] + world_delta).clamp(-6.0, 6.0);
                    }
                }
            } else if hovered {
                if ctx.io.mouse_down[MouseButton::Left.index()]
                    || ctx.io.mouse_down[MouseButton::Right.index()]
                {
                    let d = ctx.io.mouse_delta;
                    if d.x.abs() > 0.0 || d.y.abs() > 0.0 {
                        self.camera.auto_rotate = false;
                        self.camera.orbit_drag(d.x, d.y);
                    }
                }
                if ctx.io.mouse_wheel.abs() > 0.0 {
                    self.camera.zoom(ctx.io.mouse_wheel);
                }
            }

            // Draw interactive 3D translate gizmo shafts, arrowheads, and X/Y/Z labels.
            let dl_idx = ctx.current_window().draw_list_idx;
            if let Some(o) = p_origin {
                for &(axis_idx, _, base_col, label) in &axes {
                    if let Some(t) = axis_tips[axis_idx] {
                        let is_hot = self.active_gizmo_axis == Some(axis_idx)
                            || hovered_axis == Some(axis_idx);
                        let col = if is_hot {
                            im_col32(255, 240, 110, 255)
                        } else {
                            base_col
                        };
                        let thick = if is_hot { 4.0 } else { 2.8 };
                        ctx.draw_lists[dl_idx].add_line(o, t, col, thick);
                        let dir = t - o;
                        let len = dir.length();
                        if len > 4.0 {
                            let u = dir * (1.0 / len);
                            let n = Vec2::new(-u.y, u.x);
                            let head = 10.0;
                            let base = t - u * head;
                            ctx.draw_lists[dl_idx].add_triangle_filled(
                                t + u * 3.0,
                                base + n * 5.0,
                                base - n * 5.0,
                                col,
                            );
                            ctx.draw_lists[dl_idx].add_text_with_atlas(
                                &ctx.fonts,
                                t + u * 7.0 - Vec2::new(4.0, 7.0),
                                col,
                                label,
                            );
                        }
                    }
                }
                ctx.draw_lists[dl_idx].add_circle_filled(o, 4.5, im_col32(255, 255, 255, 255));
            }

            // Anchored TopRight FPS badge using Anchor helper!
            let badge_sz = Vec2::new(136.0, 26.0);
            let anchor_pos = anchor_point(img_rect, Anchor::TopRight);
            let badge_rect = Rect::from_pos_size(
                Vec2::new(anchor_pos.x - badge_sz.x - 10.0, anchor_pos.y + 10.0),
                badge_sz,
            );
            draw_fps_badge(
                &mut ctx.draw_lists[dl_idx],
                &ctx.fonts,
                badge_rect,
                self.frame_fps,
                self.frame_ms,
            );

            // Animated subtle drag-drop banner bottom-left.
            let target_alpha = if !self.last_dropped_asset.is_empty() { 1.0 } else { 0.0 };
            let badge_id = ctx.get_id_str("##DropBanner");
            let vis = animate_float(ctx, badge_id, target_alpha, 4.0);
            if vis > 0.02 {
                let mut buf = StackFmt::<96>::new();
                let _ = write!(&mut buf, "Material: {}", self.last_dropped_asset);
                let txt_pos = Vec2::new(img_rect.min.x + 12.0, img_rect.max.y - 26.0);
                let col = im_col32(230, 240, 255, (230.0 * vis) as u8);
                ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, txt_pos, col, buf.as_str());
            }
        }
        ctx.end();
    }

    fn draw_inspector_window(&mut self, ctx: &mut Context, detached: bool) {
        let flags = if detached {
            WindowFlags::NO_TITLE_BAR | WindowFlags::NO_RESIZE | WindowFlags::NO_MOVE | WindowFlags::NO_COLLAPSE
        } else {
            WindowFlags::NO_COLLAPSE | WindowFlags::NO_MOVE | WindowFlags::NO_RESIZE
        };
        if detached {
            ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            ctx.set_next_window_size(ctx.io.display_size, Cond::ALWAYS);
        }
        if ctx.begin_ex(PANEL_INSPECTOR, None, flags) {
            self.fonts.push_font(ctx, self.font_heading);
            text(ctx, "Inspector");
            self.fonts.pop_font(ctx);
            if !detached {
                ctx.same_line_ex(0.0, 12.0);
                if button(ctx, "Detach") {
                    self.toggle_detach_inspector();
                }
            } else {
                ctx.same_line_ex(0.0, 12.0);
                if button(ctx, "Reattach") {
                    self.toggle_detach_inspector();
                }
            }
            separator(ctx);

            if draw_inspector_panel(ctx, &mut self.inspector) {
                self.cube_tint = self.inspector.tint_rgba;
            }
            if begin_drag_drop_target(&mut self.drag_drop, ctx) {
                if let Some(asset_path) = accept_asset_drop(&mut self.drag_drop, ctx) {
                    let owned = asset_path.to_owned();
                    self.apply_asset_to_cube(&owned);
                }
                end_drag_drop_target(&mut self.drag_drop);
            }
        }
        ctx.end();
    }

    fn draw_asset_browser_panel(&mut self, ctx: &mut Context) {
        let flags = WindowFlags::NO_COLLAPSE | WindowFlags::NO_MOVE | WindowFlags::NO_RESIZE;
        if ctx.begin_ex(PANEL_ASSETS, None, flags) {
            let selected = draw_asset_browser(ctx, &mut self.assets);
            if let Some(asset_id) = selected
                && let Some(entry) = self.assets.entries.iter().find(|e| e.id == asset_id)
            {
                let name = entry.name.clone();
                if begin_asset_drag_source(&mut self.drag_drop, ctx, &name, &name) {
                    // Active drag source started!
                }
            }
            // Also provide explicit one-click draggable asset chips for effortless drag & drop!
            separator(ctx);
            text_disabled(ctx, "Quick drag materials onto 3D Viewport:");
            for (label, file) in [
                ("Hero Blue", "hero_blue.mat"),
                ("Lava Red", "lava_red.mat"),
                ("Forest Green", "forest_green.mat"),
                ("Amber Gold", "amber_gold.mat"),
                ("Cyber Purple", "cyber_purple.shader"),
            ] {
                let _ = button(ctx, label);
                let _ = begin_asset_drag_source(&mut self.drag_drop, ctx, file, label);
                ctx.same_line();
            }
            ctx.dummy(Vec2::new(1.0, 4.0));
        }
        ctx.end();
    }

    fn draw_console_panel(&mut self, ctx: &mut Context) {
        let flags = WindowFlags::NO_COLLAPSE | WindowFlags::NO_MOVE | WindowFlags::NO_RESIZE;
        if ctx.begin_ex(PANEL_CONSOLE, None, flags) {
            if button(ctx, "Console") {
                self.show_profiler_tab = false;
            }
            ctx.same_line();
            if button(ctx, "Profiler") {
                self.show_profiler_tab = true;
            }
            separator(ctx);

            if self.show_profiler_tab {
                draw_profiler_panel(ctx, &mut self.profiler);
            } else {
                self.fonts.push_font(ctx, self.font_small);
                for line in self.console_logs.iter().rev().take(12).rev() {
                    text(ctx, line);
                }
                self.fonts.pop_font(ctx);
            }
        }
        ctx.end();
    }
}

fn point_to_seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sqr();
    if len_sq <= 1e-6 {
        return (p - a).length();
    }
    let t = (((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / len_sq).clamp(0.0, 1.0);
    let closest = Vec2::new(a.x + ab.x * t, a.y + ab.y * t);
    (p - closest).length()
}
