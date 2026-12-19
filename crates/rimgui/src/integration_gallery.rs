// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! End-to-end integration gallery combining core [`Context`], [`crate::widgets`],
//! [`crate::tables`], [`crate::tabs_menus`], and [`crate::engine`] modules into a
//! single multi-frame showcase without external dependencies, `unsafe`, global
//! mutable state, `Rc<RefCell<_>>`, or raw pointers.

use core::fmt::Write as _;

use crate::context::Context;
use crate::engine::hud_overlay::{
    ToastLevel, ToastQueue, draw_crosshair, draw_fps_badge, draw_stat_bar,
};
use crate::engine::profiler_panel::{FrameSample, ProfilerState, draw_profiler_panel};
use crate::engine::theme_presets::{EditorTheme, ThemeAnimator};
use crate::engine::toolbar::{EditorToolbarState, ToolbarAction, draw_editor_toolbar};
use crate::tables::{
    SortDirection, TableColumnFlags, TableFlags, begin_table_ex, end_table, table_get_sort_specs,
    table_headers_row, table_next_column, table_next_row, table_setup_column_ex,
    table_setup_scroll_freeze,
};
use crate::tabs_menus::{
    begin_menu, begin_menu_bar, begin_tab_bar, begin_tab_item, end_menu, end_menu_bar, end_tab_bar,
    end_tab_item, menu_item,
};
use crate::types::{
    Col, Cond, HoveredFlags, Id, Rect, StackFmt, Vec2, WindowFlags, im_col32,
};
use crate::widgets::{
    bullet_text, button, checkbox, collapsing_header_ex, color_edit3, drag_float, input_text_hint,
    progress_bar, selectable, separator, set_tooltip, slider_float, slider_int, small_button, text,
    text_colored, text_disabled, text_wrapped, tree_node_ex, tree_pop,
};

/// Default top offset below the docked editor toolbar.
const GALLERY_TOP_Y: f32 = 46.0;

/// Single row displayed inside the integration gallery's sortable subsystem table.
#[derive(Clone, Debug)]
pub struct GalleryRow {
    pub id: u32,
    pub name: &'static str,
    pub category: &'static str,
    pub budget_ms: f32,
    pub enabled: bool,
}

/// Persistent state for [`show_feature_gallery`].
///
/// Replaces any notion of global statics with explicit caller-owned state so the
/// gallery remains thread-safe, deterministic, and easy to unit test across frames.
#[derive(Clone, Debug)]
pub struct GalleryState {
    pub open: bool,
    pub frame_counter: u64,
    pub active_theme: EditorTheme,
    pub theme_animator: ThemeAnimator,
    pub toolbar: EditorToolbarState,
    pub profiler: ProfilerState,
    pub toasts: ToastQueue,
    pub show_toast_overlay: bool,
    pub show_crosshair: bool,
    pub show_fps_badge: bool,
    pub health_ratio: f32,
    pub checkbox_enabled: bool,
    pub slider_gain: f32,
    pub slider_iterations: i32,
    pub drag_exposure: f32,
    pub accent_color: [f32; 3],
    pub search_query: String,
    pub selected_row: Option<usize>,
    pub action_count: u32,
    pub last_toolbar_action: Option<ToolbarAction>,
    pub rows: Vec<GalleryRow>,
}

impl Default for GalleryState {
    fn default() -> Self {
        Self::new()
    }
}

impl GalleryState {
    /// Creates a new gallery state populated with representative engine subsystem rows.
    pub fn new() -> Self {
        let active_theme = EditorTheme::DearDark;
        let mut toasts = ToastQueue::default();
        toasts.push("Integration gallery ready", ToastLevel::Info, 4.0);

        Self {
            open: true,
            frame_counter: 0,
            active_theme,
            theme_animator: ThemeAnimator::new(active_theme),
            toolbar: EditorToolbarState::new(),
            profiler: ProfilerState::new(),
            toasts,
            show_toast_overlay: true,
            show_crosshair: false,
            show_fps_badge: true,
            health_ratio: 0.78,
            checkbox_enabled: true,
            slider_gain: 0.65,
            slider_iterations: 4,
            drag_exposure: 1.0,
            accent_color: [0.28, 0.66, 0.94],
            search_query: String::new(),
            selected_row: Some(0),
            action_count: 0,
            last_toolbar_action: None,
            rows: vec![
                GalleryRow {
                    id: 1,
                    name: "Core Layout",
                    category: "Context",
                    budget_ms: 0.45,
                    enabled: true,
                },
                GalleryRow {
                    id: 2,
                    name: "Basic Widgets",
                    category: "Widgets",
                    budget_ms: 0.80,
                    enabled: true,
                },
                GalleryRow {
                    id: 3,
                    name: "Sortable Tables",
                    category: "Tables",
                    budget_ms: 0.62,
                    enabled: true,
                },
                GalleryRow {
                    id: 4,
                    name: "Menus & Tabs",
                    category: "TabsMenus",
                    budget_ms: 0.25,
                    enabled: true,
                },
                GalleryRow {
                    id: 5,
                    name: "Editor Toolbar",
                    category: "Engine",
                    budget_ms: 0.30,
                    enabled: true,
                },
                GalleryRow {
                    id: 6,
                    name: "Profiler Panel",
                    category: "Engine",
                    budget_ms: 0.55,
                    enabled: true,
                },
                GalleryRow {
                    id: 7,
                    name: "HUD Overlays",
                    category: "Engine",
                    budget_ms: 0.18,
                    enabled: true,
                },
            ],
        }
    }

    /// Requests a smooth animated transition to `theme` and records a toast notification.
    pub fn set_theme(&mut self, theme: EditorTheme) {
        self.active_theme = theme;
        self.theme_animator.set_target(theme);
        self.toasts.push(theme.name(), ToastLevel::Info, 2.5);
    }

    /// Resets interactive widget controls back to their initial values.
    pub fn reset_controls(&mut self) {
        self.checkbox_enabled = true;
        self.slider_gain = 0.65;
        self.slider_iterations = 4;
        self.drag_exposure = 1.0;
        self.health_ratio = 0.78;
        self.search_query.clear();
        self.selected_row = Some(0);
        self.action_count = 0;
        self.toasts.push("Controls reset", ToastLevel::Success, 2.0);
    }
}

/// Case-insensitive ASCII substring check with zero heap allocation.
fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.len() > hb.len() {
        return false;
    }
    hb.windows(nb.len())
        .any(|w| w.iter().zip(nb).all(|(a, b)| a.eq_ignore_ascii_case(b)))
}

/// Renders the integrated end-to-end feature gallery for one frame.
///
/// Must be called between [`Context::new_frame`] and [`Context::render`].
pub fn show_feature_gallery(ctx: &mut Context, state: &mut GalleryState) {
    let dt = if ctx.io.delta_time.is_finite() && ctx.io.delta_time > 0.0 {
        ctx.io.delta_time
    } else {
        1.0 / 60.0
    };

    state.frame_counter = state.frame_counter.saturating_add(1);
    state.toasts.tick(dt);
    let _ = state.theme_animator.update(&mut ctx.style, dt);

    let frame_ms = (dt * 1000.0).clamp(0.1, 250.0);
    let sample = FrameSample {
        total_ms: frame_ms,
        ui_ms: frame_ms * 0.28,
        scene_ms: frame_ms * 0.45,
        gpu_ms: frame_ms * 0.27,
        draw_calls: ctx.draw_lists.len() as u32,
        vertices: ctx
            .draw_lists
            .iter()
            .map(|dl| dl.vtx_buffer.len() as u32)
            .sum(),
    };
    state.profiler.push_sample(sample);

    if !state.open {
        return;
    }

    // 1. Engine editor toolbar (owns its own docked top window when stack is empty).
    state.last_toolbar_action = draw_editor_toolbar(ctx, &mut state.toolbar);
    if state.last_toolbar_action.is_some() {
        state.action_count = state.action_count.saturating_add(1);
    }

    // 2. Main gallery window with menu bar and tabs.
    ctx.set_next_window_pos(Vec2::new(16.0, GALLERY_TOP_Y), Cond::FIRST_USE_EVER);
    ctx.set_next_window_size(Vec2::new(720.0, 520.0), Cond::FIRST_USE_EVER);

    let mut open = state.open;
    let expanded = ctx.begin_ex("RimGui Feature Gallery", Some(&mut open), WindowFlags::MENU_BAR);
    state.open = open;
    if !expanded {
        ctx.end();
        return;
    }

    draw_gallery_menu_bar(ctx, state);

    if begin_tab_bar(ctx, "GalleryTabs") {
        if begin_tab_item(ctx, "Overview") {
            draw_overview_tab(ctx, state);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Subsystems Table") {
            draw_table_tab(ctx, state);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Profiler") {
            draw_profiler_panel(ctx, &mut state.profiler);
            end_tab_item(ctx);
        }
        if begin_tab_item(ctx, "Theme & HUD") {
            draw_theme_and_hud_tab(ctx, state, frame_ms);
            end_tab_item(ctx);
        }
        end_tab_bar(ctx);
    }

    // Optional DrawList HUD overlay rendered inside the gallery viewport bounds.
    draw_hud_overlays(ctx, state, frame_ms);

    ctx.end();
}

fn draw_gallery_menu_bar(ctx: &mut Context, state: &mut GalleryState) {
    if !begin_menu_bar(ctx) {
        return;
    }

    if begin_menu(ctx, "File") {
        if menu_item(ctx, "Reset Controls", false) {
            state.reset_controls();
        }
        if menu_item(ctx, "Push Info Toast", false) {
            state
                .toasts
                .push("Manual toast triggered", ToastLevel::Success, 2.5);
        }
        if menu_item(ctx, "Close Gallery", false) {
            state.open = false;
        }
        end_menu(ctx);
    }

    if begin_menu(ctx, "Theme") {
        for theme in EditorTheme::ALL {
            if menu_item(ctx, theme.name(), state.active_theme == theme) {
                state.set_theme(theme);
            }
        }
        end_menu(ctx);
    }

    if begin_menu(ctx, "Overlays") {
        if menu_item(ctx, "FPS Badge", state.show_fps_badge) {
            state.show_fps_badge = !state.show_fps_badge;
        }
        if menu_item(ctx, "Toast Queue", state.show_toast_overlay) {
            state.show_toast_overlay = !state.show_toast_overlay;
        }
        if menu_item(ctx, "Crosshair", state.show_crosshair) {
            state.show_crosshair = !state.show_crosshair;
        }
        end_menu(ctx);
    }

    end_menu_bar(ctx);
}

fn draw_overview_tab(ctx: &mut Context, state: &mut GalleryState) {
    text(ctx, "End-to-end integration of Context, Widgets, Tables, Tabs/Menus, and Engine.");
    text_disabled(
        ctx,
        "Zero external deps, zero unsafe, zero static mut, zero Rc<RefCell<_>>.",
    );
    separator(ctx);

    let mut summary = StackFmt::<128>::new();
    let _ = write!(
        &mut summary,
        "Gallery frame: {} | Context frame: {} | Theme: {} | Actions: {}",
        state.frame_counter,
        ctx.frame_count,
        state.active_theme.name(),
        state.action_count
    );
    text_colored(ctx, ctx.get_color_u32(Col::CheckMark), summary.as_str());

    if button(ctx, "Trigger Action") {
        state.action_count = state.action_count.saturating_add(1);
        state
            .toasts
            .push("Action triggered", ToastLevel::Success, 2.0);
    }
    if ctx.is_item_hovered(HoveredFlags::NONE) {
        set_tooltip(ctx, "Increments action counter and queues a toast");
    }
    ctx.same_line();
    if small_button(ctx, "Reset##Overview") {
        state.reset_controls();
    }

    checkbox(ctx, "Enable pipeline", &mut state.checkbox_enabled);
    slider_float(ctx, "Gain", &mut state.slider_gain, 0.0, 2.0);
    slider_int(ctx, "Iterations", &mut state.slider_iterations, 1, 16);
    drag_float(ctx, "Exposure", &mut state.drag_exposure, 0.05, 0.1, 8.0);
    color_edit3(ctx, "Accent", &mut state.accent_color);
    progress_bar(ctx, (state.slider_gain * 0.5).clamp(0.0, 1.0));

    if collapsing_header_ex(ctx, "Hierarchy & Notes", true) {
        if tree_node_ex(ctx, "Covered Modules", true) {
            bullet_text(ctx, "context::Context lifecycle & windowing");
            bullet_text(ctx, "widgets: buttons, sliders, drags, color, text, tree");
            bullet_text(ctx, "tables: sortable multi-column view");
            bullet_text(ctx, "tabs_menus: menu bar and tab bar");
            bullet_text(ctx, "engine: toolbar, profiler_panel, theme_presets, hud_overlay");
            text_wrapped(
                ctx,
                "This gallery exercises every layer together across multiple frames to validate layout stability and DrawData integrity.",
            );
            tree_pop(ctx);
        }
    }
}

fn draw_table_tab(ctx: &mut Context, state: &mut GalleryState) {
    input_text_hint(
        ctx,
        "Filter##GalleryTable",
        "Filter subsystems...",
        &mut state.search_query,
        64,
    );

    let flags = TableFlags::BORDERS
        | TableFlags::ROW_BG
        | TableFlags::RESIZABLE
        | TableFlags::SORTABLE
        | TableFlags::SORT_TRISTATE;

    if !begin_table_ex(ctx, "GallerySubsystemsTable", 4, flags, Vec2::ZERO, 0.0) {
        return;
    }

    table_setup_scroll_freeze(ctx, 0, 1);
    table_setup_column_ex(
        ctx,
        "ID",
        TableColumnFlags::WIDTH_FIXED | TableColumnFlags::DEFAULT_SORT,
        48.0,
        Id(101),
    );
    table_setup_column_ex(ctx, "Subsystem", TableColumnFlags::WIDTH_STRETCH, 1.2, Id(102));
    table_setup_column_ex(ctx, "Module", TableColumnFlags::WIDTH_FIXED, 100.0, Id(103));
    table_setup_column_ex(ctx, "Budget (ms)", TableColumnFlags::WIDTH_FIXED, 96.0, Id(104));
    table_headers_row(ctx);

    if let Some(specs) = table_get_sort_specs(ctx)
        && specs.specs_dirty
    {
        if let Some(spec) = specs.specs.first() {
            let dir = spec.sort_direction;
            match spec.column_index {
                0 => state.rows.sort_by(|a, b| match dir {
                    SortDirection::Ascending | SortDirection::None => a.id.cmp(&b.id),
                    SortDirection::Descending => b.id.cmp(&a.id),
                }),
                1 => state.rows.sort_by(|a, b| match dir {
                    SortDirection::Ascending => a.name.cmp(b.name),
                    SortDirection::Descending => b.name.cmp(a.name),
                    SortDirection::None => a.id.cmp(&b.id),
                }),
                2 => state.rows.sort_by(|a, b| match dir {
                    SortDirection::Ascending => a.category.cmp(b.category),
                    SortDirection::Descending => b.category.cmp(a.category),
                    SortDirection::None => a.id.cmp(&b.id),
                }),
                3 => state.rows.sort_by(|a, b| match dir {
                    SortDirection::Ascending => a.budget_ms.total_cmp(&b.budget_ms),
                    SortDirection::Descending => b.budget_ms.total_cmp(&a.budget_ms),
                    SortDirection::None => a.id.cmp(&b.id),
                }),
                _ => {}
            }
        }
        specs.specs_dirty = false;
    }

    for (idx, row) in state.rows.iter_mut().enumerate() {
        if !contains_ascii_ci(row.name, &state.search_query)
            && !contains_ascii_ci(row.category, &state.search_query)
        {
            continue;
        }
        ctx.push_id_int(row.id as i32);
        table_next_row(ctx);

        if table_next_column(ctx) {
            let mut id_buf = StackFmt::<16>::new();
            let _ = write!(&mut id_buf, "{}", row.id);
            text(ctx, id_buf.as_str());
        }
        if table_next_column(ctx) {
            let is_selected = state.selected_row == Some(idx);
            if selectable(ctx, row.name, is_selected) {
                state.selected_row = Some(idx);
            }
        }
        if table_next_column(ctx) {
            text_disabled(ctx, row.category);
        }
        if table_next_column(ctx) {
            let mut ms_buf = StackFmt::<24>::new();
            let _ = write!(&mut ms_buf, "{:.2} ms", row.budget_ms);
            text(ctx, ms_buf.as_str());
        }

        ctx.pop_id();
    }

    end_table(ctx);
}

fn draw_theme_and_hud_tab(ctx: &mut Context, state: &mut GalleryState, frame_ms: f32) {
    text(ctx, "Editor Theme Presets");
    for (i, theme) in EditorTheme::ALL.iter().copied().enumerate() {
        if i > 0 && i % 4 != 0 {
            ctx.same_line();
        }
        if button(ctx, theme.name()) {
            state.set_theme(theme);
        }
    }

    separator(ctx);
    checkbox(ctx, "Show FPS Badge", &mut state.show_fps_badge);
    checkbox(ctx, "Show Toast Overlay", &mut state.show_toast_overlay);
    checkbox(ctx, "Show Crosshair", &mut state.show_crosshair);
    slider_float(ctx, "HUD Health Ratio", &mut state.health_ratio, 0.0, 1.0);

    if button(ctx, "Push Warning Toast") {
        state
            .toasts
            .push("Sample warning toast", ToastLevel::Warning, 3.0);
    }
    ctx.same_line();
    if button(ctx, "Clear Toasts") {
        state.toasts.clear();
    }

    let mut status = StackFmt::<96>::new();
    let _ = write!(
        &mut status,
        "Animating: {} | Active toasts: {} | Frame: {:.2} ms",
        state.theme_animator.is_animating(&ctx.style),
        state.toasts.len(),
        frame_ms
    );
    text_disabled(ctx, status.as_str());
}

fn draw_hud_overlays(ctx: &mut Context, state: &GalleryState, frame_ms: f32) {
    let win = &ctx.windows[ctx.current_window_idx.as_usize()];
    let dl_idx = win.draw_list_idx;
    let rect = Rect::from_pos_size(win.pos, win.size);

    let dl = &mut ctx.draw_lists[dl_idx];
    let fonts = &ctx.fonts;

    if state.show_fps_badge && rect.width() > 140.0 && rect.height() > 60.0 {
        let fps = 1000.0 / frame_ms.max(0.1);
        let badge_rect = Rect::from_pos_size(
            Vec2::new(rect.max.x - 128.0, rect.min.y + 30.0),
            Vec2::new(116.0, 24.0),
        );
        draw_fps_badge(dl, fonts, badge_rect, fps, frame_ms);
    }

    if state.show_crosshair && rect.width() > 40.0 && rect.height() > 40.0 {
        let center = Vec2::new(
            (rect.min.x + rect.max.x) * 0.5,
            (rect.min.y + rect.max.y) * 0.5,
        );
        draw_crosshair(dl, center, 8.0, 3.0, im_col32(240, 240, 240, 180));
    }

    if rect.width() > 160.0 && rect.height() > 36.0 {
        let bar_rect = Rect::from_pos_size(
            Vec2::new(rect.min.x + 12.0, rect.max.y - 16.0),
            Vec2::new(140.0, 6.0),
        );
        draw_stat_bar(
            dl,
            bar_rect,
            state.health_ratio,
            im_col32(24, 28, 34, 200),
            im_col32(72, 199, 116, 255),
            im_col32(255, 255, 255, 48),
            3.0,
        );
    }

    if state.show_toast_overlay {
        state.toasts.draw(dl, fonts, rect);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_context() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        ctx.io.delta_time = 1.0 / 60.0;
        ctx
    }

    #[test]
    fn gallery_multi_frame_produces_valid_draw_data() {
        let mut ctx = make_context();
        let mut state = GalleryState::new();

        for frame in 0..10 {
            ctx.io.delta_time = 1.0 / 60.0;
            if frame == 3 {
                state.set_theme(EditorTheme::GodotSlate);
            }
            if frame == 6 {
                state.show_crosshair = true;
                state.toasts.push("Mid-run toast", ToastLevel::Warning, 1.5);
            }

            ctx.new_frame();
            show_feature_gallery(&mut ctx, &mut state);
            let draw_data = ctx.render();

            assert!(draw_data.valid, "DrawData must be valid on frame {frame}");
            assert!(!draw_data.vertices.is_empty(), "expected vertices on frame {frame}");
            assert!(!draw_data.indices.is_empty(), "expected indices on frame {frame}");
            assert!(!draw_data.commands.is_empty(), "expected commands on frame {frame}");

            let vtx_len = draw_data.vertices.len() as u32;
            assert!(
                draw_data.indices.iter().all(|&i| i < vtx_len),
                "index out of bounds on frame {frame}"
            );
        }

        assert_eq!(state.frame_counter, 10);
        assert_eq!(state.profiler.len(), 10);
    }

    #[test]
    fn gallery_closed_state_still_ticks_safely() {
        let mut ctx = make_context();
        let mut state = GalleryState::new();
        state.open = false;

        ctx.new_frame();
        show_feature_gallery(&mut ctx, &mut state);
        let draw_data = ctx.render();

        assert!(draw_data.valid);
        assert_eq!(state.frame_counter, 1);
        assert_eq!(state.profiler.len(), 1);
    }

    #[test]
    fn gallery_reset_and_filter_helpers_work() {
        let mut state = GalleryState::new();
        state.action_count = 42;
        state.search_query.push_str("table");
        state.reset_controls();

        assert_eq!(state.action_count, 0);
        assert!(state.search_query.is_empty());
        assert_eq!(state.selected_row, Some(0));
        assert!(contains_ascii_ci("Sortable Tables", "table"));
        assert!(!contains_ascii_ci("HUD Overlays", "profiler"));
    }

    #[test]
    fn gallery_theme_transition_converges_over_frames() {
        let mut ctx = make_context();
        let mut state = GalleryState::new();
        state.set_theme(EditorTheme::CyberAmber);

        for _ in 0..120 {
            ctx.io.delta_time = 1.0 / 60.0;
            ctx.new_frame();
            show_feature_gallery(&mut ctx, &mut state);
            let _ = ctx.render();
        }

        assert!(!state.theme_animator.is_animating(&ctx.style));
        assert_eq!(state.theme_animator.current_theme(), EditorTheme::CyberAmber);
    }
}
