// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Headless demonstration of [`rimgui::engine::dock_layout::EditorDockLayout`].
//!
//! Walks through five phases across multiple frames without any OS window or GPU:
//! 1. Build the default 5-pane game-engine editor layout.
//! 2. Split the right (Inspector) pane to add a docked "Properties" sub-pane.
//! 3. Swap the docked windows between the left (Hierarchy) and Inspector panes.
//! 4. Resize the display viewport and adjust the root split ratio.
//! 5. Reset back to the default 5-pane layout.
//!
//! Run with:
//! `cargo run --manifest-path examples/docking-demo/Cargo.toml`

use rimgui::engine::dock_layout::{
    EditorDockLayout, EditorPanelNames, EditorSplitRatios, PANEL_ASSET_BROWSER, PANEL_CONSOLE,
    PANEL_HIERARCHY, PANEL_INSPECTOR, PANEL_VIEWPORT,
};
use rimgui::port::dock_space::{
    dock_builder_dock_window, dock_builder_finish, dock_builder_get_node,
    dock_builder_get_node_mut, dock_builder_split_node, dock_builder_undock_window,
    dock_node_apply_rect_to_windows,
};
use rimgui::{
    Cond, Context, Direction, Id, Rect, Vec2, WindowFlags, button, checkbox, progress_bar,
    separator, slider_float, text,
};

const TAB_BAR_HEIGHT: f32 = 20.0;
const TOP_BAR_HEIGHT: f32 = 24.0;
const PANEL_PROPERTIES: &str = "Properties";

struct PanelState {
    show_grid: bool,
    exposure: f32,
    frame_idx: u32,
}

fn format_rect(r: Rect) -> String {
    format!(
        "({:.0},{:.0}) {:.0}x{:.0}",
        r.min.x,
        r.min.y,
        r.width(),
        r.height()
    )
}

fn render_frame(
    ctx: &mut Context,
    layout: &mut EditorDockLayout,
    origin: Vec2,
    area_size: Vec2,
    extra_leaves: &[Id],
    panels: &[&str],
    state: &mut PanelState,
) {
    state.frame_idx += 1;
    ctx.new_frame();

    // Host window runs layout updates and splitter logic.
    ctx.set_next_window_pos(origin, Cond::ALWAYS);
    ctx.set_next_window_size(area_size, Cond::ALWAYS);
    if ctx.begin_ex("EditorHost", None, WindowFlags::NO_TITLE_BAR) {
        layout.update_and_apply(ctx, origin, area_size, TAB_BAR_HEIGHT);
        for &leaf_id in extra_leaves {
            if let Some(node) = dock_builder_get_node(&layout.dock, leaf_id) {
                dock_node_apply_rect_to_windows(ctx, node, TAB_BAR_HEIGHT);
            }
        }
    }
    ctx.end();

    // Render every docked panel window with lightweight interactive widgets.
    for &name in panels {
        if ctx.begin(name) {
            match name {
                PANEL_VIEWPORT => {
                    text(ctx, &format!("Frame #{}", state.frame_idx));
                    checkbox(ctx, "Show Grid", &mut state.show_grid);
                }
                PANEL_HIERARCHY => {
                    text(ctx, "Scene Root");
                    text(ctx, "  Camera");
                    text(ctx, "  Directional Light");
                }
                PANEL_INSPECTOR => {
                    slider_float(ctx, "Exposure", &mut state.exposure, 0.1, 4.0);
                    separator(ctx);
                    let _ = button(ctx, "Reset Transform");
                }
                PANEL_ASSET_BROWSER => {
                    text(ctx, "meshes/  textures/  shaders/");
                }
                PANEL_CONSOLE => {
                    text(ctx, "[info] headless dock frame rendered");
                    let frac = ((state.frame_idx % 10) as f32) / 10.0;
                    progress_bar(ctx, frac);
                }
                PANEL_PROPERTIES => {
                    text(ctx, "Tag: EditorOnly");
                    text(ctx, "Layer: Default");
                }
                _ => {
                    text(ctx, name);
                }
            }
        }
        ctx.end();
    }

    ctx.end_frame();
    let _ = ctx.render();
}

fn print_phase(
    label: &str,
    ctx: &Context,
    layout: &EditorDockLayout,
    panels: &[&str],
    splitters: &mut Vec<Rect>,
) {
    layout.collect_splitter_rects(splitters);
    let draw = ctx.get_draw_data();
    println!(
        "\n=== {label} === (splitters={}, valid={}, vtx={}, idx={}, cmds={})",
        splitters.len(),
        draw.valid,
        draw.vertices.len(),
        draw.indices.len(),
        draw.commands.len()
    );
    for &name in panels {
        if let Some(widx) = ctx.find_window_by_name(name) {
            let win = &ctx.windows[widx.as_usize()];
            let rect = Rect::from_pos_size(win.pos, win.size);
            println!("  {name:<15} {}", format_rect(rect));
        }
    }
}

fn main() {
    let initial_display = Vec2::new(1280.0, 720.0);
    let origin = Vec2::new(0.0, TOP_BAR_HEIGHT);
    let initial_area = Vec2::new(initial_display.x, initial_display.y - TOP_BAR_HEIGHT);

    let mut ctx = Context::new();
    ctx.io.display_size = initial_display;
    ctx.io.delta_time = 1.0 / 60.0;

    let panel_names = EditorPanelNames::default();
    let base_panels = [
        panel_names.viewport,
        panel_names.hierarchy,
        panel_names.inspector,
        panel_names.asset_browser,
        panel_names.console,
    ];
    let mut state = PanelState {
        show_grid: true,
        exposure: 1.0,
        frame_idx: 0,
    };
    let mut splitters = Vec::new();

    // Warmup frame so all panel windows exist in Context::windows before docking.
    ctx.new_frame();
    for name in base_panels {
        ctx.begin(name);
        ctx.end();
    }
    ctx.begin(PANEL_PROPERTIES);
    ctx.end();
    ctx.end_frame();

    // 1. Build the default 5-pane editor layout and render a frame.
    let mut layout = EditorDockLayout::new();
    let built = layout.build_default_layout(
        &ctx,
        origin,
        initial_area,
        EditorSplitRatios::default(),
        panel_names,
    );
    assert!(built, "failed to build default editor dock layout");
    render_frame(
        &mut ctx,
        &mut layout,
        origin,
        initial_area,
        &[],
        &base_panels,
        &mut state,
    );
    print_phase("1. Default 5-Pane Layout (1280x720)", &ctx, &layout, &base_panels, &mut splitters);

    // 2. Split the right (Inspector) pane to dock a new "Properties" sub-pane below it.
    let (properties_id, inspector_leaf_id) =
        dock_builder_split_node(&mut layout.dock, layout.ids.right, Direction::Down, 0.45)
            .expect("split right pane");
    let _ = dock_builder_dock_window(&ctx, &mut layout.dock, panel_names.inspector, inspector_leaf_id);
    let _ = dock_builder_dock_window(&ctx, &mut layout.dock, PANEL_PROPERTIES, properties_id);
    layout.ids.right = inspector_leaf_id;
    dock_builder_finish(&mut layout.dock, layout.ids.root);

    let extended_panels = [
        panel_names.viewport,
        panel_names.hierarchy,
        panel_names.inspector,
        PANEL_PROPERTIES,
        panel_names.asset_browser,
        panel_names.console,
    ];
    render_frame(
        &mut ctx,
        &mut layout,
        origin,
        initial_area,
        &[properties_id],
        &extended_panels,
        &mut state,
    );
    print_phase(
        "2. After Splitting Right -> Inspector + Properties",
        &ctx,
        &layout,
        &extended_panels,
        &mut splitters,
    );

    // 3. Swap the docked windows between the left pane and the Inspector leaf pane.
    let hierarchy_widx = ctx.find_window_by_name(panel_names.hierarchy).expect("Hierarchy");
    let inspector_widx = ctx.find_window_by_name(panel_names.inspector).expect("Inspector");
    let left_node = layout.ids.left;
    let inspector_node = layout.ids.right;

    let left_before = layout.work_rect_for(left_node, TAB_BAR_HEIGHT).expect("left rect");
    let insp_before = layout.work_rect_for(inspector_node, TAB_BAR_HEIGHT).expect("inspector rect");

    dock_builder_undock_window(&mut layout.dock, hierarchy_widx);
    dock_builder_undock_window(&mut layout.dock, inspector_widx);
    assert!(dock_builder_dock_window(&ctx, &mut layout.dock, panel_names.hierarchy, inspector_node));
    assert!(dock_builder_dock_window(&ctx, &mut layout.dock, panel_names.inspector, left_node));
    dock_builder_finish(&mut layout.dock, layout.ids.root);

    render_frame(
        &mut ctx,
        &mut layout,
        origin,
        initial_area,
        &[properties_id],
        &extended_panels,
        &mut state,
    );
    let hierarchy_win = &ctx.windows[hierarchy_widx.as_usize()];
    let inspector_win = &ctx.windows[inspector_widx.as_usize()];
    assert!((hierarchy_win.pos.x - insp_before.min.x).abs() < 1e-2);
    assert!((inspector_win.pos.x - left_before.min.x).abs() < 1e-2);
    print_phase(
        "3. After Swapping Hierarchy <-> Inspector",
        &ctx,
        &layout,
        &extended_panels,
        &mut splitters,
    );

    // 4. Resize display to 1600x900 and adjust the root bottom split ratio.
    let resized_display = Vec2::new(1600.0, 900.0);
    let resized_area = Vec2::new(resized_display.x, resized_display.y - TOP_BAR_HEIGHT);
    ctx.io.display_size = resized_display;
    if let Some(root) = dock_builder_get_node_mut(&mut layout.dock, layout.ids.root) {
        root.split_ratio = 0.65;
    }
    render_frame(
        &mut ctx,
        &mut layout,
        origin,
        resized_area,
        &[properties_id],
        &extended_panels,
        &mut state,
    );
    print_phase(
        "4. After Resizing to 1600x900 (root split_ratio=0.65)",
        &ctx,
        &layout,
        &extended_panels,
        &mut splitters,
    );

    // 5. Reset layout back to the default 5-pane configuration.
    assert!(layout.reset_layout(
        &ctx,
        origin,
        resized_area,
        EditorSplitRatios::default(),
        panel_names,
    ));
    render_frame(
        &mut ctx,
        &mut layout,
        origin,
        resized_area,
        &[],
        &base_panels,
        &mut state,
    );
    print_phase(
        "5. After Reset to Default 5-Pane Layout (1600x900)",
        &ctx,
        &layout,
        &base_panels,
        &mut splitters,
    );
}
