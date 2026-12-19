// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use rimgui::{
    Context, SortDirection, TableColumnSortSpec, TableFlags, Vec2, begin_table_ex, end_table,
    table_get_sort_specs, table_headers_row, table_next_column, table_next_row, table_setup_column,
    table_setup_scroll_freeze, text,
};

#[derive(Clone, Copy, Debug)]
struct Item {
    id: u32,
    name: &'static str,
    category: &'static str,
    score: f32,
}

fn sort_items(items: &mut [Item], spec: &TableColumnSortSpec) {
    let dir = spec.sort_direction;
    items.sort_by(|a, b| match (spec.column_index, dir) {
        (0, SortDirection::Descending) => b.id.cmp(&a.id),
        (0, _) => a.id.cmp(&b.id),
        (1, SortDirection::Descending) => b.name.cmp(a.name),
        (1, _) => a.name.cmp(b.name),
        (2, SortDirection::Descending) => b.category.cmp(a.category),
        (2, _) => a.category.cmp(b.category),
        (3, SortDirection::Descending) => b.score.total_cmp(&a.score),
        (3, _) => a.score.total_cmp(&b.score),
        _ => a.id.cmp(&b.id),
    });
}

fn main() {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(1024.0, 768.0);
    ctx.io.delta_time = 1.0 / 60.0;

    let mut items = vec![
        Item { id: 1, name: "Atlas", category: "Render", score: 88.5 },
        Item { id: 2, name: "Docking", category: "Layout", score: 94.0 },
        Item { id: 3, name: "Tables", category: "Widget", score: 97.2 },
        Item { id: 4, name: "Input", category: "Core", score: 82.1 },
        Item { id: 5, name: "Menus", category: "Widget", score: 79.4 },
        Item { id: 6, name: "Clipping", category: "Render", score: 91.8 },
        Item { id: 7, name: "DragDrop", category: "Core", score: 85.0 },
        Item { id: 8, name: "Tooltips", category: "Widget", score: 76.3 },
    ];

    let flags = TableFlags::RESIZABLE
        | TableFlags::SORTABLE
        | TableFlags::SORT_TRISTATE
        | TableFlags::ROW_BG
        | TableFlags::BORDERS
        | TableFlags::SCROLL_Y;

    let frame_count = 4;
    for frame in 0..frame_count {
        ctx.new_frame();

        if ctx.begin("Tables Demo") {
            if begin_table_ex(
                &mut ctx,
                "MetricsTable",
                4,
                flags,
                Vec2::new(640.0, 180.0),
                0.0,
            ) {
                table_setup_scroll_freeze(&mut ctx, 0, 1);
                table_setup_column(&mut ctx, "ID");
                table_setup_column(&mut ctx, "Name");
                table_setup_column(&mut ctx, "Category");
                table_setup_column(&mut ctx, "Score");
                table_headers_row(&mut ctx);

                if let Some(specs) = table_get_sort_specs(&mut ctx) {
                    // Simulate a user selecting a new sort column on frame 2.
                    if frame == 2 {
                        specs.specs.clear();
                        specs.specs.push(TableColumnSortSpec {
                            column_index: 3,
                            sort_direction: SortDirection::Descending,
                            ..Default::default()
                        });
                        specs.specs_dirty = true;
                    }
                    if specs.specs_dirty {
                        if let Some(spec) = specs.specs.first() {
                            sort_items(&mut items, spec);
                        }
                        specs.specs_dirty = false;
                    }
                }

                for item in &items {
                    table_next_row(&mut ctx);
                    if table_next_column(&mut ctx) {
                        text(&mut ctx, &format!("{}", item.id));
                    }
                    if table_next_column(&mut ctx) {
                        text(&mut ctx, item.name);
                    }
                    if table_next_column(&mut ctx) {
                        text(&mut ctx, item.category);
                    }
                    if table_next_column(&mut ctx) {
                        text(&mut ctx, &format!("{:.1}", item.score));
                    }
                }

                end_table(&mut ctx);
            }
            ctx.end();
        }

        let draw_data = ctx.render();
        let top = &items[0];
        println!(
            "frame {frame}: valid={} vtx={} idx={} cmds={} top=({}, {}, {:.1})",
            draw_data.valid,
            draw_data.vertices.len(),
            draw_data.indices.len(),
            draw_data.commands.len(),
            top.id,
            top.name,
            top.score,
        );
    }
}
