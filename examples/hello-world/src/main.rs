// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use rimgui::{
    Context, Vec2, build_builtin_font_atlas, button, checkbox, slider_float, text,
};

fn main() {
    let mut ctx = Context::new();
    let _font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);

    ctx.io.display_size = Vec2::new(800.0, 600.0);
    ctx.io.delta_time = 1.0 / 60.0;

    let mut enabled = true;
    let mut value = 0.5_f32;
    let mut clicks = 0_u32;

    for frame in 0..2 {
        ctx.new_frame();

        if ctx.begin("Hello, rimgui!") {
            text(&mut ctx, "Minimal headless example.");

            if button(&mut ctx, "Click me") {
                clicks += 1;
            }
            checkbox(&mut ctx, "Enabled", &mut enabled);
            slider_float(&mut ctx, "Value", &mut value, 0.0, 1.0);
        }
        ctx.end();

        let draw_data = ctx.render();
        println!(
            "frame {frame}: valid={}, vertices={}, indices={}, commands={}, clicks={clicks}, enabled={enabled}, value={value:.2}",
            draw_data.valid,
            draw_data.vertices.len(),
            draw_data.indices.len(),
            draw_data.commands.len(),
        );
    }
}
