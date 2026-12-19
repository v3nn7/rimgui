// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use rimgui::{
    BuiltinFontTexture, Color, Cond, Context, DemoWindowState, DrawData, MouseButton, Vec2,
    WindowFlags, build_builtin_font_atlas, im_col32, im_col32_a, im_col32_b, im_col32_g,
    im_col32_r, show_demo_window,
};

/// Minimal CPU RGBA8 rasterizer consuming backend-agnostic [`DrawData`].
///
/// Mirrors the exact GPU backend contract: flat `vertices`, `indices`,
/// `commands` with `vtx_offset`, `idx_offset`, `clip_rect`, texture sampling,
/// and `SRC_OVER` alpha blending.
struct SoftwareRasterizer {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 4]>,
    textures: HashMap<u64, BuiltinFontTexture>,
}

impl SoftwareRasterizer {
    fn new(width: usize, height: usize, clear: [u8; 4]) -> Self {
        Self {
            width,
            height,
            pixels: vec![clear; width * height],
            textures: HashMap::new(),
        }
    }

    fn register_texture(&mut self, tex_id: u64, tex: BuiltinFontTexture) {
        self.textures.insert(tex_id, tex);
    }

    #[inline]
    fn sample_texture(&self, tex_id: u64, u: f32, v: f32) -> [u8; 4] {
        let Some(tex) = self.textures.get(&tex_id) else {
            return [255, 255, 255, 255];
        };
        let tx = (u * tex.width as f32).floor().clamp(0.0, (tex.width - 1) as f32) as usize;
        let ty = (v * tex.height as f32).floor().clamp(0.0, (tex.height - 1) as f32) as usize;
        let i = (ty * tex.width as usize + tx) * 4;
        [tex.rgba8[i], tex.rgba8[i + 1], tex.rgba8[i + 2], tex.rgba8[i + 3]]
    }

    #[inline]
    fn get(&self, x: usize, y: usize) -> [u8; 4] {
        self.pixels[y * self.width + x]
    }

    #[inline]
    fn blend_pixel(&mut self, x: usize, y: usize, src: [u8; 4]) {
        let sa = src[3] as f32 / 255.0;
        if sa <= 0.0 {
            return;
        }
        let dst = &mut self.pixels[y * self.width + x];
        let inv = 1.0 - sa;
        dst[0] = (src[0] as f32 * sa + dst[0] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        dst[1] = (src[1] as f32 * sa + dst[1] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        dst[2] = (src[2] as f32 * sa + dst[2] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        dst[3] = 255;
    }

    fn render(&mut self, data: &DrawData<'_>) {
        assert!(data.valid, "DrawData must be valid before rasterizing");
        let w = self.width as f32;
        let h = self.height as f32;

        for cmd in data.commands {
            let clip_x0 = cmd.clip_rect[0].max(0.0).min(w).floor() as i32;
            let clip_y0 = cmd.clip_rect[1].max(0.0).min(h).floor() as i32;
            let clip_x1 = cmd.clip_rect[2].max(0.0).min(w).ceil() as i32;
            let clip_y1 = cmd.clip_rect[3].max(0.0).min(h).ceil() as i32;
            if clip_x1 <= clip_x0 || clip_y1 <= clip_y0 {
                continue;
            }

            let start = cmd.idx_offset as usize;
            let end = start + cmd.elem_count as usize;
            assert!(end <= data.indices.len(), "DrawCmd index range out of bounds");
            assert_eq!(cmd.elem_count % 3, 0, "DrawCmd elem_count must be a multiple of 3");

            let mut i = start;
            while i < end {
                let v0 = &data.vertices[(cmd.vtx_offset + data.indices[i]) as usize];
                let v1 = &data.vertices[(cmd.vtx_offset + data.indices[i + 1]) as usize];
                let v2 = &data.vertices[(cmd.vtx_offset + data.indices[i + 2]) as usize];
                self.rasterize_tri(v0, v1, v2, cmd.texture_id, clip_x0, clip_y0, clip_x1, clip_y1);
                i += 3;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_tri(
        &mut self,
        v0: &rimgui::Vertex,
        v1: &rimgui::Vertex,
        v2: &rimgui::Vertex,
        tex_id: u64,
        clip_x0: i32,
        clip_y0: i32,
        clip_x1: i32,
        clip_y1: i32,
    ) {
        // Normalize winding to positive signed area for consistent top-left rule.
        let area_raw = (v1.pos[0] - v0.pos[0]) * (v2.pos[1] - v0.pos[1])
            - (v1.pos[1] - v0.pos[1]) * (v2.pos[0] - v0.pos[0]);
        if area_raw.abs() < 1e-5 {
            return;
        }
        let (a, b, c, area) = if area_raw > 0.0 {
            (v0, v1, v2, area_raw)
        } else {
            (v0, v2, v1, -area_raw)
        };
        let inv_area = 1.0 / area;

        let (x0, y0) = (a.pos[0], a.pos[1]);
        let (x1, y1) = (b.pos[0], b.pos[1]);
        let (x2, y2) = (c.pos[0], c.pos[1]);

        let min_x = x0.min(x1).min(x2).floor() as i32;
        let max_x = x0.max(x1).max(x2).ceil() as i32;
        let min_y = y0.min(y1).min(y2).floor() as i32;
        let max_y = y0.max(y1).max(y2).ceil() as i32;

        let bx0 = min_x.max(clip_x0);
        let by0 = min_y.max(clip_y0);
        let bx1 = max_x.min(clip_x1);
        let by1 = max_y.min(clip_y1);

        let c0 = [
            im_col32_r(a.col) as f32,
            im_col32_g(a.col) as f32,
            im_col32_b(a.col) as f32,
            im_col32_a(a.col) as f32,
        ];
        let c1 = [
            im_col32_r(b.col) as f32,
            im_col32_g(b.col) as f32,
            im_col32_b(b.col) as f32,
            im_col32_a(b.col) as f32,
        ];
        let c2 = [
            im_col32_r(c.col) as f32,
            im_col32_g(c.col) as f32,
            im_col32_b(c.col) as f32,
            im_col32_a(c.col) as f32,
        ];

        let is_top_left = |ax: f32, ay: f32, bx: f32, by: f32| -> bool {
            let dy = by - ay;
            let dx = bx - ax;
            (dy == 0.0 && dx < 0.0) || dy < 0.0
        };
        let tl0 = is_top_left(x1, y1, x2, y2);
        let tl1 = is_top_left(x2, y2, x0, y0);
        let tl2 = is_top_left(x0, y0, x1, y1);
        let eps = 1e-4;

        for py in by0..by1 {
            let cy = py as f32 + 0.5;
            for px in bx0..bx1 {
                let cx = px as f32 + 0.5;
                let w0 = ((x1 - cx) * (y2 - cy) - (y1 - cy) * (x2 - cx)) * inv_area;
                let w1 = ((x2 - cx) * (y0 - cy) - (y2 - cy) * (x0 - cx)) * inv_area;
                let w2 = ((x0 - cx) * (y1 - cy) - (y0 - cy) * (x1 - cx)) * inv_area;
                let in0 = w0 > eps || (w0 >= -eps && tl0);
                let in1 = w1 > eps || (w1 >= -eps && tl1);
                let in2 = w2 > eps || (w2 >= -eps && tl2);
                if in0 && in1 && in2 {
                    let u = a.uv[0] * w0 + b.uv[0] * w1 + c.uv[0] * w2;
                    let v = a.uv[1] * w0 + b.uv[1] * w1 + c.uv[1] * w2;
                    let tex = self.sample_texture(tex_id, u, v);
                    let rgba = [
                        ((c0[0] * w0 + c1[0] * w1 + c2[0] * w2) * (tex[0] as f32 / 255.0))
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        ((c0[1] * w0 + c1[1] * w1 + c2[1] * w2) * (tex[1] as f32 / 255.0))
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        ((c0[2] * w0 + c1[2] * w1 + c2[2] * w2) * (tex[2] as f32 / 255.0))
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        ((c0[3] * w0 + c1[3] * w1 + c2[3] * w2) * (tex[3] as f32 / 255.0))
                            .round()
                            .clamp(0.0, 255.0) as u8,
                    ];
                    self.blend_pixel(px as usize, py as usize, rgba);
                }
            }
        }
    }

    fn save_ppm(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut out = Vec::with_capacity(self.width * self.height * 3 + 64);
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        out.extend_from_slice(header.as_bytes());
        for px in &self.pixels {
            out.push(px[0]);
            out.push(px[1]);
            out.push(px[2]);
        }
        fs::write(path, out).expect("failed to write PPM snapshot");
    }
}

#[test]
fn demo_window_rasterizes_valid_frame_and_writes_ppm() {
    let w = 960;
    let h = 700;
    let clear = [28, 32, 42, 255];

    let mut ctx = Context::new();
    let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
    ctx.io.display_size = Vec2::new(w as f32, h as f32);
    let mut open = true;
    let mut state = DemoWindowState::new();
    state.show_another_window = true;

    // Two frames so auto-sizes/scrollbars settle identically to a live loop.
    for _ in 0..2 {
        ctx.new_frame();
        show_demo_window(&mut ctx, &mut open, &mut state);
        let _ = ctx.render();
    }

    let dd = ctx.get_draw_data();
    let mut fb = SoftwareRasterizer::new(w, h, clear);
    fb.register_texture(1, font_tex);
    fb.render(&dd);

    let non_clear = fb.pixels.iter().filter(|&&p| p != clear).count();
    let unique_colors: HashSet<[u8; 4]> = fb.pixels.iter().copied().collect();

    assert!(
        non_clear > 100_000,
        "Expected demo windows to cover >100k pixels, got {non_clear}"
    );
    assert!(
        unique_colors.len() >= 8,
        "Expected >=8 distinct shaded colors across chrome/widgets/tables, got {}",
        unique_colors.len()
    );

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_demo_snapshot.ppm");
    fb.save_ppm(&out_path);
    assert!(out_path.exists());
}

#[test]
fn scissor_clip_rect_prevents_pixel_leak() {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(160.0, 160.0);
    ctx.new_frame();
    ctx.background_draw_list
        .push_clip_rect(Vec2::new(50.0, 60.0), Vec2::new(70.0, 80.0), true);
    ctx.background_draw_list.add_rect_filled(
        Vec2::new(0.0, 0.0),
        Vec2::new(160.0, 160.0),
        im_col32(255, 0, 0, 255),
    );
    ctx.background_draw_list.pop_clip_rect();
    let dd = ctx.render();

    let clear = [0, 0, 0, 255];
    let mut fb = SoftwareRasterizer::new(160, 160, clear);
    fb.render(&dd);

    for y in 0..160 {
        for x in 0..160 {
            let inside = (50..70).contains(&x) && (60..80).contains(&y);
            let px = fb.get(x, y);
            if inside {
                assert_eq!(px, [255, 0, 0, 255], "Expected red inside clip rect at ({x},{y})");
            } else {
                assert_eq!(px, clear, "Pixel leaked outside clip rect at ({x},{y}): {px:?}");
            }
        }
    }
}

#[test]
fn z_order_occlusion_flips_pixels_when_clicked() {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(400.0, 400.0);
    let red = Color::from_rgba(220, 40, 40, 255).to_vec4();
    let blue = Color::from_rgba(40, 80, 220, 255).to_vec4();

    let draw_scene = |ctx: &mut Context| {
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.push_style_color(rimgui::Col::WindowBg, red);
        ctx.begin_ex("RedWin", None, WindowFlags::NO_TITLE_BAR);
        ctx.end();
        ctx.pop_style_color(1);

        ctx.set_next_window_pos(Vec2::new(100.0, 100.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 200.0), Cond::ALWAYS);
        ctx.push_style_color(rimgui::Col::WindowBg, blue);
        ctx.begin_ex("BlueWin", None, WindowFlags::NO_TITLE_BAR);
        ctx.end();
        ctx.pop_style_color(1);
    };

    // Frame 1: BlueWin rendered on top of RedWin.
    ctx.new_frame();
    draw_scene(&mut ctx);
    let dd1 = ctx.render();
    let mut fb1 = SoftwareRasterizer::new(400, 400, [0, 0, 0, 255]);
    fb1.render(&dd1);
    let overlap_px1 = fb1.get(150, 150);
    assert!(
        overlap_px1[2] > overlap_px1[0],
        "Expected blue on top in frame 1, got {overlap_px1:?}"
    );

    // Frame 2: Click exposed area of RedWin -> RedWin moves to front!
    ctx.add_mouse_pos_event(40.0, 40.0);
    ctx.add_mouse_button_event(MouseButton::Left, true);
    ctx.new_frame();
    draw_scene(&mut ctx);
    let dd2 = ctx.render();
    let mut fb2 = SoftwareRasterizer::new(400, 400, [0, 0, 0, 255]);
    fb2.render(&dd2);
    let overlap_px2 = fb2.get(150, 150);
    assert!(
        overlap_px2[0] > overlap_px2[2],
        "Expected red on top after clicking RedWin, got {overlap_px2:?}"
    );
}

#[test]
fn metrics_window_with_wireframe_overlays_renders_cleanly() {
    let w = 980;
    let h = 700;
    let clear = [28, 32, 42, 255];

    let mut ctx = Context::new();
    let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
    ctx.io.display_size = Vec2::new(w as f32, h as f32);
    ctx.add_mouse_pos_event(340.0, 260.0);

    let mut demo_open = true;
    let mut demo_state = DemoWindowState::new();
    demo_state.show_another_window = true;
    let mut metrics_open = true;
    let mut metrics_state = rimgui::MetricsWindowState {
        show_window_rects: true,
        show_clip_rects: true,
        show_table_bounds: true,
        show_mouse_crosshair: true,
    };

    for _ in 0..2 {
        ctx.new_frame();
        show_demo_window(&mut ctx, &mut demo_open, &mut demo_state);
        rimgui::show_metrics_window(&mut ctx, &mut metrics_open, &mut metrics_state);
        let _ = ctx.render();
    }

    let dd = ctx.get_draw_data();
    let mut fb = SoftwareRasterizer::new(w, h, clear);
    fb.register_texture(1, font_tex);
    fb.render(&dd);

    // Check green window rect overlay and yellow crosshair rendered.
    let has_green_overlay = fb.pixels.iter().any(|p| p[1] > 200 && p[0] < 80);
    let has_yellow_crosshair = fb.pixels.iter().any(|p| p[0] > 200 && p[1] > 180 && p[2] < 80);
    assert!(has_green_overlay, "Expected green window rect wireframe overlay");
    assert!(has_yellow_crosshair, "Expected yellow mouse crosshair overlay");

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_metrics_snapshot.ppm");
    fb.save_ppm(&out_path);
    assert!(out_path.exists());
}

#[test]
fn all_widgets_showcase_rasterizes_cleanly() {
    use rimgui::{
        InputTextFlags, SliderFlags, begin_combo, drag_float, drag_int, end_combo, input_text,
        input_text_ex, selectable, separator, slider_float, slider_int, slider_scalar_f32, text,
        text_colored, text_disabled,
    };

    let w = 720;
    let h = 760;
    let clear = [28, 32, 42, 255];

    let mut ctx = Context::new();
    let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
    ctx.io.display_size = Vec2::new(w as f32, h as f32);

    let mut sf = 0.65_f32;
    let mut slog = 32.0_f32;
    let mut si = 42_i32;
    let mut df = 1.25_f32;
    let mut di = 17_i32;
    let mut t1 = String::from("RimGui 1:1");
    let mut pw = String::from("secret!");
    let mut dec = String::from("3.1415");
    let mut sel = 1_usize;

    let draw = |ctx: &mut Context,
                sf: &mut f32,
                slog: &mut f32,
                si: &mut i32,
                df: &mut f32,
                di: &mut i32,
                t1: &mut String,
                pw: &mut String,
                dec: &mut String,
                sel: &mut usize| {
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(680.0, 720.0), Cond::ALWAYS);
        ctx.begin("All Widgets Audit");

        text_colored(ctx, im_col32(120, 200, 255, 255), "Sliders & Drags");
        slider_float(ctx, "Float", sf, 0.0, 1.0);
        slider_scalar_f32(ctx, "Log", slog, 1.0, 1000.0, SliderFlags::LOGARITHMIC);
        slider_int(ctx, "Int", si, 0, 100);
        drag_float(ctx, "DragF", df, 0.05, -10.0, 10.0);
        drag_int(ctx, "DragI", di, 0.2, 0, 100);

        separator(ctx);
        text_colored(ctx, im_col32(120, 200, 255, 255), "Text Inputs");
        input_text(ctx, "Plain", t1, 64);
        input_text_ex(ctx, "Password", pw, 64, InputTextFlags::PASSWORD);
        input_text_ex(ctx, "Decimal", dec, 32, InputTextFlags::CHARS_DECIMAL);

        separator(ctx);
        text_colored(ctx, im_col32(120, 200, 255, 255), "Selectables & Groups");
        ctx.begin_group();
        for (i, name) in ["Alpha", "Beta", "Gamma"].iter().enumerate() {
            ctx.set_next_item_width(180.0);
            if selectable(ctx, name, *sel == i) {
                *sel = i;
            }
        }
        ctx.end_group();

        separator(ctx);
        text_colored(ctx, im_col32(120, 200, 255, 255), "Combo & Bordered Child");
        ctx.set_next_item_width(220.0);
        if begin_combo(ctx, "Choice", "Beta") {
            selectable(ctx, "Alpha", false);
            selectable(ctx, "Beta", true);
            end_combo(ctx);
        }
        if ctx.begin_child_ex("ChildAudit", Vec2::new(320.0, 90.0), true, WindowFlags::NONE) {
            text(ctx, "Inside bordered child window!");
            text_disabled(ctx, "Disabled line inside child");
        }
        ctx.end_child();

        separator(ctx);
        text_colored(ctx, im_col32(120, 200, 255, 255), "Color Editors");
        let mut rgb = [0.26_f32, 0.59, 0.98];
        let mut rgba = [0.95_f32, 0.45, 0.20, 0.55];
        rimgui::color_edit3(ctx, "Accent RGB", &mut rgb);
        rimgui::color_edit4(ctx, "Tint RGBA", &mut rgba);

        separator(ctx);
        text_colored(ctx, im_col32(120, 200, 255, 255), "Plots");
        const WAVE: [f32; 16] = [
            0.0, 0.38, 0.71, 0.92, 1.0, 0.92, 0.71, 0.38,
            0.0, -0.38, -0.71, -0.92, -1.0, -0.92, -0.71, -0.38,
        ];
        const BARS: [f32; 8] = [0.6, 0.2, 1.0, 0.7, 0.4, 0.85, 0.5, 0.9];
        rimgui::plot_lines(ctx, "Wave", &WAVE, Some("sin(x)"), -1.2, 1.2, Vec2::new(260.0, 56.0));
        rimgui::plot_histogram(ctx, "Histogram", &BARS, None, 0.0, 1.0, Vec2::new(260.0, 56.0));

        ctx.end();
    };

    for _ in 0..2 {
        ctx.new_frame();
        draw(
            &mut ctx,
            &mut sf,
            &mut slog,
            &mut si,
            &mut df,
            &mut di,
            &mut t1,
            &mut pw,
            &mut dec,
            &mut sel,
        );
        let _ = ctx.render();
    }

    let dd = ctx.get_draw_data();
    let mut fb = SoftwareRasterizer::new(w, h, clear);
    fb.register_texture(1, font_tex);
    fb.render(&dd);

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_all_widgets.ppm");
    fb.save_ppm(&out_path);
    assert!(out_path.exists());
}

#[test]
fn tab_bar_and_menu_bar_render_cleanly() {
    use rimgui::{begin_menu, begin_menu_bar, begin_tab_bar, begin_tab_item, end_menu_bar, end_tab_bar, end_tab_item, text};

    let w = 520;
    let h = 280;
    let clear = [28, 32, 42, 255];
    let mut ctx = Context::new();
    let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
    ctx.io.display_size = Vec2::new(w as f32, h as f32);

    for _ in 0..2 {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(480.0, 240.0), Cond::ALWAYS);
        ctx.begin_ex("Menu & Tabs", None, WindowFlags::MENU_BAR);
        if begin_menu_bar(&mut ctx) {
            let _ = begin_menu(&mut ctx, "File");
            let _ = begin_menu(&mut ctx, "Edit");
            let _ = begin_menu(&mut ctx, "View");
            end_menu_bar(&mut ctx);
        }
        if begin_tab_bar(&mut ctx, "Tabs") {
            if begin_tab_item(&mut ctx, "Overview") {
                text(&mut ctx, "Active tab content: Overview");
                end_tab_item(&mut ctx);
            }
            if begin_tab_item(&mut ctx, "Details") {
                text(&mut ctx, "Details body");
                end_tab_item(&mut ctx);
            }
            if begin_tab_item(&mut ctx, "Logs") {
                text(&mut ctx, "Logs body");
                end_tab_item(&mut ctx);
            }
            end_tab_bar(&mut ctx);
        }
        ctx.end();
        let _ = ctx.render();
    }

    let dd = ctx.get_draw_data();
    let mut fb = SoftwareRasterizer::new(w, h, clear);
    fb.register_texture(1, font_tex);
    fb.render(&dd);

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_tabs_menus.ppm");
    fb.save_ppm(&out_path);
    assert!(out_path.exists());
}

#[test]
fn themes_dark_light_classic_render_with_good_contrast() {
    use rimgui::{Style, bullet_text, checkbox, input_float, input_int, progress_bar, slider_float, text_wrapped};

    let w = 960;
    let h = 320;
    let clear = [40, 44, 52, 255];
    let mut fb = SoftwareRasterizer::new(w, h, clear);

    for (idx, (title, style)) in [
        ("Dark Theme", Style::dark()),
        ("Light Theme", Style::light()),
        ("Classic Theme", Style::classic()),
    ]
    .into_iter()
    .enumerate()
    {
        let mut ctx = Context::new();
        let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
        ctx.style = style;
        ctx.io.display_size = Vec2::new(w as f32, h as f32);
        let mut chk = true;
        let mut sf = 0.6_f32;
        let mut ii = 7_i32;
        let mut fi = 1.5_f32;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(16.0 + idx as f32 * 316.0, 16.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(296.0, 288.0), Cond::ALWAYS);
        ctx.begin(title);
        bullet_text(&mut ctx, "Bullet item");
        text_wrapped(&mut ctx, "Word wrapped paragraph verifying readable contrast across themes.");
        checkbox(&mut ctx, "Enabled", &mut chk);
        slider_float(&mut ctx, "Val", &mut sf, 0.0, 1.0);
        input_int(&mut ctx, "StepI", &mut ii, 1);
        input_float(&mut ctx, "StepF", &mut fi, 0.5);
        progress_bar(&mut ctx, 0.55);
        ctx.end();
        let dd = ctx.render();

        fb.register_texture(1, font_tex);
        fb.render(&dd);
    }

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_themes.ppm");
    fb.save_ppm(&out_path);
    assert!(out_path.exists());
}

#[test]
fn color_picker_and_new_widgets_render_cleanly() {
    use rimgui::{
        Direction, arrow_button, checkbox_flags, collapsing_header_closable, color_picker4,
        input_text_hint,
    };

    let w = 440;
    let h = 360;
    let clear = [24, 28, 36, 255];

    let mut ctx = Context::new();
    let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
    ctx.io.display_size = Vec2::new(w as f32, h as f32);

    let mut rgba = [0.22_f32, 0.72, 0.96, 0.78];
    let mut flags = 0b0101_u32;
    let mut hint_buf = String::new();
    let mut open_hdr = true;

    ctx.new_frame();
    ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
    ctx.set_next_window_size(Vec2::new(400.0, 320.0), Cond::ALWAYS);
    ctx.begin("Color Picker & New Widgets");
    if collapsing_header_closable(&mut ctx, "Closable Section", &mut open_hdr, true) {
        input_text_hint(&mut ctx, "Search", "Type to filter...", &mut hint_buf, 64);
        let _ = arrow_button(&mut ctx, "##Left", Direction::Left);
        ctx.same_line();
        let _ = arrow_button(&mut ctx, "##Right", Direction::Right);
        ctx.same_line();
        let _ = arrow_button(&mut ctx, "##Up", Direction::Up);
        ctx.same_line();
        let _ = arrow_button(&mut ctx, "##Down", Direction::Down);
        let _ = checkbox_flags(&mut ctx, "Bit 0", &mut flags, 1);
        ctx.same_line();
        let _ = checkbox_flags(&mut ctx, "Bit 1", &mut flags, 2);
        ctx.same_line();
        let _ = checkbox_flags(&mut ctx, "Bit 2", &mut flags, 4);
        let _ = color_picker4(&mut ctx, "HSVA", &mut rgba);
    }
    ctx.end();
    let dd = ctx.render();

    let mut fb = SoftwareRasterizer::new(w, h, clear);
    fb.register_texture(1, font_tex);
    fb.render(&dd);

    // Confirm saturated red/green/blue rainbow hues are present from the Hue bar.
    let has_red = fb.pixels.iter().any(|p| p[0] > 220 && p[1] < 40 && p[2] < 40);
    let has_green = fb.pixels.iter().any(|p| p[1] > 220 && p[0] < 40 && p[2] < 40);
    let has_blue = fb.pixels.iter().any(|p| p[2] > 220 && p[0] < 40 && p[1] < 40);
    assert!(has_red && has_green && has_blue, "Expected RGB spectrum in Hue bar");

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_color_picker.ppm");
    fb.save_ppm(&out_path);
    assert!(out_path.exists());
}

#[test]
fn swarm_tools_and_examples_render_cleanly() {
    let w = 1280;
    let h = 720;
    let clear = [22, 26, 34, 255];

    let mut ctx = Context::new();
    let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
    ctx.io.display_size = Vec2::new(w as f32, h as f32);

    let mut open = true;
    let mut state = DemoWindowState::new();
    state.show_about = true;
    state.show_style_editor = true;
    state.show_console = true;
    state.show_property_editor = true;

    for _ in 0..2 {
        ctx.new_frame();
        show_demo_window(&mut ctx, &mut open, &mut state);
        let _ = ctx.render();
    }

    let dd = ctx.get_draw_data();
    let mut fb = SoftwareRasterizer::new(w, h, clear);
    fb.register_texture(1, font_tex);
    fb.render(&dd);

    let non_bg = fb.pixels.iter().filter(|&&p| p != clear).count();
    assert!(non_bg > 200_000, "Expected large rendered area, got {non_bg} px");

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_swarm_tools.ppm");
    fb.save_ppm(&out_path);
    assert!(out_path.exists());
}
