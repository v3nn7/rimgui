// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Demonstrates building a shared multi-size TTF atlas with Polish diacritics
//! via [`rimgui_ttf::build_multi_font_atlas`], falling back to the pure-Rust
//! built-in 5×7 bitmap atlas when no system TTF is available.

use rimgui::{Context, Vec2, build_builtin_font_atlas, text};
use rimgui_ttf::{FontRequest, POLISH_CHARS, build_multi_font_atlas};

const FONT_TEX_ID: u64 = 1;

const SYSTEM_FONT_CANDIDATES: [&str; 5] = [
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "C:\\Windows\\Fonts\\consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
];

fn load_system_ttf_bytes() -> Option<(&'static str, Vec<u8>)> {
    SYSTEM_FONT_CANDIDATES
        .iter()
        .find_map(|&path| std::fs::read(path).ok().map(|bytes| (path, bytes)))
}

fn main() {
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(800.0, 600.0);
    ctx.io.delta_time = 1.0 / 60.0;

    let sample_text = format!("Zażółć gęślą jaźń — {POLISH_CHARS}");

    if let Some((path, font_bytes)) = load_system_ttf_bytes() {
        let requests = [
            FontRequest {
                name: "body-15",
                bytes: &font_bytes,
                px_size: 15.0,
                extra_chars: POLISH_CHARS,
            },
            FontRequest {
                name: "heading-22",
                bytes: &font_bytes,
                px_size: 22.0,
                extra_chars: POLISH_CHARS,
            },
        ];

        if let Some(multi) = build_multi_font_atlas(FONT_TEX_ID, &requests) {
            println!("Loaded system TTF: {path}");
            println!(
                "Shared multi-font atlas: {}x{} ({} bytes RGBA8, {} faces)",
                multi.texture.width,
                multi.texture.height,
                multi.texture.rgba8.len(),
                multi.fonts.len()
            );

            for (req, atlas) in requests.iter().zip(multi.fonts.iter()) {
                let polish_present = POLISH_CHARS
                    .chars()
                    .filter(|&ch| atlas.glyph(ch).is_some())
                    .count();
                println!(
                    "  face `{}`: line_h={:.1}px, glyphs={}, polish={}/{}",
                    req.name,
                    atlas.font_size,
                    atlas.glyphs.len(),
                    polish_present,
                    POLISH_CHARS.chars().count()
                );
            }

            ctx.fonts = multi.fonts[0].clone();
        } else {
            let tex = build_builtin_font_atlas(&mut ctx.fonts, FONT_TEX_ID);
            println!(
                "TTF rasterization failed for {path}; fell back to built-in atlas ({}x{}, {} glyphs)",
                tex.width,
                tex.height,
                ctx.fonts.glyphs.len()
            );
        }
    } else {
        let tex = build_builtin_font_atlas(&mut ctx.fonts, FONT_TEX_ID);
        println!(
            "No system TTF found; fell back to built-in atlas ({}x{}, {} bytes RGBA8, {} glyphs)",
            tex.width,
            tex.height,
            tex.rgba8.len(),
            ctx.fonts.glyphs.len()
        );
    }

    ctx.new_frame();
    if ctx.begin("Custom Font Demo") {
        text(&mut ctx, "RimGui multi-font atlas example");
        text(&mut ctx, &sample_text);
    }
    ctx.end();

    let draw_data = ctx.render();
    println!(
        "Rendered frame: valid={}, {} vertices, {} indices, {} draw commands",
        draw_data.valid,
        draw_data.vertices.len(),
        draw_data.indices.len(),
        draw_data.commands.len()
    );
}
