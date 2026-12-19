// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Optional pure-Rust TTF font atlas builder for RimGui using `ab_glyph`.
//!
//! Keeps core `rimgui` strictly zero-dependency while giving applications a
//! single-texture atlas containing both anti-aliased glyphs and the reserved
//! solid white pixel block for UI geometry.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use rimgui::{FontAtlas, FontGlyph, Vec2};

pub mod multi_atlas;
pub use multi_atlas::{FontRequest, MultiAtlasResult, build_multi_font_atlas};

/// Default Latin-Extended Polish diacritics included alongside printable ASCII.
pub const POLISH_CHARS: &str = "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ";

/// Rasterized RGBA8 font atlas texture ready for GPU upload.
#[derive(Clone, Debug)]
pub struct TtfAtlasTexture {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Candidate system font paths checked by [`load_system_ttf`].
const SYSTEM_FONT_CANDIDATES: [&str; 5] = [
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "C:\\Windows\\Fonts\\consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
];

/// Rasterizes printable ASCII plus [`POLISH_CHARS`] from in-memory TTF/OTF
/// bytes into `atlas`, returning the RGBA8 texture buffer to upload.
pub fn rasterize_ttf_bytes(
    atlas: &mut FontAtlas,
    tex_id: u64,
    font_bytes: &[u8],
    px_size: f32,
) -> Option<TtfAtlasTexture> {
    rasterize_ttf_bytes_ex(atlas, tex_id, font_bytes, px_size, POLISH_CHARS)
}

/// Rasterizes printable ASCII plus `extra_chars` from in-memory TTF/OTF bytes
/// into `atlas`, reserving a 6×6 white pixel block in `(1..7, 1..7)` so UI
/// geometry and text share a single texture bind with linear filtering.
pub fn rasterize_ttf_bytes_ex(
    atlas: &mut FontAtlas,
    tex_id: u64,
    font_bytes: &[u8],
    px_size: f32,
    extra_chars: &str,
) -> Option<TtfAtlasTexture> {
    let font = FontRef::try_from_slice(font_bytes).ok()?;
    let scale = PxScale::from(px_size.max(6.0));
    let scaled = font.as_scaled(scale);

    let mut chars: Vec<char> = (' '..='~').collect();
    for ch in extra_chars.chars() {
        if !chars.contains(&ch) {
            chars.push(ch);
        }
    }

    // Pick a compact atlas width/height suited to the requested pixel size.
    let (tex_w, tex_h) = if px_size <= 20.0 {
        (512u32, 256u32)
    } else if px_size <= 36.0 {
        (1024u32, 512u32)
    } else {
        (1024u32, 1024u32)
    };
    let mut rgba8 = vec![0u8; (tex_w * tex_h * 4) as usize];

    // Reserve top-left solid white block with 1px transparent padding so
    // linear filtering samples pure white at `tex_uv_white_pixel`.
    for py in 1..7 {
        for px in 1..7 {
            let i = ((py * tex_w + px) * 4) as usize;
            rgba8[i] = 255;
            rgba8[i + 1] = 255;
            rgba8[i + 2] = 255;
            rgba8[i + 3] = 255;
        }
    }

    let inv_w = 1.0 / tex_w as f32;
    let inv_h = 1.0 / tex_h as f32;
    let ascent = scaled.ascent();
    let descent = scaled.descent();
    let line_h = (ascent - descent).ceil();

    atlas.glyphs.clear();
    atlas.tex_id = tex_id;
    atlas.tex_id_white_pixel = tex_id;
    atlas.tex_uv_white_pixel = Vec2::new(4.0 * inv_w, 4.0 * inv_h);
    atlas.tex_width = tex_w;
    atlas.tex_height = tex_h;
    atlas.font_size = line_h;
    atlas.ascent = ascent;
    atlas.descent = descent;
    atlas.fallback_advance_x = px_size * 0.5;

    let mut pen_x = 10u32;
    let mut pen_y = 2u32;
    let mut row_h = 10u32;

    for ch in chars {
        let gid = font.glyph_id(ch);
        let adv = scaled.h_advance(gid);
        let glyph = gid.with_scale(scale);
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            let gw = bounds.width().ceil().max(0.0) as u32;
            let gh = bounds.height().ceil().max(0.0) as u32;

            if pen_x + gw + 2 >= tex_w {
                pen_x = 2;
                pen_y += row_h + 2;
                row_h = 0;
            }
            if pen_y + gh + 2 >= tex_h {
                break;
            }

            let ox = pen_x;
            let oy = pen_y;
            outlined.draw(|gx, gy, cov| {
                let px = ox + gx;
                let py = oy + gy;
                if px < tex_w && py < tex_h {
                    let i = ((py * tex_w + px) * 4) as usize;
                    let a = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgba8[i] = 255;
                    rgba8[i + 1] = 255;
                    rgba8[i + 2] = 255;
                    rgba8[i + 3] = a;
                }
            });

            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: adv,
                    x0: bounds.min.x,
                    y0: ascent + bounds.min.y,
                    x1: bounds.min.x + gw as f32,
                    y1: ascent + bounds.min.y + gh as f32,
                    u0: ox as f32 * inv_w,
                    v0: oy as f32 * inv_h,
                    u1: (ox + gw) as f32 * inv_w,
                    v1: (oy + gh) as f32 * inv_h,
                },
            );
            pen_x += gw + 2;
            row_h = row_h.max(gh);
        } else {
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: adv,
                    ..FontGlyph::default()
                },
            );
        }
    }

    Some(TtfAtlasTexture {
        width: tex_w,
        height: tex_h,
        rgba8,
    })
}

/// Attempts to load a crisp system sans-serif TTF font from standard OS paths
/// and rasterize it into `atlas`.
pub fn load_system_ttf(
    atlas: &mut FontAtlas,
    tex_id: u64,
    px_size: f32,
) -> Option<TtfAtlasTexture> {
    let bytes = SYSTEM_FONT_CANDIDATES
        .iter()
        .find_map(|p| std::fs::read(p).ok())?;
    rasterize_ttf_bytes(atlas, tex_id, &bytes, px_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_system_font_with_ascii_and_polish_glyphs_if_available() {
        let mut atlas = FontAtlas::new();
        let Some(tex) = load_system_ttf(&mut atlas, 7, 16.0) else {
            return;
        };
        assert_eq!(atlas.tex_id, 7);
        assert_eq!(tex.rgba8.len(), (tex.width * tex.height * 4) as usize);

        // Verify solid white pixel block at tex_uv_white_pixel.
        let wx = (atlas.tex_uv_white_pixel.x * tex.width as f32) as usize;
        let wy = (atlas.tex_uv_white_pixel.y * tex.height as f32) as usize;
        let idx = (wy * tex.width as usize + wx) * 4;
        assert_eq!(&tex.rgba8[idx..idx + 4], &[255, 255, 255, 255]);

        // ASCII + Polish diacritics loaded with valid UV bounds.
        for ch in ['A', 'z', '0', 'ą', 'ć', 'ę', 'ł', 'ń', 'ó', 'ś', 'ź', 'ż'] {
            let g = atlas.glyph(ch).expect("expected glyph in atlas");
            assert!(g.advance_x > 0.0);
            assert!(g.u0 >= 0.0 && g.u1 <= 1.0 && g.u0 <= g.u1);
            assert!(g.v0 >= 0.0 && g.v1 <= 1.0 && g.v0 <= g.v1);
        }
    }
}
