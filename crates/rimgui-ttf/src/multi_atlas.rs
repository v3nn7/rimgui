// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Multi-font, multi-size shared RGBA8 atlas builder built on `ab_glyph`.
//!
//! Packs several font faces and pixel sizes (along with printable ASCII,
//! [`POLISH_CHARS`], and any caller-supplied extra glyphs) into a single
//! power-of-two RGBA8 texture that shares one 6×6 solid white pixel block at
//! `(1..7, 1..7)`.

use ab_glyph::{Font, FontRef, OutlinedGlyph, PxScale, ScaleFont};
use rimgui::{FontAtlas, FontGlyph, Vec2};

use crate::{POLISH_CHARS, TtfAtlasTexture};

/// Top-left inclusive coordinate of the reserved 6×6 solid white pixel block.
const WHITE_BLOCK_START: u32 = 1;
/// Bottom-right exclusive coordinate of the reserved 6×6 solid white pixel block.
const WHITE_BLOCK_END: u32 = 7;
/// Padding (in pixels) between packed glyphs and atlas borders.
const GLYPH_PAD: u32 = 2;
/// Starting X pen on the first shelf, clearing the white block with padding.
const FIRST_ROW_X: u32 = 10;
/// Starting Y pen on the first shelf.
const FIRST_ROW_Y: u32 = 2;
/// Minimum height of the first shelf so the first wrap clears the white block.
const FIRST_ROW_MIN_H: u32 = 10;
/// Minimum effective font pixel size clamped to match single-atlas rasterization.
const MIN_PX_SIZE: f32 = 6.0;

/// Power-of-two atlas dimensions tried in ascending area order up to 2048×2048.
const ATLAS_CANDIDATES: [(u32, u32); 7] = [
    (256, 256),
    (512, 256),
    (512, 512),
    (1024, 512),
    (1024, 1024),
    (2048, 1024),
    (2048, 2048),
];

/// Specification for a single font/size entry packed into a shared multi-atlas.
#[derive(Clone, Copy, Debug)]
pub struct FontRequest<'a> {
    pub name: &'a str,
    pub bytes: &'a [u8],
    pub px_size: f32,
    pub extra_chars: &'a str,
}

/// Output of [`build_multi_font_atlas`]: one shared RGBA8 texture and one
/// [`FontAtlas`] per [`FontRequest`], preserving request order.
#[derive(Clone, Debug)]
pub struct MultiAtlasResult {
    pub texture: TtfAtlasTexture,
    pub fonts: Vec<FontAtlas>,
}

struct GlyphItem {
    font_idx: usize,
    ch: char,
    advance_x: f32,
    bounds_min_x: f32,
    bounds_min_y: f32,
    w: u32,
    h: u32,
    outlined: OutlinedGlyph,
}

fn collect_chars(extra_chars: &str) -> Vec<char> {
    let mut chars: Vec<char> = (' '..='~').collect();
    for ch in POLISH_CHARS.chars().chain(extra_chars.chars()) {
        if !chars.contains(&ch) {
            chars.push(ch);
        }
    }
    chars
}

/// Shelf-packs glyph rectangles while reserving the top-left white pixel block.
fn try_pack_rects(sizes: &[(u32, u32)], tex_w: u32, tex_h: u32) -> Option<Vec<(u32, u32)>> {
    let mut placements = Vec::with_capacity(sizes.len());
    let mut pen_x = FIRST_ROW_X;
    let mut pen_y = FIRST_ROW_Y;
    let mut row_h = FIRST_ROW_MIN_H;

    for &(w, h) in sizes {
        let needed_x = pen_x.checked_add(w)?.checked_add(GLYPH_PAD)?;
        if needed_x >= tex_w {
            pen_x = GLYPH_PAD;
            pen_y = pen_y.checked_add(row_h)?.checked_add(GLYPH_PAD)?;
            row_h = 0;
        }
        let end_x = pen_x.checked_add(w)?.checked_add(GLYPH_PAD)?;
        let end_y = pen_y.checked_add(h)?.checked_add(GLYPH_PAD)?;
        if end_x >= tex_w || end_y >= tex_h {
            return None;
        }
        placements.push((pen_x, pen_y));
        pen_x = end_x;
        row_h = row_h.max(h);
    }

    Some(placements)
}

fn find_atlas_size_and_pack(sizes: &[(u32, u32)]) -> Option<(u32, u32, Vec<(u32, u32)>)> {
    for &(tex_w, tex_h) in &ATLAS_CANDIDATES {
        if let Some(placements) = try_pack_rects(sizes, tex_w, tex_h) {
            return Some((tex_w, tex_h, placements));
        }
    }
    None
}

/// Packs all requested fonts/sizes (each with printable ASCII, [`POLISH_CHARS`],
/// and `req.extra_chars`) into one shared power-of-two RGBA8 texture atlas with
/// a single 6×6 solid white pixel block at `(1..7, 1..7)`.
///
/// Automatically grows the atlas dimensions up to `2048×2048`. Returns `None`
/// if `requests` is empty, any font fails to parse, or the glyphs do not fit
/// within `2048×2048`.
pub fn build_multi_font_atlas(
    tex_id: u64,
    requests: &[FontRequest<'_>],
) -> Option<MultiAtlasResult> {
    if requests.is_empty() {
        return None;
    }

    let mut parsed_fonts = Vec::with_capacity(requests.len());
    for req in requests {
        parsed_fonts.push(FontRef::try_from_slice(req.bytes).ok()?);
    }

    let mut fonts = Vec::with_capacity(requests.len());
    let mut items = Vec::new();

    for (font_idx, (req, font)) in requests.iter().zip(parsed_fonts.iter()).enumerate() {
        let effective_px = req.px_size.max(MIN_PX_SIZE);
        let scale = PxScale::from(effective_px);
        let scaled = font.as_scaled(scale);
        let ascent = scaled.ascent();
        let descent = scaled.descent();
        let line_h = (ascent - descent).ceil();

        let mut atlas = FontAtlas::new();
        atlas.tex_id = tex_id;
        atlas.tex_id_white_pixel = tex_id;
        atlas.font_size = line_h;
        atlas.ascent = ascent;
        atlas.descent = descent;
        atlas.fallback_advance_x = effective_px * 0.5;

        for ch in collect_chars(req.extra_chars) {
            let gid = font.glyph_id(ch);
            let adv = scaled.h_advance(gid);
            let glyph = gid.with_scale(scale);
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                let gw = bounds.width().ceil().max(0.0) as u32;
                let gh = bounds.height().ceil().max(0.0) as u32;
                if gw == 0 || gh == 0 {
                    atlas.glyphs.insert(
                        ch,
                        FontGlyph {
                            codepoint: ch,
                            advance_x: adv,
                            ..FontGlyph::default()
                        },
                    );
                } else {
                    items.push(GlyphItem {
                        font_idx,
                        ch,
                        advance_x: adv,
                        bounds_min_x: bounds.min.x,
                        bounds_min_y: bounds.min.y,
                        w: gw,
                        h: gh,
                        outlined,
                    });
                }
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

        fonts.push(atlas);
    }

    // Sort tallest-first for tighter shelf packing across mixed font sizes.
    items.sort_unstable_by(|a, b| {
        b.h.cmp(&a.h)
            .then_with(|| b.w.cmp(&a.w))
            .then_with(|| a.font_idx.cmp(&b.font_idx))
            .then_with(|| a.ch.cmp(&b.ch))
    });

    let sizes: Vec<(u32, u32)> = items.iter().map(|it| (it.w, it.h)).collect();
    let (tex_w, tex_h, placements) = find_atlas_size_and_pack(&sizes)?;

    let mut rgba8 = vec![0u8; (tex_w as usize) * (tex_h as usize) * 4];

    // Reserve top-left 6×6 solid white block with 1px transparent padding so
    // linear filtering samples pure white at `tex_uv_white_pixel`.
    for py in WHITE_BLOCK_START..WHITE_BLOCK_END {
        for px in WHITE_BLOCK_START..WHITE_BLOCK_END {
            let i = ((py * tex_w + px) * 4) as usize;
            rgba8[i] = 255;
            rgba8[i + 1] = 255;
            rgba8[i + 2] = 255;
            rgba8[i + 3] = 255;
        }
    }

    let inv_w = 1.0 / tex_w as f32;
    let inv_h = 1.0 / tex_h as f32;
    let white_uv = Vec2::new(4.0 * inv_w, 4.0 * inv_h);

    for atlas in &mut fonts {
        atlas.tex_width = tex_w;
        atlas.tex_height = tex_h;
        atlas.tex_uv_white_pixel = white_uv;
    }

    for (item, (ox, oy)) in items.into_iter().zip(placements) {
        item.outlined.draw(|gx, gy, cov| {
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

        let atlas = &mut fonts[item.font_idx];
        let ascent = atlas.ascent;
        atlas.glyphs.insert(
            item.ch,
            FontGlyph {
                codepoint: item.ch,
                advance_x: item.advance_x,
                x0: item.bounds_min_x,
                y0: ascent + item.bounds_min_y,
                x1: item.bounds_min_x + item.w as f32,
                y1: ascent + item.bounds_min_y + item.h as f32,
                u0: ox as f32 * inv_w,
                v0: oy as f32 * inv_h,
                u1: (ox + item.w) as f32 * inv_w,
                v1: (oy + item.h) as f32 * inv_h,
            },
        );
    }

    Some(MultiAtlasResult {
        texture: TtfAtlasTexture {
            width: tex_w,
            height: tex_h,
            rgba8,
        },
        fonts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SYSTEM_FONT_CANDIDATES;

    #[test]
    fn rejects_empty_requests_and_invalid_bytes() {
        assert!(build_multi_font_atlas(1, &[]).is_none());
        let bad = [FontRequest {
            name: "invalid",
            bytes: b"not-a-ttf",
            px_size: 16.0,
            extra_chars: "",
        }];
        assert!(build_multi_font_atlas(1, &bad).is_none());
    }

    #[test]
    fn packer_grows_pot_and_rejects_oversized() {
        let small = [(12, 14); 8];
        let (w, h, pos) = find_atlas_size_and_pack(&small).expect("should fit in smallest atlas");
        assert_eq!((w, h), (256, 256));
        assert_eq!(pos.len(), small.len());
        for &(x, y) in &pos {
            assert!(x >= FIRST_ROW_X || y >= WHITE_BLOCK_END + GLYPH_PAD);
        }

        let medium = [(32, 32); 200];
        let (mw, mh, mpos) = find_atlas_size_and_pack(&medium).expect("should auto-grow");
        assert!(mw.is_power_of_two() && mh.is_power_of_two());
        assert!(mw <= 2048 && mh <= 2048);
        assert!(mw * mh > 256 * 256);
        assert_eq!(mpos.len(), medium.len());

        assert!(find_atlas_size_and_pack(&[(2048, 64)]).is_none());
        assert!(find_atlas_size_and_pack(&[(u32::MAX, 10)]).is_none());
    }

    #[test]
    fn packs_two_sizes_from_system_font_if_available() {
        let Some(bytes) = SYSTEM_FONT_CANDIDATES
            .iter()
            .find_map(|p| std::fs::read(p).ok())
        else {
            return;
        };

        let requests = [
            FontRequest {
                name: "body-14",
                bytes: &bytes,
                px_size: 14.0,
                extra_chars: POLISH_CHARS,
            },
            FontRequest {
                name: "heading-24",
                bytes: &bytes,
                px_size: 24.0,
                extra_chars: "",
            },
        ];

        let tex_id = 42;
        let result = build_multi_font_atlas(tex_id, &requests).expect("expected multi-font atlas");
        let tex = &result.texture;
        assert_eq!(result.fonts.len(), 2);
        assert!(tex.width.is_power_of_two() && tex.width <= 2048);
        assert!(tex.height.is_power_of_two() && tex.height <= 2048);
        assert_eq!(tex.rgba8.len(), (tex.width * tex.height * 4) as usize);

        // Verify entire 6x6 solid white block at (1..7, 1..7) and transparent border.
        for py in WHITE_BLOCK_START..WHITE_BLOCK_END {
            for px in WHITE_BLOCK_START..WHITE_BLOCK_END {
                let i = ((py * tex.width + px) * 4) as usize;
                assert_eq!(&tex.rgba8[i..i + 4], &[255, 255, 255, 255]);
            }
        }
        for &(bx, by) in &[(0, 4), (7, 4), (4, 0), (4, 7)] {
            let i = ((by * tex.width + bx) * 4) as usize;
            assert_eq!(&tex.rgba8[i..i + 4], &[0, 0, 0, 0]);
        }

        let expected_white_uv = Vec2::new(4.0 / tex.width as f32, 4.0 / tex.height as f32);
        assert!(result.fonts[0].font_size < result.fonts[1].font_size);

        let mut visible_rects = Vec::new();
        for atlas in &result.fonts {
            assert_eq!(atlas.tex_id, tex_id);
            assert_eq!(atlas.tex_id_white_pixel, tex_id);
            assert_eq!(atlas.tex_width, tex.width);
            assert_eq!(atlas.tex_height, tex.height);
            assert_eq!(atlas.tex_uv_white_pixel, expected_white_uv);

            for ch in ['A', 'z', '0', 'ą', 'ć', 'ę', 'ł', 'ń', 'ó', 'ś', 'ź', 'ż', 'Ą', 'Ż'] {
                let g = atlas.glyph(ch).expect("expected glyph in atlas");
                assert!(g.advance_x > 0.0);
                assert!(g.u0 >= 0.0 && g.u1 <= 1.0 && g.u0 <= g.u1);
                assert!(g.v0 >= 0.0 && g.v1 <= 1.0 && g.v0 <= g.v1);
            }

            for g in atlas.glyphs.values() {
                if g.u1 > g.u0 && g.v1 > g.v0 {
                    visible_rects.push((g.u0, g.v0, g.u1, g.v1));
                }
            }
        }

        // Verify no two packed glyphs across either font overlap.
        for i in 0..visible_rects.len() {
            let a = visible_rects[i];
            for &b in &visible_rects[i + 1..] {
                let separated = a.2 <= b.0 || b.2 <= a.0 || a.3 <= b.1 || b.3 <= a.1;
                assert!(separated, "overlapping glyph rects: {a:?} vs {b:?}");
            }
        }
    }
}
