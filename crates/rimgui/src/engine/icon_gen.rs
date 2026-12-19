// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Procedural RGBA8 editor icon atlas generator for `image`, `image_button`,
//! and asset/panel browsers.
//!
//! Icons are rendered into a single 4×4 tile atlas using analytical 2D signed
//! distance fields (SDFs) with crisp sub-pixel antialiasing. Pixels are stored
//! as pure white RGB `(255, 255, 255)` with coverage in the alpha channel so
//! callers can freely tint icons with any UI color.

use core::f32::consts::{FRAC_1_SQRT_2, PI};

use crate::types::Vec2;

const GRID_COLS: u32 = 4;
const GRID_ROWS: u32 = 4;

/// Built-in procedural editor icons packed into an [`IconAtlas`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EditorIcon {
    Play = 0,
    Pause = 1,
    Stop = 2,
    Folder = 3,
    File = 4,
    Mesh = 5,
    Texture = 6,
    Light = 7,
    Camera = 8,
    Gear = 9,
    Eye = 10,
    EyeOff = 11,
    Trash = 12,
    Detach = 13,
    Plus = 14,
    Search = 15,
}

impl EditorIcon {
    /// Every icon variant in atlas packing order.
    pub const ALL: [EditorIcon; 16] = [
        EditorIcon::Play,
        EditorIcon::Pause,
        EditorIcon::Stop,
        EditorIcon::Folder,
        EditorIcon::File,
        EditorIcon::Mesh,
        EditorIcon::Texture,
        EditorIcon::Light,
        EditorIcon::Camera,
        EditorIcon::Gear,
        EditorIcon::Eye,
        EditorIcon::EyeOff,
        EditorIcon::Trash,
        EditorIcon::Detach,
        EditorIcon::Plus,
        EditorIcon::Search,
    ];

    /// Total number of icons in [`EditorIcon`].
    #[inline]
    pub const fn count() -> usize {
        Self::ALL.len()
    }

    /// Zero-based tile index inside the 4×4 atlas grid.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Tightly packed RGBA8 texture atlas containing all [`EditorIcon`] glyphs.
#[derive(Clone, Debug)]
pub struct IconAtlas {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8 pixel buffer (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
    pub tex_id: u64,
    pub tile_size: u32,
}

impl IconAtlas {
    /// Returns normalized UV bounds `(uv0, uv1)` for `icon`.
    ///
    /// Applies a half-texel inset when `tile_size >= 2` so linear filtering
    /// never bleeds across neighboring tiles.
    pub fn uv_rect(&self, icon: EditorIcon) -> (Vec2, Vec2) {
        let idx = icon.index() as u32;
        let col = idx % GRID_COLS;
        let row = idx / GRID_COLS;

        let x0 = (col * self.tile_size) as f32;
        let y0 = (row * self.tile_size) as f32;
        let x1 = x0 + self.tile_size as f32;
        let y1 = y0 + self.tile_size as f32;

        let inset = if self.tile_size >= 2 { 0.5 } else { 0.0 };
        let inv_w = 1.0 / self.width.max(1) as f32;
        let inv_h = 1.0 / self.height.max(1) as f32;

        (
            Vec2::new((x0 + inset) * inv_w, (y0 + inset) * inv_h),
            Vec2::new((x1 - inset) * inv_w, (y1 - inset) * inv_h),
        )
    }
}

/// Generates a procedural 4×4 RGBA8 icon atlas for all [`EditorIcon`] variants.
///
/// A `tile_size` of `0` is clamped to `1` so the returned atlas always has
/// non-zero dimensions and valid UVs.
pub fn generate_editor_icon_atlas(tex_id: u64, tile_size: u32) -> IconAtlas {
    let tile_size = tile_size.max(1);
    let width = GRID_COLS * tile_size;
    let height = GRID_ROWS * tile_size;
    let mut rgba8 = vec![0u8; (width * height * 4) as usize];

    let inv_tile = 1.0 / tile_size as f32;
    let aa = (0.65 * 2.0 * inv_tile).max(1e-4);

    for icon in EditorIcon::ALL {
        let idx = icon.index() as u32;
        let origin_x = (idx % GRID_COLS) * tile_size;
        let origin_y = (idx / GRID_COLS) * tile_size;

        for ty in 0..tile_size {
            let ny = ((ty as f32 + 0.5) * inv_tile) * 2.0 - 1.0;
            for tx in 0..tile_size {
                let nx = ((tx as f32 + 0.5) * inv_tile) * 2.0 - 1.0;
                let alpha = sample_icon_alpha(icon, nx, ny, aa);
                if alpha > 0.0 {
                    let a = (alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    if a > 0 {
                        let px = origin_x + tx;
                        let py = origin_y + ty;
                        let offset = ((py * width + px) * 4) as usize;
                        rgba8[offset] = 255;
                        rgba8[offset + 1] = 255;
                        rgba8[offset + 2] = 255;
                        rgba8[offset + 3] = a;
                    }
                }
            }
        }
    }

    IconAtlas {
        width,
        height,
        rgba8,
        tex_id,
        tile_size,
    }
}

// ---------------------------------------------------------------------------
// SDF math helpers
// ---------------------------------------------------------------------------

#[inline]
fn sdf_alpha(d: f32, aa: f32) -> f32 {
    let t = ((aa - d) / (2.0 * aa)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sd_circle(px: f32, py: f32, cx: f32, cy: f32, r: f32) -> f32 {
    let dx = px - cx;
    let dy = py - cy;
    (dx * dx + dy * dy).sqrt() - r
}

#[inline]
fn sd_ring(px: f32, py: f32, cx: f32, cy: f32, r: f32, half_thick: f32) -> f32 {
    sd_circle(px, py, cx, cy, r).abs() - half_thick
}

#[inline]
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

#[inline]
fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > 0.0 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn sd_capsule(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32, r: f32) -> f32 {
    sd_segment(px, py, ax, ay, bx, by) - r
}

/// Exact winding-invariant signed distance to a triangle.
#[inline]
fn sd_triangle(px: f32, py: f32, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) -> f32 {
    let e0 = (p1.0 - p0.0, p1.1 - p0.1);
    let e1 = (p2.0 - p1.0, p2.1 - p1.1);
    let e2 = (p0.0 - p2.0, p0.1 - p2.1);

    let v0 = (px - p0.0, py - p0.1);
    let v1 = (px - p1.0, py - p1.1);
    let v2 = (px - p2.0, py - p2.1);

    let t0 = ((v0.0 * e0.0 + v0.1 * e0.1) / (e0.0 * e0.0 + e0.1 * e0.1)).clamp(0.0, 1.0);
    let t1 = ((v1.0 * e1.0 + v1.1 * e1.1) / (e1.0 * e1.0 + e1.1 * e1.1)).clamp(0.0, 1.0);
    let t2 = ((v2.0 * e2.0 + v2.1 * e2.1) / (e2.0 * e2.0 + e2.1 * e2.1)).clamp(0.0, 1.0);

    let pq0 = (v0.0 - e0.0 * t0, v0.1 - e0.1 * t0);
    let pq1 = (v1.0 - e1.0 * t1, v1.1 - e1.1 * t1);
    let pq2 = (v2.0 - e2.0 * t2, v2.1 - e2.1 * t2);

    let s = (e0.0 * e2.1 - e0.1 * e2.0).signum();
    let d0_2 = pq0.0 * pq0.0 + pq0.1 * pq0.1;
    let d1_2 = pq1.0 * pq1.0 + pq1.1 * pq1.1;
    let d2_2 = pq2.0 * pq2.0 + pq2.1 * pq2.1;

    let d0_s = s * (v0.0 * e0.1 - v0.1 * e0.0);
    let d1_s = s * (v1.0 * e1.1 - v1.1 * e1.0);
    let d2_s = s * (v2.0 * e2.1 - v2.1 * e2.0);

    let min_d2 = d0_2.min(d1_2).min(d2_2);
    let min_s = d0_s.min(d1_s).min(d2_s);
    -min_d2.sqrt() * min_s.signum()
}

/// Exact signed distance to an axis-aligned isosceles trapezoid centered at `(0, 0)`.
/// `top_hw` is the half-width at `y = -half_h`; `bottom_hw` is the half-width at `y = +half_h`.
#[inline]
fn sd_trapezoid(px: f32, py: f32, bottom_hw: f32, top_hw: f32, half_h: f32) -> f32 {
    let x = px.abs();
    let y = py;

    let cap_hw = if y < 0.0 { top_hw } else { bottom_hw };
    let ca_x = x - x.min(cap_hw);
    let ca_y = y.abs() - half_h;

    let ex = bottom_hw - top_hw;
    let ey = 2.0 * half_h;
    let vx = x - top_hw;
    let vy = y + half_h;
    let t = ((vx * ex + vy * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
    let cb_x = vx - ex * t;
    let cb_y = vy - ey * t;

    let s = if cb_x < 0.0 && ca_y < 0.0 { -1.0 } else { 1.0 };
    s * (ca_x * ca_x + ca_y * ca_y)
        .min(cb_x * cb_x + cb_y * cb_y)
        .sqrt()
}

#[inline]
fn sd_eye_almond(px: f32, py: f32, r: f32, cy_offset: f32) -> f32 {
    let d_top = sd_circle(px, py, 0.0, cy_offset, r);
    let d_bot = sd_circle(px, py, 0.0, -cy_offset, r);
    d_top.max(d_bot)
}

#[inline]
fn rotate_2d(px: f32, py: f32, angle: f32) -> (f32, f32) {
    let (s, c) = angle.sin_cos();
    (px * c - py * s, px * s + py * c)
}

// ---------------------------------------------------------------------------
// Per-icon SDF evaluators
// ---------------------------------------------------------------------------

fn sample_icon_alpha(icon: EditorIcon, x: f32, y: f32, aa: f32) -> f32 {
    match icon {
        EditorIcon::Play => {
            let d = sd_triangle(x, y, (-0.36, -0.48), (-0.36, 0.48), (0.46, 0.0)) - 0.07;
            sdf_alpha(d, aa)
        }
        EditorIcon::Pause => {
            let left = sd_rounded_box(x, y, -0.26, 0.0, 0.16, 0.54, 0.06);
            let right = sd_rounded_box(x, y, 0.26, 0.0, 0.16, 0.54, 0.06);
            sdf_alpha(left.min(right), aa)
        }
        EditorIcon::Stop => {
            let d = sd_rounded_box(x, y, 0.0, 0.0, 0.48, 0.48, 0.09);
            sdf_alpha(d, aa)
        }
        EditorIcon::Folder => {
            let tab = sd_rounded_box(x, y, -0.32, -0.34, 0.28, 0.16, 0.08);
            let back = sd_rounded_box(x, y, 0.0, 0.04, 0.62, 0.44, 0.10);
            let back_union = tab.min(back);
            let front = sd_rounded_box(x, y, 0.0, 0.14, 0.62, 0.36, 0.09);
            let crease = sd_capsule(x, y, -0.60, -0.20, 0.60, -0.20, 0.028);
            let a_back = sdf_alpha(back_union, aa) * 0.68;
            let a_front = sdf_alpha(front.max(-crease), aa);
            a_back.max(a_front)
        }
        EditorIcon::File => {
            let sheet = sd_rounded_box(x, y, 0.0, 0.0, 0.46, 0.62, 0.06);
            let cut_plane = (x * FRAC_1_SQRT_2 - y * FRAC_1_SQRT_2) - 0.52;
            let body = sheet.max(cut_plane);

            let ear = sd_triangle(x, y, (0.14, -0.62), (0.14, -0.30), (0.46, -0.30)) - 0.02;
            let ear_gap = ((x * FRAC_1_SQRT_2 - y * FRAC_1_SQRT_2) - 0.56).abs() - 0.03;

            let line1 = sd_capsule(x, y, -0.26, -0.02, 0.08, -0.02, 0.042);
            let line2 = sd_capsule(x, y, -0.26, 0.20, 0.26, 0.20, 0.042);
            let line3 = sd_capsule(x, y, -0.26, 0.42, 0.20, 0.42, 0.042);
            let lines = line1.min(line2).min(line3);

            let body_a = sdf_alpha(body.max(-lines), aa);
            let ear_a = sdf_alpha(ear.max(-ear_gap), aa) * 0.65;
            body_a.max(ear_a)
        }
        EditorIcon::Mesh => {
            let r = 0.62_f32;
            let vx = r * 0.866_025_4;
            let vy = r * 0.5;
            let v0 = (0.0, -r);
            let v1 = (vx, -vy);
            let v2 = (vx, vy);
            let v3 = (0.0, r);
            let v4 = (-vx, vy);
            let v5 = (-vx, -vy);

            let edge_r = 0.06;
            let outer = sd_capsule(x, y, v0.0, v0.1, v1.0, v1.1, edge_r)
                .min(sd_capsule(x, y, v1.0, v1.1, v2.0, v2.1, edge_r))
                .min(sd_capsule(x, y, v2.0, v2.1, v3.0, v3.1, edge_r))
                .min(sd_capsule(x, y, v3.0, v3.1, v4.0, v4.1, edge_r))
                .min(sd_capsule(x, y, v4.0, v4.1, v5.0, v5.1, edge_r))
                .min(sd_capsule(x, y, v5.0, v5.1, v0.0, v0.1, edge_r));

            let inner_r = 0.052;
            let inner = sd_capsule(x, y, 0.0, 0.0, v1.0, v1.1, inner_r)
                .min(sd_capsule(x, y, 0.0, 0.0, v3.0, v3.1, inner_r))
                .min(sd_capsule(x, y, 0.0, 0.0, v5.0, v5.1, inner_r));

            let top_face = sd_triangle(x, y, (0.0, 0.0), v5, v0)
                .min(sd_triangle(x, y, (0.0, 0.0), v0, v1));
            let left_face = sd_triangle(x, y, (0.0, 0.0), v3, v4)
                .min(sd_triangle(x, y, (0.0, 0.0), v4, v5));

            let wire_a = sdf_alpha(outer.min(inner), aa);
            let top_a = sdf_alpha(top_face, aa) * 0.34;
            let left_a = sdf_alpha(left_face, aa) * 0.16;
            wire_a.max(top_a).max(left_a)
        }
        EditorIcon::Texture => {
            let frame = sd_rounded_box(x, y, 0.0, 0.0, 0.60, 0.60, 0.10).abs() - 0.055;
            let inner_clip = sd_rounded_box(x, y, 0.0, 0.0, 0.50, 0.50, 0.05);

            let mut checker = f32::INFINITY;
            let cell_half = 0.125_f32;
            for gy in 0..4 {
                for gx in 0..4 {
                    if (gx + gy) % 2 == 0 {
                        let cx = -0.375 + gx as f32 * 0.25;
                        let cy = -0.375 + gy as f32 * 0.25;
                        let d = sd_rounded_box(x, y, cx, cy, cell_half, cell_half, 0.0);
                        checker = checker.min(d);
                    }
                }
            }

            let frame_a = sdf_alpha(frame, aa);
            let checker_a = sdf_alpha(checker.max(inner_clip), aa) * 0.85;
            frame_a.max(checker_a)
        }
        EditorIcon::Light => {
            let core = sd_circle(x, y, 0.0, 0.0, 0.26);
            let mut rays = f32::INFINITY;
            for i in 0..8 {
                let angle = i as f32 * (PI * 0.25);
                let (rx, ry) = rotate_2d(x, y, angle);
                rays = rays.min(sd_capsule(rx, ry, 0.42, 0.0, 0.62, 0.0, 0.06));
            }
            sdf_alpha(core.min(rays), aa)
        }
        EditorIcon::Camera => {
            let body = sd_rounded_box(x, y, -0.15, 0.04, 0.42, 0.34, 0.09);
            let viewfinder = sd_rounded_box(x, y, -0.22, -0.34, 0.17, 0.10, 0.05);
            let lens_cone = sd_trapezoid(y - 0.04, 0.44 - x, 0.13, 0.30, 0.17) - 0.04;
            let lens_hole = sd_circle(x, y, -0.15, 0.04, 0.125);
            let silhouette = body.min(viewfinder).min(lens_cone).max(-lens_hole);
            sdf_alpha(silhouette, aa)
        }
        EditorIcon::Gear => {
            let mut d = sd_circle(x, y, 0.0, 0.0, 0.43);
            for i in 0..8 {
                let angle = i as f32 * (PI * 0.25);
                let (rx, ry) = rotate_2d(x, y, angle);
                let tooth = sd_rounded_box(rx, ry, 0.46, 0.0, 0.16, 0.095, 0.035);
                d = d.min(tooth);
            }
            let hole = sd_circle(x, y, 0.0, 0.0, 0.20);
            sdf_alpha(d.max(-hole), aa)
        }
        EditorIcon::Eye => {
            let almond = sd_eye_almond(x, y, 0.78, 0.42).abs() - 0.065;
            let pupil = sd_circle(x, y, 0.0, 0.0, 0.20);
            sdf_alpha(almond.min(pupil), aa)
        }
        EditorIcon::EyeOff => {
            let almond = sd_eye_almond(x, y, 0.78, 0.42).abs() - 0.065;
            let pupil = sd_circle(x, y, 0.0, 0.0, 0.20);
            let eye = almond.min(pupil);
            let slash_gap = sd_capsule(x, y, -0.58, 0.58, 0.58, -0.58, 0.135);
            let slash = sd_capsule(x, y, -0.56, 0.56, 0.56, -0.56, 0.065);
            sdf_alpha(eye.max(-slash_gap).min(slash), aa)
        }
        EditorIcon::Trash => {
            let lid = sd_capsule(x, y, -0.50, -0.36, 0.50, -0.36, 0.062);
            let handle_top = sd_capsule(x, y, -0.18, -0.54, 0.18, -0.54, 0.055);
            let handle_l = sd_capsule(x, y, -0.18, -0.54, -0.18, -0.38, 0.055);
            let handle_r = sd_capsule(x, y, 0.18, -0.54, 0.18, -0.38, 0.055);

            let bin = sd_trapezoid(x, y - 0.16, 0.24, 0.34, 0.32) - 0.06;
            let slot_l = sd_capsule(x, y, -0.13, -0.02, -0.10, 0.38, 0.045);
            let slot_r = sd_capsule(x, y, 0.13, -0.02, 0.10, 0.38, 0.045);
            let body = bin.max(-slot_l).max(-slot_r);

            let d = lid
                .min(handle_top)
                .min(handle_l)
                .min(handle_r)
                .min(body);
            sdf_alpha(d, aa)
        }
        EditorIcon::Detach => {
            let frame = sd_rounded_box(x, y, -0.08, 0.08, 0.48, 0.48, 0.09).abs() - 0.062;
            let cutout = sd_rounded_box(x, y, 0.28, -0.28, 0.38, 0.38, 0.04);
            let open_frame = frame.max(-cutout);

            let shaft = sd_capsule(x, y, -0.04, 0.04, 0.52, -0.52, 0.062);
            let head_h = sd_capsule(x, y, 0.16, -0.52, 0.52, -0.52, 0.062);
            let head_v = sd_capsule(x, y, 0.52, -0.52, 0.52, -0.16, 0.062);

            sdf_alpha(open_frame.min(shaft).min(head_h).min(head_v), aa)
        }
        EditorIcon::Plus => {
            let h_bar = sd_capsule(x, y, -0.52, 0.0, 0.52, 0.0, 0.11);
            let v_bar = sd_capsule(x, y, 0.0, -0.52, 0.0, 0.52, 0.11);
            sdf_alpha(h_bar.min(v_bar), aa)
        }
        EditorIcon::Search => {
            let lens = sd_ring(x, y, -0.12, -0.12, 0.35, 0.075);
            let handle = sd_capsule(x, y, 0.16, 0.16, 0.54, 0.54, 0.085);
            sdf_alpha(lens.min(handle), aa)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile_alpha_stats(atlas: &IconAtlas, icon: EditorIcon) -> (usize, usize) {
        let idx = icon.index() as u32;
        let ox = (idx % GRID_COLS) * atlas.tile_size;
        let oy = (idx / GRID_COLS) * atlas.tile_size;
        let mut opaque_or_visible = 0usize;
        let mut antialiased = 0usize;

        for ty in 0..atlas.tile_size {
            for tx in 0..atlas.tile_size {
                let px = ox + tx;
                let py = oy + ty;
                let i = ((py * atlas.width + px) * 4) as usize;
                let a = atlas.rgba8[i + 3];
                if a > 0 {
                    opaque_or_visible += 1;
                    assert_eq!(atlas.rgba8[i], 255, "RGB should be pure white");
                    assert_eq!(atlas.rgba8[i + 1], 255, "RGB should be pure white");
                    assert_eq!(atlas.rgba8[i + 2], 255, "RGB should be pure white");
                }
                if a > 0 && a < 255 {
                    antialiased += 1;
                }
            }
        }
        (opaque_or_visible, antialiased)
    }

    fn uv_overlaps(a: (Vec2, Vec2), b: (Vec2, Vec2)) -> bool {
        let sep_x = a.1.x <= b.0.x || b.1.x <= a.0.x;
        let sep_y = a.1.y <= b.0.y || b.1.y <= a.0.y;
        !(sep_x || sep_y)
    }

    #[test]
    fn atlas_dimensions_and_metadata() {
        let atlas = generate_editor_icon_atlas(42, 32);
        assert_eq!(atlas.tex_id, 42);
        assert_eq!(atlas.tile_size, 32);
        assert_eq!(atlas.width, 128);
        assert_eq!(atlas.height, 128);
        assert_eq!(atlas.rgba8.len(), (128 * 128 * 4) as usize);
    }

    #[test]
    fn zero_tile_size_is_clamped() {
        let atlas = generate_editor_icon_atlas(7, 0);
        assert_eq!(atlas.tile_size, 1);
        assert_eq!(atlas.width, GRID_COLS);
        assert_eq!(atlas.height, GRID_ROWS);
        assert_eq!(atlas.rgba8.len(), (GRID_COLS * GRID_ROWS * 4) as usize);
    }

    #[test]
    fn every_icon_has_non_empty_antialiased_coverage() {
        let atlas = generate_editor_icon_atlas(1, 32);
        let tile_pixels = (atlas.tile_size * atlas.tile_size) as usize;
        for icon in EditorIcon::ALL {
            let (visible, aa_pixels) = tile_alpha_stats(&atlas, icon);
            assert!(visible > 0, "icon {icon:?} has no visible pixels");
            assert!(
                visible < tile_pixels,
                "icon {icon:?} fills entire tile without margin"
            );
            assert!(
                aa_pixels > 0,
                "icon {icon:?} should contain SDF-antialiased edge pixels"
            );
        }
    }

    #[test]
    fn every_icon_has_unique_non_overlapping_uv_rect() {
        let atlas = generate_editor_icon_atlas(99, 32);
        let rects: Vec<(Vec2, Vec2)> = EditorIcon::ALL
            .iter()
            .map(|&icon| atlas.uv_rect(icon))
            .collect();

        for (i, &(uv0, uv1)) in rects.iter().enumerate() {
            assert!(uv0.x >= 0.0 && uv0.y >= 0.0, "icon {i} uv0 below 0");
            assert!(uv1.x <= 1.0 && uv1.y <= 1.0, "icon {i} uv1 above 1");
            assert!(uv0.x < uv1.x && uv0.y < uv1.y, "icon {i} degenerate UV rect");

            for (j, &other) in rects.iter().enumerate().skip(i + 1) {
                assert_ne!(
                    (uv0, uv1),
                    other,
                    "icons {i} and {j} must have distinct UV rects"
                );
                assert!(
                    !uv_overlaps((uv0, uv1), other),
                    "icons {i} and {j} UV rects overlap: {:?} vs {:?}",
                    (uv0, uv1),
                    other
                );
            }
        }
    }

    #[test]
    fn distinct_icons_produce_distinct_bitmaps() {
        let atlas = generate_editor_icon_atlas(5, 24);
        let extract_tile = |icon: EditorIcon| -> Vec<u8> {
            let idx = icon.index() as u32;
            let ox = (idx % GRID_COLS) * atlas.tile_size;
            let oy = (idx / GRID_COLS) * atlas.tile_size;
            let mut buf = Vec::with_capacity((atlas.tile_size * atlas.tile_size) as usize);
            for ty in 0..atlas.tile_size {
                for tx in 0..atlas.tile_size {
                    let i = (((oy + ty) * atlas.width + (ox + tx)) * 4) as usize;
                    buf.push(atlas.rgba8[i + 3]);
                }
            }
            buf
        };

        let tiles: Vec<Vec<u8>> = EditorIcon::ALL.iter().copied().map(extract_tile).collect();
        for i in 0..tiles.len() {
            for j in (i + 1)..tiles.len() {
                assert_ne!(
                    tiles[i], tiles[j],
                    "icons {:?} and {:?} rendered identically",
                    EditorIcon::ALL[i],
                    EditorIcon::ALL[j]
                );
            }
        }
    }

    #[test]
    fn sd_triangle_sign_is_winding_invariant() {
        let cw = sd_triangle(0.2, 0.2, (0.0, 0.0), (1.0, 0.0), (0.0, 1.0));
        let ccw = sd_triangle(0.2, 0.2, (0.0, 0.0), (0.0, 1.0), (1.0, 0.0));
        assert!(cw < 0.0 && ccw < 0.0);
        assert!((cw - ccw).abs() < 1e-6);

        let out = sd_triangle(-0.5, 0.2, (0.0, 0.0), (1.0, 0.0), (0.0, 1.0));
        assert!(out > 0.0);
    }
}
