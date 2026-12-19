// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Color conversion, alpha blending, sRGB/linear transfer, and zero-allocation
//! hex formatting/parsing helpers matching Dear ImGui's color utilities.
//!
//! All packed `u32` colors use RimGui / Dear ImGui's `IM_COL32` byte layout:
//! `R` in bits `0..8`, `G` in `8..16`, `B` in `16..24`, `A` in `24..32`.

use core::fmt::Write as _;

use crate::types::{
    Color, IM_COL32_A_MASK, StackFmt, Vec4, im_col32, im_col32_a, im_col32_b, im_col32_g,
    im_col32_r,
};

const INV_255: f32 = 1.0 / 255.0;
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Byte length of an encoded `#RRGGBB` string.
pub const HEX_RGB_LEN: usize = 7;

/// Byte length of an encoded `#RRGGBBAA` string.
pub const HEX_RGBA_LEN: usize = 9;

#[inline]
fn f32_0_255_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 255.0) + 0.5) as u8
}

// ---------------------------------------------------------------------------
// Packed U32 <-> Float4 conversions (ImGui::ColorConvert*)
// ---------------------------------------------------------------------------

/// Converts a packed `IM_COL32` RGBA8 color to a normalized [`Vec4`]
/// matching `ImGui::ColorConvertU32ToFloat4`.
#[inline]
pub fn color_convert_u32_to_float4(in_col: u32) -> Vec4 {
    Color::from_u32(in_col).to_vec4()
}

/// Converts a normalized [`Vec4`] RGBA color (saturated to `[0.0, 1.0]`) to a
/// packed `IM_COL32` RGBA8 value matching `ImGui::ColorConvertFloat4ToU32`.
#[inline]
pub fn color_convert_float4_to_u32(in_col: Vec4) -> u32 {
    Color::from_vec4(in_col).to_u32()
}

/// Replaces the alpha channel of a packed `IM_COL32` color.
#[inline]
pub const fn color_with_alpha(col: u32, a: u8) -> u32 {
    Color::from_u32(col).with_alpha(a).to_u32()
}

/// Multiplies the alpha channel of a packed `IM_COL32` color by `alpha_mul`
/// (clamped to `[0.0, 1.0]`), matching `ImGui::GetColorU32(ImU32, float)` with
/// nearest-integer rounding.
#[inline]
pub fn color_mul_alpha(col: u32, alpha_mul: f32) -> u32 {
    if alpha_mul >= 1.0 {
        return col;
    }
    if alpha_mul.is_nan() || alpha_mul <= 0.0 {
        return col & !IM_COL32_A_MASK;
    }
    let a = f32_0_255_to_u8(im_col32_a(col) as f32 * alpha_mul);
    color_with_alpha(col, a)
}

// ---------------------------------------------------------------------------
// Alpha blending & interpolation (ImAlphaBlendColors / ImLerp)
// ---------------------------------------------------------------------------

/// Blends `col_b` over `col_a` using `col_b`'s alpha and returns an opaque
/// (`0xFF` alpha) packed color, matching Dear ImGui's `ImAlphaBlendColors`.
#[inline]
pub fn alpha_blend_colors(col_a: u32, col_b: u32) -> u32 {
    let a_b = im_col32_a(col_b);
    if a_b == 0 {
        return col_a | IM_COL32_A_MASK;
    }
    if a_b == 255 {
        return col_b | IM_COL32_A_MASK;
    }
    let t = a_b as f32 * INV_255;
    let r = im_col32_r(col_a) as f32 + (im_col32_r(col_b) as f32 - im_col32_r(col_a) as f32) * t;
    let g = im_col32_g(col_a) as f32 + (im_col32_g(col_b) as f32 - im_col32_g(col_a) as f32) * t;
    let b = im_col32_b(col_a) as f32 + (im_col32_b(col_b) as f32 - im_col32_b(col_a) as f32) * t;
    im_col32(f32_0_255_to_u8(r), f32_0_255_to_u8(g), f32_0_255_to_u8(b), 0xFF)
}

/// Straight-alpha Porter-Duff `src-over` compositing of `src` over `dst`,
/// preserving the resulting combined alpha in the output.
///
/// When `dst` is opaque (`a == 255`), this produces the same RGB result as
/// [`alpha_blend_colors`].
#[inline]
pub fn alpha_blend_colors_rgba(dst: u32, src: u32) -> u32 {
    let src_a_u8 = im_col32_a(src);
    if src_a_u8 == 0 {
        return dst;
    }
    let dst_a_u8 = im_col32_a(dst);
    if src_a_u8 == 255 || dst_a_u8 == 0 {
        return src;
    }
    let src_a = src_a_u8 as f32 * INV_255;
    let dst_a = dst_a_u8 as f32 * INV_255;
    let inv_src_a = 1.0 - src_a;
    let out_a = src_a + dst_a * inv_src_a;
    if out_a <= 0.0 {
        return 0;
    }
    let inv_out_a = 1.0 / out_a;
    let r = (im_col32_r(src) as f32 * src_a + im_col32_r(dst) as f32 * dst_a * inv_src_a)
        * inv_out_a;
    let g = (im_col32_g(src) as f32 * src_a + im_col32_g(dst) as f32 * dst_a * inv_src_a)
        * inv_out_a;
    let b = (im_col32_b(src) as f32 * src_a + im_col32_b(dst) as f32 * dst_a * inv_src_a)
        * inv_out_a;
    im_col32(
        f32_0_255_to_u8(r),
        f32_0_255_to_u8(g),
        f32_0_255_to_u8(b),
        f32_0_255_to_u8(out_a * 255.0),
    )
}

/// Straight-alpha Porter-Duff `src-over` compositing of `col_b` over `col_a`
/// in floating-point space.
#[inline]
pub fn alpha_blend_vec4(col_a: Vec4, col_b: Vec4) -> Vec4 {
    let a_a = col_a.w.clamp(0.0, 1.0);
    let a_b = col_b.w.clamp(0.0, 1.0);
    if a_b.is_nan() || a_b <= 0.0 {
        return col_a;
    }
    if a_b >= 1.0 || a_a.is_nan() || a_a <= 0.0 {
        return Vec4::new(col_b.x, col_b.y, col_b.z, a_b);
    }
    let inv_b = 1.0 - a_b;
    let out_a = a_b + a_a * inv_b;
    let inv_out_a = 1.0 / out_a;
    Vec4::new(
        (col_b.x * a_b + col_a.x * a_a * inv_b) * inv_out_a,
        (col_b.y * a_b + col_a.y * a_a * inv_b) * inv_out_a,
        (col_b.z * a_b + col_a.z * a_a * inv_b) * inv_out_a,
        out_a,
    )
}

/// Linearly interpolates two floating-point colors (`t` clamped to `[0.0, 1.0]`).
#[inline]
pub fn lerp_color_vec4(col_a: Vec4, col_b: Vec4, t: f32) -> Vec4 {
    let t = t.clamp(0.0, 1.0);
    Vec4::new(
        col_a.x + (col_b.x - col_a.x) * t,
        col_a.y + (col_b.y - col_a.y) * t,
        col_a.z + (col_b.z - col_a.z) * t,
        col_a.w + (col_b.w - col_a.w) * t,
    )
}

/// Linearly interpolates two packed `IM_COL32` colors (`t` clamped to `[0.0, 1.0]`).
#[inline]
pub fn lerp_color_u32(col_a: u32, col_b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let r = im_col32_r(col_a) as f32 + (im_col32_r(col_b) as f32 - im_col32_r(col_a) as f32) * t;
    let g = im_col32_g(col_a) as f32 + (im_col32_g(col_b) as f32 - im_col32_g(col_a) as f32) * t;
    let b = im_col32_b(col_a) as f32 + (im_col32_b(col_b) as f32 - im_col32_b(col_a) as f32) * t;
    let a = im_col32_a(col_a) as f32 + (im_col32_a(col_b) as f32 - im_col32_a(col_a) as f32) * t;
    im_col32(
        f32_0_255_to_u8(r),
        f32_0_255_to_u8(g),
        f32_0_255_to_u8(b),
        f32_0_255_to_u8(a),
    )
}

// ---------------------------------------------------------------------------
// sRGB <-> Linear conversions (IEC 61966-2-1)
// ---------------------------------------------------------------------------

/// Converts a single sRGB channel to linear space using the exact IEC 61966-2-1
/// transfer function. Non-positive values clamp to `0.0`; values above `1.0`
/// are preserved for extended-range colors.
#[inline]
pub fn srgb_to_linear_channel(c: f32) -> f32 {
    if c <= 0.0 {
        0.0
    } else if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a single linear channel to sRGB space using the exact IEC 61966-2-1
/// transfer function. Non-positive values clamp to `0.0`; values above `1.0`
/// are preserved for extended-range colors.
#[inline]
pub fn linear_to_srgb_channel(c: f32) -> f32 {
    if c <= 0.0 {
        0.0
    } else if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts the RGB channels of an sRGB [`Vec4`] to linear space, leaving
/// alpha (`w`) unchanged.
#[inline]
pub fn srgb_to_linear(col: Vec4) -> Vec4 {
    Vec4::new(
        srgb_to_linear_channel(col.x),
        srgb_to_linear_channel(col.y),
        srgb_to_linear_channel(col.z),
        col.w,
    )
}

/// Converts the RGB channels of a linear [`Vec4`] to sRGB space, leaving
/// alpha (`w`) unchanged.
#[inline]
pub fn linear_to_srgb(col: Vec4) -> Vec4 {
    Vec4::new(
        linear_to_srgb_channel(col.x),
        linear_to_srgb_channel(col.y),
        linear_to_srgb_channel(col.z),
        col.w,
    )
}

/// Converts an 8-bit sRGB channel value (`0..=255`) to linear `f32` (`0.0..=1.0`).
#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    srgb_to_linear_channel(v as f32 * INV_255)
}

/// Converts a linear channel value to an 8-bit sRGB byte (`0..=255`), saturated.
#[inline]
pub fn linear_to_srgb_u8(c: f32) -> u8 {
    (linear_to_srgb_channel(c).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Unpacks an sRGB `IM_COL32` color into a linear-RGB [`Vec4`] (alpha unchanged).
#[inline]
pub fn srgb_u32_to_linear_vec4(col: u32) -> Vec4 {
    srgb_to_linear(color_convert_u32_to_float4(col))
}

/// Encodes a linear-RGB [`Vec4`] into a packed sRGB `IM_COL32` color (alpha saturated).
#[inline]
pub fn linear_vec4_to_srgb_u32(col: Vec4) -> u32 {
    color_convert_float4_to_u32(linear_to_srgb(col))
}

// ---------------------------------------------------------------------------
// Hex #RRGGBB / #RRGGBBAA parse & format (zero-allocation)
// ---------------------------------------------------------------------------

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
const fn hex_byte(hi: u8, lo: u8) -> Option<u8> {
    let (Some(h), Some(l)) = (hex_nibble(hi), hex_nibble(lo)) else {
        return None;
    };
    Some((h << 4) | l)
}

#[inline]
const fn hex_pair(byte: u8, uppercase: bool) -> (u8, u8) {
    let table = if uppercase { HEX_UPPER } else { HEX_LOWER };
    (table[(byte >> 4) as usize], table[(byte & 0x0F) as usize])
}

#[inline]
const fn encode_hex_color_stack(
    col: u32,
    include_alpha: bool,
    include_hash: bool,
    uppercase: bool,
) -> ([u8; HEX_RGBA_LEN], usize) {
    let mut buf = [0u8; HEX_RGBA_LEN];
    let mut i = 0;
    if include_hash {
        buf[i] = b'#';
        i += 1;
    }
    let (r0, r1) = hex_pair(im_col32_r(col), uppercase);
    let (g0, g1) = hex_pair(im_col32_g(col), uppercase);
    let (b0, b1) = hex_pair(im_col32_b(col), uppercase);
    buf[i] = r0;
    buf[i + 1] = r1;
    buf[i + 2] = g0;
    buf[i + 3] = g1;
    buf[i + 4] = b0;
    buf[i + 5] = b1;
    i += 6;
    if include_alpha {
        let (a0, a1) = hex_pair(im_col32_a(col), uppercase);
        buf[i] = a0;
        buf[i + 1] = a1;
        i += 2;
    }
    (buf, i)
}

/// Parses a CSS/ImGui hex color (`#RRGGBB`, `RRGGBB`, `#RRGGBBAA`, or `RRGGBBAA`)
/// into a packed `IM_COL32` value. Case-insensitive and zero-allocation.
///
/// 6-digit forms default alpha to `0xFF`. Surrounding whitespace is ignored.
#[inline]
pub fn parse_hex_color(s: &str) -> Option<u32> {
    parse_hex_color_ex(s, false, 0xFF)
}

/// Extended hex color parser supporting optional shorthand `#RGB` / `#RGBA`
/// forms and a caller-supplied `default_alpha` when alpha is omitted (matching
/// Dear ImGui's hex input behavior preserving existing alpha).
pub fn parse_hex_color_ex(s: &str, allow_short: bool, default_alpha: u8) -> Option<u32> {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    let hex = if let Some(rest) = bytes.strip_prefix(b"#") {
        rest
    } else {
        bytes
    };

    match hex.len() {
        3 if allow_short => {
            let r = hex_nibble(hex[0])?;
            let g = hex_nibble(hex[1])?;
            let b = hex_nibble(hex[2])?;
            Some(im_col32(r * 17, g * 17, b * 17, default_alpha))
        }
        4 if allow_short => {
            let r = hex_nibble(hex[0])?;
            let g = hex_nibble(hex[1])?;
            let b = hex_nibble(hex[2])?;
            let a = hex_nibble(hex[3])?;
            Some(im_col32(r * 17, g * 17, b * 17, a * 17))
        }
        6 => {
            let r = hex_byte(hex[0], hex[1])?;
            let g = hex_byte(hex[2], hex[3])?;
            let b = hex_byte(hex[4], hex[5])?;
            Some(im_col32(r, g, b, default_alpha))
        }
        8 => {
            let r = hex_byte(hex[0], hex[1])?;
            let g = hex_byte(hex[2], hex[3])?;
            let b = hex_byte(hex[4], hex[5])?;
            let a = hex_byte(hex[6], hex[7])?;
            Some(im_col32(r, g, b, a))
        }
        _ => None,
    }
}

/// Parses a `#RRGGBB` / `#RRGGBBAA` hex color directly into a normalized [`Vec4`].
#[inline]
pub fn parse_hex_color_vec4(s: &str) -> Option<Vec4> {
    parse_hex_color(s).map(color_convert_u32_to_float4)
}

/// Encodes a packed `IM_COL32` color as uppercase ASCII `#RRGGBB` bytes.
#[inline]
pub const fn format_hex_rgb_bytes(col: u32) -> [u8; HEX_RGB_LEN] {
    let (r0, r1) = hex_pair(im_col32_r(col), true);
    let (g0, g1) = hex_pair(im_col32_g(col), true);
    let (b0, b1) = hex_pair(im_col32_b(col), true);
    [b'#', r0, r1, g0, g1, b0, b1]
}

/// Encodes a packed `IM_COL32` color as uppercase ASCII `#RRGGBBAA` bytes.
#[inline]
pub const fn format_hex_rgba_bytes(col: u32) -> [u8; HEX_RGBA_LEN] {
    let (r0, r1) = hex_pair(im_col32_r(col), true);
    let (g0, g1) = hex_pair(im_col32_g(col), true);
    let (b0, b1) = hex_pair(im_col32_b(col), true);
    let (a0, a1) = hex_pair(im_col32_a(col), true);
    [b'#', r0, r1, g0, g1, b0, b1, a0, a1]
}

/// Formats a packed `IM_COL32` color as uppercase `#RRGGBB` in a [`StackFmt`].
#[inline]
pub fn format_hex_rgb(col: u32) -> StackFmt<HEX_RGB_LEN> {
    let mut out = StackFmt::new();
    let _ = format_hex_color_ex(col, &mut out, false, true, true);
    out
}

/// Formats a packed `IM_COL32` color as uppercase `#RRGGBBAA` in a [`StackFmt`].
#[inline]
pub fn format_hex_rgba(col: u32) -> StackFmt<HEX_RGBA_LEN> {
    let mut out = StackFmt::new();
    let _ = format_hex_color_ex(col, &mut out, true, true, true);
    out
}

/// Appends a formatted hex color into `out` without heap allocation.
///
/// Returns `false` without modifying `out` if the remaining capacity is too small.
#[inline]
pub fn format_hex_color_ex<const N: usize>(
    col: u32,
    out: &mut StackFmt<N>,
    include_alpha: bool,
    include_hash: bool,
    uppercase: bool,
) -> bool {
    let (buf, len) = encode_hex_color_stack(col, include_alpha, include_hash, uppercase);
    if len > N - out.len() {
        return false;
    }
    let Ok(s) = core::str::from_utf8(&buf[..len]) else {
        return false;
    };
    out.write_str(s).is_ok()
}

/// Writes a formatted hex color into a caller-provided byte slice and returns
/// the formatted UTF-8 subslice, or `None` if `buf` is too small.
#[inline]
pub fn format_hex_color_str(
    col: u32,
    buf: &mut [u8],
    include_alpha: bool,
    include_hash: bool,
    uppercase: bool,
) -> Option<&str> {
    let (tmp, len) = encode_hex_color_stack(col, include_alpha, include_hash, uppercase);
    if buf.len() < len {
        return None;
    }
    buf[..len].copy_from_slice(&tmp[..len]);
    core::str::from_utf8(&buf[..len]).ok()
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn u32_float4_roundtrip_and_saturation() {
        let c = im_col32(0x12, 0x34, 0xAB, 0xFF);
        let v = color_convert_u32_to_float4(c);
        assert!(approx_eq(v.x, 0x12 as f32 / 255.0, 1e-6));
        assert!(approx_eq(v.y, 0x34 as f32 / 255.0, 1e-6));
        assert!(approx_eq(v.z, 0xAB as f32 / 255.0, 1e-6));
        assert!(approx_eq(v.w, 1.0, 1e-6));
        assert_eq!(color_convert_float4_to_u32(v), c);

        // Exhaustive single-channel roundtrip for all 256 byte values.
        for b in 0..=255u8 {
            let packed = im_col32(b, b, b, b);
            assert_eq!(color_convert_float4_to_u32(color_convert_u32_to_float4(packed)), packed);
        }

        // Saturation & NaN handling.
        assert_eq!(
            color_convert_float4_to_u32(Vec4::new(-0.5, 1.5, 0.5, f32::NAN)),
            im_col32(0, 255, 128, 0)
        );
    }

    #[test]
    fn alpha_helpers() {
        let col = im_col32(10, 20, 30, 200);
        assert_eq!(color_with_alpha(col, 50), im_col32(10, 20, 30, 50));
        assert_eq!(color_mul_alpha(col, 1.0), col);
        assert_eq!(color_mul_alpha(col, 2.0), col);
        assert_eq!(color_mul_alpha(col, 0.0), im_col32(10, 20, 30, 0));
        assert_eq!(color_mul_alpha(col, -1.0), im_col32(10, 20, 30, 0));
        assert_eq!(color_mul_alpha(col, 0.5), im_col32(10, 20, 30, 100));
        assert_eq!(color_mul_alpha(col, f32::NAN), im_col32(10, 20, 30, 0));
    }

    #[test]
    fn alpha_blend_imgui_semantics() {
        let red_half = im_col32(255, 0, 0, 128);
        let blue_opaque = im_col32(0, 0, 255, 255);
        let trans = im_col32(255, 255, 0, 0);

        assert_eq!(alpha_blend_colors(blue_opaque, trans), blue_opaque);
        assert_eq!(alpha_blend_colors(im_col32(0, 0, 255, 40), trans), blue_opaque);
        assert_eq!(alpha_blend_colors(blue_opaque, im_col32(255, 0, 0, 255)), im_col32(255, 0, 0, 255));
        assert_eq!(alpha_blend_colors(blue_opaque, red_half), im_col32(128, 0, 127, 255));

        // Porter-Duff RGBA matches opaque ImAlphaBlendColors when dst is opaque.
        assert_eq!(
            alpha_blend_colors_rgba(blue_opaque, red_half),
            alpha_blend_colors(blue_opaque, red_half)
        );
        // Transparent dst returns src unchanged.
        assert_eq!(alpha_blend_colors_rgba(0, red_half), red_half);
        // Transparent src returns dst unchanged.
        assert_eq!(alpha_blend_colors_rgba(im_col32(10, 20, 30, 100), trans), im_col32(10, 20, 30, 100));

        // Two semi-transparent layers combine alpha properly.
        let blended = alpha_blend_colors_rgba(im_col32(0, 0, 255, 128), red_half);
        assert_eq!(im_col32_a(blended), 192);
        assert_eq!(im_col32_r(blended), 170);
        assert_eq!(im_col32_g(blended), 0);
        assert_eq!(im_col32_b(blended), 85);

        // Vec4 Porter-Duff.
        let v = alpha_blend_vec4(Vec4::new(0.0, 0.0, 1.0, 0.5), Vec4::new(1.0, 0.0, 0.0, 0.5));
        assert!(approx_eq(v.w, 0.75, 1e-6));
        assert!(approx_eq(v.x, 2.0 / 3.0, 1e-6));
        assert!(approx_eq(v.y, 0.0, 1e-6));
        assert!(approx_eq(v.z, 1.0 / 3.0, 1e-6));
    }

    #[test]
    fn lerp_colors() {
        let a = im_col32(0, 100, 200, 0);
        let b = im_col32(100, 200, 0, 200);
        assert_eq!(lerp_color_u32(a, b, -1.0), a);
        assert_eq!(lerp_color_u32(a, b, 2.0), b);
        assert_eq!(lerp_color_u32(a, b, 0.5), im_col32(50, 150, 100, 100));

        let va = Vec4::new(0.0, 0.2, 0.4, 0.6);
        let vb = Vec4::new(1.0, 0.6, 0.8, 1.0);
        let vm = lerp_color_vec4(va, vb, 0.5);
        assert!(approx_eq(vm.x, 0.5, 1e-6));
        assert!(approx_eq(vm.y, 0.4, 1e-6));
        assert!(approx_eq(vm.z, 0.6, 1e-6));
        assert!(approx_eq(vm.w, 0.8, 1e-6));
    }

    #[test]
    fn srgb_linear_exactness_and_roundtrip() {
        assert_eq!(srgb_to_linear_channel(0.0), 0.0);
        assert_eq!(srgb_to_linear_channel(-0.2), 0.0);
        assert!(approx_eq(srgb_to_linear_channel(1.0), 1.0, 1e-6));
        assert_eq!(linear_to_srgb_channel(0.0), 0.0);
        assert_eq!(linear_to_srgb_channel(-0.2), 0.0);
        assert!(approx_eq(linear_to_srgb_channel(1.0), 1.0, 1e-6));

        // Linear toe segment check.
        assert!(approx_eq(srgb_to_linear_channel(0.02), 0.02 / 12.92, 1e-7));
        assert!(approx_eq(linear_to_srgb_channel(0.001), 0.001 * 12.92, 1e-7));

        // Mid-grey (~0.5 sRGB ≈ 0.214 linear).
        assert!(approx_eq(srgb_to_linear_channel(0.5), 0.214_041_14, 1e-6));

        // Alpha is untouched by sRGB/linear Vec4 helpers.
        let srgb = Vec4::new(0.5, 0.25, 0.75, 0.33);
        let lin = srgb_to_linear(srgb);
        assert_eq!(lin.w, 0.33);
        let back = linear_to_srgb(lin);
        assert!(approx_eq(back.x, srgb.x, 1e-5));
        assert!(approx_eq(back.y, srgb.y, 1e-5));
        assert!(approx_eq(back.z, srgb.z, 1e-5));
        assert_eq!(back.w, 0.33);

        // Extended HDR values (> 1.0) roundtrip without clamping.
        let hdr = 1.5;
        assert!(approx_eq(linear_to_srgb_channel(srgb_to_linear_channel(hdr)), hdr, 1e-5));

        // All 256 8-bit sRGB values roundtrip exactly through linear f32.
        for v in 0..=255u8 {
            assert_eq!(linear_to_srgb_u8(srgb_u8_to_linear(v)), v);
        }

        // Packed u32 <-> linear Vec4 roundtrip.
        let col = im_col32(64, 128, 220, 180);
        assert_eq!(linear_vec4_to_srgb_u32(srgb_u32_to_linear_vec4(col)), col);
    }

    #[test]
    fn hex_parse_and_format_zero_alloc() {
        assert_eq!(parse_hex_color("#FF8000"), Some(im_col32(0xFF, 0x80, 0x00, 0xFF)));
        assert_eq!(parse_hex_color("ff8000"), Some(im_col32(0xFF, 0x80, 0x00, 0xFF)));
        assert_eq!(parse_hex_color("  #11223344  "), Some(im_col32(0x11, 0x22, 0x33, 0x44)));
        assert_eq!(parse_hex_color("aAbBcCdD"), Some(im_col32(0xAA, 0xBB, 0xCC, 0xDD)));

        // Vec4 helper.
        let v = parse_hex_color_vec4("#FF0080FF").unwrap();
        assert_eq!(color_convert_float4_to_u32(v), im_col32(0xFF, 0x00, 0x80, 0xFF));

        // Default alpha preservation and shorthand _ex behavior.
        assert_eq!(parse_hex_color_ex("#123456", false, 0x77), Some(im_col32(0x12, 0x34, 0x56, 0x77)));
        assert_eq!(parse_hex_color_ex("#F0A", true, 0x80), Some(im_col32(0xFF, 0x00, 0xAA, 0x80)));
        assert_eq!(parse_hex_color_ex("#F0A8", true, 0x00), Some(im_col32(0xFF, 0x00, 0xAA, 0x88)));
        assert_eq!(parse_hex_color("#F0A"), None);

        // Invalid inputs rejected.
        assert_eq!(parse_hex_color(""), None);
        assert_eq!(parse_hex_color("#"), None);
        assert_eq!(parse_hex_color("##FF0000"), None);
        assert_eq!(parse_hex_color("#12345"), None);
        assert_eq!(parse_hex_color("#1234567"), None);
        assert_eq!(parse_hex_color("#123456789"), None);
        assert_eq!(parse_hex_color("#GGGGGG"), None);

        // Format helpers.
        let c = im_col32(0x0A, 0xBC, 0xEF, 0x7F);
        assert_eq!(&format_hex_rgb_bytes(c), b"#0ABCEF");
        assert_eq!(&format_hex_rgba_bytes(c), b"#0ABCEF7F");
        assert_eq!(format_hex_rgb(c).as_str(), "#0ABCEF");
        assert_eq!(format_hex_rgba(c).as_str(), "#0ABCEF7F");
        assert_eq!(parse_hex_color(format_hex_rgba(c).as_str()), Some(c));

        // Extended formatting into caller StackFmt (lowercase, no hash, atomic overflow check).
        let mut out = StackFmt::<16>::new();
        assert!(format_hex_color_ex(c, &mut out, true, false, false));
        assert_eq!(out.as_str(), "0abcef7f");
        assert!(format_hex_color_ex(c, &mut out, true, false, true));
        assert_eq!(out.as_str(), "0abcef7f0ABCEF7F");
        assert!(!format_hex_color_ex(c, &mut out, false, false, true));
        assert_eq!(out.as_str(), "0abcef7f0ABCEF7F");

        // Slice formatting.
        let mut buf = [0u8; 8];
        assert_eq!(format_hex_color_str(c, &mut buf, true, true, true), None);
        assert_eq!(format_hex_color_str(c, &mut buf, false, true, false), Some("#0abcef"));
        assert_eq!(format_hex_color_str(c, &mut buf, true, false, true), Some("0ABCEF7F"));
    }
}
