// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure WebGL2 draw-command encoding helpers and GLSL ES 3.00 shaders for RimGui.
//!
//! This crate intentionally has zero WebGL/JS runtime dependencies so that it
//! compiles identically on native targets (for unit testing and tooling) and on
//! `wasm32-unknown-unknown` (for pairing with any `web-sys` or raw FFI WebGL2
//! wrapper).

use core::mem::{offset_of, size_of};

use rimgui::{DrawData, Vertex};

/// GLSL ES 3.00 vertex shader matching [`rimgui::Vertex`] and WebGL2 clip space.
///
/// Expects attribute locations matching [`ATTR_POS_LOCATION`], [`ATTR_UV_LOCATION`],
/// and [`ATTR_COL_LOCATION`]. Uniforms match [`rimgui::DrawData::display_pos`] and
/// [`rimgui::DrawData::display_size`].
pub const VERTEX_SHADER_ES300: &str = r#"#version 300 es
precision highp float;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_col;

uniform vec2 u_display_pos;
uniform vec2 u_display_size;
uniform float u_is_srgb;

out vec2 v_uv;
out vec4 v_col;

float srgb_to_linear_channel(float c) {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

void main() {
    vec2 norm = (a_pos - u_display_pos) / max(u_display_size, vec2(1.0));
    float ndc_x = norm.x * 2.0 - 1.0;
    float ndc_y = 1.0 - norm.y * 2.0;
    gl_Position = vec4(ndc_x, ndc_y, 0.0, 1.0);
    v_uv = a_uv;
    if (u_is_srgb > 0.5) {
        v_col = vec4(
            srgb_to_linear_channel(a_col.r),
            srgb_to_linear_channel(a_col.g),
            srgb_to_linear_channel(a_col.b),
            a_col.a
        );
    } else {
        v_col = a_col;
    }
}
"#;

/// GLSL ES 3.00 fragment shader multiplying vertex color by the bound 2D texture.
pub const FRAGMENT_SHADER_ES300: &str = r#"#version 300 es
precision mediump float;

uniform sampler2D u_tex;

in vec2 v_uv;
in vec4 v_col;

out vec4 o_color;

void main() {
    o_color = v_col * texture(u_tex, v_uv);
}
"#;

/// Byte stride of a single [`rimgui::Vertex`] element in a WebGL2 vertex buffer.
pub const VERTEX_STRIDE: i32 = size_of::<Vertex>() as i32;

/// Byte size of a single `u32` (`UNSIGNED_INT`) index element in a WebGL2 index buffer.
pub const INDEX_STRIDE: i32 = size_of::<u32>() as i32;

/// Attribute location for `Vertex::pos` (`vec2`, `FLOAT`, normalized = false).
pub const ATTR_POS_LOCATION: u32 = 0;
/// Byte offset of `Vertex::pos` inside [`rimgui::Vertex`].
pub const ATTR_POS_OFFSET: i32 = offset_of!(Vertex, pos) as i32;
/// Number of components for `Vertex::pos`.
pub const ATTR_POS_COMPONENTS: i32 = 2;

/// Attribute location for `Vertex::uv` (`vec2`, `FLOAT`, normalized = false).
pub const ATTR_UV_LOCATION: u32 = 1;
/// Byte offset of `Vertex::uv` inside [`rimgui::Vertex`].
pub const ATTR_UV_OFFSET: i32 = offset_of!(Vertex, uv) as i32;
/// Number of components for `Vertex::uv`.
pub const ATTR_UV_COMPONENTS: i32 = 2;

/// Attribute location for `Vertex::col` (`vec4`, `UNSIGNED_BYTE`, normalized = true).
pub const ATTR_COL_LOCATION: u32 = 2;
/// Byte offset of `Vertex::col` inside [`rimgui::Vertex`].
pub const ATTR_COL_OFFSET: i32 = offset_of!(Vertex, col) as i32;
/// Number of components for `Vertex::col`.
pub const ATTR_COL_COMPONENTS: i32 = 4;

/// A WebGL2 scissor rectangle using OpenGL's bottom-left origin convention.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ScissorRect {
    /// Distance in physical pixels from the left edge of the framebuffer.
    pub x: i32,
    /// Distance in physical pixels from the bottom edge of the framebuffer.
    pub y: i32,
    /// Width in physical pixels (always `> 0` for valid emitted commands).
    pub width: i32,
    /// Height in physical pixels (always `> 0` for valid emitted commands).
    pub height: i32,
}

impl ScissorRect {
    /// Returns `[x, y, width, height]` matching `gl.scissor(x, y, width, height)`.
    #[inline]
    pub const fn to_array(self) -> [i32; 4] {
        [self.x, self.y, self.width, self.height]
    }
}

/// Encoded WebGL2 draw call derived from a [`rimgui::DrawCmd`].
///
/// WebGL2 does not have `glDrawElementsBaseVertex`, so a caller using a single
/// packed vertex buffer should rebind vertex attribute pointers with
/// `ATTR_*_OFFSET + cmd.vertex_byte_offset` (or offset the buffer binding with
/// `bindBufferRange` / vertex offset emulation) before issuing
/// `gl.drawElements(TRIANGLES, cmd.elem_count, UNSIGNED_INT, cmd.index_byte_offset)`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct WebGlCmd {
    /// Scissor rectangle in physical framebuffer pixels (bottom-left origin).
    pub scissor: ScissorRect,
    /// Backend texture identifier to bind to texture unit 0.
    pub texture_id: u64,
    /// Base vertex index from [`rimgui::DrawCmd::vtx_offset`].
    pub vtx_offset: u32,
    /// Byte offset into the packed vertex buffer corresponding to `vtx_offset`.
    pub vertex_byte_offset: usize,
    /// First index element from [`rimgui::DrawCmd::idx_offset`].
    pub idx_offset: u32,
    /// Byte offset into the `UNSIGNED_INT` index buffer corresponding to `idx_offset`.
    pub index_byte_offset: usize,
    /// Number of indices to draw (`gl.drawElements` count).
    pub elem_count: u32,
}

/// Computes the byte offset into a packed [`rimgui::Vertex`] buffer for `vtx_offset`.
#[inline]
pub const fn vertex_byte_offset(vtx_offset: u32) -> usize {
    (vtx_offset as usize) * size_of::<Vertex>()
}

/// Computes the byte offset into a packed `u32` (`UNSIGNED_INT`) index buffer for `idx_offset`.
#[inline]
pub const fn index_byte_offset(idx_offset: u32) -> usize {
    (idx_offset as usize) * size_of::<u32>()
}

/// Converts a top-left logical clip rectangle `[min_x, min_y, max_x, max_y]` into
/// a clamped WebGL2 scissor rectangle with bottom-left framebuffer origin.
///
/// Returns `None` if the framebuffer is empty or the clipped rectangle has zero
/// visible area.
#[inline]
pub fn clip_rect_to_gl_scissor(
    clip_rect: [f32; 4],
    display_pos: [f32; 2],
    framebuffer_scale: [f32; 2],
    fb_width: u32,
    fb_height: u32,
) -> Option<ScissorRect> {
    if fb_width == 0 || fb_height == 0 {
        return None;
    }

    let fb_w = fb_width as f32;
    let fb_h = fb_height as f32;
    let scale_x = framebuffer_scale[0];
    let scale_y = framebuffer_scale[1];

    let x0 = ((clip_rect[0] - display_pos[0]) * scale_x)
        .floor()
        .clamp(0.0, fb_w) as i32;
    let y0 = ((clip_rect[1] - display_pos[1]) * scale_y)
        .floor()
        .clamp(0.0, fb_h) as i32;
    let x1 = ((clip_rect[2] - display_pos[0]) * scale_x)
        .ceil()
        .clamp(0.0, fb_w) as i32;
    let y1 = ((clip_rect[3] - display_pos[1]) * scale_y)
        .ceil()
        .clamp(0.0, fb_h) as i32;

    if x1 <= x0 || y1 <= y0 {
        return None;
    }

    Some(ScissorRect {
        x: x0,
        y: fb_height as i32 - y1,
        width: x1 - x0,
        height: y1 - y0,
    })
}

/// Encodes all visible draw commands in `draw_data` into pure WebGL2 [`WebGlCmd`] records.
///
/// Empty or invalid `draw_data`, zero-sized framebuffers, zero-element commands,
/// and fully clipped rectangles are skipped.
pub fn encode_draw_commands(
    draw_data: &DrawData<'_>,
    fb_width: u32,
    fb_height: u32,
) -> Vec<WebGlCmd> {
    if !draw_data.valid
        || draw_data.vertices.is_empty()
        || draw_data.indices.is_empty()
        || fb_width == 0
        || fb_height == 0
    {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(draw_data.commands.len());
    for cmd in draw_data.commands {
        if cmd.elem_count == 0 {
            continue;
        }
        let Some(scissor) = clip_rect_to_gl_scissor(
            cmd.clip_rect,
            draw_data.display_pos,
            draw_data.framebuffer_scale,
            fb_width,
            fb_height,
        ) else {
            continue;
        };

        out.push(WebGlCmd {
            scissor,
            texture_id: cmd.texture_id,
            vtx_offset: cmd.vtx_offset,
            vertex_byte_offset: vertex_byte_offset(cmd.vtx_offset),
            idx_offset: cmd.idx_offset,
            index_byte_offset: index_byte_offset(cmd.idx_offset),
            elem_count: cmd.elem_count,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rimgui::DrawCmd;

    fn sample_vertex() -> Vertex {
        Vertex {
            pos: [0.0, 0.0],
            uv: [0.0, 0.0],
            col: 0xFFFF_FFFF,
        }
    }

    #[test]
    fn vertex_layout_constants_match_struct() {
        assert_eq!(VERTEX_STRIDE as usize, size_of::<Vertex>());
        assert_eq!(VERTEX_STRIDE, 20);
        assert_eq!(INDEX_STRIDE, 4);
        assert_eq!(ATTR_POS_LOCATION, 0);
        assert_eq!(ATTR_POS_OFFSET, 0);
        assert_eq!(ATTR_POS_COMPONENTS, 2);
        assert_eq!(ATTR_UV_LOCATION, 1);
        assert_eq!(ATTR_UV_OFFSET, 8);
        assert_eq!(ATTR_UV_COMPONENTS, 2);
        assert_eq!(ATTR_COL_LOCATION, 2);
        assert_eq!(ATTR_COL_OFFSET, 16);
        assert_eq!(ATTR_COL_COMPONENTS, 4);
    }

    #[test]
    fn shader_constants_are_webgl2_es300() {
        assert!(VERTEX_SHADER_ES300.starts_with("#version 300 es\n"));
        assert!(VERTEX_SHADER_ES300.contains("layout(location = 0) in vec2 a_pos;"));
        assert!(VERTEX_SHADER_ES300.contains("layout(location = 1) in vec2 a_uv;"));
        assert!(VERTEX_SHADER_ES300.contains("layout(location = 2) in vec4 a_col;"));
        assert!(VERTEX_SHADER_ES300.contains("u_display_pos"));
        assert!(VERTEX_SHADER_ES300.contains("u_display_size"));
        assert!(VERTEX_SHADER_ES300.contains("u_is_srgb"));

        assert!(FRAGMENT_SHADER_ES300.starts_with("#version 300 es\n"));
        assert!(FRAGMENT_SHADER_ES300.contains("uniform sampler2D u_tex;"));
        assert!(FRAGMENT_SHADER_ES300.contains("out vec4 o_color;"));
    }

    #[test]
    fn byte_offset_helpers_scale_by_element_size() {
        assert_eq!(vertex_byte_offset(0), 0);
        assert_eq!(vertex_byte_offset(1), 20);
        assert_eq!(vertex_byte_offset(42), 840);

        assert_eq!(index_byte_offset(0), 0);
        assert_eq!(index_byte_offset(3), 12);
        assert_eq!(index_byte_offset(100), 400);
    }

    #[test]
    fn scissor_math_flips_y_and_applies_dpr() {
        // Logical rect (10, 20) -> (110, 70) in a 400x300 logical window at DPR 2.0
        // Physical framebuffer is 800x600.
        // Physical top-left rect: x=[20, 220], y=[40, 140].
        // GL bottom-left origin: y = 600 - 140 = 460, height = 100.
        let rect = clip_rect_to_gl_scissor(
            [10.0, 20.0, 110.0, 70.0],
            [0.0, 0.0],
            [2.0, 2.0],
            800,
            600,
        )
        .expect("visible scissor");
        assert_eq!(
            rect,
            ScissorRect {
                x: 20,
                y: 460,
                width: 200,
                height: 100,
            }
        );
        assert_eq!(rect.to_array(), [20, 460, 200, 100]);
    }

    #[test]
    fn scissor_math_subtracts_display_pos_and_clamps() {
        let rect = clip_rect_to_gl_scissor(
            [-10.0, 5.2, 250.3, 150.8],
            [10.0, 5.0],
            [1.0, 1.0],
            200,
            100,
        )
        .expect("clamped scissor");
        // x0 = floor(-20) -> 0, x1 = ceil(240.3) -> 200
        // y0 = floor(0.2) -> 0, y1 = ceil(145.8) -> 100
        assert_eq!(
            rect,
            ScissorRect {
                x: 0,
                y: 0,
                width: 200,
                height: 100,
            }
        );
    }

    #[test]
    fn scissor_math_rejects_empty_or_offscreen_rects() {
        assert_eq!(
            clip_rect_to_gl_scissor([0.0, 0.0, 100.0, 100.0], [0.0, 0.0], [1.0, 1.0], 0, 100),
            None
        );
        assert_eq!(
            clip_rect_to_gl_scissor([250.0, 0.0, 300.0, 50.0], [0.0, 0.0], [1.0, 1.0], 200, 100),
            None
        );
        assert_eq!(
            clip_rect_to_gl_scissor([10.0, 10.0, 10.0, 50.0], [0.0, 0.0], [1.0, 1.0], 200, 100),
            None
        );
    }

    #[test]
    fn encode_draw_commands_filters_invalid_and_encodes_offsets() {
        let vertices = [sample_vertex(); 4];
        let indices = [0u32, 1, 2, 0, 2, 3];
        let commands = [
            // Skipped: elem_count == 0
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 1,
                vtx_offset: 0,
                idx_offset: 0,
                elem_count: 0,
            },
            // Skipped: fully clipped outside framebuffer
            DrawCmd {
                clip_rect: [500.0, 0.0, 600.0, 100.0],
                texture_id: 2,
                vtx_offset: 1,
                idx_offset: 0,
                elem_count: 3,
            },
            // Emitted
            DrawCmd {
                clip_rect: [10.0, 15.0, 110.0, 65.0],
                texture_id: 7,
                vtx_offset: 3,
                idx_offset: 6,
                elem_count: 12,
            },
        ];

        let draw_data = DrawData {
            valid: true,
            vertices: &vertices,
            indices: &indices,
            commands: &commands,
            display_pos: [0.0, 0.0],
            display_size: [200.0, 100.0],
            framebuffer_scale: [1.5, 1.5],
        };

        let encoded = encode_draw_commands(&draw_data, 300, 150);
        assert_eq!(encoded.len(), 1);
        assert_eq!(
            encoded[0],
            WebGlCmd {
                scissor: ScissorRect {
                    x: 15,
                    y: 52,
                    width: 150,
                    height: 76,
                },
                texture_id: 7,
                vtx_offset: 3,
                vertex_byte_offset: 60,
                idx_offset: 6,
                index_byte_offset: 24,
                elem_count: 12,
            }
        );

        let invalid = DrawData {
            valid: false,
            ..draw_data
        };
        assert!(encode_draw_commands(&invalid, 300, 150).is_empty());
        assert!(encode_draw_commands(&draw_data, 0, 150).is_empty());
    }
}
