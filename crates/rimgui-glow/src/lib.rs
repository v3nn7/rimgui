// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! OpenGL 3.3 Core / OpenGL ES 3.0 / WebGL2 backend primitives for [`rimgui`].
//!
//! This crate has zero mandatory OS windowing dependencies. It provides:
//! - Exact vertex layout constants matching [`rimgui::Vertex`] (20 bytes).
//! - Paired GLSL 330 core and GLSL 300 es shader sources matching `rimgui-wgpu`
//!   projection and sRGB-conversion semantics.
//! - Top-left (ImGui) to bottom-left (OpenGL) scissor rectangle conversion.
//! - A frame draw-command planner converting [`rimgui::DrawData`] into
//!   ready-to-dispatch [`PlannedDrawCmd`] entries with texture bind tracking.

use core::mem::{offset_of, size_of};

use rimgui::{DrawData, Vertex};

// ---------------------------------------------------------------------------
// Vertex layout constants matching `rimgui::Vertex` (20 bytes)
// ---------------------------------------------------------------------------

/// Stride of [`rimgui::Vertex`] in bytes.
pub const VERTEX_STRIDE: usize = 20;

/// Shader attribute location for `pos: [f32; 2]`.
pub const VERTEX_ATTR_POS_LOCATION: u32 = 0;
/// Byte offset of `pos` inside [`rimgui::Vertex`].
pub const VERTEX_ATTR_POS_OFFSET: usize = 0;
/// Number of scalar components in `pos`.
pub const VERTEX_ATTR_POS_COMPONENTS: i32 = 2;

/// Shader attribute location for `uv: [f32; 2]`.
pub const VERTEX_ATTR_UV_LOCATION: u32 = 1;
/// Byte offset of `uv` inside [`rimgui::Vertex`].
pub const VERTEX_ATTR_UV_OFFSET: usize = 8;
/// Number of scalar components in `uv`.
pub const VERTEX_ATTR_UV_COMPONENTS: i32 = 2;

/// Shader attribute location for packed RGBA8 `col: u32`.
pub const VERTEX_ATTR_COLOR_LOCATION: u32 = 2;
/// Byte offset of `col` inside [`rimgui::Vertex`].
pub const VERTEX_ATTR_COLOR_OFFSET: usize = 16;
/// Number of scalar components in `col` (4 x `u8` normalized to `[0, 1]`).
pub const VERTEX_ATTR_COLOR_COMPONENTS: i32 = 4;
/// Whether `col` should be normalized by the GPU input assembler.
pub const VERTEX_ATTR_COLOR_NORMALIZED: bool = true;

/// Component storage type for a vertex attribute.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VertexAttribType {
    /// 32-bit IEEE floating-point (`GL_FLOAT`).
    Float32,
    /// Unsigned 8-bit integer (`GL_UNSIGNED_BYTE`).
    UnsignedByte,
}

/// Backend-neutral descriptor for one vertex attribute in [`rimgui::Vertex`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VertexAttribDesc {
    pub location: u32,
    pub components: i32,
    pub ty: VertexAttribType,
    pub normalized: bool,
    pub offset: usize,
}

/// Complete vertex attribute layout matching [`rimgui::Vertex`].
pub const VERTEX_LAYOUT: [VertexAttribDesc; 3] = [
    VertexAttribDesc {
        location: VERTEX_ATTR_POS_LOCATION,
        components: VERTEX_ATTR_POS_COMPONENTS,
        ty: VertexAttribType::Float32,
        normalized: false,
        offset: VERTEX_ATTR_POS_OFFSET,
    },
    VertexAttribDesc {
        location: VERTEX_ATTR_UV_LOCATION,
        components: VERTEX_ATTR_UV_COMPONENTS,
        ty: VertexAttribType::Float32,
        normalized: false,
        offset: VERTEX_ATTR_UV_OFFSET,
    },
    VertexAttribDesc {
        location: VERTEX_ATTR_COLOR_LOCATION,
        components: VERTEX_ATTR_COLOR_COMPONENTS,
        ty: VertexAttribType::UnsignedByte,
        normalized: VERTEX_ATTR_COLOR_NORMALIZED,
        offset: VERTEX_ATTR_COLOR_OFFSET,
    },
];

// Compile-time guarantees that the layout constants never drift from `Vertex`.
const _: () = assert!(size_of::<Vertex>() == VERTEX_STRIDE);
const _: () = assert!(offset_of!(Vertex, pos) == VERTEX_ATTR_POS_OFFSET);
const _: () = assert!(offset_of!(Vertex, uv) == VERTEX_ATTR_UV_OFFSET);
const _: () = assert!(offset_of!(Vertex, col) == VERTEX_ATTR_COLOR_OFFSET);

/// Reinterprets a slice of [`Vertex`] values as raw bytes for GL buffer upload.
#[inline]
pub fn vertex_bytes(vertices: &[Vertex]) -> &[u8] {
    let len = core::mem::size_of_val(vertices);
    // Safe: `Vertex` is `#[repr(C)] Copy` with no uninitialized padding bytes.
    unsafe { core::slice::from_raw_parts(vertices.as_ptr().cast::<u8>(), len) }
}

/// Reinterprets a slice of `u32` indices as raw bytes for GL buffer upload.
#[inline]
pub fn index_bytes(indices: &[u32]) -> &[u8] {
    let len = core::mem::size_of_val(indices);
    // Safe: `u32` is plain POD data with no uninitialized padding bytes.
    unsafe { core::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), len) }
}

// ---------------------------------------------------------------------------
// GLSL 330 core (desktop OpenGL 3.3+) & GLSL 300 es (GLES 3.0 / WebGL2)
// ---------------------------------------------------------------------------

/// Target GLSL dialect for OpenGL / WebGL2 shader compilation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GlslDialect {
    /// Desktop OpenGL 3.3 Core Profile (`#version 330 core`).
    Glsl330,
    /// OpenGL ES 3.0 / WebGL2 (`#version 300 es`).
    Glsl300Es,
}

/// Uniform name for `display_pos` (`vec2`).
pub const UNIFORM_DISPLAY_POS: &str = "uDisplayPos";
/// Uniform name for `display_size` (`vec2`).
pub const UNIFORM_DISPLAY_SIZE: &str = "uDisplaySize";
/// Uniform name for the sRGB conversion flag (`float`, `1.0` = convert to linear).
pub const UNIFORM_IS_SRGB: &str = "uIsSrgb";
/// Uniform name for the active 2D texture sampler (`sampler2D`).
pub const UNIFORM_TEXTURE: &str = "uTexture";

/// Vertex shader for desktop OpenGL 3.3 Core Profile.
pub const VERTEX_SHADER_GLSL_330: &str = r#"#version 330 core

layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aUv;
layout (location = 2) in vec4 aCol;

uniform vec2 uDisplayPos;
uniform vec2 uDisplaySize;
uniform float uIsSrgb;

out vec2 vUv;
out vec4 vCol;

float srgb_to_linear_channel(float c) {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

void main() {
    float ndc_x = ((aPos.x - uDisplayPos.x) / uDisplaySize.x) * 2.0 - 1.0;
    float ndc_y = 1.0 - ((aPos.y - uDisplayPos.y) / uDisplaySize.y) * 2.0;
    gl_Position = vec4(ndc_x, ndc_y, 0.0, 1.0);
    vUv = aUv;
    if (uIsSrgb > 0.5) {
        vCol = vec4(
            srgb_to_linear_channel(aCol.r),
            srgb_to_linear_channel(aCol.g),
            srgb_to_linear_channel(aCol.b),
            aCol.a
        );
    } else {
        vCol = aCol;
    }
}
"#;

/// Fragment shader for desktop OpenGL 3.3 Core Profile.
pub const FRAGMENT_SHADER_GLSL_330: &str = r#"#version 330 core

in vec2 vUv;
in vec4 vCol;

uniform sampler2D uTexture;

layout (location = 0) out vec4 FragColor;

void main() {
    FragColor = vCol * texture(uTexture, vUv);
}
"#;

/// Vertex shader for OpenGL ES 3.0 / WebGL2.
pub const VERTEX_SHADER_GLSL_300_ES: &str = r#"#version 300 es
precision highp float;

layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aUv;
layout (location = 2) in vec4 aCol;

uniform vec2 uDisplayPos;
uniform vec2 uDisplaySize;
uniform float uIsSrgb;

out vec2 vUv;
out vec4 vCol;

float srgb_to_linear_channel(float c) {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

void main() {
    float ndc_x = ((aPos.x - uDisplayPos.x) / uDisplaySize.x) * 2.0 - 1.0;
    float ndc_y = 1.0 - ((aPos.y - uDisplayPos.y) / uDisplaySize.y) * 2.0;
    gl_Position = vec4(ndc_x, ndc_y, 0.0, 1.0);
    vUv = aUv;
    if (uIsSrgb > 0.5) {
        vCol = vec4(
            srgb_to_linear_channel(aCol.r),
            srgb_to_linear_channel(aCol.g),
            srgb_to_linear_channel(aCol.b),
            aCol.a
        );
    } else {
        vCol = aCol;
    }
}
"#;

/// Fragment shader for OpenGL ES 3.0 / WebGL2.
pub const FRAGMENT_SHADER_GLSL_300_ES: &str = r#"#version 300 es
precision mediump float;

in vec2 vUv;
in vec4 vCol;

uniform sampler2D uTexture;

layout (location = 0) out vec4 FragColor;

void main() {
    FragColor = vCol * texture(uTexture, vUv);
}
"#;

/// Returns `(vertex_source, fragment_source)` for the requested GLSL dialect.
#[inline]
pub const fn shader_sources(dialect: GlslDialect) -> (&'static str, &'static str) {
    match dialect {
        GlslDialect::Glsl330 => (VERTEX_SHADER_GLSL_330, FRAGMENT_SHADER_GLSL_330),
        GlslDialect::Glsl300Es => (VERTEX_SHADER_GLSL_300_ES, FRAGMENT_SHADER_GLSL_300_ES),
    }
}

// ---------------------------------------------------------------------------
// Scissor & projection helpers
// ---------------------------------------------------------------------------

/// Integer scissor rectangle using OpenGL's bottom-left origin convention.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GlScissorRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Converts a top-left ImGui/RimGui clip rect `[min_x, min_y, max_x, max_y]`
/// into an OpenGL bottom-left `glScissor(x, y, width, height)` rectangle.
///
/// Returns `None` if the clipped rectangle has zero or negative area after
/// clamping to `[0, fb_width] x [0, fb_height]`.
pub fn clip_rect_to_gl_scissor(
    clip_rect: [f32; 4],
    display_pos: [f32; 2],
    framebuffer_scale: [f32; 2],
    fb_width: u32,
    fb_height: u32,
) -> Option<GlScissorRect> {
    if fb_width == 0 || fb_height == 0 {
        return None;
    }
    let scale_x = framebuffer_scale[0];
    let scale_y = framebuffer_scale[1];
    let fb_w = fb_width as f32;
    let fb_h = fb_height as f32;

    let x0 = ((clip_rect[0] - display_pos[0]) * scale_x)
        .floor()
        .clamp(0.0, fb_w) as u32;
    let y0 = ((clip_rect[1] - display_pos[1]) * scale_y)
        .floor()
        .clamp(0.0, fb_h) as u32;
    let x1 = ((clip_rect[2] - display_pos[0]) * scale_x)
        .ceil()
        .clamp(0.0, fb_w) as u32;
    let y1 = ((clip_rect[3] - display_pos[1]) * scale_y)
        .ceil()
        .clamp(0.0, fb_h) as u32;

    if x1 <= x0 || y1 <= y0 {
        return None;
    }

    // Flip Y from top-left origin to OpenGL bottom-left origin.
    let gl_y = fb_height - y1;
    Some(GlScissorRect {
        x: x0 as i32,
        y: gl_y as i32,
        width: (x1 - x0) as i32,
        height: (y1 - y0) as i32,
    })
}

/// Builds a column-major 4x4 orthographic projection matrix mapping top-left
/// logical display coordinates (`display_pos`..`display_pos + display_size`)
/// to OpenGL clip space (`[-1, 1]` X, `[1, -1]` Y).
pub fn ortho_projection(display_pos: [f32; 2], display_size: [f32; 2]) -> [f32; 16] {
    let l = display_pos[0];
    let r = display_pos[0] + display_size[0].max(1.0);
    let t = display_pos[1];
    let b = display_pos[1] + display_size[1].max(1.0);
    [
        2.0 / (r - l),
        0.0,
        0.0,
        0.0,
        0.0,
        2.0 / (t - b),
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        (r + l) / (l - r),
        (t + b) / (b - t),
        0.0,
        1.0,
    ]
}

// ---------------------------------------------------------------------------
// Draw-command planner
// ---------------------------------------------------------------------------

/// Per-frame uniform values matching the GLSL shaders in this crate.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FrameUniforms {
    pub display_pos: [f32; 2],
    pub display_size: [f32; 2],
    pub is_srgb: bool,
}

/// A single validated, scissor-converted OpenGL draw command.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PlannedDrawCmd {
    /// Bottom-left OpenGL scissor rectangle for `glScissor`.
    pub scissor: GlScissorRect,
    /// Texture identifier from [`rimgui::DrawCmd::texture_id`].
    pub texture_id: u64,
    /// `true` when this command uses a different texture than the previous command.
    pub bind_texture: bool,
    /// Base vertex offset for `glDrawElementsBaseVertex`.
    pub vtx_offset: u32,
    /// Starting index element offset in the index buffer.
    pub idx_offset: u32,
    /// Number of indices to draw.
    pub elem_count: u32,
    /// Byte offset into the `u32` index buffer (`idx_offset * 4`).
    pub index_byte_offset: usize,
}

/// Complete planned OpenGL draw sequence for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawPlan {
    pub uniforms: FrameUniforms,
    pub commands: Vec<PlannedDrawCmd>,
    pub vertex_count: usize,
    pub index_count: usize,
}

/// Plans OpenGL draw commands from backend-agnostic [`rimgui::DrawData`].
///
/// Filters out invalid frames, zero-sized framebuffers, zero-element commands,
/// and commands whose clip rectangle is empty after clamping to the framebuffer.
/// Marks `bind_texture = true` only when `texture_id` changes between emitted
/// commands so callers can avoid redundant texture binds.
pub fn plan_draw_data(
    draw_data: &DrawData<'_>,
    fb_width: u32,
    fb_height: u32,
    is_srgb: bool,
) -> DrawPlan {
    let uniforms = FrameUniforms {
        display_pos: draw_data.display_pos,
        display_size: [
            draw_data.display_size[0].max(1.0),
            draw_data.display_size[1].max(1.0),
        ],
        is_srgb,
    };

    if !draw_data.valid
        || draw_data.vertices.is_empty()
        || draw_data.indices.is_empty()
        || fb_width == 0
        || fb_height == 0
    {
        return DrawPlan {
            uniforms,
            commands: Vec::new(),
            vertex_count: 0,
            index_count: 0,
        };
    }

    let mut commands = Vec::with_capacity(draw_data.commands.len());
    let mut bound_texture: Option<u64> = None;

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

        let bind_texture = bound_texture != Some(cmd.texture_id);
        bound_texture = Some(cmd.texture_id);

        commands.push(PlannedDrawCmd {
            scissor,
            texture_id: cmd.texture_id,
            bind_texture,
            vtx_offset: cmd.vtx_offset,
            idx_offset: cmd.idx_offset,
            elem_count: cmd.elem_count,
            index_byte_offset: (cmd.idx_offset as usize) * size_of::<u32>(),
        });
    }

    DrawPlan {
        uniforms,
        commands,
        vertex_count: draw_data.vertices.len(),
        index_count: draw_data.indices.len(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rimgui::DrawCmd;

    #[test]
    fn vertex_layout_matches_rimgui_vertex() {
        assert_eq!(size_of::<Vertex>(), 20);
        assert_eq!(VERTEX_STRIDE, 20);
        assert_eq!(offset_of!(Vertex, pos), 0);
        assert_eq!(offset_of!(Vertex, uv), 8);
        assert_eq!(offset_of!(Vertex, col), 16);

        assert_eq!(VERTEX_LAYOUT[0].location, 0);
        assert_eq!(VERTEX_LAYOUT[0].ty, VertexAttribType::Float32);
        assert_eq!(VERTEX_LAYOUT[1].location, 1);
        assert_eq!(VERTEX_LAYOUT[1].offset, 8);
        assert_eq!(VERTEX_LAYOUT[2].location, 2);
        assert_eq!(VERTEX_LAYOUT[2].ty, VertexAttribType::UnsignedByte);
        assert!(VERTEX_LAYOUT[2].normalized);
    }

    #[test]
    fn byte_view_helpers_match_element_sizes() {
        let vertices = [Vertex::default(); 3];
        let indices = [0u32, 1, 2, 2, 3, 0];
        assert_eq!(vertex_bytes(&vertices).len(), 60);
        assert_eq!(index_bytes(&indices).len(), 24);
    }

    #[test]
    fn shaders_contain_expected_versions_and_symbols() {
        let (vs330, fs330) = shader_sources(GlslDialect::Glsl330);
        assert!(vs330.starts_with("#version 330 core"));
        assert!(fs330.starts_with("#version 330 core"));
        assert!(vs330.contains(UNIFORM_DISPLAY_POS));
        assert!(vs330.contains(UNIFORM_DISPLAY_SIZE));
        assert!(vs330.contains(UNIFORM_IS_SRGB));
        assert!(fs330.contains(UNIFORM_TEXTURE));

        let (vs300, fs300) = shader_sources(GlslDialect::Glsl300Es);
        assert!(vs300.starts_with("#version 300 es"));
        assert!(fs300.starts_with("#version 300 es"));
        assert!(vs300.contains("precision highp float;"));
        assert!(fs300.contains("precision mediump float;"));
        assert!(vs300.contains("layout (location = 0) in vec2 aPos;"));
        assert!(vs300.contains("layout (location = 1) in vec2 aUv;"));
        assert!(vs300.contains("layout (location = 2) in vec4 aCol;"));
    }

    #[test]
    fn scissor_conversion_flips_y_and_scales_hidpi() {
        // Fullscreen at 1x scale.
        assert_eq!(
            clip_rect_to_gl_scissor([0.0, 0.0, 800.0, 600.0], [0.0, 0.0], [1.0, 1.0], 800, 600),
            Some(GlScissorRect {
                x: 0,
                y: 0,
                width: 800,
                height: 600,
            })
        );

        // Top-left box (10, 20) -> (110, 70) on 800x600 becomes bottom-left y = 600 - 70 = 530.
        assert_eq!(
            clip_rect_to_gl_scissor([10.0, 20.0, 110.0, 70.0], [0.0, 0.0], [1.0, 1.0], 800, 600),
            Some(GlScissorRect {
                x: 10,
                y: 530,
                width: 100,
                height: 50,
            })
        );

        // HiDPI 2x scale with non-zero display_pos.
        assert_eq!(
            clip_rect_to_gl_scissor([20.0, 30.0, 70.0, 50.0], [10.0, 10.0], [2.0, 2.0], 400, 200),
            Some(GlScissorRect {
                x: 20,
                y: 120,
                width: 100,
                height: 40,
            })
        );

        // Clamped out-of-bounds rect returns None when empty.
        assert_eq!(
            clip_rect_to_gl_scissor([900.0, 0.0, 1000.0, 100.0], [0.0, 0.0], [1.0, 1.0], 800, 600),
            None
        );
        // Zero framebuffer returns None.
        assert_eq!(
            clip_rect_to_gl_scissor([0.0, 0.0, 100.0, 100.0], [0.0, 0.0], [1.0, 1.0], 0, 600),
            None
        );
        // Inverted rect returns None.
        assert_eq!(
            clip_rect_to_gl_scissor([50.0, 50.0, 50.0, 100.0], [0.0, 0.0], [1.0, 1.0], 800, 600),
            None
        );
    }

    #[test]
    fn ortho_projection_maps_corners_to_gl_ndc() {
        let m = ortho_projection([0.0, 0.0], [800.0, 600.0]);
        let transform = |x: f32, y: f32| -> (f32, f32) {
            (m[0] * x + m[4] * y + m[12], m[1] * x + m[5] * y + m[13])
        };
        assert_eq!(transform(0.0, 0.0), (-1.0, 1.0));
        assert_eq!(transform(800.0, 600.0), (1.0, -1.0));
    }

    #[test]
    fn plan_draw_data_filters_and_tracks_texture_binds() {
        let vertices = [Vertex::default(); 4];
        let indices = [0u32, 1, 2, 0, 2, 3];
        let commands = [
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 1,
                vtx_offset: 0,
                idx_offset: 0,
                elem_count: 3,
            },
            // Zero elem_count: skipped.
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 2,
                vtx_offset: 0,
                idx_offset: 3,
                elem_count: 0,
            },
            // Same texture as first emitted command: bind_texture == false.
            DrawCmd {
                clip_rect: [10.0, 10.0, 60.0, 40.0],
                texture_id: 1,
                vtx_offset: 0,
                idx_offset: 3,
                elem_count: 3,
            },
            // Different texture: bind_texture == true.
            DrawCmd {
                clip_rect: [0.0, 0.0, 200.0, 200.0],
                texture_id: 7,
                vtx_offset: 1,
                idx_offset: 3,
                elem_count: 3,
            },
            // Clipped outside framebuffer: skipped.
            DrawCmd {
                clip_rect: [500.0, 500.0, 600.0, 600.0],
                texture_id: 9,
                vtx_offset: 0,
                idx_offset: 0,
                elem_count: 3,
            },
        ];

        let draw_data = DrawData {
            valid: true,
            vertices: &vertices,
            indices: &indices,
            commands: &commands,
            display_pos: [0.0, 0.0],
            display_size: [0.0, 200.0],
            framebuffer_scale: [1.0, 1.0],
        };

        let plan = plan_draw_data(&draw_data, 200, 200, true);
        assert_eq!(plan.uniforms.display_size, [1.0, 200.0]);
        assert!(plan.uniforms.is_srgb);
        assert_eq!(plan.vertex_count, 4);
        assert_eq!(plan.index_count, 6);
        assert_eq!(plan.commands.len(), 3);

        assert!(plan.commands[0].bind_texture);
        assert_eq!(plan.commands[0].texture_id, 1);
        assert_eq!(plan.commands[0].index_byte_offset, 0);

        assert!(!plan.commands[1].bind_texture);
        assert_eq!(plan.commands[1].texture_id, 1);
        assert_eq!(plan.commands[1].index_byte_offset, 12);
        assert_eq!(
            plan.commands[1].scissor,
            GlScissorRect {
                x: 10,
                y: 160,
                width: 50,
                height: 30,
            }
        );

        assert!(plan.commands[2].bind_texture);
        assert_eq!(plan.commands[2].texture_id, 7);
        assert_eq!(plan.commands[2].vtx_offset, 1);
    }

    #[test]
    fn plan_draw_data_returns_empty_for_invalid_or_empty_input() {
        let empty = DrawData::empty([800.0, 600.0]);
        let plan = plan_draw_data(&empty, 800, 600, false);
        assert!(plan.commands.is_empty());
        assert_eq!(plan.vertex_count, 0);
        assert_eq!(plan.index_count, 0);
    }
}
