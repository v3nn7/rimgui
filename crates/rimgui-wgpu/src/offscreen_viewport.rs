// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::mem::size_of;

use crate::slice_as_bytes;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

const CUBE_HALF_EXTENT: f32 = 0.5;
const GRID_HALF_SIZE: f32 = 5.0;
const GRID_DIVISIONS: usize = 10;
const GRID_Y: f32 = -1.0;

const IDENTITY_MAT4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0, //
];

/// Normalized default directional light vector (upper front-right).
const DEFAULT_LIGHT_DIR: [f32; 4] = [0.420_542_4, 0.747_630_9, 0.513_996_2, 0.0];

/// Embedded WGSL shader for the lit 3D cube and checkerboard ground grid.
pub const SCENE_SHADER_WGSL: &str = r#"
// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    light_dir: vec4<f32>,
    tint: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: SceneUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let world_pos = u.model * vec4<f32>(in.pos, 1.0);
    let model_mat3 = mat3x3<f32>(
        u.model[0].xyz,
        u.model[1].xyz,
        u.model[2].xyz,
    );
    var out: VsOut;
    out.clip_pos = u.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = normalize(model_mat3 * in.normal);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(u.light_dir.xyz);
    let ndotl = max(dot(n, l), 0.0);

    // Hemisphere ambient (sky / ground bounce) + directional key + cool fill light.
    let hemi = n.y * 0.5 + 0.5;
    let ambient = mix(vec3<f32>(0.10, 0.11, 0.14), vec3<f32>(0.28, 0.32, 0.40), hemi);
    let diffuse = vec3<f32>(1.0, 0.96, 0.90) * ndotl * 0.85;
    let fill_dir = normalize(vec3<f32>(-l.x, 0.35, -l.z));
    let fill = vec3<f32>(0.20, 0.28, 0.42) * max(dot(n, fill_dir), 0.0) * 0.45;

    let base = in.color * u.tint.rgb;
    var lit = base * (ambient + diffuse + fill);

    // Subtle distance fade so the outer edges of the ground grid soften cleanly.
    let dist = length(in.world_pos.xz);
    let fog = clamp((dist - 4.0) / 4.5, 0.0, 1.0);
    let fog_color = vec3<f32>(0.08, 0.10, 0.14);
    lit = mix(lit, fog_color, fog * 0.50);

    return vec4<f32>(lit, u.tint.a);
}
"#;

/// Vertex layout for the 3D offscreen scene pipeline (36 bytes, tightly packed).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SceneVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

/// Uniform block uploaded to the 3D offscreen scene shader (160 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SceneUniforms {
    pub view_proj: [f32; 16],
    pub model: [f32; 16],
    pub light_dir: [f32; 4],
    pub tint: [f32; 4],
}

/// Builds a 24-vertex, 36-index lit unit cube centered at the origin with CCW outward faces.
pub fn build_cube_geometry(half_extent: f32) -> (Vec<SceneVertex>, Vec<u32>) {
    let h = half_extent;
    let faces: [([[f32; 3]; 4], [f32; 3], [f32; 3]); 6] = [
        // +Z (Front) - coral red
        (
            [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
            [0.0, 0.0, 1.0],
            [0.92, 0.36, 0.32],
        ),
        // -Z (Back) - teal
        (
            [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],
            [0.0, 0.0, -1.0],
            [0.24, 0.72, 0.78],
        ),
        // +X (Right) - amber gold
        (
            [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]],
            [1.0, 0.0, 0.0],
            [0.94, 0.72, 0.28],
        ),
        // -X (Left) - violet
        (
            [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]],
            [-1.0, 0.0, 0.0],
            [0.56, 0.42, 0.90],
        ),
        // +Y (Top) - emerald
        (
            [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]],
            [0.0, 1.0, 0.0],
            [0.34, 0.80, 0.48],
        ),
        // -Y (Bottom) - slate blue
        (
            [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],
            [0.0, -1.0, 0.0],
            [0.32, 0.44, 0.64],
        ),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (corners, normal, color) in faces {
        let base = vertices.len() as u32;
        for pos in corners {
            vertices.push(SceneVertex { pos, normal, color });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    (vertices, indices)
}

/// Builds a checkerboard ground grid on the XZ plane at height `y` with CCW upward (+Y) faces.
pub fn build_ground_grid_geometry(
    half_size: f32,
    divisions: usize,
    y: f32,
) -> (Vec<SceneVertex>, Vec<u32>) {
    let divs = divisions.max(1);
    let step = (half_size * 2.0) / divs as f32;
    let light_tile = [0.30, 0.34, 0.41];
    let dark_tile = [0.16, 0.19, 0.25];
    let normal = [0.0, 1.0, 0.0];

    let mut vertices = Vec::with_capacity(divs * divs * 4);
    let mut indices = Vec::with_capacity(divs * divs * 6);

    for row in 0..divs {
        let z0 = -half_size + row as f32 * step;
        let z1 = z0 + step;
        for col in 0..divs {
            let x0 = -half_size + col as f32 * step;
            let x1 = x0 + step;
            let color = if (row + col) % 2 == 0 {
                light_tile
            } else {
                dark_tile
            };
            let base = vertices.len() as u32;
            vertices.push(SceneVertex {
                pos: [x0, y, z1],
                normal,
                color,
            });
            vertices.push(SceneVertex {
                pos: [x1, y, z1],
                normal,
                color,
            });
            vertices.push(SceneVertex {
                pos: [x1, y, z0],
                normal,
                color,
            });
            vertices.push(SceneVertex {
                pos: [x0, y, z0],
                normal,
                color,
            });
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    (vertices, indices)
}

fn create_color_texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rimgui_offscreen_color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_depth_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rimgui_offscreen_depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_static_buffer<T: Copy>(
    device: &wgpu::Device,
    label: &str,
    usage: wgpu::BufferUsages,
    data: &[T],
) -> wgpu::Buffer {
    let bytes = slice_as_bytes(data);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as wgpu::BufferAddress,
        usage,
        mapped_at_creation: true,
    });
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .expect("newly created mapped buffer must be writable")
        .copy_from_slice(bytes);
    buffer.unmap();
    buffer
}

/// Offscreen 3D viewport rendering a lit rotating cube over a checkerboard ground grid.
///
/// Renders into a `RENDER_ATTACHMENT | TEXTURE_BINDING` color target paired with a
/// `Depth32Float` depth buffer so the resulting texture can be registered in
/// [`crate::Renderer`] and displayed inside an `rimgui` widget.
pub struct OffscreenViewport {
    pipeline: wgpu::RenderPipeline,
    cube_uniform_buffer: wgpu::Buffer,
    cube_uniform_bg: wgpu::BindGroup,
    grid_uniform_buffer: wgpu::Buffer,
    grid_uniform_bg: wgpu::BindGroup,
    cube_vertex_buffer: wgpu::Buffer,
    cube_index_buffer: wgpu::Buffer,
    cube_index_count: u32,
    grid_vertex_buffer: wgpu::Buffer,
    grid_index_buffer: wgpu::Buffer,
    grid_index_count: u32,
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    texture_id: u64,
}

impl OffscreenViewport {
    /// Creates a new offscreen 3D viewport with target `format` (typically `Rgba8Unorm`).
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        texture_id: u64,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rimgui_offscreen_scene_shader"),
            source: wgpu::ShaderSource::Wgsl(SCENE_SHADER_WGSL.into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rimgui_offscreen_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rimgui_offscreen_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bgl)],
            immediate_size: 0,
        });

        let vertex_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 24,
                shader_location: 2,
            },
        ];

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rimgui_offscreen_scene_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<SceneVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &vertex_attrs,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cube_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rimgui_offscreen_cube_uniforms"),
            size: size_of::<SceneUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cube_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rimgui_offscreen_cube_uniform_bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cube_uniform_buffer.as_entire_binding(),
            }],
        });

        let grid_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rimgui_offscreen_grid_uniforms"),
            size: size_of::<SceneUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grid_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rimgui_offscreen_grid_uniform_bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: grid_uniform_buffer.as_entire_binding(),
            }],
        });

        let (cube_vertices, cube_indices) = build_cube_geometry(CUBE_HALF_EXTENT);
        let cube_vertex_buffer = create_static_buffer(
            device,
            "rimgui_offscreen_cube_vtx",
            wgpu::BufferUsages::VERTEX,
            &cube_vertices,
        );
        let cube_index_buffer = create_static_buffer(
            device,
            "rimgui_offscreen_cube_idx",
            wgpu::BufferUsages::INDEX,
            &cube_indices,
        );

        let (grid_vertices, grid_indices) =
            build_ground_grid_geometry(GRID_HALF_SIZE, GRID_DIVISIONS, GRID_Y);
        let grid_vertex_buffer = create_static_buffer(
            device,
            "rimgui_offscreen_grid_vtx",
            wgpu::BufferUsages::VERTEX,
            &grid_vertices,
        );
        let grid_index_buffer = create_static_buffer(
            device,
            "rimgui_offscreen_grid_idx",
            wgpu::BufferUsages::INDEX,
            &grid_indices,
        );

        let (color_texture, color_view) = create_color_texture(device, format, width, height);
        let (depth_texture, depth_view) = create_depth_texture(device, width, height);

        Self {
            pipeline,
            cube_uniform_buffer,
            cube_uniform_bg,
            grid_uniform_buffer,
            grid_uniform_bg,
            cube_vertex_buffer,
            cube_index_buffer,
            cube_index_count: cube_indices.len() as u32,
            grid_vertex_buffer,
            grid_index_buffer,
            grid_index_count: grid_indices.len() as u32,
            color_texture,
            color_view,
            _depth_texture: depth_texture,
            depth_view,
            format,
            width,
            height,
            texture_id,
        }
    }

    /// Resizes the offscreen color and depth attachments if dimensions changed.
    ///
    /// Returns `true` when new GPU textures were allocated, indicating callers should
    /// re-register [`Self::texture_view`] with the UI renderer.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let width = width.max(1);
        let height = height.max(1);
        if width == self.width && height == self.height {
            return false;
        }
        let (color_texture, color_view) = create_color_texture(device, self.format, width, height);
        let (depth_texture, depth_view) = create_depth_texture(device, width, height);
        self.color_texture = color_texture;
        self.color_view = color_view;
        self._depth_texture = depth_texture;
        self.depth_view = depth_view;
        self.width = width;
        self.height = height;
        true
    }

    /// Returns the underlying offscreen color texture.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.color_texture
    }

    /// Returns the render/sampling view of the offscreen color texture.
    pub fn texture_view(&self) -> &wgpu::TextureView {
        &self.color_view
    }

    /// Returns the texture ID assigned to this viewport.
    pub fn texture_id(&self) -> u64 {
        self.texture_id
    }

    /// Returns the current `(width, height)` pixel dimensions of the offscreen target.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the color attachment format of the offscreen target.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Renders the checkerboard ground grid and lit rotating cube into the offscreen target.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: [f32; 16],
        model: [f32; 16],
        tint: [f32; 4],
        clear: wgpu::Color,
    ) {
        let grid_uniforms = SceneUniforms {
            view_proj,
            model: IDENTITY_MAT4,
            light_dir: DEFAULT_LIGHT_DIR,
            tint: [1.0, 1.0, 1.0, 1.0],
        };
        let cube_uniforms = SceneUniforms {
            view_proj,
            model,
            light_dir: DEFAULT_LIGHT_DIR,
            tint,
        };
        queue.write_buffer(
            &self.grid_uniform_buffer,
            0,
            slice_as_bytes(core::slice::from_ref(&grid_uniforms)),
        );
        queue.write_buffer(
            &self.cube_uniform_buffer,
            0,
            slice_as_bytes(core::slice::from_ref(&cube_uniforms)),
        );

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rimgui_offscreen_viewport_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_pipeline(&self.pipeline);

        // Draw stationary checkerboard ground grid first.
        pass.set_bind_group(0, &self.grid_uniform_bg, &[]);
        pass.set_vertex_buffer(0, self.grid_vertex_buffer.slice(..));
        pass.set_index_buffer(self.grid_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.grid_index_count, 0, 0..1);

        // Draw rotating lit cube.
        pass.set_bind_group(0, &self.cube_uniform_bg, &[]);
        pass.set_vertex_buffer(0, self.cube_vertex_buffer.slice(..));
        pass.set_index_buffer(self.cube_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.cube_index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[test]
    fn scene_vertex_and_uniform_sizes_match_shader_contract() {
        assert_eq!(size_of::<SceneVertex>(), 36);
        assert_eq!(size_of::<SceneUniforms>(), 160);
        assert_eq!(size_of::<SceneUniforms>() % 16, 0);
    }

    #[test]
    fn cube_geometry_counts_and_outward_ccw_winding() {
        let (verts, indices) = build_cube_geometry(CUBE_HALF_EXTENT);
        assert_eq!(verts.len(), 24);
        assert_eq!(indices.len(), 36);

        for tri in indices.chunks_exact(3) {
            let v0 = verts[tri[0] as usize];
            let v1 = verts[tri[1] as usize];
            let v2 = verts[tri[2] as usize];
            let face_n = cross(sub(v1.pos, v0.pos), sub(v2.pos, v0.pos));
            assert!(
                dot(face_n, v0.normal) > 0.0,
                "cube triangle {:?} has inward winding",
                tri
            );
        }
    }

    #[test]
    fn ground_grid_geometry_counts_and_upward_winding() {
        let (verts, indices) = build_ground_grid_geometry(GRID_HALF_SIZE, GRID_DIVISIONS, GRID_Y);
        assert_eq!(verts.len(), GRID_DIVISIONS * GRID_DIVISIONS * 4);
        assert_eq!(indices.len(), GRID_DIVISIONS * GRID_DIVISIONS * 6);

        for tri in indices.chunks_exact(3) {
            let v0 = verts[tri[0] as usize];
            let v1 = verts[tri[1] as usize];
            let v2 = verts[tri[2] as usize];
            let face_n = cross(sub(v1.pos, v0.pos), sub(v2.pos, v0.pos));
            assert!(
                dot(face_n, v0.normal) > 0.0 && v0.normal == [0.0, 1.0, 0.0],
                "ground tile triangle {:?} does not face +Y",
                tri
            );
        }
    }
}
