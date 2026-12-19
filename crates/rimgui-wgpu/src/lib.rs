// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::collections::HashMap;
use std::mem::size_of;

use rimgui::{DrawData, Vertex};

pub mod multi_window;
pub mod offscreen_viewport;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct Uniforms {
    display_pos: [f32; 2],
    display_size: [f32; 2],
    is_srgb: f32,
    _pad: [f32; 3],
}

fn slice_as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    // Safe for plain `#[repr(C)] Copy` POD types with no uninitialized padding.
    let len = core::mem::size_of_val(slice);
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), len) }
}

struct GpuTexture {
    _texture: Option<wgpu::Texture>,
    bind_group: wgpu::BindGroup,
}

/// Pure-`wgpu` renderer backend consuming backend-agnostic [`rimgui::DrawData`].
///
/// Reuses vertex and index GPU buffers across frames (growing geometrically when
/// needed) and supports arbitrary RGBA8 textures indexed by `u64` texture IDs.
pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    nearest_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    textures: HashMap<u64, GpuTexture>,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_buffer: wgpu::Buffer,
    index_capacity: usize,
    is_srgb: bool,
}

impl Renderer {
    const INITIAL_VERTEX_CAP: usize = 4096;
    const INITIAL_INDEX_CAP: usize = 8192;

    /// Creates a new renderer pipeline targeting `output_format`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
    ) -> Self {
        let is_srgb = output_format.is_srgb();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rimgui_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("rimgui.wgsl").into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rimgui_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rimgui_texture_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rimgui_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&texture_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let vertex_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 8,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Unorm8x4,
                offset: 16,
                shader_location: 2,
            },
        ];

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rimgui_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &vertex_attrs,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Cw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rimgui_uniforms"),
            size: size_of::<Uniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rimgui_uniform_bg"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rimgui_sampler_nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rimgui_sampler_linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rimgui_vtx_buf"),
            size: (Self::INITIAL_VERTEX_CAP * size_of::<Vertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rimgui_idx_buf"),
            size: (Self::INITIAL_INDEX_CAP * size_of::<u32>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut renderer = Self {
            pipeline,
            uniform_buffer,
            uniform_bind_group,
            texture_bind_group_layout,
            nearest_sampler,
            linear_sampler,
            textures: HashMap::new(),
            vertex_buffer,
            vertex_capacity: Self::INITIAL_VERTEX_CAP,
            index_buffer,
            index_capacity: Self::INITIAL_INDEX_CAP,
            is_srgb,
        };

        // Always register default 1x1 white pixel texture at ID 0.
        renderer.register_texture_rgba8(
            device,
            queue,
            0,
            1,
            1,
            &rimgui::FontAtlas::white_pixel_rgba8(),
        );
        renderer
    }

    /// Uploads or replaces an RGBA8 texture bound to `tex_id` using nearest-neighbor filtering.
    pub fn register_texture_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex_id: u64,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) {
        self.register_texture_rgba8_filtered(device, queue, tex_id, width, height, rgba8, false);
    }

    /// Uploads or replaces an RGBA8 texture with selectable linear (TTF) or
    /// nearest-neighbor (pixel/bitmap font) filtering.
    #[allow(clippy::too_many_arguments)]
    pub fn register_texture_rgba8_filtered(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex_id: u64,
        width: u32,
        height: u32,
        rgba8: &[u8],
        linear: bool,
    ) {
        assert_eq!(
            rgba8.len(),
            (width * height * 4) as usize,
            "RGBA8 texture byte length mismatch"
        );
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rimgui_tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = if linear {
            &self.linear_sampler
        } else {
            &self.nearest_sampler
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rimgui_tex_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        self.textures.insert(
            tex_id,
            GpuTexture {
                _texture: Some(texture),
                bind_group,
            },
        );
    }

    /// Registers an existing GPU [`wgpu::TextureView`] (such as an
    /// [`offscreen_viewport::OffscreenViewport`] render target) under `tex_id`
    /// with zero CPU readback.
    pub fn register_texture_view(
        &mut self,
        device: &wgpu::Device,
        tex_id: u64,
        view: &wgpu::TextureView,
        linear: bool,
    ) {
        let sampler = if linear {
            &self.linear_sampler
        } else {
            &self.nearest_sampler
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rimgui_view_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        self.textures.insert(
            tex_id,
            GpuTexture {
                _texture: None,
                bind_group,
            },
        );
    }

    /// Uploads a [`rimgui::BuiltinFontTexture`] produced by `build_builtin_font_atlas`.
    pub fn upload_builtin_font(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex_id: u64,
        font_tex: &rimgui::BuiltinFontTexture,
    ) {
        self.register_texture_rgba8(
            device,
            queue,
            tex_id,
            font_tex.width,
            font_tex.height,
            &font_tex.rgba8,
        );
    }

    /// Uploads flat vertex/index buffers and records all draw commands onto `pass`.
    pub fn render<'rp>(
        &'rp mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'rp>,
        draw_data: &DrawData<'_>,
        fb_width: u32,
        fb_height: u32,
    ) {
        if !draw_data.valid || draw_data.vertices.is_empty() || draw_data.indices.is_empty() {
            return;
        }
        if fb_width == 0 || fb_height == 0 {
            return;
        }

        // Grow GPU buffers geometrically only when needed.
        if draw_data.vertices.len() > self.vertex_capacity {
            let new_cap = draw_data
                .vertices
                .len()
                .next_power_of_two()
                .max(self.vertex_capacity * 2);
            self.vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rimgui_vtx_buf"),
                size: (new_cap * size_of::<Vertex>()) as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vertex_capacity = new_cap;
        }
        if draw_data.indices.len() > self.index_capacity {
            let new_cap = draw_data
                .indices
                .len()
                .next_power_of_two()
                .max(self.index_capacity * 2);
            self.index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rimgui_idx_buf"),
                size: (new_cap * size_of::<u32>()) as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.index_capacity = new_cap;
        }

        let uniforms = Uniforms {
            display_pos: draw_data.display_pos,
            display_size: [
                draw_data.display_size[0].max(1.0),
                draw_data.display_size[1].max(1.0),
            ],
            is_srgb: if self.is_srgb { 1.0 } else { 0.0 },
            _pad: [0.0; 3],
        };
        queue.write_buffer(&self.uniform_buffer, 0, slice_as_bytes(core::slice::from_ref(&uniforms)));
        queue.write_buffer(&self.vertex_buffer, 0, slice_as_bytes(draw_data.vertices));
        queue.write_buffer(&self.index_buffer, 0, slice_as_bytes(draw_data.indices));

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);

        let scale_x = draw_data.framebuffer_scale[0];
        let scale_y = draw_data.framebuffer_scale[1];
        let mut bound_tex: Option<u64> = None;

        for cmd in draw_data.commands {
            if cmd.elem_count == 0 {
                continue;
            }
            let x0 = ((cmd.clip_rect[0] - draw_data.display_pos[0]) * scale_x)
                .floor()
                .clamp(0.0, fb_width as f32) as u32;
            let y0 = ((cmd.clip_rect[1] - draw_data.display_pos[1]) * scale_y)
                .floor()
                .clamp(0.0, fb_height as f32) as u32;
            let x1 = ((cmd.clip_rect[2] - draw_data.display_pos[0]) * scale_x)
                .ceil()
                .clamp(0.0, fb_width as f32) as u32;
            let y1 = ((cmd.clip_rect[3] - draw_data.display_pos[1]) * scale_y)
                .ceil()
                .clamp(0.0, fb_height as f32) as u32;
            if x1 <= x0 || y1 <= y0 {
                continue;
            }

            if bound_tex != Some(cmd.texture_id) {
                let tex = self
                    .textures
                    .get(&cmd.texture_id)
                    .or_else(|| self.textures.get(&0))
                    .expect("default white pixel texture must exist");
                pass.set_bind_group(1, &tex.bind_group, &[]);
                bound_tex = Some(cmd.texture_id);
            }

            pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
            let idx_end = cmd.idx_offset + cmd.elem_count;
            pass.draw_indexed(cmd.idx_offset..idx_end, cmd.vtx_offset as i32, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_and_uniform_layouts_match_shader_contract() {
        assert_eq!(size_of::<Vertex>(), 20);
        assert_eq!(size_of::<Uniforms>(), 32);
    }
}
