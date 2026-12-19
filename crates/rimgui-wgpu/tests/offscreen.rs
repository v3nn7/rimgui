// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use rimgui::{Context, DemoWindowState, Vec2, build_builtin_font_atlas, show_demo_window};
use rimgui_wgpu::Renderer;

#[test]
fn offscreen_gpu_render_draws_demo_window_pixels() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
        })
    else {
        eprintln!("Skipping offscreen_gpu_render_draws_demo_window_pixels: no wgpu adapter found");
        return;
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("rimgui_offscreen_test"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::default(),
        trace: wgpu::Trace::Off,
    }))
    .expect("request device");

    let width = 960u32;
    let height = 700u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = Renderer::new(&device, &queue, format);
    let mut ctx = Context::new();
    ctx.io.display_size = Vec2::new(width as f32, height as f32);
    let font_tex = build_builtin_font_atlas(&mut ctx.fonts, 1);
    renderer.upload_builtin_font(&device, &queue, 1, &font_tex);

    let mut open = true;
    let mut state = DemoWindowState::new();
    state.show_another_window = true;
    let mut mopen = true;
    let mut mstate = rimgui::MetricsWindowState {
        show_window_rects: true,
        show_clip_rects: true,
        show_table_bounds: true,
        show_mouse_crosshair: false,
    };
    for _ in 0..2 {
        ctx.new_frame();
        show_demo_window(&mut ctx, &mut open, &mut state);
        rimgui::show_metrics_window(&mut ctx, &mut mopen, &mut mstate);
        let _ = ctx.render();
    }
    let dd = ctx.get_draw_data();

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen_enc"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("offscreen_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.012,
                        g: 0.015,
                        b: 0.023,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.render(&device, &queue, &mut pass, &dd, width, height);
    }

    let bytes_per_row = width * 4;
    assert_eq!(bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen_readback"),
        size: (bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(core::iter::once(encoder.finish()));

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |res| res.expect("map readback"));
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = slice.get_mapped_range().expect("mapped readback range");
    let non_black = data
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
        .count();
    assert!(
        non_black > 100_000,
        "Expected GPU offscreen render to draw >100k non-black pixels, got {non_black}"
    );

    let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/rimgui_gpu_offscreen.ppm");
    let mut ppm = Vec::with_capacity((width * height * 3) as usize + 64);
    ppm.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
    for px in data.as_chunks::<4>().0 {
        ppm.push(px[0]);
        ppm.push(px[1]);
        ppm.push(px[2]);
    }
    std::fs::write(&out_path, ppm).expect("write GPU PPM");

    drop(data);
    readback.unmap();
}
