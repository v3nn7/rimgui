// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

mod editor;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use editor::{EditorState, TEX_ID_FONTS, TEX_ID_ICONS, TEX_ID_VIEWPORT};
use rimgui::Context;
use rimgui_ttf::{FontRequest, POLISH_CHARS, build_multi_font_atlas};
use rimgui_wgpu::Renderer;
use rimgui_wgpu::multi_window::{SecondarySurface, SecondaryWindowConfig};
use rimgui_wgpu::offscreen_viewport::OffscreenViewport;
use rimgui_winit::WinitPlatform;
use rimgui_winit::dpi_scaler::DpiScaler;
use rimgui_winit::ini_file::{load_ini_file, resolve_ini_path, save_ini_file_atomic};
use rimgui_winit::viewport_bridge::{
    SecondaryWindowDesc, SecondaryWindowEvent, SecondaryWindowRegistry, apply_secondary_event,
    build_secondary_window_attributes, route_secondary_event,
};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

struct SecondaryOsWindow {
    window: Arc<Window>,
    surface: SecondarySurface,
    ctx: Context,
    renderer: Renderer,
}

struct GpuState {
    instance: wgpu::Instance,
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    format: wgpu::TextureFormat,
    renderer: Renderer,
    offscreen: OffscreenViewport,
    secondary: Option<SecondaryOsWindow>,
    secondary_registry: SecondaryWindowRegistry,
    icon_rgba8: Vec<u8>,
    icon_size: (u32, u32),
    font_atlas_rgba8: Option<(u32, u32, Vec<u8>)>,
}

struct DemoApp {
    gpu: Option<GpuState>,
    platform: WinitPlatform,
    ctx: Context,
    editor: EditorState,
    dpi_scaler: DpiScaler,
    ini_path: PathBuf,
    last_tick: Instant,
}

impl DemoApp {
    fn new() -> Self {
        let mut ctx = Context::new();
        let dpi_scaler = DpiScaler::from_context(1.0, &ctx);
        let editor = EditorState::new();
        let ini_path = resolve_ini_path("rimgui_demo_3d");
        if let Some(ini) = load_ini_file(&ini_path) {
            let mut ed_ini = editor.ini.clone();
            let _ = ed_ini.load_context_ini_from_str(&mut ctx, &ini);
        }
        Self {
            gpu: None,
            platform: WinitPlatform::new(),
            ctx,
            editor,
            dpi_scaler,
            ini_path,
            last_tick: Instant::now(),
        }
    }

    fn load_shared_font_atlas(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        let candidates = [
            "C:\\Windows\\Fonts\\segoeui.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ];
        let bytes = candidates.iter().find_map(|p| std::fs::read(p).ok())?;
        let reqs = [
            FontRequest {
                name: "body_16",
                bytes: &bytes,
                px_size: 16.0,
                extra_chars: POLISH_CHARS,
            },
            FontRequest {
                name: "small_13",
                bytes: &bytes,
                px_size: 13.0,
                extra_chars: POLISH_CHARS,
            },
            FontRequest {
                name: "heading_22",
                bytes: &bytes,
                px_size: 22.0,
                extra_chars: POLISH_CHARS,
            },
        ];
        let multi = build_multi_font_atlas(TEX_ID_FONTS, &reqs)?;
        let mut fonts = multi.fonts;
        if fonts.len() == 3 {
            let heading = fonts.remove(2);
            let small = fonts.remove(1);
            let body = fonts.remove(0);
            self.ctx.fonts = body.clone();
            self.editor.font_body = self.editor.fonts.register_font("body_16", 16.0, body);
            self.editor.font_small = self.editor.fonts.register_font("small_13", 13.0, small);
            self.editor.font_heading =
                self.editor.fonts.register_font("heading_22", 22.0, heading);
        }
        Some((multi.texture.width, multi.texture.height, multi.texture.rgba8))
    }

    fn init_gpu(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("RimGui 3D Editor Demo (Docking, DnD, INI, RTT, Multi-Viewport, Icons, DPI, Fonts, Anim)")
            .with_inner_size(winit::dpi::LogicalSize::new(1360.0, 820.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        self.platform.attach_window(&mut self.ctx, &window);
        let _ = self.dpi_scaler.update_monitor_scale(window.scale_factor());

        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("request GPU adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rimgui_editor_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .expect("request GPU device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::default(),
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let mut renderer = Renderer::new(&device, &queue, format);

        let font_atlas_rgba8 = self.load_shared_font_atlas();
        if let Some((w, h, ref rgba)) = font_atlas_rgba8 {
            renderer.register_texture_rgba8_filtered(&device, &queue, TEX_ID_FONTS, w, h, rgba, true);
        } else {
            let builtin = rimgui::build_builtin_font_atlas(&mut self.ctx.fonts, TEX_ID_FONTS);
            renderer.upload_builtin_font(&device, &queue, TEX_ID_FONTS, &builtin);
        }

        // Upload procedural SDF icon atlas (image / image_button).
        let icon_w = self.editor.icon_atlas.width;
        let icon_h = self.editor.icon_atlas.height;
        let icon_rgba8 = self.editor.icon_atlas.rgba8.clone();
        renderer.register_texture_rgba8_filtered(
            &device,
            &queue,
            TEX_ID_ICONS,
            icon_w,
            icon_h,
            &icon_rgba8,
            true,
        );

        // Create real 3D offscreen render-to-texture viewport.
        let offscreen = OffscreenViewport::new(
            &device,
            wgpu::TextureFormat::Rgba8Unorm,
            640,
            420,
            TEX_ID_VIEWPORT,
        );
        renderer.register_texture_view(&device, TEX_ID_VIEWPORT, offscreen.texture_view(), true);

        self.ctx.style = self.editor.theme.to_style();
        self.ctx.style.window_rounding = 7.0;
        self.ctx.style.child_rounding = 5.0;
        self.ctx.style.frame_rounding = 4.0;
        self.ctx.style.popup_rounding = 5.0;
        self.ctx.style.window_border_size = 1.0;
        self.dpi_scaler.set_base_style(self.ctx.style.clone());
        self.dpi_scaler.apply_to_context(&mut self.ctx);

        self.gpu = Some(GpuState {
            instance,
            window,
            surface,
            adapter,
            device,
            queue,
            config,
            format,
            renderer,
            offscreen,
            secondary: None,
            secondary_registry: SecondaryWindowRegistry::new(),
            icon_rgba8,
            icon_size: (icon_w, icon_h),
            font_atlas_rgba8,
        });
    }

    fn sync_secondary_windows(&mut self, event_loop: &ActiveEventLoop) {
        let spawn_reqs = self.editor.viewports.take_spawn_requests();
        let close_reqs = self.editor.viewports.take_close_requests();
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        for _host_id in close_reqs {
            if let Some(sec) = gpu.secondary.take() {
                gpu.secondary_registry.remove_by_window_id(sec.window.id());
            }
        }

        if let Some(req) = spawn_reqs.into_iter().next() {
            if gpu.secondary.is_none() {
                let desc = SecondaryWindowDesc {
                    host_id: 1,
                    window_name: req.window_name,
                    title: req.title,
                    logical_pos: req.pos,
                    logical_size: req.size,
                };
                let attrs = build_secondary_window_attributes(&desc);
                if let Ok(win) = event_loop.create_window(attrs) {
                    let win = Arc::new(win);
                    if let Ok(surf) = gpu.instance.create_surface(win.clone()) {
                        let sz = win.inner_size();
                        let win_cfg = SecondaryWindowConfig::new(sz.width.max(1), sz.height.max(1));
                        let mut sec_surface = SecondarySurface::new(surf, &gpu.adapter, &gpu.device, &win_cfg);
                        let _ = sec_surface.resize(&gpu.device, sz.width.max(1), sz.height.max(1));
                        let mut sec_renderer = Renderer::new(&gpu.device, &gpu.queue, gpu.format);
                        if let Some((w, h, ref rgba)) = gpu.font_atlas_rgba8 {
                            sec_renderer.register_texture_rgba8_filtered(
                                &gpu.device,
                                &gpu.queue,
                                TEX_ID_FONTS,
                                w,
                                h,
                                rgba,
                                true,
                            );
                        }
                        sec_renderer.register_texture_rgba8_filtered(
                            &gpu.device,
                            &gpu.queue,
                            TEX_ID_ICONS,
                            gpu.icon_size.0,
                            gpu.icon_size.1,
                            &gpu.icon_rgba8,
                            true,
                        );
                        let mut sec_ctx = Context::new();
                        sec_ctx.fonts = self.ctx.fonts.clone();
                        sec_ctx.style = self.ctx.style.clone();
                        sec_ctx.io.display_size = req.size;
                        gpu.secondary_registry.insert(win.id(), 1);
                        gpu.secondary = Some(SecondaryOsWindow {
                            window: win,
                            surface: sec_surface,
                            ctx: sec_ctx,
                            renderer: sec_renderer,
                        });
                    }
                }
            }
        }
    }

    fn save_ini_now(&mut self) {
        let text = self.editor.ini.save_to_string(&self.ctx);
        let _ = save_ini_file_atomic(&self.ini_path, &text);
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32();
        self.last_tick = now;
        self.editor.tick(dt);

        if let Some(new_scale) = self.editor.ui_scale_request.take() {
            self.editor.active_ui_scale = new_scale;
            self.editor.theme_anim_active = false;
            self.dpi_scaler.set_base_style(self.editor.theme.to_style());
            let _ = self.dpi_scaler.set_user_ui_scale(new_scale);
            self.dpi_scaler.apply_to_context(&mut self.ctx);
            // Switch active crisp TTF font slot from shared multi-atlas so text scales visibly!
            let target_font = if new_scale < 0.90 {
                self.editor.font_small
            } else if new_scale > 1.22 {
                self.editor.font_heading
            } else {
                self.editor.font_body
            };
            if let Some(atlas) = self.editor.fonts.atlas(&self.ctx, target_font).cloned() {
                self.ctx.fonts = atlas;
            }
            self.editor.toasts.push(
                format!("UI Scale: {new_scale:.2}x"),
                rimgui::engine::hud_overlay::ToastLevel::Info,
                2.0,
            );
        }
        if self.editor.save_ini_requested {
            self.editor.save_ini_requested = false;
            self.save_ini_now();
        }

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        self.platform.prepare_frame(&mut self.ctx, &gpu.window);

        let output = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            _ => return,
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Resize offscreen 3D viewport texture when docked panel resizes.
        let (vp_w, vp_h) = self.editor.viewport_pixel_size;
        if gpu.offscreen.resize(&gpu.device, vp_w.max(64), vp_h.max(64)) {
            gpu.renderer.register_texture_view(
                &gpu.device,
                TEX_ID_VIEWPORT,
                gpu.offscreen.texture_view(),
                true,
            );
        }

        let (view_proj, model) = self.editor.compute_scene_matrices();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rimgui_editor_encoder"),
            });

        // Pass 1: render real 3D lit cube + ground grid to offscreen texture.
        gpu.offscreen.render_scene(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            view_proj,
            model,
            self.editor.cube_tint,
            wgpu::Color {
                r: 0.08,
                g: 0.10,
                b: 0.14,
                a: 1.0,
            },
        );

        // Pass 2: build & render RimGui docked editor UI on top.
        self.ctx.new_frame();
        self.editor.build_main_ui(&mut self.ctx);
        self.platform.prepare_render(&self.ctx, &gpu.window);
        let draw_data = self.ctx.render();

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rimgui_editor_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.035,
                            g: 0.042,
                            b: 0.058,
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
            gpu.renderer.render(
                &gpu.device,
                &gpu.queue,
                &mut pass,
                &draw_data,
                gpu.config.width,
                gpu.config.height,
            );
        }

        gpu.queue.submit(core::iter::once(encoder.finish()));
        gpu.queue.present(output);

        // Pass 3: render detached secondary OS window (Multi-Viewport) if open!
        if let Some(sec) = gpu.secondary.as_mut() {
            let logical = sec.window.inner_size().to_logical::<f32>(sec.window.scale_factor());
            sec.ctx.io.display_size = rimgui::Vec2::new(logical.width.max(1.0), logical.height.max(1.0));
            sec.ctx.io.delta_time = dt.clamp(1e-5, 0.1);
            sec.ctx.new_frame();
            self.editor.build_detached_inspector_ui(&mut sec.ctx);
            let sec_dd = sec.ctx.render();
            let _ = sec.surface.render_draw_data(
                &mut sec.renderer,
                &gpu.device,
                &gpu.queue,
                &sec_dd,
                wgpu::Color {
                    r: 0.09,
                    g: 0.10,
                    b: 0.13,
                    a: 1.0,
                },
            );
            sec.window.request_redraw();
        }

        gpu.window.request_redraw();
    }
}

impl ApplicationHandler for DemoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            self.init_gpu(event_loop);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        // Route events for secondary detached OS window first.
        if let Some(gpu) = self.gpu.as_mut()
            && let Some(sec) = gpu.secondary.as_mut()
            && sec.window.id() == window_id
        {
            let scale = sec.window.scale_factor();
            if let WindowEvent::Resized(size) = event {
                let _ = sec.surface.resize(&gpu.device, size.width, size.height);
                return;
            }
            if let Some(ev) = route_secondary_event(&gpu.secondary_registry, window_id, &event, scale, 1.0) {
                if matches!(ev, SecondaryWindowEvent::CloseRequested { .. }) {
                    self.editor.viewports.reattach_panel(editor::PANEL_INSPECTOR);
                } else {
                    let _ = apply_secondary_event(&mut sec.ctx, ev);
                }
            }
            return;
        }

        self.platform.handle_window_event(&mut self.ctx, &event);
        match event {
            WindowEvent::CloseRequested => {
                self.save_ini_now();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = self.gpu.as_mut()
                    && size.width > 0
                    && size.height > 0
                {
                    gpu.config.width = size.width;
                    gpu.config.height = size.height;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if self.dpi_scaler.update_monitor_scale(scale_factor) {
                    self.dpi_scaler.apply_to_context(&mut self.ctx);
                }
            }
            WindowEvent::RedrawRequested => {
                self.sync_secondary_windows(event_loop);
                self.render_frame();
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = DemoApp::new();
    event_loop.run_app(&mut app).expect("run 3d editor demo app");
}
