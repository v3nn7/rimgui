// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Helpers for managing secondary OS window swapchain surfaces in `wgpu`.
//!
//! Each detached viewport window owns a [`SecondarySurface`] that shares the
//! primary `wgpu::Device`, `wgpu::Queue`, and [`crate::Renderer`] pipeline.

/// Outcome of attempting to render and present a frame onto a [`SecondarySurface`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SurfaceHealth {
    /// The frame was rendered and presented normally.
    Ok,
    /// The surface was lost, outdated, or suboptimal and has been reconfigured.
    Reconfigured,
    /// Rendering was skipped (zero-sized surface, invalid draw data, timeout, or other error).
    Skipped,
}

/// Configuration for creating and clamping a [`SecondarySurface`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecondaryWindowConfig {
    /// Initial surface width in physical pixels.
    pub width: u32,
    /// Initial surface height in physical pixels.
    pub height: u32,
    /// Desired swapchain presentation mode.
    pub present_mode: wgpu::PresentMode,
    /// Maximum number of queued frames allowed in flight (`1..=3`).
    pub desired_maximum_frame_latency: u32,
    /// Optional preferred texture format; falls back to an sRGB format when available.
    pub format: Option<wgpu::TextureFormat>,
    /// Optional preferred composite alpha mode; falls back to the surface default.
    pub alpha_mode: Option<wgpu::CompositeAlphaMode>,
}

impl SecondaryWindowConfig {
    /// Minimum valid surface dimension in pixels.
    pub const MIN_SIZE: u32 = 1;
    /// Default fallback maximum surface dimension in pixels.
    pub const MAX_SIZE: u32 = 16_384;
    /// Default secondary window width in physical pixels.
    pub const DEFAULT_WIDTH: u32 = 640;
    /// Default secondary window height in physical pixels.
    pub const DEFAULT_HEIGHT: u32 = 480;
    /// Minimum allowed frame latency.
    pub const MIN_FRAME_LATENCY: u32 = 1;
    /// Maximum allowed frame latency.
    pub const MAX_FRAME_LATENCY: u32 = 3;
    /// Default frame latency matching the primary window surface.
    pub const DEFAULT_FRAME_LATENCY: u32 = 2;

    /// Creates a config with the given dimensions (clamped) and default swapchain settings.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            ..Self::default()
        }
        .clamped()
    }

    /// Returns a copy with dimensions clamped to `MIN_SIZE..=MAX_SIZE` and
    /// frame latency clamped to `MIN_FRAME_LATENCY..=MAX_FRAME_LATENCY`.
    pub fn clamped(&self) -> Self {
        self.clamped_with_max(Self::MAX_SIZE)
    }

    /// Returns a copy with dimensions clamped to `MIN_SIZE..=max_dimension`
    /// (respecting a device limit such as `max_texture_dimension_2d`) and
    /// frame latency clamped to `MIN_FRAME_LATENCY..=MAX_FRAME_LATENCY`.
    pub fn clamped_with_max(&self, max_dimension: u32) -> Self {
        let upper = max_dimension.max(Self::MIN_SIZE);
        Self {
            width: self.width.clamp(Self::MIN_SIZE, upper),
            height: self.height.clamp(Self::MIN_SIZE, upper),
            present_mode: self.present_mode,
            desired_maximum_frame_latency: self
                .desired_maximum_frame_latency
                .clamp(Self::MIN_FRAME_LATENCY, Self::MAX_FRAME_LATENCY),
            format: self.format,
            alpha_mode: self.alpha_mode,
        }
    }

    /// Builds a clamped [`wgpu::SurfaceConfiguration`] using the resolved
    /// format, alpha mode, and present mode.
    pub fn to_surface_configuration(
        &self,
        format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        present_mode: wgpu::PresentMode,
    ) -> wgpu::SurfaceConfiguration {
        let clamped = self.clamped();
        wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::default(),
            width: clamped.width,
            height: clamped.height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: clamped.desired_maximum_frame_latency,
        }
    }
}

impl Default for SecondaryWindowConfig {
    fn default() -> Self {
        Self {
            width: Self::DEFAULT_WIDTH,
            height: Self::DEFAULT_HEIGHT,
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: Self::DEFAULT_FRAME_LATENCY,
            format: None,
            alpha_mode: None,
        }
    }
}

fn resolve_format(
    available: &[wgpu::TextureFormat],
    preferred: Option<wgpu::TextureFormat>,
) -> wgpu::TextureFormat {
    if let Some(fmt) = preferred {
        if available.contains(&fmt) {
            return fmt;
        }
    }
    available
        .iter()
        .copied()
        .find(|f| f.is_srgb())
        .unwrap_or(available[0])
}

fn resolve_alpha_mode(
    available: &[wgpu::CompositeAlphaMode],
    preferred: Option<wgpu::CompositeAlphaMode>,
) -> wgpu::CompositeAlphaMode {
    if let Some(mode) = preferred {
        if available.contains(&mode) {
            return mode;
        }
    }
    available[0]
}

fn resolve_present_mode(
    available: &[wgpu::PresentMode],
    preferred: wgpu::PresentMode,
) -> wgpu::PresentMode {
    if matches!(
        preferred,
        wgpu::PresentMode::AutoVsync | wgpu::PresentMode::AutoNoVsync
    ) || available.contains(&preferred)
    {
        return preferred;
    }
    available
        .first()
        .copied()
        .unwrap_or(wgpu::PresentMode::AutoVsync)
}

/// Swapchain surface state for a secondary OS window.
pub struct SecondarySurface {
    /// Underlying `wgpu` surface for the secondary window.
    pub surface: wgpu::Surface<'static>,
    /// Active surface configuration kept in sync across resizes and reconfigurations.
    pub config: wgpu::SurfaceConfiguration,
    /// Last reported physical width (may be `0` while minimized).
    pub width: u32,
    /// Last reported physical height (may be `0` while minimized).
    pub height: u32,
}

impl SecondarySurface {
    /// Configures `surface` using capabilities queried from `adapter` and the
    /// clamped parameters in `window_config`.
    ///
    /// # Panics
    ///
    /// Panics if the surface reports no supported formats or alpha modes for `adapter`.
    pub fn new(
        surface: wgpu::Surface<'static>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        window_config: &SecondaryWindowConfig,
    ) -> Self {
        let caps = surface.get_capabilities(adapter);
        assert!(
            !caps.formats.is_empty(),
            "secondary surface reported no supported texture formats"
        );
        assert!(
            !caps.alpha_modes.is_empty(),
            "secondary surface reported no supported alpha modes"
        );

        let max_dim = device.limits().max_texture_dimension_2d;
        let clamped = window_config.clamped_with_max(max_dim);
        let format = resolve_format(&caps.formats, clamped.format);
        let alpha_mode = resolve_alpha_mode(&caps.alpha_modes, clamped.alpha_mode);
        let present_mode = resolve_present_mode(&caps.present_modes, clamped.present_mode);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::default(),
            width: clamped.width,
            height: clamped.height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: clamped.desired_maximum_frame_latency,
        };
        surface.configure(device, &config);

        Self {
            surface,
            config,
            width: clamped.width,
            height: clamped.height,
        }
    }

    /// Returns the configured surface texture format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Returns the last reported physical dimensions `(width, height)`.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns `true` when both physical dimensions are non-zero.
    pub fn is_valid_size(&self) -> bool {
        self.width > 0 && self.height > 0 && self.config.width > 0 && self.config.height > 0
    }

    /// Updates surface dimensions and reconfigures the swapchain when needed.
    ///
    /// Zero-sized updates (e.g. minimized windows) are recorded without calling
    /// `surface.configure` and return `false`. Returns `true` when the surface
    /// was reconfigured.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            self.width = width;
            self.height = height;
            return false;
        }

        let max_dim = device
            .limits()
            .max_texture_dimension_2d
            .max(SecondaryWindowConfig::MIN_SIZE);
        let clamped_w = width.clamp(SecondaryWindowConfig::MIN_SIZE, max_dim);
        let clamped_h = height.clamp(SecondaryWindowConfig::MIN_SIZE, max_dim);

        let changed = self.width != clamped_w
            || self.height != clamped_h
            || self.config.width != clamped_w
            || self.config.height != clamped_h;

        self.width = clamped_w;
        self.height = clamped_h;
        self.config.width = clamped_w;
        self.config.height = clamped_h;

        if changed {
            self.surface.configure(device, &self.config);
        }
        changed
    }

    /// Acquires the next swapchain texture, clears to `clear_color`, records
    /// `draw_data` via `renderer`, submits, and presents the frame.
    pub fn render_draw_data(
        &mut self,
        renderer: &mut crate::Renderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        draw_data: &rimgui::DrawData<'_>,
        clear_color: wgpu::Color,
    ) -> SurfaceHealth {
        if !self.is_valid_size() || !draw_data.valid {
            return SurfaceHealth::Skipped;
        }

        let (output, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(device, &self.config);
                return SurfaceHealth::Reconfigured;
            }
            _ => return SurfaceHealth::Skipped,
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rimgui_secondary_window_encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rimgui_secondary_window_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.render(
                device,
                queue,
                &mut pass,
                draw_data,
                self.config.width,
                self.config.height,
            );
        }

        queue.submit(core::iter::once(encoder.finish()));
        queue.present(output);

        if suboptimal {
            self.surface.configure(device, &self.config);
            SurfaceHealth::Reconfigured
        } else {
            SurfaceHealth::Ok
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_values() {
        let cfg = SecondaryWindowConfig::default();
        assert_eq!(cfg.width, SecondaryWindowConfig::DEFAULT_WIDTH);
        assert_eq!(cfg.height, SecondaryWindowConfig::DEFAULT_HEIGHT);
        assert_eq!(cfg.present_mode, wgpu::PresentMode::AutoVsync);
        assert_eq!(
            cfg.desired_maximum_frame_latency,
            SecondaryWindowConfig::DEFAULT_FRAME_LATENCY
        );
        assert_eq!(cfg.format, None);
        assert_eq!(cfg.alpha_mode, None);
    }

    #[test]
    fn new_clamps_zero_and_oversized_dimensions() {
        let tiny = SecondaryWindowConfig::new(0, 0);
        assert_eq!(tiny.width, SecondaryWindowConfig::MIN_SIZE);
        assert_eq!(tiny.height, SecondaryWindowConfig::MIN_SIZE);

        let huge = SecondaryWindowConfig::new(u32::MAX, u32::MAX);
        assert_eq!(huge.width, SecondaryWindowConfig::MAX_SIZE);
        assert_eq!(huge.height, SecondaryWindowConfig::MAX_SIZE);
    }

    #[test]
    fn clamped_bounds_dimensions_and_latency() {
        let low = SecondaryWindowConfig {
            width: 0,
            height: 0,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 0,
            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
            alpha_mode: Some(wgpu::CompositeAlphaMode::Opaque),
        }
        .clamped();
        assert_eq!(low.width, 1);
        assert_eq!(low.height, 1);
        assert_eq!(low.desired_maximum_frame_latency, 1);
        assert_eq!(low.present_mode, wgpu::PresentMode::Fifo);
        assert_eq!(low.format, Some(wgpu::TextureFormat::Rgba8UnormSrgb));
        assert_eq!(low.alpha_mode, Some(wgpu::CompositeAlphaMode::Opaque));

        let high = SecondaryWindowConfig {
            width: 100_000,
            height: 50_000,
            desired_maximum_frame_latency: 16,
            ..Default::default()
        }
        .clamped();
        assert_eq!(high.width, SecondaryWindowConfig::MAX_SIZE);
        assert_eq!(high.height, SecondaryWindowConfig::MAX_SIZE);
        assert_eq!(high.desired_maximum_frame_latency, 3);
    }

    #[test]
    fn clamped_with_max_respects_device_limit() {
        let cfg = SecondaryWindowConfig {
            width: 4096,
            height: 1024,
            ..Default::default()
        };
        let limited = cfg.clamped_with_max(2048);
        assert_eq!(limited.width, 2048);
        assert_eq!(limited.height, 1024);

        let degenerate = cfg.clamped_with_max(0);
        assert_eq!(degenerate.width, SecondaryWindowConfig::MIN_SIZE);
        assert_eq!(degenerate.height, SecondaryWindowConfig::MIN_SIZE);
    }

    #[test]
    fn to_surface_configuration_applies_clamping_and_usage() {
        let cfg = SecondaryWindowConfig {
            width: 0,
            height: 720,
            present_mode: wgpu::PresentMode::Mailbox,
            desired_maximum_frame_latency: 10,
            format: None,
            alpha_mode: None,
        };
        let surface_cfg = cfg.to_surface_configuration(
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::PresentMode::Fifo,
        );
        assert_eq!(surface_cfg.usage, wgpu::TextureUsages::RENDER_ATTACHMENT);
        assert_eq!(surface_cfg.format, wgpu::TextureFormat::Bgra8UnormSrgb);
        assert_eq!(surface_cfg.alpha_mode, wgpu::CompositeAlphaMode::Opaque);
        assert_eq!(surface_cfg.present_mode, wgpu::PresentMode::Fifo);
        assert_eq!(surface_cfg.width, 1);
        assert_eq!(surface_cfg.height, 720);
        assert_eq!(surface_cfg.desired_maximum_frame_latency, 3);
        assert!(surface_cfg.view_formats.is_empty());
    }

    #[test]
    fn capability_resolution_helpers_prefer_valid_overrides_and_srgb() {
        let formats = [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        ];
        assert_eq!(
            resolve_format(&formats, None),
            wgpu::TextureFormat::Bgra8UnormSrgb
        );
        assert_eq!(
            resolve_format(&formats, Some(wgpu::TextureFormat::Rgba8Unorm)),
            wgpu::TextureFormat::Rgba8Unorm
        );
        assert_eq!(
            resolve_format(&formats, Some(wgpu::TextureFormat::Rgba16Float)),
            wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let alphas = [
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::PreMultiplied,
        ];
        assert_eq!(
            resolve_alpha_mode(&alphas, None),
            wgpu::CompositeAlphaMode::Opaque
        );
        assert_eq!(
            resolve_alpha_mode(&alphas, Some(wgpu::CompositeAlphaMode::PreMultiplied)),
            wgpu::CompositeAlphaMode::PreMultiplied
        );
        assert_eq!(
            resolve_alpha_mode(&alphas, Some(wgpu::CompositeAlphaMode::Inherit)),
            wgpu::CompositeAlphaMode::Opaque
        );

        let modes = [wgpu::PresentMode::Fifo];
        assert_eq!(
            resolve_present_mode(&modes, wgpu::PresentMode::AutoVsync),
            wgpu::PresentMode::AutoVsync
        );
        assert_eq!(
            resolve_present_mode(&modes, wgpu::PresentMode::Mailbox),
            wgpu::PresentMode::Fifo
        );
        assert_eq!(
            resolve_present_mode(&[], wgpu::PresentMode::Immediate),
            wgpu::PresentMode::AutoVsync
        );
    }

    #[test]
    fn surface_health_variants_are_distinct() {
        assert_ne!(SurfaceHealth::Ok, SurfaceHealth::Reconfigured);
        assert_ne!(SurfaceHealth::Ok, SurfaceHealth::Skipped);
        assert_ne!(SurfaceHealth::Reconfigured, SurfaceHealth::Skipped);
        let copied = SurfaceHealth::Ok;
        assert_eq!(copied, SurfaceHealth::Ok);
    }
}
