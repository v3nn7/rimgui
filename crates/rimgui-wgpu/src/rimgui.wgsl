// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

struct Uniforms {
    display_pos: vec2<f32>,
    display_size: vec2<f32>,
    is_srgb: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var rimgui_tex: texture_2d<f32>;

@group(1) @binding(1)
var rimgui_sampler: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) col: vec4<f32>,
};

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) col: vec4<f32>,
};

fn srgb_to_linear_channel(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let ndc_x = ((in.pos.x - uniforms.display_pos.x) / uniforms.display_size.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((in.pos.y - uniforms.display_pos.y) / uniforms.display_size.y) * 2.0;
    out.position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    if (uniforms.is_srgb > 0.5) {
        out.col = vec4<f32>(
            srgb_to_linear_channel(in.col.r),
            srgb_to_linear_channel(in.col.g),
            srgb_to_linear_channel(in.col.b),
            in.col.a,
        );
    } else {
        out.col = in.col;
    }
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(rimgui_tex, rimgui_sampler, in.uv);
    return in.col * tex;
}
