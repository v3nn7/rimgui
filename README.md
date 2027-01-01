<div align="center">

<img src="docs/logo.png" alt="RimGui logo" width="128" />

# RimGui

**A faithful 1:1 port of [Dear ImGui](https://github.com/ocornut/imgui) in pure Rust (Edition 2024).**

Zero core dependencies · Zero global mutable state · Zero per-frame heap allocations after warmup

[![Crates.io](https://img.shields.io/crates/v/rimgui?style=flat-square&color=38bdf8)](https://crates.io/crates/rimgui)
[![Docs.rs](https://img.shields.io/docsrs/rimgui?style=flat-square&color=0ea5e9)](https://docs.rs/rimgui)
[![Rust](https://img.shields.io/badge/rust-Edition%202024-orange?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![wgpu](https://img.shields.io/badge/wgpu-30-6366f1?style=flat-square)](https://crates.io/crates/wgpu)
[![License: MPL-2.0](https://img.shields.io/badge/license-MPL--2.0-22c55e?style=flat-square)](LICENSE)

[Documentation](https://docs.rs/rimgui) · [Crates.io](https://crates.io/crates/rimgui) · [Website](https://v3nn7.github.io/rimgui/) · [3D Editor Demo](#3d-editor-demo) · [Quick Start](#quick-start)

<br />

<img src="docs/rimgui_demo.gif" alt="RimGui Demo & Metrics preview (8s @ 50 FPS)" width="780" />

</div>

---

## Why RimGui?

RimGui reproduces Dear ImGui's architecture, layout math, input routing, and edge cases faithfully in safe Rust — before exploring more idiomatic Rust APIs and optimizations in later versions.

| Design Principle | Implementation |
| --- | --- |
| **Zero core dependencies** | `rimgui` has no GPU, OS, or windowing dependencies. It outputs flat backend-agnostic `DrawData` (`&[Vertex]`, `&[u32]`, `&[DrawCmd]`). |
| **No `static mut GImGui`** | All state lives inside `Context`. Window, table, and viewport relations use copyable `WindowIdx(usize)` and `Id(u32)` handles into flat `Vec` arenas. |
| **No `Rc<RefCell<_>>` or raw pointers** | Core avoids reference cycles and borrow-checker gymnastics entirely by resolving handles through arena indices. |
| **Zero allocations per frame** | Draw buffers (`Vec<Vertex>`, `Vec<u32>`, `Vec<DrawCmd>`) are cleared with `.clear()` retaining capacity — proven by `tests/zero_alloc.rs` using a counting `#[global_allocator]`. |
| **Dear ImGui ID semantics** | Zero-allocation byte-slice `##` / `###` hashing without `CString`. |
| **Built-in font fallback** | Embedded 5×7 ASCII bitmap font atlas with white-pixel packing, plus optional `rimgui-ttf` for crisp multi-size TrueType atlases. |

## Architecture

```mermaid
flowchart LR
    App["Your App / Game"] --> Ctx["rimgui::Context<br/>(zero deps, zero alloc)"]
    Winit["rimgui-winit<br/>(input, DPI, INI, viewports)"] --> Ctx
    Ttf["rimgui-ttf<br/>(multi-size TTF atlas)"] --> Ctx
    Ctx --> DD["DrawData<br/>Vertex / u32 / DrawCmd"]
    DD --> Wgpu["rimgui-wgpu<br/>(wgpu 30 + offscreen 3D)"]
    Ctx -.-> C["rimgui-c<br/>(C ABI + rimgui.h)"]
```

## Workspace Crates

All crates are published at **`0.3.0`** on crates.io:

| Crate | Version | Description |
| --- | --- | --- |
| [`rimgui`](crates/rimgui) | [![crates.io](https://img.shields.io/crates/v/rimgui?style=flat-square)](https://crates.io/crates/rimgui) | Core library: math/types, `DrawList`/`DrawListSplitter`, `Context`, widgets, tables, tabs/menus, docking helpers, animation utilities, `demo`, `metrics` |
| [`rimgui-wgpu`](crates/rimgui-wgpu) | [![crates.io](https://img.shields.io/crates/v/rimgui-wgpu?style=flat-square)](https://crates.io/crates/rimgui-wgpu) | `wgpu 30` renderer (WGSL shader, sRGB, nearest/linear textures, clamped scissor rects), offscreen 3D viewport, multi-window surface helper |
| [`rimgui-winit`](crates/rimgui-winit) | [![crates.io](https://img.shields.io/crates/v/rimgui-winit?style=flat-square)](https://crates.io/crates/rimgui-winit) | `winit 0.30` platform integration, DPI scaler, atomic INI persistence, multi-viewport event bridge |
| [`rimgui-ttf`](crates/rimgui-ttf) | [![crates.io](https://img.shields.io/crates/v/rimgui-ttf?style=flat-square)](https://crates.io/crates/rimgui-ttf) | `ab_glyph` TTF rasterizer with Polish diacritics and multi-size shared atlas packing |
| [`rimgui-c`](crates/rimgui-c) | [![crates.io](https://img.shields.io/crates/v/rimgui-c?style=flat-square)](https://crates.io/crates/rimgui-c) | C ABI bindings (`rlib` / `cdylib` / `staticlib`), `build.rs`, and `include/rimgui.h` |
| [`rimgui-glow`](crates/rimgui-glow) | [![crates.io](https://img.shields.io/crates/v/rimgui-glow?style=flat-square)](https://crates.io/crates/rimgui-glow) | OpenGL / GLSL draw planner for `glow` |
| [`rimgui-webgl`](crates/rimgui-webgl) | [![crates.io](https://img.shields.io/crates/v/rimgui-webgl?style=flat-square)](https://crates.io/crates/rimgui-webgl) | Pure WebGL2 draw-command encoder |
| [`examples/demo`](examples/demo) | — | Full 3D editor demo showcasing docking, RTT viewport, gizmo, multi-viewport, DnD, INI, icons, fonts, and animations |

## Quick Start

Add `rimgui` to your `Cargo.toml`:

```toml
[dependencies]
rimgui = "0.3.0"
# Optional backends:
# rimgui-wgpu = "0.3.0"
# rimgui-winit = "0.3.0"
# rimgui-ttf = "0.3.0"
```

Minimal headless frame loop:

```rust
use rimgui::{Context, Vec2, build_builtin_font_atlas, show_demo_window, DemoWindowState};

let mut ctx = Context::new();
ctx.io.display_size = Vec2::new(1280.0, 720.0);
let _font_atlas = build_builtin_font_atlas(&mut ctx.fonts, 1);

let mut open = true;
let mut demo_state = DemoWindowState::new();

ctx.new_frame();
show_demo_window(&mut ctx, &mut open, &mut demo_state);
let draw_data = ctx.render();

// Upload/draw draw_data.vertices, draw_data.indices, draw_data.commands with your renderer
println!("{} draw commands", draw_data.commands.len());
```

The optional `Ui` wrapper closes every scope for you:

```rust
use rimgui::{Context, Ui};

fn settings(ctx: &mut Context, quality: &mut usize, volume: &mut f32) {
    Ui::new(ctx).window("Settings", |ui| {
        ui.combo_items("Quality", quality, &["Low", "Medium", "High"]);
        ui.slider_float("Volume", volume, 0.0, 1.0);
        ui.item_tooltip("Master volume");
        if ui.is_item_deactivated_after_edit() {
            // The drag just ended: save the value or record an undo step.
        }

        if ui.button("Reset") {
            ui.open_popup("Reset settings?");
        }
        ui.modal("Reset settings?", None, |ui| {
            if ui.button("Yes") {
                *volume = 1.0;
                ui.close_current_popup();
            }
        });
    });
}
```

Input queued between two frames is never lost: a press and release that arrive together are
spread over consecutive frames. If your app only redraws on demand, request another frame
while `ctx.has_pending_input_events()` returns `true`.

## 3D Editor Demo

Run the included interactive 3D editor demo (`wgpu 30` + `winit 0.30`):

```powershell
cargo run -p rimgui-demo
```

It demonstrates:
- **Docking** — rounded pane cards, draggable splitters, drag-title-bar-to-swap with preview badges, and layout presets
- **Render-to-texture 3D Viewport** — lit rotating cube over a ground grid with orbit camera, zoom, and an interactive 3-axis translate gizmo
- **Multi-Viewport** — detach/reattach Inspector into a real secondary OS window
- **Drag & Drop** — drag assets into Viewport/Inspector and reparent scene entities
- **INI Persistence** — atomic layout save/load (`rimgui.ini`)
- **Procedural Icon Atlas** — SDF-generated toolbar & asset browser icons
- **DPI Scaling & Multi-Size Fonts** — shared TTF atlas with Polish diacritics (`13px`, `16px`, `22px`)
- **Animations & Themes** — smooth float/theme transitions and toast notifications

## Commands

```powershell
# Check the entire workspace
cargo check --workspace

# Run all core tests (unit, interaction, zero-alloc, scrolling, snapshots)
cargo test -p rimgui

# Run wgpu backend unit + GPU offscreen tests
cargo test -p rimgui-wgpu

# Launch the 3D Editor Demo
cargo run -p rimgui-demo
```

## Roadmap

- [x] Core `Context`, `DrawList`, layout engine, widgets, tables, tabs/menus
- [x] Zero-allocation per-frame verification & SPDX header enforcement
- [x] `wgpu 30`, `winit 0.30`, `ab_glyph` TTF, and C ABI crates on crates.io
- [x] 3D Editor Demo with docking, RTT viewport, gizmo, and multi-viewport
- [x] Clean up remaining unit test assertions in newly ported modules
- [x] Remove compiler warnings across `crates/rimgui/src/port/`
- [ ] Upgrade to `wgpu 31` once `gpu-allocator` updates its `windows` dependency
- [x] Optional ergonomic Rust API layer (`Ui`) on top of the 1:1 core

## Licensing

- RimGui source code is licensed under **MPL-2.0** — see [LICENSE](LICENSE).
- RimGui ports design, algorithms, layout math, and conventions 1:1 from **Dear ImGui** (MIT License, Copyright (c) 2014-2026 Omar Cornut) — see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
