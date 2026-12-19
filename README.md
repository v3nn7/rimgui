# RimGui

A faithful 1:1 port of **Dear ImGui** in **Rust Edition 2024**.

- **Zero global mutable state** (`static mut GImGui`): all state lives inside `Context`.
- **Zero `Rc<RefCell<...>>` or raw pointers in core**: windows and tables live in flat `Vec` arenas referenced by `WindowIdx(usize)` and `Id(u32)`.
- **Zero heap allocations per frame after warmup**: proven with a counting `#[global_allocator]` integration test covering `show_demo_window` and `show_metrics_window`.
- **Zero external dependencies in core (`rimgui`)** and pure safe Rust.
- **Built-in 5×7 ASCII bitmap font atlas** (single-texture white-pixel packing) ready for immediate rendering and drop-in replacement by a pure-Rust TTF rasterizer.

## Workspace Layout

| Crate | Description |
| --- | --- |
| [`crates/rimgui`](crates/rimgui) | Core library: math/types, `DrawList`/`DrawListSplitter`, `Context`, `widgets`, `tables`, `tabs_menus`, `builtin_font`, `demo`, `metrics` |
| [`crates/rimgui-c`](crates/rimgui-c) | C-ABI bindings (`rlib`/`cdylib`/`staticlib`), `build.rs`, and verified `include/rimgui.h` |
| [`crates/rimgui-ttf`](crates/rimgui-ttf) | Optional `ab_glyph` TTF atlas rasterizer (ASCII + Polish diacritics, white-pixel packing) |
| [`crates/rimgui-winit`](crates/rimgui-winit) | `winit 0.30` platform integration (mouse, wheel, keyboard, UTF-8 text, DPI scaling, cursors, `Clipboard` sync) |
| [`crates/rimgui-wgpu`](crates/rimgui-wgpu) | `wgpu 24` rendering backend (WGSL shader, sRGB conversion, nearest/linear RGBA8 textures, dynamic GPU buffers, clamped scissor rects, base-vertex indexed draws) |
| [`examples/demo`](examples/demo) | Minimal windowed demo running `show_demo_window` and `show_metrics_window` |

## Commands

```powershell
# Check & test core + backends
cargo check --workspace
cargo test --workspace

# Run the windowed demo (wgpu + winit)
cargo run -p rimgui-demo
```

## Licensing

- RimGui source code is licensed under **MPL-2.0** — see [LICENSE](LICENSE).
- RimGui ports design, algorithms, layout math, and conventions 1:1 from **Dear ImGui** (MIT License, Copyright (c) 2014-2026 Omar Cornut) — see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
