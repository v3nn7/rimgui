# Changelog

All notable changes to **RimGui** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-19

### Added
- Ergonomic RAII `Ui<'ctx>` wrapper (`crates/rimgui/src/ui.rs`) with balanced closure-scoped helpers (`window`, `child`, `table`, `tree_node`, `menu_bar`, `menu`, `tab_bar`, `tab_item`, `tooltip`, `id_scope`, `style_color`).
- Core modules: `docking_core`, `viewport_core`, `input_text_ext` (UTF-8 + IME + undo/redo), `nav_controller` (keyboard/gamepad), `ttf_core` (pure-Rust TTF loader + shelf packer), `a11y` (AccessKit-compatible tree builder), `popup_core`, `scroll_core`, and `integration_gallery`.
- `rimgui-winit/src/nav_ime_bridge.rs` for `winit::event::Ime`, clipboard shortcuts, and nav key mappings.
- `crates/rimgui-c/src/extended.rs` adding 37 new C-ABI bindings with zero collisions against `lib.rs`.
- New backend crates: `crates/rimgui-glow` (OpenGL/GLSL planner) and `crates/rimgui-webgl` (pure WebGL2 draw-command encoder).
- New standalone examples: `hello-world`, `custom-font`, `tables-demo`, `docking-demo`, plus `crates/rimgui/benches/frame_bench.rs` (~68.9 µs avg frame time for Demo + Metrics).
- Live WebAssembly + WebGL2 RimGui demo (`examples/wasm-demo`) hosted on [GitHub Pages](https://v3nn7.github.io/rimgui/).
- Community and repository scaffolding: `CONTRIBUTING.md`, `CODEOWNERS`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue templates, PR template, and CI workflow.
- RimGui logo used as README banner, navbar icon, and site favicon.

### Fixed
- Fixed all 24 previously failing unit tests across `crates/rimgui/src/port/` (`1,968 passed; 0 failed`).
- Fixed WebGL2 base vertex offset handling for multi-window draw commands in the WASM demo.

## [0.1.1] - 2026-12-19

### Changed
- Upgraded `wgpu` backend (`rimgui-wgpu` and `examples/demo`) to **`wgpu 30`**.
- Updated `Cargo.lock` and workspace crate versions to `0.1.1`.

## [0.1.0] - 2026-12-19

### Added
- Initial release of **RimGui**, a faithful 1:1 port of [Dear ImGui](https://github.com/ocornut/imgui) in pure Rust (Edition 2024) under the **MPL-2.0** license.
- **`rimgui`**: Zero-dependency core library with no global mutable state and zero per-frame heap allocations after warmup, including math/types, `DrawList`/`DrawListSplitter`, `Context`, widgets, tables, tabs/menus, docking helpers, animation utilities, `demo`, and `metrics`.
- **`rimgui-wgpu`**: `wgpu` renderer (WGSL shader, sRGB, nearest/linear textures, clamped scissor rects), offscreen 3D viewport, and multi-window surface helper.
- **`rimgui-winit`**: `winit 0.30` platform integration, DPI scaler, atomic INI persistence, and multi-viewport event bridge.
- **`rimgui-ttf`**: `ab_glyph` TTF rasterizer with Polish diacritics and multi-size shared atlas packing.
- **`rimgui-c`**: C ABI bindings (`rlib` / `cdylib` / `staticlib`), `build.rs`, and `include/rimgui.h`.
- **`examples/demo`**: 3D editor demo showcasing docking, render-to-texture viewport, gizmo, multi-viewport, drag & drop, INI persistence, procedural icons, multi-size fonts, and animations.
- Verification tests in `rimgui`: `zero_alloc`, `spdx_headers`, `scroll_repro`, and `visual_snapshot`.
- Crates.io publishing metadata for all workspace library crates.

[Unreleased]: https://github.com/v3nn7/rimgui/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/v3nn7/rimgui/releases/tag/v0.1.1
[0.1.0]: https://github.com/v3nn7/rimgui/commits/v0.1.0
