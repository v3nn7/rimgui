# Contributing to RimGui

Thank you for your interest in contributing to **RimGui**!

RimGui is currently in its **1:1 Dear ImGui port** stage: our primary goal is faithful architecture, layout math, input routing, and edge-case parity before exploring ergonomic Rust API layers.

## Development Setup

You need a recent stable Rust toolchain supporting **Edition 2024**.

```powershell
# Check the workspace
cargo check --workspace

# Run core verification tests
cargo test -p rimgui --test spdx_headers --test zero_alloc --test scroll_repro --test visual_snapshot

# Run wgpu backend unit + offscreen GPU tests
cargo test -p rimgui-wgpu

# Run the 3D Editor Demo
cargo run -p rimgui-demo
```

To rebuild the WebAssembly demo in `docs/rimgui_demo.wasm`:

```powershell
rustup target add wasm32-unknown-unknown
cargo build -p rimgui-wasm-demo --target wasm32-unknown-unknown --release
Copy-Item target\wasm32-unknown-unknown\release\rimgui_wasm_demo.wasm docs\rimgui_demo.wasm -Force
```

## Project Rules (Core Invariants)

1. **SPDX License Header:** Every `.rs`, `.h`, and `.c` file must start with:
   ```rust
   // SPDX-License-Identifier: MPL-2.0
   // Copyright (c) 2026 v3nn7
   ```
   (Enforced by `cargo test -p rimgui --test spdx_headers`.)
2. **Zero External Dependencies in Core:** `crates/rimgui` must remain dependency-free with no GPU, OS, or windowing crates.
3. **No Global Mutable State:** All state lives inside `Context`. Use copyable `WindowIdx(usize)` and `Id(u32)` handles into flat `Vec`s — no `static mut GImGui`, no `Rc<RefCell<_>>`, and no raw pointers in core.
4. **Zero Per-Frame Heap Allocations:** Frame loops must `.clear()` existing buffers rather than allocating. Verified by `cargo test -p rimgui --test zero_alloc`.
5. **Dear ImGui Conventions:** Keep `"Label##HiddenID"` / `"Visible###ID"` byte-slice hashing and simple default-argument function pairs (`button` / `button_ex`).

## Pull Requests

- Keep changes focused and minimal.
- Run the relevant tests above before opening a PR.
- Add or update unit/integration tests for bug fixes (especially layout, scrolling, and input routing).
- For visual/backend changes, mention your OS, GPU, and backend (`wgpu`, `winit`, or WebGL2 WASM).

## Licensing

By submitting a contribution, you agree that your work will be licensed under **MPL-2.0** (matching [LICENSE](LICENSE)).
