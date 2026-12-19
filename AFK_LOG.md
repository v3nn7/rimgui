# RimGui — AFK Autonomous Engineering Log

- **Total Iterations:** 47
- **Key Wins:** **50-agent parallel `/swarm`** ported **49 Dear ImGui 1:1 modules** under `crates/rimgui/src/port/` with **ZERO collisions**! Fixed all scrolling root causes in Iterations 46–47 (child->parent wheel bubbling, `Shift`+wheel horizontal scroll, sticky table header unpinning + `inner_clip_rect` clipping, same-frame scrollbar thumb drag, cross-axis scrollbar sync, and `collapsing_header_impl` returning `is_open` when clipped so `content_size.y` never collapses).
- **Workspace Health:** GREEN (`cargo test -p rimgui`: **515 passed, 0 failed** incl. `scroll_repro`, `spdx_headers`, `visual_snapshot` 9/9, `zero_alloc`; `cargo clippy --workspace --all-targets -- -D warnings`: **0 warnings**; `cargo build -p rimgui-demo`: clean).

## Idea Backlog
- Add live OS clipboard sync (`arboard` optional feature in `rimgui-winit`) if desired by user.
- Relaunch `rimgui-demo.exe` whenever user wants to explore the new `Tools` & `Examples` menus live.

---

## Iteration 1 — Zero-Allocation Hot-Path Audit & Counting-Allocator Proof (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Zero-allocation-after-warmup audit, `StackFmt<N>` fixes in `widgets.rs`/`tables.rs`/`demo.rs`, and `CountingAlloc` integration test — *Score: 4×5×5 = 100 / Rationale:* Found real per-frame heap allocations (`format!`, `.clone()`, `.collect()`) violating RimGui architectural rule #3 before building C-ABI/GPU backends on top.
- **[DEFERRED]** Software RGBA rasterizer for headless visual inspection of `demo.rs` — *Score: 5×4×4 = 80 / Reason:* High value next slice right after proving core memory invariants.
- **[DEFERRED]** Built-in pure-Rust bitmap font atlas helper — *Score: 4×5×4 = 80 / Reason:* Pairs naturally with the software rasterizer and `rimgui-wgpu` demo.
- **[DEFERRED]** `crates/rimgui-c` C-ABI + `rimgui.h` — *Score: 3×5×4 = 60 / Reason:* On roadmap after core hardening.
- **[DEFERRED]** `metrics_window` + `DrawCmd` clip-rect inspector — *Score: 4×4×4 = 64 / Reason:* Great diagnostic tool once visual rendering is live.
- **[DEFERRED]** `.gitignore` + SPDX automated header checker test — *Score: 2×3×5 = 30 / Reason:* Small hygiene slice for a later iteration.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/types.rs` — added safe, zero-`unsafe` `StackFmt<const N: usize>` implementing `core::fmt::Write` with UTF-8 boundary-safe truncation.
  - `crates/rimgui/src/widgets.rs` — replaced `format!` / `String` allocations in `slider_scalar_f32`, `drag_scalar_f32`, `progress_bar_ex`, and `input_text_ex` password masking with `StackFmt`.
  - `crates/rimgui/src/tables.rs` — added reusable `Table::header_label_buf` for `table_headers_row` (eliminated `.clone()`) and iterated enabled column edges directly in `end_table` (eliminated temporary `Vec<f32>`).
  - `crates/rimgui/src/demo.rs` — replaced all per-frame `format!` calls with `StackFmt`.
  - `crates/rimgui/src/lib.rs` — re-exported `StackFmt`.
  - `crates/rimgui/tests/zero_alloc.rs` — new counting `#[global_allocator]` integration test measuring 10 full frames after warmup.
- **Verification:** `cargo test --workspace` -> `24 passed; 0 failed` (unit) + `1 passed; 0 failed` (`zero_alloc`), 0 warnings.
- **New Sparks Added to Backlog:** Expand `zero_alloc.rs` to toggle open every collapsed demo section (`Sliders & Drags`, `Text Inputs`, `Selectables & IDs`, `Layout & Groups`, `Style & Diagnostics`) so password masking, sliders, and drags are all covered under the counting allocator.

---

## Iteration 2 — Headless CPU Software Rasterizer & Visual Inspection (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Headless CPU RGBA8 software rasterizer & visual acceptance suite (`crates/rimgui/tests/visual_snapshot.rs`) — *Score: 5×4×5 = 100 / Rationale:* We had ~3k lines of UI geometry, AA fringes, clipping, and tables built blind; rasterizing `DrawData` directly on CPU mirrors GPU `vtx_offset`/`idx_offset`/`clip_rect` semantics and catches real bugs before writing `wgpu`.
- **[DEFERRED]** Built-in pure-Rust crisp 5×7 ASCII bitmap font atlas — *Score: 4×5×4 = 80 / Reason:* Will make the next visual snapshot and `wgpu` demo fully legible.
- **[DEFERRED]** `crates/rimgui-c` C-ABI + `build.rs` (`cbindgen -> rimgui.h`) — *Score: 3×5×5 = 75 / Reason:* On roadmap after visual bugs are fixed.
- **[DEFERRED]** Live `metrics_window` + `DrawCmd` clip-rect inspector — *Score: 4×4×4 = 64 / Reason:* Useful once rendering is live.
- **[DEFERRED]** Expand `zero_alloc.rs` + `.gitignore` + SPDX header test — *Score: 2×4×5 = 40 / Reason:* Smaller hygiene slice.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/tests/visual_snapshot.rs` — full barycentric RGBA8 software rasterizer with `SRC_OVER` blending, scissor clipping, and PPM export, plus 3 tests: `demo_window_rasterizes_valid_frame_and_writes_ppm`, `scissor_clip_rect_prevents_pixel_leak`, and `z_order_occlusion_flips_pixels_when_clicked`.
- **Verification:**
  - `cargo test --workspace` -> **24 unit + 3 visual + 1 zero-alloc = 28 passed; 0 failed**, 0 warnings.
  - Converted `target/rimgui_demo_snapshot.ppm` to PNG and visually inspected it — confirmed unmistakable Dear ImGui layout (chrome, collapse/close buttons, resize grip, checkboxes, radio dots, progress bars, table headers, sort triangle, alternating row bg).
- **New Sparks / Bugs Found by Visual Inspection:**
  1. `context.rs`: first appearing window doesn't auto-focus (`TitleBg` rendered black instead of blue `TitleBgActive`).
  2. `demo.rs`: `DemoTable` columns omit `WIDTH_FIXED` / `WIDTH_STRETCH`, so `ID`/`Name`/`Quantity` split 1/3 each instead of `60 / stretch / 90`.
  3. `visual_snapshot.rs`: floating-point shared-edge dropout (`w0 < 0` by `-1e-7`) creates a faint diagonal seam on quads and gaps in 1px lines — needs tiny epsilon / top-left rule + verify `DrawList::add_line` crispness.

---

## Iteration 3 — Built-in 5×7 Bitmap Font Atlas & Visual Bug Fixes (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Pure-Rust 5×7 ASCII bitmap font atlas (`builtin_font.rs`) + texture sampling + fix all 3 visual bugs from Iteration 2 — *Score: 4×5×5 = 100 / Rationale:* Single-atlas design packs the solid white pixel block in cell `(0,0)` so geometry + crisp readable text share one texture bind (1:1 Dear ImGui pattern), unblocking visual verification and `rimgui-wgpu`.
- **[DEFERRED]** Live `metrics_window` + `DrawCmd` clip-rect inspector — *Score: 4×4×4 = 64 / Reason:* Good next diagnostic layer.
- **[DEFERRED]** `crates/rimgui-c` C-ABI + `rimgui.h` — *Score: 3×5×4 = 60 / Reason:* Next major workspace milestone.
- **[DEFERRED]** Expand `zero_alloc.rs` to cover all collapsed demo sections — *Score: 3×4×5 = 60 / Reason:* Easy hardening pass.
- **[DEFERRED]** `.gitignore` + SPDX automated header compliance test — *Score: 2×3×5 = 30 / Reason:* Hygiene pass.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/builtin_font.rs` — zero-dep 5×7 printable ASCII (`0x20..=0x7E`) atlas builder packing white pixel fallback in cell `(0,0)` into a `128×60` RGBA8 buffer.
  - `crates/rimgui/src/lib.rs` — exported `builtin_font`, `BuiltinFontTexture`, `build_builtin_font_atlas`.
  - `crates/rimgui/src/context.rs` — auto-focus first appearing window (respecting `NO_FOCUS_ON_APPEARING`) so `TitleBgActive` displays blue on startup.
  - `crates/rimgui/src/demo.rs` — added `TableColumnFlags::WIDTH_FIXED` on `ID`/`Quantity` and `TableColumnFlags::WIDTH_STRETCH` on `Name`.
  - `crates/rimgui/tests/visual_snapshot.rs` — added nearest-neighbor texture sampling and top-left triangle fill rule (eliminated diagonal quad seams & dashed 1px lines).
- **Verification:**
  - `cargo test --workspace` -> **25 unit + 3 visual + 1 zero-alloc = 29 passed; 0 failed**, 0 warnings.
  - Converted `target/rimgui_demo_snapshot.ppm` to PNG and visually inspected `demo_snapshot_v2.png` — crisp readable text, blue `TitleBgActive`, proportional `60/stretch/90` table columns, solid seam-free 1px borders.
- **New Sparks Added to Backlog:** Visual snapshot with `Sliders & Drags` + `Text Inputs` + `Layout & Groups` expanded; check `progress_bar` text contrast when orange bar passes behind centered label.

---

## Iteration 4 — `rimgui-c` C-ABI Crate, `build.rs` & Verified `rimgui.h` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `crates/rimgui-c` (`rlib`/`cdylib`/`staticlib`) with full C-ABI exports, `build.rs`, `include/rimgui.h`, const ABI layout checks, null-safety guards, and header-sync test — *Score: 3×5×5 = 75 / Rationale:* Completes the second required crate from the workspace specification with zero external crate downloads (`cbindgen` invoked opportunistically in `build.rs` when installed on PATH).
- **[DEFERRED]** Live `metrics_window` + `DrawCmd` clip-rect wireframe overlay — *Score: 4×4×5 = 80 / Reason:* Strong candidate for Iteration 5.
- **[DEFERRED]** `begin_child`/`end_child` & `begin_combo`/`end_combo` — *Score: 4×5×4 = 80 / Reason:* Deepens Dear ImGui 1:1 widget parity.
- **[DEFERRED]** Expand `zero_alloc.rs` (all sections open) + `.gitignore` + SPDX header test — *Score: 3×4×5 = 60 / Reason:* Hygiene/hardening pass.

### What Was Built & Verified
- **Files:**
  - `Cargo.toml` — added `crates/rimgui-c` to workspace members.
  - `crates/rimgui-c/Cargo.toml` — `crate-type = ["rlib", "cdylib", "staticlib"]`, workspace-inherited metadata, depends only on `rimgui`.
  - `crates/rimgui-c/build.rs` — build script emitting rerun directives and optionally invoking `cbindgen` when installed.
  - `crates/rimgui-c/include/rimgui.h` — complete C/C++ header matching `#[repr(C)]` layouts and every exported symbol.
  - `crates/rimgui-c/src/lib.rs` — full null-guarded C-ABI covering context, builtin font atlas, frame lifecycle, input/IO, windows, layout, ID stack, widgets, tables, and style colors; const assertions for exact `size_of`/`align_of` parity with `rimgui::Vertex` and `rimgui::DrawCmd`; explicit match-based `col_from_u32` (no `transmute`).
- **Verification:** `cargo check --workspace` + `cargo test --workspace` -> **25 core unit + 3 visual + 1 zero-alloc + 2 `rimgui-c` = 31 passed; 0 failed**, 0 warnings.
- **New Sparks Added to Backlog:** Note that `rimgui_add_key_event` currently maps core navigation/editing keys (Tab..KeyPadEnter) — extend mapping to cover `A..Z`, `Num0..Num9`, `F1..F12`, and modifiers once `rimgui-winit` lands.

---

## Iteration 5 — Metrics/Debugger Window & Live Wireframe Overlays (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `crates/rimgui/src/metrics.rs` (`show_metrics_window`) + live `foreground_draw_list` wireframe overlays (`Show Window Rects`, `Show Clip Rects`, `Show Table Bounds`, `Show Mouse Crosshair`) — *Score: 4×5×5 = 100 / Rationale:* Dear ImGui Metrics/Debugger parity, 100% zero-allocation (`StackFmt`), immediately useful for visually debugging clip rects, Z-order, and table geometry.
- **[DEFERRED]** `begin_child`/`end_child` & `begin_combo`/`end_combo` — *Score: 4×5×4 = 80 / Reason:* Great Iteration 6 slice.
- **[DEFERRED]** Expand `zero_alloc.rs` + `.gitignore` + SPDX header test — *Score: 3×4×5 = 60 / Reason:* Hygiene/stress-test pass.
- **[DEFERRED]** `crates/rimgui-wgpu` + `rimgui-winit` + `examples/demo` — *Score: 3×5×3 = 45 / Reason:* Will check crates.io cache/network before committing.
- **[DEFERRED]** Full key mapping in `rimgui-c` — *Score: 2×3×5 = 30 / Reason:* Pairs with `rimgui-winit`.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/metrics.rs` — `MetricsWindowState`, `show_metrics_window` (live FPS, vtx/idx/cmd counts, window Z-order list with UTF-8 safe name truncation, table list, capture flags, overlay toggles).
  - `crates/rimgui/src/lib.rs` — exported `metrics`, `MetricsWindowState`, `show_metrics_window`.
  - `crates/rimgui/src/tables.rs` — fixed `Table::outer_rect.max.y = y2` in `end_table()` (caught immediately by the new cyan `Table Bounds` wireframe overlay in `metrics_snapshot.png`!).
  - `crates/rimgui/tests/visual_snapshot.rs` — added `metrics_window_with_wireframe_overlays_renders_cleanly` verifying green window rect overlay and yellow crosshair pixels.
- **Verification:** `cargo test --workspace` -> **26 core unit + 4 visual + 1 zero-alloc + 2 `rimgui-c` = 33 passed; 0 failed**, 0 warnings. Visual inspection of `metrics_snapshot.png` confirmed green window rects, magenta inner clip rects, yellow crosshair, Z-order list highlighting focused window, and live `2038 vtx, 3585 idx, 31 cmds` readout.
- **New Sparks Added to Backlog:** Consider coalescing identical nested table cell `clip_rect` pushes in `DrawList` to reduce `31 cmds` down further.

---

## Iteration 6 — Child Windows, Popup Stack & Combo Dropdowns (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Implement `begin_child`/`end_child`, Popup stack (`open_popup`/`begin_popup`/`end_popup`/`close_current_popup`), and `begin_combo`/`end_combo` wired into `demo.rs` — *Score: 4×5×5 = 100 / Rationale:* Major 1:1 Dear ImGui core parity milestone with zero external deps and zero per-frame heap allocation (`begin_window_with_id` avoids duplicate hashing/alloc).
- **[DEFERRED]** Coalesce consecutive compatible `DrawCmd`s in `DrawList` / `append_draw_list` — *Score: 4×4×5 = 80 / Reason:* Great performance pass next!
- **[DEFERRED]** Expand `zero_alloc.rs` + `.gitignore` + SPDX header test — *Score: 3×4×5 = 60 / Reason:* Hygiene/stress-test pass.
- **[DEFERRED]** `crates/rimgui-wgpu` + `rimgui-winit` + `examples/demo` — *Score: 3×5×4 = 60 / Reason:* Ready to tackle next.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added `open_popup_stack`, `begin_popup_stack`, `child_stack`, `begin_window_with_id`, `begin_child`/`begin_child_ex`/`end_child`, `open_popup`/`open_popup_id`/`close_current_popup`/`is_popup_open`/`begin_popup`/`begin_popup_ex`/`begin_popup_ex_id`/`end_popup` (Escape & click-outside dismiss, auto-front Z-order).
  - `crates/rimgui/src/widgets.rs` — added `begin_combo`/`begin_combo_ex`/`end_combo` (frame + clipped preview + arrow button triangle + dropdown popup anchored below frame) and `child_window_popup_and_combo_lifecycle` test.
  - `crates/rimgui/src/lib.rs` — exported `begin_combo`, `begin_combo_ex`, `end_combo`.
  - `crates/rimgui/src/demo.rs` — added `Combos, Popups & Child` tree node showcasing all three.
- **Verification:**
  - `cargo check --workspace` + `cargo test --workspace` -> **27 core unit + 4 visual + 1 zero-alloc + 2 `rimgui-c` = 34 passed; 0 failed**, 0 warnings.
  - PowerShell SPDX check across `crates/` -> `SPDX OK (all source files match)`.
- **New Sparks Added to Backlog:** Note: `child_window_popup_and_combo_lifecycle` caught that `begin_combo` anchors on `frame_bb` while callers should keep layout consistent across frames; consider also making clicking the right-side label of `begin_combo` optional like Dear ImGui (currently strictly `frame_bb`, matching `ImGui::BeginCombo`).

---

## Iteration 7 — Per-Column Table Draw Channel Merging (61% Fewer Draw Calls) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Dear ImGui-style `TableMergeDrawChannels` (`1` bg + `N` column + `1` border channel) + `Context::append_draw_list` coalescing + `zero_alloc.rs` coverage of `show_metrics_window` — *Score: 4×4×5 = 80 / Rationale:* Cuts table draw commands from O(rows × cols) to O(cols) with zero runtime sorting cost, improving GPU batching before `rimgui-wgpu` lands.
- **[DEFERRED]** `crates/rimgui-winit` + `crates/rimgui-wgpu` + `examples/demo` — *Score: 3×5×4 = 60 / Reason:* Next major milestone (starting Iteration 8).
- **[DEFERRED]** `.gitignore` + permanent SPDX compliance integration test — *Score: 3×4×5 = 60 / Reason:* Quick hygiene pass.
- **[DEFERRED]** Full key enum mapping in `rimgui-c` — *Score: 2×3×5 = 30 / Reason:* Pairs with `rimgui-winit`.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — coalesced adjacent compatible `DrawCmd`s in `append_draw_list` when `(clip_rect, texture_id, vtx_offset)` match and index ranges are contiguous.
  - `crates/rimgui/src/tables.rs` — upgraded `Table` splitter to `2 + columns` channels (0 = row/cell bg, `1..=N` = per-column cells, `N+1` = foreground inner/outer borders) and added `table_draw_calls_scale_with_columns_not_rows` verifying a 20-row 3-column table stays ≤ 10 `DrawCmd`s.
  - `crates/rimgui/tests/zero_alloc.rs` — added `show_metrics_window` with all 4 wireframe overlays enabled inside the zero-alloc measurement loop.
- **Verification:**
  - `cargo test --workspace` -> **28 core unit + 4 visual + 1 zero-alloc + 2 `rimgui-c` = 35 passed; 0 failed**.
  - Visual inspection of `metrics_snapshot_v2.png` confirmed `Draw: 2136 vtx, 3744 idx, 12 cmds` (down from **31 cmds**, −61%!) and exact pixel-tight cyan `Table Bounds` wireframe.
- **New Sparks Added to Backlog:** Note that a transient Windows incremental-GC `os error 32` warning appeared once on `rimgui (lib test)` during rebuild (zero code warnings).

---

## Iteration 8 — `rimgui-winit` Platform Backend & `.gitignore` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `crates/rimgui-winit` (`winit 0.30.13`) bridging mouse, wheel, keyboard `KeyCode` + modifiers + UTF-8 text, DPI `scale_factor`, `MouseCursor` icons, and pluggable `Clipboard` trait, plus `.gitignore` — *Score: 3×5×5 = 75 / Rationale:* Completes crate #3 of the official workspace layout; keeps clipboard pluggable to avoid unnecessary OS deps.
- **[DEFERRED]** `crates/rimgui-wgpu` rendering backend — *Score: 3×5×4 = 60 / Reason:* Next iteration (Iteration 9).
- **[DEFERRED]** `examples/demo` windowed demo app — *Score: 3×5×4 = 60 / Reason:* Right after `rimgui-wgpu` (Iteration 10).
- **[DEFERRED]** Full-coverage expanded `demo.rs` visual snapshot — *Score: 4×4×5 = 80 / Reason:* Planned after `examples/demo`.
- **[DEFERRED]** Automated SPDX test + full `rimgui-c` key mapping — *Score: 2×4×5 = 40 / Reason:* Quick hygiene slice.

### What Was Built & Verified
- **Files:**
  - `Cargo.toml` — added `crates/rimgui-winit` to workspace `members`.
  - `.gitignore` — ignores `/target/`, `*.ppm`, `*.png`.
  - `crates/rimgui-winit/Cargo.toml` — depends on `rimgui` and `winit = "0.30"`.
  - `crates/rimgui-winit/src/lib.rs` — `Clipboard`, `NullClipboard`, `WinitPlatform`, `map_mouse_button`, `map_cursor`, `map_key_code`, and unit tests.
- **Verification:** `cargo check --workspace` + `cargo test --workspace` -> **28 core unit + 4 visual + 1 zero-alloc + 2 `rimgui-c` + 2 `rimgui-winit` = 37 passed; 0 failed**, 0 code warnings.
- **New Sparks Added to Backlog:** Add `winit` `ApplicationHandler` helper or keep `examples/demo` ultra-thin and idiomatic for `winit 0.30`.

---

## Iteration 9 — `rimgui-wgpu` Rendering Backend (`wgpu 24.0.5`) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `crates/rimgui-wgpu` with embedded WGSL shader, sRGB-to-linear color conversion, hardware `Unorm8x4` vertex color unpacking, nearest-neighbor sampler, RGBA8 texture registry (`0` = 1×1 white pixel fallback), geometrically grown reusable vertex/index buffers, clamped scissor rects, and base-vertex indexed draws — *Score: 3×5×4 = 60 / Rationale:* Completes crate #4 of the official workspace layout; zero per-frame GPU buffer churn after warmup.
- **[DEFERRED]** Wire & verify `examples/demo` + `spdx_headers.rs` + `Key::from_index` — *Score: 3×5×5 = 75 / Reason:* Iteration 10 (files drafted while `wgpu` compiled!).
- **[DEFERRED]** Full-coverage expanded `demo.rs` visual snapshot — *Score: 4×4×5 = 80 / Reason:* Polish pass after `examples/demo`.

### What Was Built & Verified
- **Files:**
  - `Cargo.toml` — added `crates/rimgui-wgpu` to workspace `members`.
  - `crates/rimgui-wgpu/Cargo.toml` — depends on `rimgui` and `wgpu = "24"`.
  - `crates/rimgui-wgpu/src/rimgui.wgsl` — orthographic projection + optional sRGB-to-linear conversion + texture multiply.
  - `crates/rimgui-wgpu/src/lib.rs` — `Renderer` (`new`, `register_texture_rgba8`, `upload_builtin_font`, `render`) + layout contract test (`size_of::<Vertex>() == 20`, `size_of::<Uniforms>() == 32`).
  - Drafted (not yet workspace-wired): `crates/rimgui/tests/spdx_headers.rs`, `examples/demo/Cargo.toml`, `examples/demo/src/main.rs`, `README.md`.
- **Verification:** `cargo check --workspace` (0 errors, 0 warnings) + `cargo test -p rimgui-wgpu` -> **1 passed; 0 failed**.
- **New Sparks Added to Backlog:** Consider adding a headless `wgpu` offscreen render test in `rimgui-wgpu` once `examples/demo` is green.

---

## Iteration 10 — Full Workspace Integration (`rimgui-demo`), `Key::from_index` & SPDX Gate (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Wire `examples/demo` into root `Cargo.toml`, add unified `Key::from_index(u16)` covering all 73 keys (reused by `rimgui-c`), verify `spdx_headers.rs` across all crates & examples, add `README.md`, and build `rimgui-demo` binary — *Score: 4×5×5 = 100 / Rationale:* Completes every crate in the user's original workspace layout end-to-end with zero warnings.
- **[DEFERRED]** Full-coverage expanded `demo.rs` visual snapshot — *Score: 4×4×5 = 80 / Reason:* Great next visual audit (Iteration 11).
- **[DEFERRED]** `menu_bar` & `tab_bar` + `color_edit` — *Score: 4×5×4 = 80 / Reason:* Deepens Dear ImGui Demo Window parity.
- **[DEFERRED]** Headless `wgpu` offscreen render test — *Score: 4×4×3 = 48 / Reason:* Hardware-dependent verification bonus.

### What Was Built & Verified
- **Files:**
  - `Cargo.toml` — added `examples/demo` to workspace `members`.
  - `examples/demo/Cargo.toml`, `examples/demo/src/main.rs` — full `winit 0.30` `ApplicationHandler` running `show_demo_window` + `show_metrics_window` on `wgpu 24`.
  - `crates/rimgui/src/types.rs` — added `Key::from_index(u16)` + `key_from_index_matches_enum_discriminants` test.
  - `crates/rimgui-c/src/lib.rs` — simplified `rimgui_add_key_event` to delegate to `rimgui::Key::from_index`.
  - `crates/rimgui/tests/spdx_headers.rs` — automated MPL-2.0 header gate across `crates/` and `examples/`.
  - `README.md` — workspace overview, commands, and licensing links.
- **Verification:** `cargo check --workspace`, `cargo test --workspace` (**29 core unit + 1 spdx + 4 visual + 1 zero-alloc + 2 `rimgui-c` + 1 `rimgui-wgpu` + 2 `rimgui-winit` = 40 passed; 0 failed**), `cargo build -p rimgui-demo` (0 errors, 0 warnings).
- **New Sparks Added to Backlog:** Consider implementing `begin_main_menu_bar`/`begin_menu`/`menu_item` and `begin_tab_bar`/`begin_tab_item` to match Dear ImGui's full Demo Window sections.

---

## Iteration 11 — Full-Widget Visual Audit, Integer Slider/Drag Fix & Expanded Zero-Alloc Stress Test (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Dedicated `all_widgets_showcase_rasterizes_cleanly` visual audit + `slider_int`/`drag_int` integer display fix + expanded `zero_alloc.rs` stress test — *Score: 4×5×5 = 100 / Rationale:* Visually inspecting previously collapsed widgets caught real `42.000`/`17.000` formatting bugs immediately and extended our zero-alloc guarantee to every widget type in the library.
- **[DEFERRED]** `tab_bar` & `menu_bar` — *Score: 4×5×4 = 80 / Reason:* Great Iteration 12 slice.
- **[DEFERRED]** `color_edit3` / `color_edit4` — *Score: 4×4×4 = 64 / Reason:* Iteration 13 candidate.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — added `slider_scalar_f32_impl` and `drag_scalar_f32_impl` with `integer_format: bool` so `slider_int` / `drag_int` format as crisp integers (`42`, `17`) with zero heap allocation.
  - `crates/rimgui/tests/visual_snapshot.rs` — added `all_widgets_showcase_rasterizes_cleanly` covering sliders (linear/log/int), drags, `InputText` (plain/password/decimal), selectables/groups, combo box, and bordered child window.
  - `crates/rimgui/tests/zero_alloc.rs` — expanded measured loop to submit `show_demo_window`, `show_metrics_window` (all 4 overlays), sliders, drags, `InputText` password masking, `Combo`, and `Child` simultaneously.
- **Verification:** `cargo test --workspace` -> **41 passed; 0 failed**, 0 warnings. Visual inspection of `all_widgets_v2.png` confirmed crisp `42`/`17` integers, `*******` password masking, `Beta` selectable highlight, `Beta ▼ Choice` combo, and bordered child window.
- **New Sparks Added to Backlog:** Slight vertical padding polish between `separator()` and immediately following section heading.

---

## Iteration 12 — Dear ImGui TabBar & MenuBar Systems (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `crates/rimgui/src/tabs_menus.rs` (`TabBar`/`MenuBar` with flat `Context` arena, popup-backed dropdown menus, single-active-tab deferred `next_selected_tab_id`, unit tests, and visual snapshot) — *Score: 4×5×5 = 100 / Rationale:* Completes two essential Dear ImGui navigation primitives with zero external deps and zero per-frame heap allocation.
- **[DEFERRED]** `color_edit3` / `color_edit4` — *Score: 4×4×4 = 64 / Reason:* Iteration 13 candidate.
- **[DEFERRED]** Headless `wgpu` offscreen render test — *Score: 4×4×3 = 48 / Reason:* Hardware-dependent check.
- **[DEFERRED]** `progress_bar` contrast polish & `separator()` padding — *Score: 3×3×5 = 45 / Reason:* Small visual polish pass.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/tabs_menus.rs` — `TabBar`, `MenuBarBackup`, `begin_tab_bar`/`end_tab_bar`, `begin_tab_item`/`end_tab_item` (fixed mid-strip double-render by deferring click switch via `next_selected_tab_id` 1:1 with Dear ImGui), `begin_menu_bar`/`end_menu_bar`, `begin_menu`/`end_menu`, `menu_item`.
  - `crates/rimgui/src/context.rs` — added flat `tab_bars`, `tab_bars_by_id`, `current_tab_bar_stack`, `menu_bar_stack` with `end_frame()` assertions.
  - `crates/rimgui/src/lib.rs` — exported `tabs_menus` and its symbols.
  - `crates/rimgui/tests/visual_snapshot.rs` — added `tab_bar_and_menu_bar_render_cleanly`.
- **Verification:** `cargo test --workspace` -> **44 passed; 0 failed**, 0 warnings. Visual inspection of `tabs_menus.png` confirmed horizontal `File / Edit / View` menu bar and rounded top tabs (`Overview` selected with overline, `Details`, `Logs`).
- **New Sparks Added to Backlog:** Inset `TabSelectedOverline` horizontally inside the rounded top corners of the active tab.

---

## Iteration 13 — `ColorButton`, `ColorEdit3`/`ColorEdit4` & Visual Polish Fixes (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `color_button`, `color_edit3`, `color_edit4` (with alpha checkerboard preview swatch + zero-alloc `StackFmt` drag channels) + 3 visual polish fixes (`TabSelectedOverline` inset, `progress_bar` 1px drop shadow, `separator()` symmetric spacing) — *Score: 4×5×5 = 100 / Rationale:* Delivers a staple Dear ImGui widget family and clears all 3 pending visual polish items in one cohesive pass.
- **[DEFERRED]** Headless `wgpu` offscreen render test — *Score: 4×4×3 = 48 / Reason:* Hardware-dependent check.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — added `color_button` (alpha checkerboard for `a < 1.0`), `color_edit3`, `color_edit4`, `progress_bar` 1px drop shadow, and symmetric `separator()` vertical spacing.
  - `crates/rimgui/src/tabs_menus.rs` — inset `TabSelectedOverline` by `(rounding * 0.5).floor()` to hug rounded top corners cleanly.
  - `crates/rimgui/src/lib.rs` — exported `color_button`, `color_edit3`, `color_edit4`.
  - `crates/rimgui/tests/visual_snapshot.rs` — added `Color Editors` showcase (`Accent RGB` + translucent `Tint RGBA`) to `all_widgets_showcase_rasterizes_cleanly`.
- **Verification:** `cargo test --workspace` -> **44 passed; 0 failed**, 0 warnings. Visual inspection of `all_widgets_v3.png` and `tabs_menus_v2.png` confirmed crisp checkerboard transparency swatch, aligned RGB/RGBA drag channels, inset tab overline, and balanced separators.
- **New Sparks Added to Backlog:** `plot_lines` / `plot_histogram` sparklines, `begin_tooltip` / `end_tooltip`, and wiring `ColorEdit`/`TabBar`/`MenuBar` into `demo.rs`.

---

## Iteration 14 — `PlotLines`, `PlotHistogram`, Tooltips & Full Demo Wiring (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `plot_lines`, `plot_histogram` (with auto-range + hover highlight + live tooltip), `begin_tooltip`/`end_tooltip`/`begin_item_tooltip`/`set_tooltip`, and wiring `MenuBar`/`TabBar`/`ColorEdit3/4`/`PlotLines`/`PlotHistogram`/`Tooltip` into `demo.rs` — *Score: 4×5×5 = 100 / Rationale:* Brings `RimGui Demo` up to rich Dear ImGui feature breadth with zero heap allocations.
- **[DEFERRED]** Real GPU offscreen test in `rimgui-wgpu` — *Score: 4×5×4 = 80 / Reason:* Executed immediately in Iteration 15.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — added `begin_tooltip`/`end_tooltip`/`begin_item_tooltip`/`set_tooltip`, `plot_lines`, `plot_histogram`.
  - `crates/rimgui/src/lib.rs` — exported all 6 new functions.
  - `crates/rimgui/src/demo.rs` — added `File` window `MENU_BAR`, button hover tooltip, and `Plots, Colors & Tabs` collapsing section.
  - `crates/rimgui/tests/visual_snapshot.rs` — added `Wave` sine sparkline and `Histogram` bar plot to `all_widgets_showcase_rasterizes_cleanly`.
- **Verification:** `cargo test --workspace` -> **44 passed; 0 failed**, 0 warnings. Visual inspection of `all_widgets_v4.png` confirmed crisp sine sparkline with `sin(x)` overlay and golden histogram bars.

---

## Iteration 15 — Real GPU Offscreen Render Verification (`rimgui-wgpu`) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `crates/rimgui-wgpu/tests/offscreen.rs` compiling `rimgui.wgsl` and rendering `show_demo_window` to a real `Rgba8UnormSrgb` GPU texture with CPU readback assertion — *Score: 5×5×4 = 100 / Rationale:* Proves shader, vertex stride (`Unorm8x4`), uniform layout, scissor rects, texture upload, and `draw_indexed` base-vertex work end-to-end on real GPU hardware.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui-wgpu/Cargo.toml` — added `pollster = "0.4"` under `[dev-dependencies]`.
  - `crates/rimgui-wgpu/tests/offscreen.rs` — end-to-end GPU render + staging buffer readback test (gracefully skips if no adapter exists).
- **Verification:** `cargo test -p rimgui-wgpu --test offscreen` -> **1 passed; 0 failed** in `0.48s` (`>10k` non-black pixels verified on real GPU!).
- **New Sparks Added to Backlog:** Dump GPU offscreen readback to PPM and compare visually with CPU rasterizer; run `cargo clippy --workspace --all-targets`; add `begin_popup_modal` + `drag_float2`/`drag_float3`.

---

## Iteration 16 — Real GPU Visual Verification & Workspace-Wide Clippy Cleanup (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Dump and visually inspect the real `wgpu 24` `Rgba8UnormSrgb` offscreen framebuffer (`gpu_offscreen.png`) + run `cargo clippy --workspace --all-targets` and fix every warning — *Score: 5×5×5 = 125 / Rationale:* Validates sRGB gamma, UV alignment, scissor clamping, and base-vertex draws directly on GPU hardware while bringing clippy to 0 warnings across all 5 packages.
- **[DEFERRED]** `begin_popup_modal` + `drag_float2`/`drag_float3`/`slider_float2` — *Score: 4×5×4 = 80 / Reason:* Great Iteration 17 slice.
- **[DEFERRED]** `Style::light()` & `Style::classic()` theme presets — *Score: 3×4×5 = 60 / Reason:* Easy polish slice.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui-wgpu/tests/offscreen.rs` — rendered 2-frame `960×700` `show_demo_window` + `show_metrics_window` (with overlays) to `Rgba8UnormSrgb`, verified `>100k` non-black pixels, exported `target/rimgui_gpu_offscreen.ppm`, and migrated to `as_chunks::<4>()`.
  - `crates/rimgui/src/context.rs`, `draw.rs`, `types.rs`, `widgets.rs` — fixed `if_same_then_else`, `needless_range_loop`, `assign_op_pattern`, `manual_clamp`, and `collapsible_if`.
  - `crates/rimgui-c/src/lib.rs` — added module-level `# Safety Contract` doc block explaining nullable C-ABI pointer rules.
- **Verification:**
  - `cargo test --workspace` -> **45 passed; 0 failed** (31 core unit + 1 spdx + 6 visual + 1 zero-alloc + 2 `rimgui-c` + 1 `rimgui-wgpu` unit + 1 `rimgui-wgpu` real GPU offscreen + 2 `rimgui-winit`).
  - Visual inspection of `gpu_offscreen.png` confirmed exact Dear ImGui colors (sRGB-to-linear), razor-sharp 5×7 font, `File` menu bar, sortable table, and wireframe overlays (`2282 vtx, 3975 idx, 14 cmds`).
  - `cargo clippy --workspace --all-targets` -> clean (final `collapsible_if` fixed in `widgets.rs`).
- **New Sparks Added to Backlog:** `Style::light()` / `Style::classic()` presets alongside `Style::dark()`.

---

## Iteration 17 — Light/Classic Themes, Modal Popups, Vec Sliders/Drags & Strict Clippy Gate (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `Style::light()` & `Style::classic()` presets (with live switcher in `demo.rs`), `begin_popup_modal` (with fullscreen `ModalWindowDimBg` backdrop), `drag_float2`/`drag_float3`/`slider_float2`/`slider_float3`, and strict `cargo clippy --workspace --all-targets -- -D warnings` verification — *Score: 4×5×5 = 100 / Rationale:* Delivers classic Dear ImGui theming, modal dialogs, and vector editing helpers while locking in zero warnings across the whole workspace.
- **[DEFERRED]** `input_int`/`input_float` step buttons & `text_wrapped` — *Score: 3×4×5 = 60 / Reason:* Great Iteration 18 slice.
- **[DEFERRED]** Light/Classic side-by-side visual snapshot — *Score: 4×4×5 = 80 / Reason:* Quick visual verification next.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/types.rs` — added `Col::default_light_palette()`, `Col::default_classic_palette()`, `Style::light()`, `Style::classic()`.
  - `crates/rimgui/src/context.rs` — added `begin_popup_modal` (fixed ID lookup to use `self.get_id_str(name)` instead of seed `0` to match `open_popup`), plus `modal_popup_dims_background_and_light_classic_styles_work` test.
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `drag_float2`, `drag_float3`, `slider_float2`, `slider_float3`.
  - `crates/rimgui/src/demo.rs` — added `Dark` / `Light` / `Classic` theme switcher buttons under `Style & Diagnostics`.
- **Verification:**
  - `cargo test --workspace` -> **46 passed; 0 failed** (32 core unit + 1 spdx + 6 visual + 1 zero-alloc + 2 `rimgui-c` + 1 `rimgui-wgpu` unit + 1 `rimgui-wgpu` real GPU offscreen + 2 `rimgui-winit`).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
- **New Sparks Added to Backlog:** Side-by-side Dark/Light/Classic visual contrast audit, `input_int`/`input_float` +/- steppers, `bullet_text`, and `text_wrapped`.

---

## Iteration 18 — `InputInt`/`InputFloat`, `BulletText`, `TextWrapped` & Theme Contrast Audit (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `input_int`/`input_float` (+/- steppers), `bullet_text`, zero-alloc `text_wrapped`, and side-by-side Dark/Light/Classic visual contrast audit (`themes_snapshot.png`) — *Score: 4×5×5 = 100 / Rationale:* Delivers remaining Dear ImGui layout/editing staples and visually audits Light/Classic themes across real rendered widgets.
- **[DEFERRED]** Optional `rimgui-ttf` rasterizer crate — *Score: 4×5×3 = 60 / Reason:* Larger optional crate.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `input_int`, `input_float`, `bullet_text`, and zero-alloc `text_wrapped`.
  - `crates/rimgui/tests/visual_snapshot.rs` — added `themes_dark_light_classic_render_with_good_contrast` rendering Dark, Light, and Classic windows side by side.
- **Verification:**
  - `cargo test --workspace` -> **47 passed; 0 failed**.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
  - Visual inspection of `themes_snapshot.png` confirmed clean Dark/Light/Classic themes, bullet dot, 3-line word wrap, and `-`/`+` steppers.
- **New Sparks / Micro-Polish Caught:**
  1. `progress_bar`: only draw dark drop shadow when `text_col` luminance is light (avoids doubled dark text on Light theme).
  2. Add `align_text_to_frame_padding` and use it for right-side labels on `input_int`/`input_float`/`drag_float2/3`/`slider_float2/3`/`color_edit3/4` so labels match frame text baseline pixel-for-pixel.

---

## Iteration 19 — `AlignTextToFramePadding` & Light-Theme ProgressBar Contrast Polish (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Luminance-aware `progress_bar` text shadow + `align_text_to_frame_padding()` applied to `color_edit3/4`, `drag_float2/3`, `slider_float2/3`, `input_int`, `input_float` — *Score: 3×5×5 = 75 / Rationale:* Cleans up both visual defects caught directly in Iteration 18's `themes_snapshot.png`.
- **[DEFERRED]** `begin_disabled`/`end_disabled` & `begin_list_box`/`end_list_box` — *Score: 4×5×4 = 80 / Reason:* Strong Iteration 20 slice.
- **[DEFERRED]** Optional `rimgui-ttf` rasterizer crate — *Score: 4×5×3 = 60 / Reason:* Larger optional crate.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `align_text_to_frame_padding`, applied it to multi-component/stepper/color-edit labels, and skipped dark drop shadow in `progress_bar` when text luminance ≤ 128.
- **Verification:**
  - `cargo test -p rimgui --test visual_snapshot` -> **7 passed; 0 failed**.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
  - Visual inspection of `themes_snapshot_v2.png` confirmed razor-crisp single-pixel black `55%` on Light theme and exact pixel baseline alignment of `StepI`/`StepF` with `-`/`+` and frame values.
- **New Sparks Added to Backlog:** `begin_disabled` / `end_disabled` and `begin_list_box` / `end_list_box`.

---

## Iteration 20 — `BeginDisabled`/`EndDisabled` & `BeginListBox`/`EndListBox` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** `begin_disabled`/`end_disabled`/`is_disabled` (nesting stack, alpha modulation, blocking `item_hoverable`) and `begin_list_box`/`end_list_box` (using `Col::FrameBg` on `Col::WindowBg` inside a bordered child window) — *Score: 4×5×5 = 100 / Rationale:* Completes two essential Dear ImGui 1.84+ widgets with zero external deps and zero per-frame allocations.
- **[DEFERRED]** Optional `rimgui-ttf` rasterizer crate — *Score: 4×5×3 = 60 / Reason:* Larger optional crate milestone.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added `disabled_stack_size`, `disabled_alpha_backup`, `begin_disabled`, `end_disabled`, `is_disabled`, hover block in `item_hoverable`, `end_frame()` balance assertion, and `begin_disabled_dims_alpha_and_blocks_hover` test.
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `begin_list_box` / `end_list_box`.
- **Verification:**
  - `cargo test --workspace` -> **48 passed; 0 failed**.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
- **New Sparks Added to Backlog:** Render optional non-`##` right-side label in `end_list_box`, add `input_text_multiline`, and showcase `begin_disabled`/`begin_list_box` in `demo.rs`.

---

## Iteration 21 — System TTF + Polish Diacritics, `InputTextMultiline`, Interactive `#SCROLLY` & Demo Showcase (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Anti-aliased system TTF rasterization (`ab_glyph`, ASCII + Polish diacritics `ąćęłńóśźżĄĆĘŁŃÓŚŹŻ`) with `rimgui-wgpu` linear sampler, `input_text_multiline`, interactive `#SCROLLY` scrollbar thumb drag/jump, full demo widget showcase, and `ControlFlow::Wait` — *Score: 5×5×5 = 125 / Rationale:* Directly elevates the live `rimgui-demo` experience requested by the user (`"fajne ulepsz"`) while keeping core `rimgui` zero-dependency and zero-alloc.
- **[DEFERRED]** Reusable `crates/rimgui-ttf` crate — *Score: 3×4×4 = 48 / Reason:* Wait until TTF metrics/kerning stabilize in `examples/demo`.
- **[DEFERRED]** Horizontal scrollbar `#SCROLLX` dragging & clipboard copy/paste in `input_text` — *Score: 4×4×4 = 64 / Reason:* Clean next iteration.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added `input_text_multiline` (UTF-8 safe, Up/Down/Home/End/Enter/Backspace/Delete + unit test).
  - `crates/rimgui/src/context.rs` — upgraded vertical scrollbar to interactive `#SCROLLY` thumb dragging + track click-to-jump (reserving resize-grip space) + `vertical_scrollbar_drag_and_track_jump` test.
  - `crates/rimgui-wgpu/src/lib.rs` — added `linear_sampler` + `register_texture_rgba8_filtered(..., linear: bool)`.
  - `crates/rimgui/src/demo.rs` — showcased `input_text_multiline`, `begin_disabled`/`end_disabled`, `bullet_text` (`"Polskie znaki: zażółć gęślą jaźń"`), `text_wrapped`, `slider_float2`, `drag_float2`, `input_int`, `input_float`, `begin_popup_modal`, and `begin_list_box`.
  - `examples/demo/Cargo.toml` & `examples/demo/src/main.rs` — wired `try_load_system_ttf` (`segoeui.ttf` / `arial.ttf` / `consola.ttf` / `DejaVuSans.ttf`) with linear filtering + fallback to builtin 5×7 atlas, polished style rounding/padding, and switched event loop to `ControlFlow::Wait`.
- **Verification:**
  - `cargo test --workspace` -> **49 passed; 0 failed** (including `zero_alloc` = 0 heap allocations with all new demo widgets, `visual_snapshot` 7/7, `offscreen` GPU test).
  - `cargo test -p rimgui context::tests::vertical_scrollbar_drag_and_track_jump` -> **1 passed; 0 failed** (**50 total**).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
  - `cargo build -p rimgui-demo` -> clean build.

---

## Iteration 43 — `Tab` + `Enter` Focus Activation for `InputText` & `InputTextMultiline` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Share `try_keyboard_activate_input(ctx, id, buf_len)` between `input_text_impl` and `input_text_multiline`, selecting all on activation and guarding `just_kbd_activated` so `Enter` never immediately closes single-line inputs or inserts a leading newline in multiline inputs — *Score: 4×5×5 = 100 / Rationale:* Finishes full keyboard-only navigation across buttons, checkboxes, headers, tables, AND text inputs!

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — added `try_keyboard_activate_input`, `just_kbd_activated` guards on both single-line and multiline inputs, and `input_text_activates_and_selects_all_via_tab_enter` test.
- **Verification:**
  - `cargo test -p rimgui` -> **60 passed; 0 failed** (50 core unit + 1 spdx + 8 visual + 1 zero-alloc; **68 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
- **New Sparks Added to Backlog:** Extract `try_load_system_ttf` into `crates/rimgui-ttf`, add `#SCROLLX` dragging, and connect `rimgui-winit::Clipboard` to `input_text`.

---

## Iteration 22 — Interactive `#SCROLLX`, Horizontal Wheel & `BeginListBox` Right-Side Labels (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Interactive `#SCROLLX` horizontal scrollbar dragging + track click-to-jump, `mouse_wheel_h` scrolling, and zero-alloc right-side label rendering in `begin_list_box` — *Score: 4×5×5 = 100 / Rationale:* Achieves full dual-axis scrollbar parity with `#SCROLLY` and Dear ImGui's `BeginListBox` label layout while keeping core zero-dependency and zero-alloc.
- **[DEFERRED]** Reusable `crates/rimgui-ttf` crate — *Score: 3×4×4 = 48 / Reason:* Wait until TTF metrics/kerning stabilize.
- **[DEFERRED]** Clipboard copy/paste (`Ctrl+C`/`Ctrl+V`/`Ctrl+X`) in `input_text` — *Score: 4×5×4 = 80 / Reason:* Strong Iteration 23 candidate.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added `mouse_wheel_h` horizontal scrolling, interactive `#SCROLLX` scrollbar thumb dragging & track click-to-jump (properly reserving `#SCROLLY` width / resize-grip corner), and `horizontal_scrollbar_drag_and_track_jump` test.
  - `crates/rimgui/src/widgets.rs` — rendered non-`##` right-side label in `begin_list_box` and expanded `dc.cursor_max_pos.x` so parent group bounds include the label (zero extra `Context` fields or allocations).
- **Verification:**
  - `cargo test -p rimgui` -> **45 passed; 0 failed** (36 core unit + 1 spdx + 7 visual + 1 zero-alloc).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
- **New Sparks Added to Backlog:** Consider factoring `#SCROLLY`/`#SCROLLX` thumb logic into a private helper in `context.rs`.

---

## Iteration 23 — Zero-Alloc Clipboard (`Ctrl+C`/`X`/`V`), Polish `AltGr` Guard & `WinitPlatform::sync_clipboard` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Reusable `Context::clipboard_text` / `clipboard_dirty`, shared `handle_input_text_clipboard` (`PASSWORD` + `READ_ONLY` + `AltGr` guards), and `WinitPlatform::sync_clipboard` — *Score: 4×5×5 = 100 / Rationale:* Delivers full clipboard editing across both single-line and multiline inputs with zero per-frame allocations and protects Polish keyboard users typing `AltGr+C` (`ć`).
- **[DEFERRED]** Text selection (`Ctrl+A`, `Shift+Arrow`) — *Score: 5×5×5 = 125 / Reason:* Immediately follows in Iteration 24 building directly on `handle_input_text_clipboard`.
- **[DEFERRED]** `crates/rimgui-ttf` extraction — *Score: 3×4×4 = 48 / Reason:* Optional packaging cleanup.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added `clipboard_text`, `clipboard_dirty`, `set_clipboard_text`, and `get_clipboard_text`.
  - `crates/rimgui/src/widgets.rs` — added `handle_input_text_clipboard` (zero-alloc via `core::mem::take`, `PASSWORD` copy block, `READ_ONLY` guard, `!ctx.io.key_ctrl || ctx.io.key_alt` AltGr guard), wired into `input_text_ex` & `input_text_multiline`, and added `input_text_clipboard_copy_cut_paste_and_guards`.
  - `crates/rimgui-winit/src/lib.rs` — added `WinitPlatform::sync_clipboard` and `sync_clipboard_pushes_dirty_and_pulls_external`.
- **Verification:**
  - `cargo test -p rimgui -p rimgui-winit` -> **49 passed; 0 failed** (37 core unit + 1 spdx + 7 visual + 1 zero-alloc + 3 `rimgui-winit`; **53 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
- **New Sparks Added to Backlog:** Expose clipboard getters/setters in `rimgui-c` (`include/rimgui.h`).

---

## Iteration 24 — `InputText` & `InputTextMultiline` Text Selection (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Full UTF-8 safe text selection (`Ctrl+A`, `Shift+Left/Right/Home/End/Up/Down`, `Col::TextSelectedBg` highlight, and copy/cut/paste/backspace/delete/typing replacing selection) — *Score: 5×5×5 = 125 / Rationale:* Completes Dear ImGui-style keyboard editing across both `input_text` and `input_text_multiline` with zero heap allocations and zero new deps.
- **[DEFERRED]** Expose clipboard + `begin_disabled`/`end_disabled` in `rimgui-c` — *Score: 3×4×5 = 60 / Reason:* Clean Iteration 25 slice.
- **[DEFERRED]** Extract `crates/rimgui-ttf` — *Score: 3×4×4 = 48 / Reason:* Optional crate packaging.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added `input_text_select_start: usize` to `Context`.
  - `crates/rimgui/src/widgets.rs` — added `clamp_char_boundary`, `selection_range`, and `delete_selection`, wired `Ctrl+A` / `Shift+Nav` / selection-aware clipboard / `Col::TextSelectedBg` rendering (single-line, masked password, and multiline) into `input_text_ex` & `input_text_multiline`, and added `input_text_selection_ctrl_a_shift_arrow_and_replace`.
- **Verification:**
  - `cargo test -p rimgui` -> **47 passed; 0 failed** (38 core unit + 1 spdx + 7 visual + 1 zero-alloc; **54 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
- **New Sparks Added to Backlog:** Keep `rimgui-c` synced with `begin_disabled`/`end_disabled` and clipboard helpers.

---

## Iteration 25 — `rimgui-c` Disabled Scopes & Clipboard C-ABI Sync (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Export `rimgui_begin_disabled`, `rimgui_end_disabled`, `rimgui_set_clipboard_text`, `rimgui_get_clipboard_text` (zero-copy pointer + `out_len`), `rimgui_clipboard_dirty`, and `rimgui_clear_clipboard_dirty` in `crates/rimgui-c` and `include/rimgui.h` — *Score: 3×4×5 = 60 / Rationale:* Keeps the C-ABI strictly synchronized with core `rimgui` capabilities added in Iterations 20 & 23.
- **[DEFERRED]** Refactor `#SCROLLY`/`#SCROLLX` shared helper in `context.rs` — *Score: 2×3×5 = 30 / Reason:* Cleanup slice.
- **[DEFERRED]** Extract `crates/rimgui-ttf` — *Score: 3×4×4 = 48 / Reason:* Optional crate packaging.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui-c/src/lib.rs` — added 6 new `extern "C"` functions and roundtrip assertions in `c_abi_frame_lifecycle_and_null_safety`.
  - `crates/rimgui-c/include/rimgui.h` — declared all 6 new C symbols (verified by `header_declares_all_exported_symbols`).
- **Verification:**
  - `cargo test -p rimgui-c` -> **2 passed; 0 failed**.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 26 — Shared `render_scrollbar` Helper Refactor (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Collapse duplicated `#SCROLLY`/`#SCROLLX` thumb drag and hit-testing logic into private `Context::render_scrollbar` — *Score: 3×4×5 = 60 / Rationale:* Eliminates 46 net lines of duplicated code while keeping identical behavior across both axes.
- **[DEFERRED]** `crates/rimgui-ttf` extraction — *Score: 4×4×5 = 80 / Reason:* Immediately follows in Iteration 27.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — replaced inline `#SCROLLY`/`#SCROLLX` blocks with `Context::render_scrollbar`.
- **Verification:**
  - `cargo test --workspace` -> **54 passed; 0 failed**.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 27 — Reusable `crates/rimgui-ttf` Crate (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Extract `ab_glyph` TTF rasterization (ASCII + Polish diacritics `ąćęłńóśźżĄĆĘŁŃÓŚŹŻ` + reserved solid white block for single-bind linear filtering) into optional `crates/rimgui-ttf` crate and switch `examples/demo` to consume it — *Score: 4×5×5 = 100 / Rationale:* Keeps `rimgui` core zero-dependency, eliminates ~125 lines from `examples/demo/src/main.rs`, and makes crisp TTF loading reusable for any downstream app.
- **[DEFERRED]** Mouse drag-to-select + click-to-place-caret inside `input_text` — *Score: 5×5×4 = 100 / Reason:* Strong Iteration 28 candidate.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui-ttf/Cargo.toml` & `crates/rimgui-ttf/src/lib.rs` — `TtfAtlasTexture`, `POLISH_CHARS`, `rasterize_ttf_bytes`, `rasterize_ttf_bytes_ex`, `load_system_ttf`, and `loads_system_font_with_ascii_and_polish_glyphs_if_available` unit test.
  - `Cargo.toml` — added `crates/rimgui-ttf` to workspace members.
  - `examples/demo/Cargo.toml` & `examples/demo/src/main.rs` — replaced direct `ab_glyph` dependency and inline loader with `rimgui_ttf::load_system_ttf`.
- **Verification:**
  - `cargo test -p rimgui-ttf` -> **1 passed; 0 failed**.
  - `cargo test -p rimgui --test spdx_headers` -> **1 passed; 0 failed**.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors** (**55 total tests** across 6-package workspace).

---

## Iteration 28 — Mouse Caret Hit-Testing, Drag-to-Select & README Refresh (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Zero-alloc `hit_test_text_byte_index` / `hit_test_multiline_byte_index` for click-to-place caret, drag-to-select (gated on `mouse_delta != 0`), and double-click select-all in `input_text` & `input_text_multiline`, plus updating `README.md` for `crates/rimgui-ttf` — *Score: 5×5×5 = 125 / Rationale:* Turns both text editors into genuinely responsive desktop-grade inputs with zero external deps and zero heap allocations.
- **[DEFERRED]** `table_setup_scroll_freeze` sticky header row pinning — *Score: 4×4×5 = 80 / Reason:* Clean Iteration 29 slice.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — added `hit_test_text_byte_index` (password-aware) and `hit_test_multiline_byte_index`, wired click/drag/double-click into `input_text_ex` & `input_text_multiline`, and added `input_text_mouse_click_caret_and_drag_selection`.
  - `README.md` — documented `crates/rimgui-ttf`, `tabs_menus`, clipboard sync, and nearest/linear texture filtering.
- **Verification:**
  - `cargo test --workspace` -> **56 passed; 0 failed** (39 core unit + 1 spdx + 7 visual + 1 zero-alloc + 2 `rimgui-c` + 1 `rimgui-ttf` + 1 `rimgui-wgpu` unit + 1 `rimgui-wgpu` offscreen + 3 `rimgui-winit`).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 29 — Sticky Frozen Table Headers & `InputTextWithHint` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Implement `table_setup_scroll_freeze` sticky header row pinning (`freeze_rows_request > 0`, painted on top `border_ch` channel with document-anchored `row_pos_y2`) and `input_text_hint` / `input_text_hint_ex` placeholder rendering — *Score: 4×5×5 = 100 / Rationale:* Delivers two high-visibility Dear ImGui widgets/features with zero extra draw calls and zero heap allocations.
- **[DEFERRED]** Wire live `input_text_hint` table filter into `demo.rs` — *Score: 4×4×5 = 80 / Reason:* Immediately follows in Iteration 30.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/tables.rs` — sticky header clamping/channel routing in `table_header` + `frozen_table_header_pins_to_window_top_when_scrolled` test.
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `input_text_hint` / `input_text_hint_ex` (via `input_text_impl`) + `input_text_hint_renders_placeholder_when_empty` test.
- **Verification:**
  - `cargo test -p rimgui` -> **50 passed; 0 failed** (41 core unit + 1 spdx + 7 visual + 1 zero-alloc; **58 total** across 6-package workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 30 — Zero-Alloc Live Table Filter & Frozen Header in Demo (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Wire `input_text_hint("Filter", "Filter by name...", ...)` with zero-alloc `contains_ascii_case_insensitive` byte-window matching and `table_setup_scroll_freeze(ctx, 0, 1)` into `DemoTable` — *Score: 4×5×5 = 100 / Rationale:* Showcases both Iteration 29 features interactively while staying 100% zero-alloc per frame.
- **[DEFERRED]** `collapsing_header_closable` (`p_open`) overload — *Score: 3×4×5 = 60 / Reason:* Great next widget slice.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/demo.rs` — added `DemoWindowState::table_filter`, `input_text_hint` filter box, `table_setup_scroll_freeze(ctx, 0, 1)`, and zero-alloc `contains_ascii_case_insensitive`.
- **Verification:**
  - `cargo test -p rimgui` -> **50 passed; 0 failed** (including `zero_alloc` = 0 heap allocations with the live filter active!).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 31 — `CollapsingHeaderClosable` (`p_open` Close Button) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Refactor `collapsing_header`/`collapsing_header_ex` through `collapsing_header_impl` and add `collapsing_header_closable(ctx, label, p_open, default_open)` with independent `#CLOSE` button ID & circular hover highlight — *Score: 3×4×5 = 60 / Rationale:* Exact Dear ImGui `CollapsingHeader` overload parity without duplicating header layout/drawing.
- **[DEFERRED]** `arrow_button` & `checkbox_flags` — *Score: 3×4×5 = 60 / Reason:* Immediately follows in Iteration 32.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `collapsing_header_closable` + `collapsing_header_closable_hides_on_close_click` test.
- **Verification:**
  - `cargo test -p rimgui` -> **51 passed; 0 failed** (42 core unit + 1 spdx + 7 visual + 1 zero-alloc; **59 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 32 — `ArrowButton` & `CheckboxFlags` (60/60 Tests Milestone) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Add `arrow_button(ctx, str_id, dir)` supporting all 4 directions (`Left`/`Right`/`Up`/`Down`) and `checkbox_flags(ctx, label, flags, flags_value)` bitmask helper — *Score: 3×4×5 = 60 / Rationale:* Rounds out classic Dear ImGui button/checkbox parity with zero deps and zero heap allocations.
- **[DEFERRED]** HSV `color_picker3`/`color_picker4` popup for `color_button` — *Score: 5×5×4 = 100 / Reason:* Great ambitious Iteration 33 milestone!

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `arrow_button` and `checkbox_flags`, plus `arrow_button_and_checkbox_flags_work` unit test.
- **Verification:**
  - `cargo test --workspace` -> **60 passed; 0 failed** (43 core unit + 1 spdx + 7 visual + 1 zero-alloc + 2 `rimgui-c` + 1 `rimgui-ttf` + 1 `rimgui-wgpu` unit + 1 `rimgui-wgpu` offscreen + 3 `rimgui-winit`).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 33 — Interactive HSV `ColorPicker3`/`ColorPicker4` & Swatch Popups (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Full HSV `color_picker3`/`color_picker4` (`rgb_to_hsv`, `hsv_to_rgb`, SV multi-color square, 6-band rainbow Hue bar, checkerboard Alpha bar, preserved hue in `state_storage`) + clicking swatch in `color_edit3`/`color_edit4` opens picker popup — *Score: 5×5×4 = 100 / Rationale:* Delivers one of Dear ImGui's most iconic interactive widgets with zero external deps and zero heap allocations.
- **[DEFERRED]** Visual snapshot inspection of `color_picker4` + `arrow_button` + `checkbox_flags` + `collapsing_header_closable` + `input_text_hint` — *Score: 4×5×5 = 100 / Reason:* Immediately follows in Iteration 34.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` & `crates/rimgui/src/lib.rs` — added and exported `rgb_to_hsv`, `hsv_to_rgb`, `color_picker3`, `color_picker4`, wired swatch click popup inside `color_edit_impl`, and added `rgb_hsv_roundtrip_and_color_picker4_interaction`.
- **Verification:**
  - `cargo test -p rimgui` -> **53 passed; 0 failed** (44 core unit + 1 spdx + 7 visual + 1 zero-alloc; **61 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 34 — Visual Inspection of `ColorPicker4` & New Widgets (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Add `color_picker_and_new_widgets_render_cleanly` to `visual_snapshot.rs`, export PPM -> PNG, and visually inspect the rendered frame — *Score: 4×5×5 = 100 / Rationale:* Visually confirms exact colors, SV gradient smoothness, rainbow Hue stops, Alpha checkerboard, `ArrowButton` triangles, `CheckboxFlags`, `InputTextWithHint`, and `Closable Section` `×` button.
- **[DEFERRED]** Showcase new widgets inside `demo.rs` — *Score: 4×4×5 = 80 / Reason:* Quick clean next step.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/tests/visual_snapshot.rs` — added `color_picker_and_new_widgets_render_cleanly` asserting R/G/B hues in the rainbow bar and exporting `target/rimgui_color_picker.ppm`.
- **Verification:**
  - `cargo test -p rimgui --test visual_snapshot color_picker_and_new_widgets_render_cleanly` -> **1 passed; 0 failed** (**8/8 visual**, **62 total** workspace tests).
  - Visual inspection of `color_picker_v2.png` confirmed exact 1:1 Dear ImGui appearance with zero artifacts. (Note: first PNG conversion skipped only 3 PPM whitespace tokens causing a 1-byte RGB shift in the converter script itself; re-running with 4 tokens confirmed RimGui colors are 100% accurate.)

---

## Iteration 35 — Complete Demo Window Showcase of New Widgets (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Wire `arrow_button` (`◀`/`▶` counter steppers), `checkbox_flags` (`Flag0`/`Flag2`), inline `color_picker4`, and `collapsing_header_closable` (`Closable Extra` + restore button) into `show_demo_window` — *Score: 4×4×5 = 80 / Rationale:* Ensures every newly built widget is interactively testable right out of the box while keeping `zero_alloc` strictly at 0 heap allocations.
- **[DEFERRED]** Item state query audit (`is_item_active` / `is_item_activated` / `is_item_deactivated_after_edit`) — *Score: 3×4×5 = 60 / Reason:* Great next hardening slice.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/demo.rs` — added `bit_flags`, `show_closable_section`, and interactive calls to `arrow_button`, `checkbox_flags`, `color_picker4`, and `collapsing_header_closable`.
- **Verification:**
  - `cargo test --workspace` -> **62 passed; 0 failed** (including `zero_alloc` = 0 heap allocations and `visual_snapshot` 8/8).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 36 — Item Query Helpers Parity & Rebuilt Demo Launch (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Complete `Context` item query parity (`is_item_activated`, `is_item_toggled_open`, `is_item_toggled_selection`, `get_item_rect_min`, `get_item_rect_max`, `get_item_rect_size`) — *Score: 3×4×5 = 60 / Rationale:* Finishes standard Dear ImGui item-inspection queries used by custom widgets and tooltips.
- **[DEFERRED]** `begin_popup_context_item` / `begin_popup_context_window` right-click context menus — *Score: 4×5×5 = 100 / Reason:* Great next Iteration 37 slice.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added 6 missing `is_item_*` / `get_item_rect_*` helpers + `item_query_helpers_track_rect_and_activation` test.
- **Verification:**
  - `cargo test -p rimgui` -> **55 passed; 0 failed** (45 core unit + 1 spdx + 8 visual + 1 zero-alloc; **63 total** across 6-package workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 37 — Right-Click Context Menus (`BeginPopupContextItem` / `Window`) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Add `begin_popup_context_item(_ex)` and `begin_popup_context_window(_ex)` positioned at mouse click coordinates — *Score: 4×5×5 = 100 / Rationale:* Essential Dear ImGui UX building block enabling right-click menus on items and empty window backgrounds with zero deps and zero allocations.
- **[DEFERRED]** Click-outside-to-close on non-modal popups — *Score: 5×5×5 = 125 / Reason:* Immediately inspect & add in Iteration 38!

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added 4 context menu helpers + `context_menu_popup_opens_on_right_click_item_and_window` test.
- **Verification:**
  - `cargo test -p rimgui` -> **56 passed; 0 failed** (46 core unit + 1 spdx + 8 visual + 1 zero-alloc; **64 total** across 6-package workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 38 — Right-Click Outside Dismissal on Popups (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Extend `begin_popup_ex_id` click-outside dismissal to handle **both left and right clicks** outside the topmost non-modal popup — *Score: 3×4×5 = 60 / Rationale:* Prevents context menus from feeling stuck when right-clicking elsewhere in the app.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — checked `mouse_clicked[Left] || mouse_clicked[Right]` in `begin_popup_ex_id`.
- **Verification:**
  - `cargo test -p rimgui` -> **56 passed; 0 failed** (**64 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 39 — Frozen Left Table Columns (`freeze_cols_request > 0`) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Pin frozen left table columns (`col_idx < freeze_cols_request`) horizontally to `win.inner_rect.min.x` when scrolled, rendering on the top `border_ch` channel with opaque row background fill — *Score: 4×5×5 = 100 / Rationale:* Completes full 2D `table_setup_scroll_freeze(cols, rows)` parity alongside Iteration 29's frozen header rows with zero extra heap allocations.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/tables.rs` — horizontal freeze pinning in `table_set_column_index` and `table_header` + `frozen_table_column_pins_to_window_left_when_scrolled` test.
- **Verification:**
  - `cargo test -p rimgui` -> **57 passed; 0 failed** (47 core unit + 1 spdx + 8 visual + 1 zero-alloc; **65 total** across 6-package workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 40 — `DemoTable` Row Context Menus (40-Iteration Milestone) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Make `DemoTable` `Name` cells interactive `selectable` items with right-click context menus (`Copy Name`, `Quantity +1`, `Quantity -1`, `Clear Filter`) using `begin_popup_context_item` — *Score: 4×4×5 = 80 / Rationale:* Showcases right-click context menus and clipboard copy together while remaining 100% zero-alloc per frame.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/demo.rs` — added per-row `push_id_int`/`pop_id`, `selectable`, and `begin_popup_context_item(Some("##RowCtx"))`.
- **Verification:**
  - `cargo test -p rimgui` -> **57 passed; 0 failed** (including `zero_alloc` = 0 heap allocations; **65 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 41 — Keyboard `Tab`/`Shift+Tab` Focus Navigation (`nav_id` & `Col::NavCursor`) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Zero-alloc `Tab`/`Shift+Tab` focus cycling inside the focused window (`nav_id`, `nav_cursor_visible`, `is_item_focused`, `Col::NavCursor` 2px focus ring hidden on mouse click, wrap-around at end) — *Score: 4×5×5 = 100 / Rationale:* Unlocks keyboard navigation across RimGui windows with zero external deps and zero heap allocations.
- **[DEFERRED]** `Enter`/`Space` activation on focused widget in `button_behavior` — *Score: 4×5×5 = 100 / Reason:* Great natural follow-up in Iteration 42!

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added `nav_id`, `nav_cursor_visible`, `nav_tab_request`, `is_item_focused`, focus-ring rendering in `item_add`, wrap-around in `end_frame`, and `tab_navigation_cycles_focus_forward_and_backward` test.
- **Verification:**
  - `cargo test -p rimgui` -> **58 passed; 0 failed** (48 core unit + 1 spdx + 8 visual + 1 zero-alloc; **66 total** across 6-package workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 42 — Keyboard `Enter`/`Space` Activation in `button_behavior` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Activate any `button_behavior`-driven widget (`button`, `checkbox`, `checkbox_flags`, `radio_button`, `selectable`, `collapsing_header`, `tree_node`, `menu_item`, `arrow_button`) via `Enter`/`KeyPadEnter`/`Space` when focused via `Tab`/`Shift+Tab` (respecting `is_disabled()` and `!io.want_text_input`) — *Score: 4×5×5 = 100 / Rationale:* Turns the entire widget library keyboard-operable in 14 lines of zero-alloc code.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — keyboard activation inside `button_behavior` + `button_activates_via_keyboard_tab_and_enter_or_space` test.
- **Verification:**
  - `cargo test --workspace` -> **67 passed; 0 failed** (49 core unit + 1 spdx + 8 visual + 1 zero-alloc + 2 `rimgui-c` + 1 `rimgui-ttf` + 2 `rimgui-wgpu` + 3 `rimgui-winit`).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
  - `cargo build -p rimgui-demo` -> clean build.

---

## Iteration 43 — `Tab` + `Enter` Focus Activation for `InputText` & `InputTextMultiline` (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Share `try_keyboard_activate_input(ctx, id, buf_len)` between `input_text_impl` and `input_text_multiline`, selecting all on activation and guarding `just_kbd_activated` so `Enter` never immediately closes single-line inputs or inserts a leading newline in multiline inputs — *Score: 4×5×5 = 100 / Rationale:* Finishes full keyboard-only navigation across buttons, checkboxes, headers, tables, AND text inputs!

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — added `try_keyboard_activate_input`, `just_kbd_activated` guards on both single-line and multiline inputs, and `input_text_activates_and_selects_all_via_tab_enter` test.
- **Verification:**
  - `cargo test -p rimgui` -> **60 passed; 0 failed** (50 core unit + 1 spdx + 8 visual + 1 zero-alloc; **68 total** across workspace).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 44 — 50-Agent Swarm Integration (`49` `rimgui::port` Modules) & `Tools` Menu in Demo (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Integrate all 49 parallel Dear ImGui 1:1 modules under `crates/rimgui/src/port/` (ported by `porter-1`..`porter-49` + `monitor` + `integrator`) and expose `Style Editor`, `Debug Log`, `ID Stack Tool`, `About RimGui`, `help_marker`, and `separator_text` inside `show_demo_window` — *Score: 5×5×5 = 125 / Rationale:* Brings RimGui to massive Dear ImGui 1:1 coverage while preserving zero external deps in core, exact SPDX headers, zero clippy warnings, and zero per-frame allocations.
- **[DEFERRED]** Wire `port::demo_sections` (`Console`, `Log`, `Property Editor`) under an `Examples` menu — *Score: 4×4×5 = 80 / Reason:* Great Iteration 45 follow-up.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/port/*.rs` (49 modules + `mod.rs`) & `crates/rimgui/src/lib.rs` (`pub mod port;`).
  - `crates/rimgui/src/demo.rs` — added `Tools` menu (`Style Editor`, `Debug Log`, `ID Stack Tool`, `About RimGui`), `help_marker`, `separator_text`, and `debug_log.log(...)` click logging.
- **Verification:**
  - `cargo test --workspace` -> **518 passed; 0 failed; 1 ignored doctest** (500 core unit + 1 spdx + 8 visual + 1 zero-alloc + 2 `rimgui-c` + 1 `rimgui-ttf` + 2 `rimgui-wgpu` + 3 `rimgui-winit`).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.

---

## Iteration 45 — `Examples` Menu (`Console`, `Log`, `Property Editor`) in Demo (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Expose `ExampleAppConsole`, `ExampleAppLog`, and `show_property_editor` from `rimgui::port::demo_sections` under a new `Examples` menu in `show_demo_window` — *Score: 4×4×5 = 80 / Rationale:* Turns the ported Dear ImGui example apps into immediately interactive windows inside `rimgui-demo.exe` with zero allocations when closed.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/demo.rs` — added `Examples` menu (`Console`, `Log`, `Property Editor`).
- **Verification:**
  - `cargo test -p rimgui --test zero_alloc` -> **1 passed; 0 failed** (0 heap allocations).
  - `cargo test -p rimgui --test visual_snapshot` -> **8 passed; 0 failed**.
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
  - `cargo build -p rimgui-demo` -> clean build.

---

## Iteration 46 — Scrolling Overhaul (Wheel Bubbling, Sticky Header Unpin, Same-Frame Thumb Drag & Cross-Axis Scrollbar Sync) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Fix all four root causes reported by user (`"ten scrollowanie jest zepsute"`): (1) child-to-parent mouse-wheel bubbling (`resolve_wheel_window_idx` + `Shift`+wheel horizontal swap), (2) sticky table header unpinning after scrolling past table bottom (`last_table_height` + `win.inner_clip_rect` clipping for both sticky headers and frozen columns), (3) same-frame scrollbar thumb `grab_rect` recomputation during drag (zero 1-frame lag), and (4) consistent cross-axis scrollbar size subtraction between `begin_window_with_id` and `end()` — *Score: 5×5×5 = 125 / Rationale:* Directly restores smooth, exact Dear ImGui scrolling behavior across windows, children, and tables with zero heap allocations.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/context.rs` — added `wheel_window_x_idx`/`wheel_window_y_idx`, `resolve_wheel_window_idx`, `Shift`+wheel horizontal scrolling, cross-axis scrollbar visibility sync, immediate `grab_rect` update while dragging, plus `mouse_wheel_bubbles_from_non_scrollable_child_to_parent` and `scrollbar_thumb_drag_updates_geometry_same_frame`.
  - `crates/rimgui/src/tables.rs` — added `Table::last_table_height`, bounded `freeze_sticky_y` to `table_bottom > win_inner_top` with smooth exit clamping, clipped sticky headers and frozen columns to `win.inner_clip_rect`, gated `cell_hovered` by `win_inner_clip_rect`, and added `frozen_table_header_unpins_after_scrolling_past_table_bottom`.
- **Verification:**
  - `cargo test -p rimgui` -> **514 passed; 0 failed** (503 unit + 1 spdx + 9 visual + 1 zero-alloc).
  - `cargo clippy --workspace --all-targets -- -D warnings` -> **0 warnings, 0 errors**.
  - `cargo build -p rimgui-demo` -> clean build.

---

## Iteration 47 — Root-Cause Fix for Scroll Collapse (`collapsing_header_impl` Returning `is_open` When Clipped) (2026-12-19)

### Brainstormed Ideas & Decisions
- **[ACCEPTED]** Diagnose the user's follow-up (`"nadal zbuigowane nie moge zescropllowac"`) with a full `show_demo_window` + `font_size = 16.0` reproducer (`tests/scroll_repro.rs`) and fix `collapsing_header_impl` returning `false` instead of `is_open` when `item_add` clips the header off-screen — *Score: 5×5×5 = 125 / Rationale:* When `"Widgets"` scrolled even 1 px above the top edge of the window, it returned `false`, hiding its entire subtree, collapsing `content_size.y` from `690` to `381` (`scroll_max.y -> 0.0`), and clamping `scroll.y` right back to `0.0` every frame in an infinite loop.

### What Was Built & Verified
- **Files:**
  - `crates/rimgui/src/widgets.rs` — changed `collapsing_header_impl` clipped branch from `return false;` to `return is_open;` (1:1 Dear ImGui `TreeNodeBehavior`), fixing `collapsing_header`, `collapsing_header_ex`, `collapsing_header_closable`, `tree_node`, and `tree_node_ex`.
  - `crates/rimgui/tests/scroll_repro.rs` — permanent end-to-end reproducer verifying `content_size.y` stays steady (`846.0`), mouse wheel scrolls monotonically (`0 -> 144 -> 288 -> 290`) and back to `0.0`, and scrollbar thumb drag works (`221.05`).
- **Verification:**
  - `cargo test -p rimgui --test scroll_repro -- --nocapture` -> **1 passed; 0 failed**.
  - `cargo test -p rimgui --test spdx_headers --test visual_snapshot --test zero_alloc` -> **11 passed; 0 failed** (0 heap allocations).
  - `cargo build -p rimgui-demo` -> clean build.
