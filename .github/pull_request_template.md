## Summary

<!-- Briefly describe what this PR changes and why. -->

## Checklist

- [ ] Every new/edited `.rs`, `.h`, `.c` file begins with the required MPL-2.0 SPDX header
- [ ] `crates/rimgui` remains zero-dependency with no global `static mut` / `Rc<RefCell<_>>` / raw pointers
- [ ] `cargo test -p rimgui --test spdx_headers --test zero_alloc --test scroll_repro --test visual_snapshot` passes
- [ ] Added/updated tests where applicable
- [ ] Tested on affected backend (`wgpu` / `winit` / WASM WebGL2)
