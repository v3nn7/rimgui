// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=include/rimgui.h");

    // If `cbindgen` is installed in PATH, regenerate into OUT_DIR for verification.
    let has_cbindgen = Command::new("cbindgen")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if has_cbindgen && let Ok(out_dir) = env::var("OUT_DIR") {
        let out_header = PathBuf::from(out_dir).join("rimgui_generated.h");
        let _ = Command::new("cbindgen")
            .args(["--lang", "c", "--output"])
            .arg(&out_header)
            .status();
    }
}
