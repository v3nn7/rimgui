// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use std::fs;
use std::path::Path;

fn check_dir(dir: &Path, failures: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "target" || name.starts_with('.') {
                continue;
            }
            check_dir(&path, failures);
            continue;
        }
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if !matches!(ext, "rs" | "h" | "c") {
            continue;
        }
        let content = fs::read_to_string(&path).expect("failed to read source file");
        let mut lines = content.lines();
        let l0 = lines.next().unwrap_or("");
        let l1 = lines.next().unwrap_or("");
        if l0 != "// SPDX-License-Identifier: MPL-2.0" || l1 != "// Copyright (c) 2026 v3nn7" {
            failures.push(format!("{}: got {:?} / {:?}", path.display(), l0, l1));
        }
    }
}

#[test]
fn all_source_files_have_required_spdx_header() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut failures = Vec::new();
    check_dir(&root.join("crates"), &mut failures);
    if root.join("examples").exists() {
        check_dir(&root.join("examples"), &mut failures);
    }
    assert!(
        failures.is_empty(),
        "Files missing required 2-line MPL-2.0 header:\n{}",
        failures.join("\n")
    );
}
