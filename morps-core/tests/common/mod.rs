//! The source scan the two source pins share (`no_bare_transcript`,
//! `constant_sites`): the nine MORPS crates' `src` trees. `morps-pcs`'s
//! `mode_stays_at_the_boundary` mounts it by path for [`workspace`] and
//! [`rust_files`], `morps-iop`'s `leaf_registry` for [`rust_files`].

use std::fs;
use std::path::{Path, PathBuf};

/// The crates scanned, relative to the workspace root.
const CRATES: [&str; 8] = ["morps-core", "morps-sumcheck", "morps-artifact", "morps-pcs", "morps-snark", "morps-iop", "morps-decider", "morps"];

/// The workspace root.
pub fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("workspace root").to_path_buf()
}

/// `path` if it is a `.rs` file, or every `.rs` file under it.
pub fn rust_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())) {
            rust_files(&entry.expect("dir entry").path(), out);
        }
    } else if path.extension().is_some_and(|x| x == "rs") {
        out.push(path.to_path_buf());
    }
}

/// Every `.rs` file under the scanned crates' `src`, sorted, each with its
/// path relative to `root` (`/`-separated).
pub fn src_files(root: &Path) -> Vec<(String, PathBuf)> {
    let mut files = Vec::new();
    for crate_dir in CRATES {
        rust_files(&root.join(crate_dir).join("src"), &mut files);
    }
    files.sort();
    assert!(files.len() > 20, "the scan found only {} files — is the workspace layout what this test expects?", files.len());
    files.into_iter().map(|p| (p.strip_prefix(root).expect("under the workspace").to_string_lossy().replace('\\', "/"), p)).collect()
}
