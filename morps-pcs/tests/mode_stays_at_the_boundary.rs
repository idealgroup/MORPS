//! Pin: the PCS mode marker never enters the protocol
//! (`docs/pcs-interface.md` §5). The bodies in `morps-pcs/src/ligero/` take
//! a `&Layout` and carry no mode generic.
//!
//! The check is negative on easily typed names (the failure mode is
//! `if M::HIDING` inside `protocol/`), with a positive companion so it cannot
//! pass by the code becoming empty: the entry points must still name
//! `Layout`. It skips the bare word `Plain` (`morps_core::sym::Plain` is a
//! sink, used inside `ligero/`) and `Layout::hiding` (the scan is
//! case-sensitive). Comments are stripped first; the stripper ignores string
//! literals, which can only make the scan miss a hit, left to review.

use std::fs;

use crate::common::{rust_files, workspace};

/// The names that may not appear in the protocol's code. Case-sensitive
/// and substring, so `HIDING` catches `M::HIDING` and `Mode` catches
/// `M: Mode` and `mode::Mode` alike.
const FORBIDDEN: [&str; 5] = ["mode::", "Hiding", "HIDING", "PhantomData", "Mode"];

/// The trees the rule covers: the protocol module and its files.
const SCANNED: [&str; 2] = ["morps-pcs/src/ligero.rs", "morps-pcs/src/ligero"];

/// Public entry points that must name `Layout` in their signature —
/// the positive half. `prove_committed` is not listed because it takes
/// a `&Committed` and reads `cmt.layout`; the geometry still arrives as
/// data, one indirection further in.
const MUST_NAME_LAYOUT: [(&str, &str); 3] = [
    ("morps-pcs/src/ligero/commit.rs", "pub fn commit("),
    ("morps-pcs/src/ligero/protocol/verify.rs", "pub fn verify_row_half"),
    ("morps-pcs/src/ligero/protocol/verify.rs", "pub fn verify_query_half"),
];

/// Blank out `//`-to-end-of-line and `/* … */` comments, keeping the
/// line structure so reported line numbers stay true.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_block = false;
    for line in text.lines() {
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if in_block {
                if bytes[i..].starts_with(b"*/") {
                    in_block = false;
                    i += 2;
                } else {
                    i += 1;
                }
            } else if bytes[i..].starts_with(b"//") {
                break;
            } else if bytes[i..].starts_with(b"/*") {
                in_block = true;
                i += 2;
            } else {
                out.push(line[i..].chars().next().expect("char boundary"));
                i += line[i..].chars().next().expect("char boundary").len_utf8();
            }
        }
        out.push('\n');
    }
    out
}

/// No file under `ligero/` names a mode marker in code.
#[test]
fn ligero_names_no_mode_marker() {
    let root = workspace();
    let mut files = Vec::new();
    for scanned in SCANNED {
        let path = root.join(scanned);
        assert!(path.exists(), "the scan target moved: {scanned}");
        rust_files(&path, &mut files);
    }
    files.sort();
    assert!(files.len() >= 5, "the scan found only {} files — is the module layout what this test expects?", files.len());

    let mut offenders = Vec::new();
    for path in &files {
        let rel = path.strip_prefix(&root).expect("under the workspace").to_string_lossy().replace('\\', "/");
        let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{rel}: {e}"));
        for (i, line) in strip_comments(&text).lines().enumerate() {
            for needle in FORBIDDEN {
                if line.contains(needle) {
                    offenders.push(format!("  {rel}:{}: {} — `{needle}`", i + 1, line.trim()));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a mode marker reached the protocol:\n{}\n\
         The PCS mode is a `Layout`, not a parameter of the body \
         (`docs/pcs-interface.md` §5): if a branch here needs to know \
         whether the mask region exists, ask the layout — `Layout::masks()` \
         — and if the layout cannot answer, give it the field. The markers \
         live in `morps_pcs::mode` and reach no further than \
         `Pcs::build`.",
        offenders.join("\n")
    );
}

/// …and the geometry still arrives as one, which is what makes the
/// negative check above mean something.
#[test]
fn the_protocols_entry_points_name_layout() {
    let root = workspace();
    for (file, signature) in MUST_NAME_LAYOUT {
        let text = fs::read_to_string(root.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let code = strip_comments(&text);
        let at = code.find(signature).unwrap_or_else(|| panic!("{file}: `{signature}` is gone — update this pin"));
        let rest = &code[at..];
        let end = rest.find('{').unwrap_or_else(|| panic!("{file}: `{signature}` has no body"));
        assert!(
            rest[..end].contains("Layout"),
            "{file}: `{signature}` no longer takes a `Layout` — the mode must \
             reach the protocol as geometry and nothing else"
        );
    }
}
