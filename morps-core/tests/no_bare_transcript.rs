//! Pin: no protocol function takes a bare `&mut Transcript`.
//!
//! The Fiat-Shamir state travels inside the two handles, `Prover<S>` and
//! `Verifier<D>`; a `&mut Transcript` in a signature is a way around the
//! phase discipline, the mode-as-type pin and the tape. This test scans the
//! `src` trees of the crates `common::CRATES` lists, test modules included,
//! for the text `mut Transcript`, and fails on any file outside the
//! allowlist and on a listed file that no longer names it. The allowlist
//! and its classes are `docs/transcript.md` §6; changing it is a design
//! change.

use std::fs;

const NEEDLE: &str = "mut Transcript";

/// Files that may name a bare `&mut Transcript`, relative to the workspace
/// root (the list in `docs/transcript.md` §6).
const ALLOWED: [&str; 5] = [
    // class A: phase internals
    "morps-core/src/channel.rs",
    "morps-core/src/sym.rs",
    "morps-core/src/trace.rs",
    // class F: the interpreter and the decider
    "morps-core/src/interp.rs",
    "morps-decider/src/run.rs",
];

/// Every `mut Transcript` in the listed crates' `src` trees sits in an
/// allowlisted file, and every allowlisted file has one.
#[test]
fn no_bare_transcript_outside_the_allowlist() {
    let root = crate::common::workspace();
    for allowed in ALLOWED {
        let text = fs::read_to_string(root.join(allowed))
            .unwrap_or_else(|e| panic!("allowlist names a missing file: {allowed} ({e}) — update the list and `docs/transcript.md` §6"));
        assert!(text.contains(NEEDLE), "allowlist names a file with no bare transcript: {allowed} — drop it from the list and `docs/transcript.md` §6");
    }

    let mut offenders = Vec::new();
    for (rel, path) in crate::common::src_files(&root) {
        if ALLOWED.contains(&rel.as_str()) {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{rel}: {e}"));
        for (i, line) in text.lines().enumerate() {
            if line.contains(NEEDLE) {
                offenders.push(format!("  {rel}:{}: {}", i + 1, line.trim()));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "a bare `&mut Transcript` outside the allowlist:\n{}\n\
         A protocol takes `&mut Prover<S>` or `&mut Verifier<D>` and reaches the sponge \
         through the handle. See `docs/transcript.md` §4 and §6 before adding a file to the allowlist.",
        offenders.join("\n")
    );
}
