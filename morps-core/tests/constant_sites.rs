//! Pin: every site that mints a shape or program constant into a
//! verifier's domain is listed, with its reason.
//!
//! `docs/transcript.md` §4.1: a verifier value is fixed by type
//! (`sym::Fixed`), and the one door that lifts an arbitrary field element
//! into one is the handle's `constant(c)` / `constants()`
//! (`sym::Constants::constant`). Rust cannot tell a program constant from
//! a runtime `F128` handed in from outside, so this test scans the seven
//! MORPS crates' `src` trees for the calls — `.constant(` with an argument
//! and `.constants()` — outside comments, and requires each file's count to
//! be the one listed here. A new site moves a count: list it with its
//! reason, or fix the value on the transcript instead.
//!
//! Two keccak table builders have a `constant(..)` method of their own
//! (`chain.rs`, `prover/tail.rs`); they mint nothing and are listed so.

use std::collections::BTreeMap;
use std::fs;

/// Each file that names the door, its count of sites, and why each is a
/// program constant.
const SITES: &[(&str, usize, &str)] = &[
    ("morps-core/src/channel.rs", 2, "the door itself: `Verifier::constant`, over `constants()`"),
    ("morps-core/src/sym.rs", 2, "the door itself: `Source::constant`, over `constants()`"),
    (
        "morps-pcs/src/zk.rs",
        2,
        "tests: the cap's elements for the test-only whole-opening `verify`, handed in as the `Fixed` digests only `cs::read_commitment` makes: read off the stream before `λ`",
    ),
    (
        "morps-core/src/testing/trivial.rs",
        6,
        "tests: the trivial PCS's cells, read in the clear off the commitment before `λ` (refused when hidden), and an `Explicit` cell's fixed slot vector, as the handle's constants; its test's cap elements",
    ),
    (
        "morps-snark/src/pads/trace.rs",
        2,
        "the compiled tape's `p` program's constants (`Node::Const`, the compile's, fixed by the key through the artifact) and `p_0 = 1`",
    ),
    ("morps-pcs/src/ligero/mu.rs", 2, "μ̃(ξ)'s shape constants: `κ_i[w]` of a cell's fixed slot vector (two)"),
    ("morps-pcs/src/ligero/protocol/verify.rs", 1, "the handle's constants for μ̃(ξ)"),
    (
        "morps-pcs/src/ligero/protocol/tests.rs",
        2,
        "tests: an opening's cap, `ū` and nonces handed to the native query half as the tests' `bind` absorbs them, or tampered",
    ),
    (
        "morps-iop/src/lookup_encode/query.rs",
        4,
        "the child's code's basis tables on the standard coset (`morps_ntt::basis::Tables`): each `Ŵ_i`'s offset and row, and the handle's constants handed to them",
    ),
    ("morps-iop/src/lookup_encode/steering.rs", 3, "the packing point and scale (`LOG_PACKING`), and the phase's constants handed to them"),
    (
        "morps-snark/src/recursion/consumer.rs",
        5,
        "the packing point and scale of a packed tile (stand-in and query consumers), and the handle's constants handed to them",
    ),
    (
        "morps-snark/src/recursion/sc.rs",
        9,
        "the transition weight of an application with one transition, one; an owed claim's and a direct child's vector MLE's constant coordinates (`Coord::Const`, the shape's), `Φ₀`'s packing basis, and the handle's constants handed to them",
    ),
    ("morps-iop/src/keccak/chain.rs", 1, "not the door: the round-constant classifier's own `constant(..)`"),
    ("morps-iop/src/keccak/prover/tail.rs", 1, "not the door: the tail table builder's own `constant(..)`"),
];

/// The calls on one line, its `//` comment cut off.
fn sites(line: &str) -> usize {
    let code = line.split("//").next().unwrap_or("");
    let mut n = code.matches(".constants()").count();
    let mut rest = code;
    while let Some(i) = rest.find(".constant(") {
        rest = &rest[i + ".constant(".len()..];
        if !rest.starts_with(')') {
            n += 1;
        }
    }
    n
}

/// Every constant site in the seven crates' `src` trees is listed, file by
/// file, at the listed count.
#[test]
fn every_constant_site_is_listed() {
    let root = crate::common::workspace();
    let mut found: BTreeMap<String, usize> = BTreeMap::new();
    for (rel, path) in crate::common::src_files(&root) {
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{rel}: {e}"));
        let n: usize = text.lines().map(sites).sum();
        if n > 0 {
            found.insert(rel, n);
        }
    }
    let listed: BTreeMap<String, usize> = SITES.iter().map(|&(f, n, _)| (f.to_string(), n)).collect();
    assert_eq!(
        found, listed,
        "the constant sites moved: a site that lifts a field element into a verifier's domain is a program \
         constant only by review — list it here with its reason, or fix the value on the transcript \
         (`docs/transcript.md` §4.1)"
    );
}
