//! The leaf registry table in `docs/verifier-artifact-format.md` §7 equals
//! the set of ids the code registers.
//!
//! Two views of the code are taken. The typed one instantiates every
//! public leaf and asks it for its `id()` — the path a supplier actually
//! uses. The scanned one reads the three owning crates' sources, and
//! `morps-snark`'s, for every `fn id(&self) -> &'static str` body, so a leaf implemented privately
//! beside its protocol (`keccak.v_star`) cannot hide from the pin. The
//! typed set must be inside the scanned set; the scanned set, restricted
//! to the prefixes the document declares, must equal the document's rows.
//!
//! §7.1 then carries one contract paragraph per id — the ABI — led in as
//! `` **`id`** `` at the start of a line; the set of those must equal the
//! table's rows too, so an id cannot be registered without its contract
//! and a contract cannot outlive its id.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use morps_core::F128;
use morps_core::sym::{Leaf, LinearMap};
use morps_iop::keccak::region::fixed::FixedLeaf;
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::matrix::DenseMatrix;

const DOC: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/verifier-artifact-format.md");
const CRATE_SRCS: [&str; 6] = [
    concat!(env!("CARGO_MANIFEST_DIR"), "/../morps-core/src"),
    concat!(env!("CARGO_MANIFEST_DIR"), "/../morps-sumcheck/src"),
    concat!(env!("CARGO_MANIFEST_DIR"), "/../morps-artifact/src"),
    concat!(env!("CARGO_MANIFEST_DIR"), "/../morps-iop/src"),
    concat!(env!("CARGO_MANIFEST_DIR"), "/../morps-pcs/src"),
    concat!(env!("CARGO_MANIFEST_DIR"), "/../morps-snark/src"),
];

/// Ids reachable through the public leaf types.
fn typed_ids() -> BTreeSet<String> {
    // Any matrix will do: the id is what is being collected, and a
    // `LinearMap` carries its matrix as data rather than as a type.
    let linear = LinearMap::new(vec![vec![F128::ONE]], [0u8; 32]).unwrap();
    // The deferred leaves: any matrix, any shape's first vector and its
    // first naming spec's cut.
    let dense = DenseMatrix { nu_rows: 0, nu_cols: 0, entries: vec![F128::ONE] };
    let matrix = MatrixMleLeaf { matrix: &dense, digest: [0u8; 32] };
    let layout = morps_iop::keccak::region::fixtures::duplex_layout();
    let file = morps_iop::keccak::region::fixed::vectors(&layout);
    let spec = morps_iop::keccak::region::fixed::specs(&layout).into_iter().find(|s| s.vector == Some(0)).unwrap();
    let fixed = FixedLeaf { vector: &file[0], cut_lg: spec.cut_lg(), pieces: spec.pieces.clone(), high: spec.high.clone() };
    let leaves: Vec<&dyn Leaf> = vec![&linear, &matrix, &fixed];
    let mut ids: BTreeSet<String> = leaves.iter().map(|l| l.id().to_string()).collect();
    ids.extend(morps_artifact::leaf::IDS.iter().map(|s| s.to_string()));
    ids
}

/// Every string literal returned from a `fn id(&self) -> &'static str` body
/// in the owning crates' sources.
fn scanned_ids() -> BTreeSet<String> {
    const HEAD: &str = "fn id(&self) -> &'static str";
    let mut files = Vec::new();
    for dir in CRATE_SRCS {
        crate::common::rust_files(Path::new(dir), &mut files);
    }
    let mut ids = BTreeSet::new();
    for file in files {
        let text = fs::read_to_string(&file).unwrap();
        let mut rest = text.as_str();
        while let Some(at) = rest.find(HEAD) {
            rest = &rest[at + HEAD.len()..];
            // A body that returns no literal delegates to the leaf it wraps
            // (a leaf read at its prover's claims), and names no id of its own.
            let end = rest.find('}').expect("an id body closes");
            let Some(open) = rest[..end].find('"') else {
                rest = &rest[end..];
                continue;
            };
            let close = open + 1 + rest[open + 1..].find('"').expect("closed literal");
            ids.insert(rest[open + 1..close].to_string());
            rest = &rest[close + 1..];
        }
    }
    ids
}

/// The §7 text, from its heading to §8's.
fn section_7() -> String {
    let text = fs::read_to_string(DOC).unwrap_or_else(|e| panic!("{DOC}: {e}"));
    let start = text.find("\n## 7.").expect("§7 present");
    let end = text[start + 1..].find("\n## 8.").map(|i| start + 1 + i).unwrap_or(text.len());
    text[start..end].to_string()
}

/// The §7 tables: the declared prefixes (rows whose first code span ends in
/// a dot) and the registry rows.
fn doc_ids() -> (BTreeSet<String>, BTreeSet<String>) {
    let (mut prefixes, mut ids) = (BTreeSet::new(), BTreeSet::new());
    for line in section_7().lines() {
        let Some(cell) = line.strip_prefix("| `") else { continue };
        let Some(close) = cell.find('`') else { continue };
        let name = &cell[..close];
        if name.ends_with('.') {
            prefixes.insert(name.to_string());
        } else {
            ids.insert(name.to_string());
        }
    }
    (prefixes, ids)
}

/// The ids §7.1 gives a contract paragraph: a line opening with
/// `` **`id`** ``. Duplicates are a failure — one ABI per id.
fn doc_paragraph_ids() -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for line in section_7().lines() {
        let Some(rest) = line.strip_prefix("**`") else { continue };
        let Some(close) = rest.find("`**") else { continue };
        let id = rest[..close].to_string();
        assert!(ids.insert(id.clone()), "§7.1 has two contract paragraphs for {id}");
    }
    ids
}

#[test]
fn the_registry_table_equals_the_code() {
    let typed = typed_ids();
    let scanned = scanned_ids();
    let (prefixes, doc) = doc_ids();
    assert!(!prefixes.is_empty() && !doc.is_empty(), "§7 tables parsed empty");

    let missing: Vec<_> = typed.difference(&scanned).collect();
    assert!(missing.is_empty(), "typed ids the source scan did not find: {missing:?}");

    let prefix_of = |id: &str| id.split_once('.').map(|(p, _)| format!("{p}.")).unwrap_or_default();
    let (registered, foreign): (BTreeSet<String>, BTreeSet<String>) = scanned.iter().cloned().partition(|id| prefixes.contains(&prefix_of(id)));
    let unexplained: Vec<_> = foreign.iter().filter(|id| !id.starts_with("test.")).collect();
    assert!(unexplained.is_empty(), "leaf ids under a prefix §7 does not declare: {unexplained:?}");

    let only_code: Vec<_> = registered.difference(&doc).collect();
    let only_doc: Vec<_> = doc.difference(&registered).collect();
    assert!(only_code.is_empty() && only_doc.is_empty(), "registry drift — in code but not §7: {only_code:?}; in §7 but not code: {only_doc:?}");
}

#[test]
fn every_registered_id_has_one_contract_paragraph() {
    let (_, table) = doc_ids();
    let paragraphs = doc_paragraph_ids();
    assert!(!paragraphs.is_empty(), "§7.1 contract paragraphs parsed empty");
    let no_contract: Vec<_> = table.difference(&paragraphs).collect();
    let no_row: Vec<_> = paragraphs.difference(&table).collect();
    assert!(
        no_contract.is_empty() && no_row.is_empty(),
        "contract drift — registered without a §7.1 paragraph: {no_contract:?}; \
         a §7.1 paragraph for an unregistered id: {no_row:?}"
    );
}
