//! **The matrix file is the round map's definition.**
//!
//! `cart::keccak_m_artifact` writes Keccak's linear round map as an
//! expression, and every apply the prover runs is the file's. The file is
//! held here to [`map::row_sources`], the definition, entry for entry, and
//! its applies to the dense matrix those entries make. `matrix-catalog.md`
//! §5's differential obligation for this entry is this test.

use expect_test::expect;
use morps_cart::{AlignedBytes, Artifact};
use morps_core::F128;
use morps_core::testing::SplitMix;
use morps_iop::keccak::cart::{KECCAK_M, KECCAK_M_HASH, keccak_m_artifact};
use morps_iop::keccak::layout::{self, BLOCK_CELLS};
use morps_iop::keccak::map;
use morps_iop::keccak::weight::pullback;

/// `(out-cell, in-cell)` for every one of `m`, from the definition.
fn entries() -> std::collections::BTreeSet<(usize, usize)> {
    let mut out = std::collections::BTreeSet::new();
    for y in 0..5 {
        for x in 0..5 {
            for z in 0..64 {
                for b in map::row_sources(x, y, z) {
                    assert!(out.insert((layout::cell(x, y, z), b)), "a duplicate source");
                }
            }
        }
    }
    out
}

#[test]
fn the_file_is_the_definition_entry_for_entry() {
    let bytes = AlignedBytes::from_slice(&keccak_m_artifact().expect("emit"));
    let a = Artifact::parse(&bytes).expect("parse");
    let m = a.matrix_named(KECCAK_M).expect("keccak.m");
    assert_eq!((m.num_rows(), m.num_cols()), (BLOCK_CELLS as u64, BLOCK_CELLS as u64));

    let want = entries();
    assert_eq!(want.len(), 17_600);
    for r in 0..BLOCK_CELLS {
        for c in 0..BLOCK_CELLS {
            assert_eq!(m.entry(r as u64, c as u64) == F128::ONE, want.contains(&(r, c)), "({r}, {c})");
        }
    }

    // The walk and both applies are the same entries.
    let mut walked = std::collections::BTreeSet::new();
    m.walk_local(|r, c, v| {
        assert_eq!(v, F128::ONE);
        walked.insert((r as usize, c as usize));
    })
    .expect("the entries are stored");
    assert_eq!(walked, want);
    for seed in [1u64, 2, 3] {
        let w = SplitMix(seed).point(BLOCK_CELLS);
        let mut forward = vec![F128::ZERO; BLOCK_CELLS];
        let mut back = vec![F128::ZERO; BLOCK_CELLS];
        for &(r, c) in &want {
            forward[r] += w[c];
            back[c] += w[r];
        }
        assert_eq!(m.apply(&w).expect("apply"), forward, "forward, seed {seed}");
        assert_eq!(m.apply_transpose(&w).expect("transpose"), back, "transpose, seed {seed}");
        assert_eq!(pullback(&w), back, "the prover's pullback is the file's");
    }
}

/// The content hash, pinned.
///
/// A recursion statement names this matrix by hash, so the hash is the
/// interface. It moves only when the map does, and the map is a Keccak
/// constant: if this test fails, either the wiring changed or the file
/// encoding did, and both are deliberate acts.
#[test]
fn the_content_hash_is_pinned() {
    let h = morps_cart::content_hash_of(&keccak_m_artifact().expect("emit"), KECCAK_M).expect("keccak.m");
    let hex = morps_field::hex::encode(&h);
    expect!["0b9c3498b5ddfca4d053e8158ed4abf990ec99ada81e473cc73a9f1cbb3a5ff7"].assert_eq(&hex);
    assert_eq!(h, KECCAK_M_HASH, "the named constant is the emitted file's hash");
}

/// The file's size, so a re-encoding that inflates it is visible.
#[test]
fn the_file_stays_small() {
    let n = keccak_m_artifact().expect("emit").len();
    println!("keccak.m artifact: {n} bytes");
    assert!(n < 128 * 1024, "keccak.m grew to {n} bytes");
}
