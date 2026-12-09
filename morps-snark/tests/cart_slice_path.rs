//! **Every matrix the catalog emits, through both operators.**
//!
//! `morps_cart::Matrix::apply` and `apply_transpose` take a slice path on a
//! run of an identity with replication on the low blocks, the shape most of
//! this catalog is. `morps-cart`'s `tests/slice_path.rs` pins that path
//! against the record walk on synthetic bodies covering every branch; this
//! file applies the *real* files, emitted by the functions a decider and a
//! level call, once by `apply` and once by `apply_reference` (the record
//! walk alone), so a recognizer wrong only on a shipped matrix is caught.
//! Sizes are small: the shape, not the size, is on trial.

use morps_cart::{AlignedBytes, Artifact, Matrix};
use morps_core::F128;
use morps_field::testing::Xorshift;
use morps_iop::keccak::cart::keccak_m_artifact;
use morps_iop::keccak::dense::{DenseLayout, dense_gather_artifact_in};
use morps_iop::keccak::sponge::{HashClass, Salt, layout};

fn vector(seed: u64, len: usize) -> Vec<F128> {
    Xorshift::seeded(seed).point(len)
}

/// Both operators against the record walk, on one matrix.
fn agrees(m: &Matrix<'_>, what: &str, seed: u64) {
    let name = m.name().unwrap_or("(unnamed)");

    let v = vector(seed, m.num_cols() as usize);
    assert_eq!(m.apply(&v).expect("apply"), m.apply_reference(&v).expect("the walk"), "apply moved on {what}::{name}");

    let r = vector(seed + 1, m.num_rows() as usize);
    assert_eq!(m.apply_transpose(&r).expect("transpose"), m.apply_transpose_reference(&r).expect("the walk"), "apply_transpose moved on {what}::{name}");
}

/// Every matrix of one emitted file.
fn file_agrees(what: &str, bytes: &[u8]) {
    let aligned = AlignedBytes::from_slice(bytes);
    let a = Artifact::parse(&aligned).unwrap_or_else(|e| panic!("{what} must parse: {e}"));
    assert!(!a.matrices.is_empty(), "{what} emitted nothing to check");
    for id in 0..a.matrices.len() as u32 {
        let m = a.matrix(id).expect("validated");
        // A catalog matrix can be large; these are driven at small parameters
        // on purpose, and this is what says so if one stops being. The bound
        // is a budget, not a property: `selector.*` addresses the whole
        // committed cube, and the fresh-sponge format's block counts push the
        // statement's instance axis up one power of two at every shape (the
        // cap's 61 → 65 blocks round its slot count 64 → 128), so `m = 16`'s
        // selector is 2^22 columns rather than 2^21. It still runs in a tenth
        // of a second.
        assert!(
            m.num_rows() + m.num_cols() <= 1 << 23,
            "{what}[{id}] is {} x {} — pick smaller parameters rather than time it out",
            m.num_rows(),
            m.num_cols()
        );
        agrees(&m, what, 0x0C_A27_u64 + id as u64);
    }
}

/// The unpack matrix that makes `X` virtual, over the bit box.
#[test]
fn the_gather_agrees_with_the_walk() {
    // A node-shaped class (one block) beside a multi-block one, sized in
    // the fresh-sponge convention: `payload_len` is the absorbed bytes,
    // header included, and a block carries 128 of them.
    let cs = vec![
        HashClass { hashes: 6, payload_len: 96, tag: morps_hash::domain::MERKLE_NODE, salt: Salt::Unsalted },
        HashClass { hashes: 3, payload_len: 384, tag: morps_hash::domain::MERKLE_LEAF, salt: Salt::Unsalted },
    ];
    let lay = layout(&cs);

    let dense = DenseLayout::fresh_sponge(&lay);

    // A deployed proof's rate, 1/64, and no encode cap. Plain: a hiding
    // layout of a witness this small has no room for its query padding
    // past the column cube (`docs/beep-opening.md` §3.4), and the box the
    // gather reads is the grid's either way.
    let opts = morps_pcs::SearchOpts { rate0: Some(6), max_encode: None, ..Default::default() };
    let shape = morps_pcs::Shape::<morps_artifact::mode::Plain>::search_for(&dense.witness(0), &opts).expect("a shape for the dense witness");
    let pcs = morps_pcs::PlainPcs::build(&shape.pcs_shape()).expect("the shape builds");
    let bx = morps_iop::keccak::dense::DenseBox::new(&morps_core::cs::Pcs::grid(&pcs));
    file_agrees("x_gather", &dense_gather_artifact_in(&lay, &dense, bx).expect("emit"));
}

/// The round map. The opening's path emits no file: its last matrix,
/// `merkle.child`, is the `Path.Children` tile.
#[test]
fn the_keccak_catalog_agrees_with_the_walk() {
    file_agrees("keccak.m", &keccak_m_artifact().expect("emit"));
}

/// The PCS's own: the commitment's encoder, the lifted identity, and the
/// terminal weight's map.
#[test]
fn the_pcs_catalog_agrees_with_the_walk() {
    file_agrees("encoder", &morps_core::code::encode_matrix_artifact(5, 7).expect("emit"));
    file_agrees("identity", &morps_pcs::testing::identity_artifact(5, 8, 7).expect("emit"));
    file_agrees("untwisted_duals", &morps_artifact::leaf::untwisted_duals_artifact());
}
