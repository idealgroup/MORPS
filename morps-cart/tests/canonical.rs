//! Canonical form (§5.1): what the content hash is a function of.

use expect_test::expect;
use morps_cart::{Artifact, Builder, CANON_VERSION, HASH_DOMAIN, NttDomain, Repl};
use morps_field::F128;

use crate::support::f;

fn hash_of(bytes: &[u8]) -> [u8; 32] {
    let aligned = morps_cart::AlignedBytes::from_slice(bytes);
    let a = Artifact::parse(&aligned).unwrap();
    a.matrix(0).unwrap().content_hash()
}

use morps_field::hex::encode as hex;

fn square(build: impl FnOnce(&mut Builder) -> morps_cart::NodeId, width: u32) -> Vec<u8> {
    let mut b = Builder::new();
    let r = b.space("rows", &[("i", width)]).unwrap();
    let c = b.space("cols", &[("j", width)]).unwrap();
    let body = build(&mut b);
    b.matrix("m", r, c, &[], body).unwrap();
    b.build()
}

/// The pool positions, the names and unrelated matrices are not in the hash.
#[test]
fn a_matrix_hashes_the_same_wherever_it_sits() {
    let plain = square(|b| b.run_list(&[(1, 3, 2)]), 4);
    let elsewhere = {
        let mut b = Builder::new();
        let pr = b.space("pad", &[("p", 2)]).unwrap();
        let id = b.id();
        b.matrix("pad", pr, pr, &[], id).unwrap();
        let r = b.space("other", &[("x", 4)]).unwrap();
        let c = b.space("names", &[("y", 4)]).unwrap();
        let body = b.run_list(&[(1, 3, 2)]);
        b.matrix("renamed", r, c, &[], body).unwrap();
        let bytes = morps_cart::AlignedBytes::from_slice(&b.build());
        let a = Artifact::parse(&bytes).unwrap();
        a.matrix_named("renamed").unwrap().content_hash()
    };
    assert_eq!(hash_of(&plain), elsewhere);
}

/// A terminal's hash is a function of its map: the builder's normal form
/// makes the writer's order, a duplicate that adds, a zero that drops and
/// a run cut in two all one file.
#[test]
fn normal_forms_identify_a_map_across_its_writers() {
    let base = hash_of(&square(|b| b.csr(3, &[vec![(0, f(3)), (2, F128::ONE)], vec![], vec![(1, f(5))]]), 3));
    let shuffled = hash_of(&square(|b| b.csr(3, &[vec![(2, F128::ONE), (0, f(3))], vec![(7, F128::ZERO)], vec![(1, f(4)), (1, f(1))]]), 3));
    assert_eq!(base, shuffled);

    let a = hash_of(&square(|b| b.run_list(&[(0, 4, 8)]), 4));
    let cut = hash_of(&square(|b| b.run_list(&[(2, 2, 10), (0, 2, 8)]), 4));
    assert_eq!(a, cut);

    let s = hash_of(&square(|b| b.outer(&[(0, 4)], &[(1, 2)]), 3));
    let t = hash_of(&square(|b| b.outer(&[(2, 4), (0, 2)], &[(1, 2)]), 3));
    assert_eq!(s, t);
}

/// `A + B` and `B + A` are one node; other splittings of the map are not
/// (the catalog pins the expression, `docs/matrix-catalog.md`).
#[test]
fn a_sum_hashes_its_operands_as_a_set() {
    let a_b = hash_of(&square(
        |b| {
            let x = b.outer(&[(0, 1)], &[(0, 1)]);
            let y = b.outer(&[(2, 3)], &[(2, 3)]);
            b.sum(x, y)
        },
        2,
    ));
    let b_a = hash_of(&square(
        |b| {
            let x = b.outer(&[(0, 1)], &[(0, 1)]);
            let y = b.outer(&[(2, 3)], &[(2, 3)]);
            b.sum(y, x)
        },
        2,
    ));
    assert_eq!(a_b, b_a);
    let csr = hash_of(&square(|b| b.csr(2, &[vec![(0, F128::ONE)], vec![], vec![(2, F128::ONE)]]), 2));
    assert_ne!(a_b, csr, "two kinds, one map, two hashes");
}

/// The replication pairs are a set in the hash, as the row and column
/// widths and pairs are structure.
#[test]
fn the_replication_pairs_are_a_sorted_set() {
    let of = |repls: &[Repl]| {
        let mut b = Builder::new();
        let r = b.space("r", &[("a", 1), ("b", 1), ("c", 2)]).unwrap();
        let c = b.space("c", &[("a", 1), ("b", 1), ("c", 2)]).unwrap();
        let body = b.run_list(&[(0, 1, 2)]);
        b.matrix("m", r, c, repls, body).unwrap();
        hash_of(&b.build())
    };
    let (ab, ba) = (
        of(&[Repl { row_block: 0, col_block: 0 }, Repl { row_block: 1, col_block: 1 }]),
        of(&[Repl { row_block: 1, col_block: 1 }, Repl { row_block: 0, col_block: 0 }]),
    );
    assert_eq!(ab, ba);
}

/// The version and domain the encoding is under, and the pin the writer owes
/// the catalog: `pcs.encode`'s and the `Ntt` kind's encoding bytes.
#[test]
fn the_canonical_bytes_are_pinned() {
    assert_eq!(CANON_VERSION, 2);
    assert_eq!(HASH_DOMAIN, b"CART/matrix/v5\0");
    let mut b = Builder::new();
    let r = b.space("code", &[("position", 3)]).unwrap();
    let c = b.space("msg", &[("coefficient", 2)]).unwrap();
    let ntt = b.ntt(2, 3, NttDomain::StandardCoset).unwrap();
    b.matrix("m", r, c, &[], ntt).unwrap();
    let bytes = morps_cart::AlignedBytes::from_slice(&b.build());
    let a = Artifact::parse(&bytes).unwrap();
    let m = a.matrix(0).unwrap();
    let c = m.canonical_bytes();
    assert_eq!(
        c,
        [
            &[2u8][..],
            &1u32.to_le_bytes(),
            &3u32.to_le_bytes(),
            &1u32.to_le_bytes(),
            &2u32.to_le_bytes(),
            &0u32.to_le_bytes(),
            &[0x01],
            &2u32.to_le_bytes(),
            &3u32.to_le_bytes(),
            &0u32.to_le_bytes(),
        ]
        .concat()
    );
    expect!["cbdc1f7aa9e82e026686e047e7a7acae1facfe9c5bc5275e5d76d92527be364a"].assert_eq(&hex(&m.content_hash()));
}
