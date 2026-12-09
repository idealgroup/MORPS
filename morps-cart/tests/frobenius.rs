//! The `Frob` node: `B·(I ⊗ Φ_128)`, against its definition written out over
//! the child and the builtin.

use morps_cart::{Artifact, Builder, Repl};
use morps_field::{F128, dot};

use crate::support::{f, vector, with_file};

/// A file holding `B`, `Φ_128` and `Frob(B)` on `B`'s spaces.
fn file() -> Vec<u8> {
    let mut b = Builder::new();
    let rows = b.space("r", &[("row", 2), ("view", 1)]).unwrap();
    let cols = b.space("c", &[("power", 7), ("cell", 2)]).unwrap();
    let inner = b.csr(3, &[vec![(0, f(3)), (129, F128::ONE)], vec![(1, f(5)), (300, f(9))], vec![], vec![(255, F128::ONE)]]);
    b.matrix("inner", rows, cols, &[], inner).unwrap();
    let phi_r = b.space("phi_r", &[("power", 7)]).unwrap();
    let phi_c = b.space("phi_c", &[("slot", 7)]).unwrap();
    let phi = b.phi();
    b.matrix("phi", phi_r, phi_c, &[], phi).unwrap();
    let bits = b.frob(inner);
    let slot_cols = b.space("slots", &[("slot", 7), ("cell", 2)]).unwrap();
    b.matrix("bits", rows, slot_cols, &[], bits).unwrap();
    b.build()
}

fn with(f: impl FnOnce(&Artifact<'_>)) {
    with_file(&file(), f);
}

/// `E[r, 128c + u] = Σ_k M[r, 128c + k]·Φ[k, u]`.
#[test]
fn the_entries_are_the_definition() {
    with(|a| {
        let (inner, phi, bits) = (a.matrix(0).unwrap(), a.matrix(1).unwrap(), a.matrix(2).unwrap());
        for r in 0..8 {
            for c in [0u64, 1, 5, 129, 300, 511] {
                let (cell, slot) = (c >> 7, c & 127);
                let want = (0..128).fold(F128::ZERO, |acc, k| acc + inner.entry(r, (cell << 7) | k) * phi.entry(k, slot));
                assert_eq!(bits.entry(r, c), want, "({r},{c})");
            }
        }
    });
}

#[test]
fn apply_and_transpose_are_the_definition() {
    with(|a| {
        let (inner, phi, bits) = (a.matrix(0).unwrap(), a.matrix(1).unwrap(), a.matrix(2).unwrap());
        let v = vector(5, bits.num_cols() as usize);
        let mut powers = Vec::with_capacity(v.len());
        for slots in v.chunks(128) {
            powers.extend(phi.apply(slots).unwrap());
        }
        assert_eq!(bits.apply(&v).unwrap(), inner.apply(&powers).unwrap());

        let r = vector(6, bits.num_rows() as usize);
        let inner_t = inner.apply_transpose(&r).unwrap();
        let mut spread = Vec::with_capacity(inner_t.len());
        for cell in inner_t.chunks(128) {
            spread.extend(phi.apply_transpose(cell).unwrap());
        }
        assert_eq!(bits.apply_transpose(&r).unwrap(), spread);
    });
}

/// Its extension is `Σ_k M̃(x, (k, c))·Φ̃(k, s)`, through the file's two
/// `mle_at`s and against the sparse path and the dense one.
#[test]
fn the_mle_is_the_tower_sum_on_a_sparse_and_a_dense_child() {
    with(|a| {
        let (inner, phi, bits) = (a.matrix(0).unwrap(), a.matrix(1).unwrap(), a.matrix(2).unwrap());
        let (x, y) = (vector(11, 3), vector(12, 9));
        let (s, c) = y.split_at(7);
        let want = (0..128u64).fold(F128::ZERO, |acc, k| {
            let bit = |b: u64| if (k >> b) & 1 == 1 { F128::ONE } else { F128::ZERO };
            let kp: Vec<F128> = (0..7).map(bit).collect();
            let col: Vec<F128> = kp.iter().chain(c).copied().collect();
            acc + inner.mle_at(&x, &col).unwrap() * phi.mle_at(&kp, s).unwrap()
        });
        assert_eq!(bits.mle_at(&x, &y).unwrap(), want);
        let dense_rhs = morps_field::eq_table(&y);
        let row = bits.apply_transpose(&morps_field::eq_table(&x)).unwrap();
        assert_eq!(dot(&row, &dense_rhs), want);
    });
}

/// A bit form's hash is a function of its field form's: `Frob` over the
/// same child hashes the same whatever pool it sits in, and moves with the
/// child.
#[test]
fn a_bit_forms_hash_follows_its_field_form() {
    let bits_hash = |seed: u64, pad_first: bool| {
        let mut b = Builder::new();
        if pad_first {
            let r = b.space("padr", &[("x", 1)]).unwrap();
            let c = b.space("padc", &[("x", 1)]).unwrap();
            let id = b.id();
            b.matrix("pad", r, c, &[], id).unwrap();
        }
        let rows = b.space("r", &[("row", 2)]).unwrap();
        let cols = b.space("c", &[("slot", 7)]).unwrap();
        let inner = b.csr(2, &[vec![(seed as u32 & 127, f(3))]]);
        let bits = b.frob(inner);
        b.matrix("bits", rows, cols, &[], bits).unwrap();
        let bytes = morps_cart::AlignedBytes::from_slice(&b.build());
        let a = Artifact::parse(&bytes).unwrap();
        a.matrix_named("bits").unwrap().content_hash()
    };
    assert_eq!(bits_hash(5, false), bits_hash(5, true));
    assert_ne!(bits_hash(5, false), bits_hash(6, false));
}

/// **A file's hashes are its matrices'** ([`morps_cart::canon::content_hashes`]):
/// a `Frob` whose child is another matrix of the file on the same spaces
/// takes that matrix's hash, one whose child is no matrix hashes it, and
/// each is [`morps_cart::Matrix::content_hash`].
#[test]
fn a_files_hashes_are_its_matrices() {
    let alone = {
        let mut b = Builder::new();
        let rows = b.space("r", &[("row", 2)]).unwrap();
        let cols = b.space("c", &[("slot", 7)]).unwrap();
        let inner = b.csr(2, &[vec![(3, f(3))]]);
        let bits = b.frob(inner);
        b.matrix("bits", rows, cols, &[], bits).unwrap();
        b.build()
    };
    for bytes in [file(), alone] {
        with_file(&bytes, |a| {
            let each: Vec<[u8; 32]> = (0..a.matrices.len() as u32).map(|id| a.matrix(id).unwrap().content_hash()).collect();
            assert_eq!(morps_cart::canon::content_hashes(a).unwrap(), each);
        });
    }
    with(|a| {
        let (bits, field) = (a.matrix(2).unwrap(), a.matrix(0).unwrap().content_hash());
        assert_eq!(bits.content_hash_over(&field), Some(bits.content_hash()), "the bit form's child is the file's field form");
        assert_ne!(bits.content_hash_over(&[0; 32]), Some(bits.content_hash()), "and no other");
    });
}

/// A replicated bit form is its field form's replicated expansion.
#[test]
fn replication_of_a_frob_is_the_instance_walk() {
    let mut b = Builder::new();
    let r = b.space("r", &[("rep", 1), ("row", 1)]).unwrap();
    let c = b.space("c", &[("rep", 1), ("slot", 7), ("cell", 1)]).unwrap();
    let inner = b.csr(1, &[vec![(0, f(3)), (129, F128::ONE)]]);
    let bits = b.frob(inner);
    b.matrix("bits", r, c, &[Repl { row_block: 0, col_block: 0 }], bits).unwrap();
    with_file(&b.build(), |a| {
        let m = a.matrix(0).unwrap();
        let v = vector(9, m.num_cols() as usize);
        assert_eq!(m.apply(&v).unwrap(), m.apply_reference(&v).unwrap());
    });
}
