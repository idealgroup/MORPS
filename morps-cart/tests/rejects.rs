//! Every normal-form and group rule, broken one field at a time on a real
//! file: a loader that accepted any of these would read a different matrix.

use morps_cart::format::types::tag;
use morps_cart::{Builder, Error};

use crate::support::{NODE, U32S, WORDS, f, node_err, one, parse_err, patch};

#[test]
fn v4_files_and_unknown_kinds_are_refused() {
    let mut f4 = one(|b| b.id(), 2, 2);
    f4[16 + 4..16 + 6].copy_from_slice(&4u16.to_le_bytes());
    assert_eq!(parse_err(&f4), Error::UnsupportedVersion { major: 4, supported: 5 });
    let mut unknown = one(|b| b.id(), 2, 2);
    patch(&mut unknown, NODE, WORDS, 0, 0, 14);
    assert_eq!(parse_err(&unknown), Error::Reserved { what: "node kind" });
    // Kind 13 (`Affine`) is minor 1's: in a minor-0 file it is refused
    // before its fields are read (`tests/affine.rs` has the rest).
    let mut newer = one(|b| b.id(), 2, 2);
    patch(&mut newer, NODE, WORDS, 0, 0, 13);
    assert_eq!(node_err(&newer), "a node kind newer than the file's minor");
    let mut zero = one(|b| b.id(), 2, 2);
    patch(&mut zero, NODE, WORDS, 0, 0, 0);
    assert_eq!(parse_err(&zero), Error::Reserved { what: "node kind" });
}

#[test]
fn a_sections_padding_must_be_zero() {
    let good = one(|b| b.id(), 2, 2);
    let (start, len) = crate::support::section(&good, tag::STRINGS);
    assert!(!len.is_multiple_of(16), "the string table is padded");
    let mut padded = good.clone();
    padded[(start + len).next_multiple_of(16) - 1] = 1;
    assert_eq!(parse_err(&padded), Error::Reserved { what: "a section's padding" });
}

#[test]
fn a_set_must_be_in_normal_form() {
    let good = || one(|b| b.outer(&[(0, 2), (4, 6)], &[(1, 2)]), 3, 3);
    let mut adjacent = good();
    patch(&mut adjacent, U32S, 1, 2, 0, 2); // (0,2),(2,6)
    assert_eq!(node_err(&adjacent), "ranges not ascending and non-adjacent");
    let mut empty = good();
    patch(&mut empty, U32S, 1, 0, 0, 2); // (2,2),...
    assert_eq!(node_err(&empty), "a range empty or past its group");
    let mut past = good();
    patch(&mut past, U32S, 1, 3, 0, 9);
    assert_eq!(node_err(&past), "a range empty or past its group");
    let mut none = good();
    patch(&mut none, NODE, WORDS, 0, 2, 0);
    assert_eq!(node_err(&none), "an empty set");
}

#[test]
fn a_run_list_must_be_maximal() {
    let good = || one(|b| b.run_list(&[(0, 2, 4), (2, 2, 0)]), 3, 3);
    let mut continuing = good();
    patch(&mut continuing, U32S, 1, 5, 0, 6); // the second run continues the first
    assert_eq!(node_err(&continuing), "a run that continues the one before it");
    let mut overlap = good();
    patch(&mut overlap, U32S, 1, 3, 0, 1);
    assert_eq!(node_err(&overlap), "runs not ascending and disjoint");
    let mut past = good();
    patch(&mut past, U32S, 1, 2, 0, 7);
    assert_eq!(node_err(&past), "a run past its groups");
    let mut empty = good();
    patch(&mut empty, U32S, 1, 1, 0, 0);
    assert_eq!(node_err(&empty), "an empty run");
}

#[test]
fn a_csr_must_be_in_normal_form() {
    let rows = |_: u32| vec![vec![(1u32, F128x::ONE), (2, f(3))], vec![(0, f(5))]];
    let good = || one(|b| b.csr(3, &rows(0)), 3, 3);
    // `U32S`: pairs (row0, start0, row1, start1, final), then the entries,
    // then the exceptions.
    let mut unsorted_rows = good();
    patch(&mut unsorted_rows, U32S, 1, 2, 0, 0);
    assert_eq!(node_err(&unsorted_rows), "rows not ascending");
    let mut unsorted_cols = good();
    patch(&mut unsorted_cols, U32S, 1, 6, 0, 1);
    assert_eq!(node_err(&unsorted_cols), "a row's columns are not ascending");
    let mut col_past = good();
    patch(&mut col_past, U32S, 1, 7, 0, 8);
    assert_eq!(node_err(&col_past), "a column past its group");
    let mut final_start = good();
    patch(&mut final_start, U32S, 1, 4, 0, 9);
    assert_eq!(node_err(&final_start), "the row table's final start is not the entry count");
    let mut exception_past = good();
    patch(&mut exception_past, U32S, 1, 8, 0, 9);
    assert_eq!(node_err(&exception_past), "an exception past the entries");
    let mut one_exception = good();
    patch(&mut one_exception, U32S, 1, 9, 0, 0); // value id 0 is the constant one
    assert_eq!(node_err(&one_exception), "an exception holds the constant zero or one");
}

#[test]
fn the_row_encoding_is_forced() {
    // Two of eight rows: pairs. Force the flag and it is refused.
    let mut wrong_encoding = one(|b| b.csr(3, &[vec![(1, F128x::ONE)], vec![(0, F128x::ONE)]]), 3, 3);
    patch(&mut wrong_encoding, NODE, WORDS, 0, 7, 1);
    assert_eq!(node_err(&wrong_encoding), "the row encoding is not the one the row count forces");
}

#[test]
fn a_rotation_amount_is_below_its_block() {
    let mut big = one(|b| b.rot(0, 3), 3, 3);
    patch(&mut big, NODE, WORDS, 0, 2, 8);
    assert_eq!(node_err(&big), "a rotation amount not below the block's size");
}

#[test]
fn groups_are_checked_top_down() {
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 3)]).unwrap();
    let c = b.space("c", &[("j", 2)]).unwrap();
    let id = b.id();
    assert_eq!(b.matrix("m", r, c, &[], id), Err(Error::BadNode { node: 0, what: "an identity on a group that is not square" }));

    // A shared node with a second, different group.
    let mut b = Builder::new();
    let a2 = b.space("a2", &[("i", 2)]).unwrap();
    let a3 = b.space("a3", &[("i", 3)]).unwrap();
    let id = b.id();
    b.matrix("two", a2, a2, &[], id).unwrap();
    assert_eq!(b.matrix("three", a3, a3, &[], id), Err(Error::BadNode { node: 0, what: "a shared node assigned two different groups" }));

    // Sum children on different groups.
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 2), ("k", 1)]).unwrap();
    let c = b.space("c", &[("j", 1), ("l", 2)]).unwrap();
    let k = b.outer(&[(0, 1)], &[(0, 1)]);
    let kr = b.kron(k, k, 1, 1);
    let s = b.sum(kr, k);
    assert_eq!(
        b.matrix("s", r, c, &[], s),
        Err(Error::BadNode { node: 0, what: "a shared node assigned two different groups" }),
        "a shared node on two groups"
    );
}

#[test]
fn a_relabelling_is_by_a_permutation_like_node() {
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 2)]).unwrap();
    let c = b.space("c", &[("j", 2)]).unwrap();
    let id = b.id();
    let body = b.csr(2, &[]);
    let rel = b.relabel(id, body, 0, 1);
    assert_eq!(b.matrix("m", r, c, &[], rel), Err(Error::BadNode { node: 2, what: "a relabelling by a node that is not permutation-like" }));
}

#[test]
fn a_cycle_is_refused_not_followed() {
    let mut bytes = {
        let mut b = Builder::new();
        let r = b.space("r", &[("i", 2)]).unwrap();
        let id = b.id();
        let sum = b.sum(id, id);
        b.matrix("m", r, r, &[], sum).unwrap();
        b.build()
    };
    // Point the Sum (node 1) at itself.
    patch(&mut bytes, NODE, WORDS, 1, 1, 1);
    assert_eq!(node_err(&bytes), "a node is its own descendant");
}

#[test]
fn a_body_that_expands_without_bound_is_refused() {
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 2)]).unwrap();
    let mut top = b.id();
    for _ in 0..30 {
        top = b.sum(top, top);
    }
    assert!(matches!(b.matrix("bomb", r, r, &[], top), Err(Error::BadNode { what: "a body that expands past the format's bound", .. })));
}

/// A kilobyte of shared `Sum`s must not resolve: the reader would build one
/// tree node per reference.
#[test]
fn a_tiny_file_of_shared_sums_is_refused() {
    for depth in [17, 22, 27] {
        let mut b = Builder::new();
        let r = b.space("r", &[("i", 2)]).unwrap();
        let mut top = b.id();
        for _ in 0..depth {
            top = b.sum(top, top);
        }
        assert!(matches!(b.matrix("bomb", r, r, &[], top), Err(Error::BadNode { what: "a body that expands past the format's bound", .. })));
    }
}

#[test]
fn a_rotation_table_of_one_amount_is_the_constant_rotation() {
    let table = one(|b| b.rot_table(0, &[3]), 4, 4);
    let constant = one(|b| b.rot(0, 3), 4, 4);
    assert_eq!(table, constant, "the builder writes the one encoding");
    // Refused by the loader: two amounts, patched equal.
    let mut b = Builder::new();
    let rows = b.space("r", &[("z", 3), ("t", 1)]).unwrap();
    let cols = b.space("c", &[("z", 3), ("t", 1)]).unwrap();
    let body = b.rot_table(0, &[1, 2]);
    b.matrix("m", rows, cols, &[], body).unwrap();
    let mut file = b.build();
    patch(&mut file, U32S, 1, 1, 0, 1);
    assert_eq!(node_err(&file), "a rotation table of one amount");
}

#[test]
fn a_node_no_matrix_reaches_is_refused() {
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 2)]).unwrap();
    let id = b.id();
    b.matrix("m", r, r, &[], id).unwrap();
    let _stray = b.id();
    assert_eq!(node_err(&b.build()), "a node no matrix reaches");
}

#[test]
fn a_frobenius_expansion_sits_at_a_root() {
    let mut b = Builder::new();
    let r = b.space("r", &[("x", 1), ("i", 2)]).unwrap();
    let c = b.space("c", &[("x", 1), ("slot", 7), ("cell", 1)]).unwrap();
    let inner = b.csr(2, &[]);
    let frob = b.frob(inner);
    let one = b.outer(&[(0, 1)], &[(0, 1)]);
    let kron = b.kron(frob, one, 1, 1);
    assert!(matches!(b.matrix("m", r, c, &[], kron), Err(Error::BadNode { what: "a Frobenius expansion below a matrix's root", .. })));
}

#[test]
fn a_frobenius_child_has_a_power_axis() {
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 2)]).unwrap();
    let c = b.space("c", &[("cell", 2), ("power", 7)]).unwrap();
    let inner = b.csr(2, &[]);
    let frob = b.frob(inner);
    assert_eq!(b.matrix("m", r, c, &[], frob), Err(Error::BadNode { node: frob.0, what: "a Frobenius expansion's column block 0 must be seven bits" }));
}

#[test]
fn a_builtin_is_at_a_defined_width_on_its_groups() {
    // The width field holds 128 (§6.1); the retired 32 and 64, and 16, are
    // refused.
    for w in [16u32, 32, 64] {
        let mut phi = one(|b| b.phi(), 7, 7);
        patch(&mut phi, NODE, WORDS, 0, 1, w);
        assert_eq!(node_err(&phi), "a builtin at a width the format does not define", "Phi at {w}");
        let mut duals = one(|b| b.untwisted_duals(), 7, 7);
        patch(&mut duals, NODE, WORDS, 0, 1, w);
        assert_eq!(node_err(&duals), "a builtin at a width the format does not define", "UntwistedDuals at {w}");
    }
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 4)]).unwrap();
    let phi = b.phi();
    assert_eq!(b.matrix("m", r, r, &[], phi), Err(Error::BadNode { node: 0, what: "a builtin whose groups are not log2 of its width" }));
}

#[test]
fn the_retired_subfield_domains_are_unknown() {
    // Domains 2 and 3 were the subfield cosets of widths 32 and 64; the
    // format keeps them reserved (§6), and a reader refuses them.
    for d in [2u32, 3] {
        let mut ntt = one(|b| b.ntt(2, 4, morps_cart::NttDomain::StandardCoset).unwrap(), 4, 2);
        patch(&mut ntt, NODE, WORDS, 0, 3, d);
        assert_eq!(node_err(&ntt), "an NTT over an unknown evaluation domain", "domain {d}");
    }
}

use morps_field::F128 as F128x;
