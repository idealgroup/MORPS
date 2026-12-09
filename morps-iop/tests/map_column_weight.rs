//! **The round map's streamed face against its dense one.**
//!
//! `morps_sumcheck::linrows`'s streaming backend reads a matrix by column:
//! `column_weight(rows, c)` is column `c` of `mᵀ·rows`, computed from the
//! transpose's structure rather than from a table. For `m` that structure
//! is [`morps_iop::keccak::map::column_readers`], [`row_sources`] inverted in
//! closed form.
//!
//! An inverted index is exactly the kind of derivation that is right in
//! the algebra and wrong in the indices, so it is differential-tested
//! against [`FoldMatrixProver::apply_transpose`] — `weight::pullback`,
//! the independent scatter — on random row weights, in both row-weight
//! forms ([`RowWeight::Dense`] and the √-split), and through the lift the
//! deployed level actually folds.

use morps_core::F128;
use morps_core::testing::SplitMix;
use morps_field::eq_table;
use morps_iop::keccak::layout::{BLOCK_CELLS, STATE_VARS, cell};
use morps_iop::keccak::map::{KeccakMap, column_readers, row_sources};
use morps_sumcheck::eqmat::EqSum;
use morps_sumcheck::matrix::FoldMatrixProver;
use morps_sumcheck::matrix::{ColumnWeight, RowForm, RowWeight, SPLIT_ROWS_MIN, SplitRows};

/// **The inverse index is the index.** Every `(column, row)` incidence
/// [`column_readers`] reports is one [`row_sources`] reports, and the
/// counts match — so neither direction has an entry the other does not.
#[test]
fn column_readers_invert_row_sources() {
    let mut forward: Vec<Vec<usize>> = vec![Vec::new(); BLOCK_CELLS];
    for y in 0..5 {
        for x in 0..5 {
            for z in 0..64 {
                for b in row_sources(x, y, z) {
                    forward[b].push(cell(x, y, z));
                }
            }
        }
    }
    for (c, want) in forward.iter().enumerate() {
        let mut want = want.clone();
        want.sort_unstable();
        match column_readers(c) {
            None => assert!(!morps_iop::keccak::layout::is_live_cell(c) && want.is_empty(), "column {c} claims no readers"),
            Some(got) => {
                let mut got = got.to_vec();
                got.sort_unstable();
                assert_eq!(got, want, "column {c}");
            }
        }
    }
}

/// **The column face is the transpose.** For random row weights held as
/// eq terms, `column_weight` over every column equals
/// `apply_transpose` of the same weight materialized — in both
/// [`RowWeight`] forms, so the √-split's half tables are checked against
/// the same reference as the dense one.
#[test]
fn column_weight_is_apply_transpose() {
    let mut s = SplitMix(0x3E11);
    let m = KeccakMap;
    for n_terms in [1usize, 3] {
        let mut w = EqSum::new();
        for _ in 0..n_terms {
            w.push(s.f128(), s.point(STATE_VARS));
        }
        let table = w.table(STATE_VARS);
        let want = m.apply_transpose(&table);
        // The dense form, and the √-split built by hand at this row
        // count (`STATE_VARS` is under the threshold that picks one).
        let split: Vec<_> = w.terms.iter().map(|(sc, p)| (*sc, eq_table(&p[..STATE_VARS / 2]), eq_table(&p[STATE_VARS / 2..]))).collect();
        let by_hand = |r: usize| -> F128 {
            let (lo, hi) = (r & ((1 << (STATE_VARS / 2)) - 1), r >> (STATE_VARS / 2));
            split.iter().fold(F128::ZERO, |a, (sc, l, h)| a + *sc * l[lo] * h[hi])
        };
        for (r, &t) in table.iter().enumerate() {
            assert_eq!(by_hand(r), t, "the split row weight at row {r}");
        }
        // The form `SplitRows` picks for a `2^12` row space, and the
        // dense table beside it: the columns agree with the transpose
        // through both.
        let picked = SplitRows::of(&w, STATE_VARS);
        assert_eq!(matches!(picked.form, RowForm::Split { .. }), STATE_VARS >= SPLIT_ROWS_MIN, "the form at the threshold");
        assert_eq!(picked.table(), table, "the picked row weight is the materialized one");
        for (c, &wc) in want.iter().enumerate() {
            let dense = m.column_weight(&RowWeight::Dense(&table), c);
            assert_eq!(dense, wc, "column {c}, {n_terms} terms");
            assert_eq!(m.column_weight(&picked.view(), c), wc, "split column {c}");
        }
    }
}

/// **Through the lift the deployed level folds.** `map::lifted_map_lin`
/// places `m` in the low corner of a level's cubes; its columns are the
/// map's inside the block and zero outside, and the whole column vector
/// is the lift's own `apply_transpose` — the shortcut and the full-size
/// formula, as `eqmat`'s lift test pins for the other faces.
#[test]
fn the_lift_places_the_columns() {
    let mut s = SplitMix(0x11F7);
    let dims = (STATE_VARS + 2, STATE_VARS + 3);
    let lift = morps_iop::keccak::map::lifted_map_lin(dims);
    assert_eq!((lift.nu_rows(), lift.nu_cols()), dims);

    let mut w = EqSum::new();
    // One point inside the corner's rows and one with a high coordinate
    // outside it, which selects no row of the block.
    let mut outside = s.point(dims.0);
    outside[dims.0 - 1] = F128::ONE;
    let mut inside = s.point(dims.0);
    for x in &mut inside[STATE_VARS..] {
        *x = F128::ZERO;
    }
    for p in [s.point(dims.0), outside, inside] {
        w.push(s.f128(), p);
    }
    let rows = SplitRows::of(&w, dims.0);
    let want = lift.transpose_eq(&w);
    assert_eq!(want.len(), 1usize << dims.1);
    // The block face across the block's edge.
    for (c0, len) in [(0usize, 1usize << dims.1), (BLOCK_CELLS - 5, 40), (BLOCK_CELLS + 3, 9)] {
        let mut got = vec![F128::ZERO; len];
        lift.column_weight_block(&rows.view(), c0, F128::ONE, &mut got);
        assert_eq!(got, want[c0..c0 + len], "lift block at {c0}");
    }
    for (c, &wc) in want.iter().enumerate() {
        assert_eq!(lift.column_weight(&rows.view(), c), wc, "column {c}");
        if c >= BLOCK_CELLS {
            assert!(wc.is_zero(), "column {c} is outside the map's block");
        }
    }
}
