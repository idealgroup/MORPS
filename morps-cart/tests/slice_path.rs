//! The slice path a run list takes under low-block replication and the
//! instance walk are the same matrix, on both directions and on shapes the
//! path does not take.

use morps_cart::affine::{Affine, AffineMap, Field};
use morps_cart::{Builder, Factored, NodeId, Repl};

use crate::support::{vector, with_file};

/// Rows `(cell, row)`, columns `(cell, col)`, replication on `(0, 0)`.
fn low(runs: &[(u32, u32, u32)]) -> Vec<u8> {
    let mut b = Builder::new();
    let r = b.space("r", &[("cell", 3), ("row", 4)]).unwrap();
    let c = b.space("c", &[("cell", 3), ("col", 5)]).unwrap();
    let body = b.run_list(runs);
    b.matrix("m", r, c, &[Repl { row_block: 0, col_block: 0 }], body).unwrap();
    b.build()
}

#[test]
fn the_slice_path_is_the_instance_walk() {
    for runs in [vec![(0, 4, 1), (4, 3, 12), (9, 7, 20)], vec![(1, 1, 31), (2, 1, 31), (15, 1, 0)], vec![(0, 16, 16)], vec![]] {
        let bytes = low(&runs);
        with_file(&bytes, |a| {
            let m = a.matrix(0).unwrap();
            let v = vector(1, m.num_cols() as usize);
            assert_eq!(m.apply(&v).unwrap(), m.apply_reference(&v).unwrap());
            let r = vector(2, m.num_rows() as usize);
            assert_eq!(m.apply_transpose(&r).unwrap(), m.apply_transpose_reference(&r).unwrap());
        });
    }
}

/// Columns may be read twice: the transpose adds, on the slice path and on
/// the walk.
#[test]
fn a_column_read_twice_adds() {
    let bytes = low(&[(0, 2, 3), (5, 2, 3)]);
    with_file(&bytes, |a| {
        let m = a.matrix(0).unwrap();
        let r = vector(3, m.num_rows() as usize);
        let t = m.apply_transpose(&r).unwrap();
        // Column 3 of instance 0 is read by local rows 0 and 5.
        assert_eq!(t[3 << 3], r[0] + r[5 << 3]);
    });
}

/// `runs` as one `Affine::Pair` per piece on [`low`]'s spaces, a `Sum`
/// of them: a piece `(row0, n, col0)` is the line `x ↦ (row0 + x, col0 + x)`
/// over `[0, n)`.
fn low_affine(pieces: &[(u32, u32, u32)]) -> Vec<u8> {
    let mut b = Builder::new();
    let r = b.space("r", &[("cell", 3), ("row", 4)]).unwrap();
    let c = b.space("c", &[("cell", 3), ("col", 5)]).unwrap();
    let line = |bits: usize, o: u32, n: u32| {
        AffineMap::new(bits, o as usize, vec![Field::new(n.next_power_of_two().trailing_zeros() as usize, n as usize, 1)]).unwrap()
    };
    let nodes: Vec<NodeId> = pieces.iter().map(|&(r0, n, c0)| b.affine(&Affine::Pair(line(4, r0, n), line(5, c0, n))).unwrap()).collect();
    let body = nodes.into_iter().reduce(|x, y| b.sum(x, y)).unwrap();
    b.matrix("m", r, c, &[Repl { row_block: 0, col_block: 0 }], body).unwrap();
    b.build()
}

/// **An all-`Affine` body lowers to the run list it equals**: pieces cut
/// inside a run come back as the maximal run, and every operation on the
/// lowered body is the `RunList` file's and the instance walk's. A `Sum`
/// with a row hit twice is no run list: it keeps the walk, and agrees.
#[test]
fn an_affine_body_lowers_to_its_maximal_runs() {
    let runs = [(0, 4, 1), (4, 3, 12), (9, 7, 20)];
    let cut = [(0, 2, 1), (2, 2, 3), (4, 3, 12), (9, 3, 20), (12, 4, 23)];
    let (old, new) = (low(&runs), low_affine(&cut));
    with_file(&old, |a| {
        with_file(&new, |b| {
            let (o, m) = (a.matrix(0).unwrap(), b.matrix(0).unwrap());
            assert_eq!(m.runs(), o.runs(), "the lowered runs are the RunList's");
            assert_eq!(m.runs().unwrap().len(), runs.len(), "maximal");
            let v = vector(4, m.num_cols() as usize);
            assert_eq!(m.apply(&v).unwrap(), o.apply(&v).unwrap());
            assert_eq!(m.apply(&v).unwrap(), m.apply_reference(&v).unwrap());
            let r = vector(5, m.num_rows() as usize);
            assert_eq!(m.apply_transpose(&r).unwrap(), o.apply_transpose(&r).unwrap());
            assert_eq!(m.apply_transpose(&r).unwrap(), m.apply_transpose_reference(&r).unwrap());
            let x = vector(6, 7);
            let f = Factored::eq(&x, &[3, 4]);
            assert_eq!(m.apply_transpose_factored(&f).unwrap().to_dense(), o.apply_transpose_factored(&f).unwrap().to_dense());
            let y = vector(7, 8);
            assert_eq!(m.mle_at(&x, &y).unwrap(), o.mle_at(&x, &y).unwrap());
        })
    });
    let twice = low_affine(&[(0, 4, 1), (2, 1, 9)]);
    with_file(&twice, |a| {
        let m = a.matrix(0).unwrap();
        assert_eq!(m.runs(), None, "two entries in local row 2");
        let v = vector(8, m.num_cols() as usize);
        assert_eq!(m.apply(&v).unwrap(), m.apply_reference(&v).unwrap());
        let r = vector(9, m.num_rows() as usize);
        assert_eq!(m.apply_transpose(&r).unwrap(), m.apply_transpose_reference(&r).unwrap());
    });
}
