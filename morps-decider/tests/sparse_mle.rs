//! **The evaluations over stored entries are the definitions.** The
//! decider evaluates a sparse body's extension, a bit form's and a
//! contraction from the entries the file stores, with replication factored
//! out and eq read off half-width tables; each is held here to the sum its
//! definition is, entry by entry over the whole matrix
//! (`morps_cart::Matrix::entry`) — on bodies with exceptions and on
//! replication paired at blocks that are not the low ones, where a wrong
//! bit placement would hide.

use morps_cart::{AlignedBytes, Artifact, Builder, Repl};
use morps_core::F128;
use morps_decider::{Contraction, SparseColumn, matrix_mle};
use morps_field::eq_table;

/// Deterministic field elements.
fn elems(seed: u128, n: usize) -> Vec<F128> {
    (0..n as u128).map(|i| F128::from_u128((seed ^ (i + 1)).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))).collect()
}

fn parse(b: &Builder) -> AlignedBytes {
    AlignedBytes::from_slice(&b.build())
}

/// Every entry of `m`, row by row, read one at a time
/// (`morps_cart::Matrix::entry`).
fn dense(m: &morps_cart::Matrix<'_>) -> Vec<Vec<F128>> {
    (0..m.num_rows()).map(|r| (0..m.num_cols()).map(|c| m.entry(r, c)).collect()).collect()
}

/// `eq(x)ᵀ M eq(y)` over `M`'s every entry ([`dense`]).
fn dense_table_mle(m: &[Vec<F128>], x: &[F128], y: &[F128]) -> F128 {
    let (ex, ey) = (eq_table(x), eq_table(y));
    let mut acc = F128::ZERO;
    for (row, e) in m.iter().zip(&ex) {
        for (&v, f) in row.iter().zip(&ey) {
            acc += *e * v * *f;
        }
    }
    acc
}

/// `eq(x)ᵀ M eq(y)` by enumerating every entry.
fn dense_mle(m: &morps_cart::Matrix<'_>, x: &[F128], y: &[F128]) -> F128 {
    dense_table_mle(&dense(m), x, y)
}

/// A body of every entry shape: explicit columns and values, a duplicate
/// that adds, a stretch of zero rows, over `rows_local` local row bits.
fn body(b: &mut Builder, rows_local: u32) -> morps_cart::NodeId {
    let n = 1usize << rows_local;
    let q = n / 4;
    let mut rows: Vec<Vec<(u32, F128)>> = vec![Vec::new(); n];
    for (i, v) in elems(7, q).into_iter().enumerate() {
        rows[i] = vec![((i as u32 * 5 + 3) % 8, v), (i as u32, F128::ONE)];
    }
    for row in &mut rows[2 * q..3 * q] {
        *row = vec![(2, F128::from_u128(0xabc)), (2, F128::ONE)];
    }
    for (i, row) in rows.iter_mut().enumerate().skip(3 * q) {
        *row = vec![(7 - (i - 3 * q) as u32, F128::ONE)];
    }
    b.csr(rows_local, &rows)
}

#[test]
fn an_unreplicated_body_is_its_entries() {
    let mut b = Builder::new();
    let rows = b.space("r", &[("lo", 2), ("hi", 3)]).unwrap();
    let cols = b.space("c", &[("x", 3)]).unwrap();
    let bd = body(&mut b, 5);
    b.matrix("m", rows, cols, &[], bd).unwrap();
    let bytes = parse(&b);
    let a = Artifact::parse(&bytes).unwrap();
    let m = a.matrix(0).unwrap();
    for seed in 0..4 {
        let (x, y) = (elems(seed, 5), elems(seed + 100, 3));
        assert_eq!(matrix_mle(&m, &x, &y).unwrap(), dense_mle(&m, &x, &y), "seed {seed}");
    }
}

#[test]
fn replication_at_a_middle_block_is_factored_where_it_sits() {
    // Rows: [a: 2][inst: 2][b: 3]; columns: [c: 1][inst: 2][d: 2]. The
    // instance block is neither side's low block, and the local blocks
    // sit on both sides of it.
    let mut b = Builder::new();
    let rows = b.space("r", &[("a", 2), ("inst", 2), ("b", 3)]).unwrap();
    let cols = b.space("c", &[("c", 1), ("inst", 2), ("d", 2)]).unwrap();
    let bd = body(&mut b, 5);
    b.matrix("m", rows, cols, &[Repl { row_block: 1, col_block: 1 }], bd).unwrap();
    let bytes = parse(&b);
    let a = Artifact::parse(&bytes).unwrap();
    let m = a.matrix(0).unwrap();
    assert_eq!(m.instances(), 4);
    for seed in 0..4 {
        let (x, y) = (elems(seed, 7), elems(seed + 100, 5));
        assert_eq!(matrix_mle(&m, &x, &y).unwrap(), dense_mle(&m, &x, &y), "seed {seed}");
    }
}

#[test]
fn a_bit_form_is_its_definition() {
    // `M_bits~(x, (s, c)) = Σ_k M~(x, (k, c))·Φ~(k, s)`, each factor at a
    // boolean `k` an evaluation of its own.
    let mut b = Builder::new();
    let rows = b.space("r", &[("row", 3)]).unwrap();
    let cols = b.space("c", &[("slot", 7), ("cell", 1)]).unwrap();
    let e = elems(3, 4);
    let c9 = F128::from_u128(9);
    let m_rows: Vec<Vec<(u32, F128)>> = vec![
        vec![(0, e[0]), (5, F128::ONE)],
        vec![(129, e[1]), (45, F128::ONE)],
        vec![(77, e[2]), (85, F128::ONE)],
        vec![(255, e[3]), (125, F128::ONE)],
        vec![(200, c9)],
        vec![(200, c9)],
        vec![(200, c9)],
        vec![(200, c9)],
    ];
    let inner = b.csr(3, &m_rows);
    b.matrix("m", rows, cols, &[], inner).unwrap();
    let frob = b.frob(inner);
    let frob_cols = b.space("sc", &[("slot", 7), ("cell", 1)]).unwrap();
    b.matrix("bits", rows, frob_cols, &[], frob).unwrap();
    let s128 = b.space("slots", &[("k", 7)]).unwrap();
    let phi = b.phi();
    b.matrix("phi", s128, s128, &[], phi).unwrap();
    let bytes = parse(&b);
    let a = Artifact::parse(&bytes).unwrap();
    let (m, phi) = (a.matrix(0).unwrap(), a.matrix_named("phi").unwrap());
    let bit_form = a.matrix_named("bits").unwrap();
    let bits = |k: usize| (0..7).map(|j| if k >> j & 1 == 1 { F128::ONE } else { F128::ZERO }).collect::<Vec<_>>();
    // Each matrix's entries are read once; every factor below is still a
    // whole `eq(x)ᵀ M eq(y)` over them.
    let (dm, dphi) = (dense(&m), dense(&phi));
    assert_eq!((dm.len(), dm[0].len(), dphi.len(), dphi[0].len()), (8, 256, 128, 128));
    for seed in 0..3 {
        let (x, y) = (elems(seed, 3), elems(seed + 50, 8));
        let (s, c) = y.split_at(7);
        let want = (0..128).fold(F128::ZERO, |acc, k| {
            let kc: Vec<F128> = bits(k).into_iter().chain(c.iter().copied()).collect();
            acc + dense_table_mle(&dm, &x, &kc) * dense_table_mle(&dphi, &bits(k), s)
        });
        assert_eq!(matrix_mle(&bit_form, &x, &y).unwrap(), want, "seed {seed}");
    }
}

#[test]
#[allow(clippy::needless_range_loop, reason = "the sums run over index ranges of the two eq tables")]
fn a_contraction_reads_the_stored_entries() {
    // A 2^6-row vector stored in three groups, one of them zero rows, and
    // a contraction over one piece of the low 3 bits (cells 1..7) and a
    // high box of the top 3 bits (cells 1..4 at stride 2).
    let mut b = Builder::new();
    let rows = b.space("r", &[("i", 6)]).unwrap();
    let cols = b.space("c", &[("value", 0)]).unwrap();
    let mut column: Vec<Vec<(u32, F128)>> = vec![Vec::new(); 64];
    for (i, v) in elems(11, 20).into_iter().enumerate() {
        column[i] = vec![(0, v)];
    }
    for (i, v) in elems(12, 20).into_iter().enumerate() {
        column[44 + i] = vec![(0, v), (0, F128::ONE)];
    }
    let body = b.csr(6, &column);
    b.matrix("v", rows, cols, &[], body).unwrap();
    let bytes = parse(&b);
    let a = Artifact::parse(&bytes).unwrap();
    let v = a.matrix(0).unwrap();
    let f = |x: u128| F128::from_u128(x);
    // [cut_lg, n_pieces, piece: bits, offset, n_fields, (lo, extent, lg, stride), high: …]
    let param: Vec<F128> = [3, 1, 3, 0, 1, 1, 7, 3, 1, 3, 0, 1, 1, 4, 2, 2].into_iter().map(f).collect();
    let con = Contraction::decode(&param).unwrap();
    let inputs = elems(5, 5);
    let (low, high) = inputs.split_at(3);
    let (el, eh) = (eq_table(low), eq_table(high));
    let mut want = F128::ZERO;
    for h in 1..4usize {
        for l in 1..7usize {
            want += eh[h] * el[l] * v.entry(((2 * h) << 3 | l) as u64, 0);
        }
    }
    assert_eq!(con.eval_column(&SparseColumn::of(&v).unwrap(), &inputs).unwrap(), want);

    // Boxes with more cells than the vector has entries (64 against 40):
    // the contraction walks the entries against two weight tables instead
    // of looking the cells up — two pieces, so a low cell carries the sum
    // of both pieces' eq.
    let param: Vec<F128> = [3, 2, 3, 0, 1, 0, 8, 3, 1, 3, 0, 1, 2, 6, 3, 1, 3, 0, 1, 0, 8, 3, 1].into_iter().map(f).collect();
    let con = Contraction::decode(&param).unwrap();
    let inputs = elems(9, 6);
    let (low, high) = inputs.split_at(3);
    let (el, eh) = (eq_table(low), eq_table(high));
    let mut want = F128::ZERO;
    for h in 0..8usize {
        for (l, flat) in (0..8usize).map(|l| (l, l)).chain((2..6usize).map(|x| (x, x))) {
            want += eh[h] * el[l] * v.entry((h << 3 | flat) as u64, 0);
        }
    }
    assert_eq!(con.eval_column(&SparseColumn::of(&v).unwrap(), &inputs).unwrap(), want, "the walk over the entries");
}

/// **A contraction's boxes are [`morps_cart::affine::AffineMap`]s**: a
/// zero stride and a box that is not injective are refused as a shape,
/// not read.
#[test]
fn a_contraction_refuses_a_box_that_is_not_a_map() {
    let refused = |what: &str, words: &[u128]| {
        let param: Vec<F128> = words.iter().map(|&x| F128::from_u128(x)).collect();
        assert!(matches!(Contraction::decode(&param), Err(morps_decider::Error::Shape { .. })), "{what} is refused");
    };
    refused("a zero stride", &[3, 1, 3, 0, 1, 1, 7, 3, 1, 3, 0, 1, 1, 4, 2, 0]);
    refused("a box hitting a cell twice", &[3, 1, 3, 0, 1, 1, 7, 3, 1, 3, 0, 2, 0, 2, 1, 1, 0, 2, 1, 1]);
    // Two 40-bit halves: an index no u64 row reaches, refused at decode
    // rather than shifted past the word.
    refused("an index past 64 bits", &[3, 1, 40, 0, 1, 1, 7, 3, 1, 40, 0, 1, 1, 4, 2, 2]);
}
