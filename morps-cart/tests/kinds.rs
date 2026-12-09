//! **Every kind's five operations against a dense reference.** The reference
//! is operation 5 itself, the entry oracle, materialized: apply and transpose
//! against it, the factored transpose against the dense transpose of the
//! materialized eq tensor, the MLE against `eq(x)ᵀ M eq(y)`, and the stored
//! entries (where a kind stores them) against it.

use morps_cart::affine::{Affine, AffineMap, Field};
use morps_cart::{Artifact, Builder, Factored, MatrixId, NodeId, NttDomain, Repl, SpaceId};
use morps_field::eq_table;
use morps_field::testing::Xorshift;
use morps_field::{F128, dot};

use crate::support::{f, vector, with_file};

/// One instance: rows and columns (by block), replication, and its body.
struct Case {
    name: &'static str,
    rows: Vec<u32>,
    cols: Vec<u32>,
    repls: Vec<Repl>,
    build: fn(&mut Builder) -> NodeId,
}

fn build_case(c: &Case) -> Vec<u8> {
    let mut b = Builder::new();
    let r: Vec<(String, u32)> = c.rows.iter().enumerate().map(|(i, &w)| (format!("r{i}"), w)).collect();
    let cs: Vec<(String, u32)> = c.cols.iter().enumerate().map(|(i, &w)| (format!("c{i}"), w)).collect();
    let rr: Vec<(&str, u32)> = r.iter().map(|(n, w)| (n.as_str(), *w)).collect();
    let cc: Vec<(&str, u32)> = cs.iter().map(|(n, w)| (n.as_str(), *w)).collect();
    let rs: SpaceId = b.space("rows", &rr).unwrap();
    let cs: SpaceId = b.space("cols", &cc).unwrap();
    let body = (c.build)(&mut b);
    let _: MatrixId = b.matrix(c.name, rs, cs, &c.repls, body).unwrap();
    b.build()
}

/// `(row, col)` of the materialized matrix.
fn dense_of(m: &morps_cart::Matrix<'_>) -> Vec<Vec<F128>> {
    (0..m.num_rows()).map(|i| (0..m.num_cols()).map(|j| m.entry(i, j)).collect()).collect()
}

/// A random point of `n` coordinates.
fn point(seed: u64, n: usize) -> Vec<F128> {
    Xorshift::seeded(seed).point(n)
}

fn check_case(c: &Case) {
    let bytes = build_case(c);
    // The file is its own normal form: it re-parses and re-hashes.
    with_file(&bytes, |a: &Artifact<'_>| {
        let m = a.matrix_named(c.name).unwrap();
        let (nr, nc) = (m.num_rows() as usize, m.num_cols() as usize);
        let d = dense_of(&m);
        for trial in 0..3u64 {
            let v = vector(100 + trial, nc);
            let want: Vec<F128> = d.iter().map(|row| dot(row, &v)).collect();
            assert_eq!(m.apply(&v).unwrap(), want, "{}: apply", c.name);
            assert_eq!(m.apply_reference(&v).unwrap(), want, "{}: reference apply", c.name);

            let w = vector(200 + trial, nr);
            let mut want_t = vec![F128::ZERO; nc];
            for (row, &x) in d.iter().zip(&w) {
                for (o, &e) in want_t.iter_mut().zip(row) {
                    *o += e * x;
                }
            }
            assert_eq!(m.apply_transpose(&w).unwrap(), want_t, "{}: transpose", c.name);
            assert_eq!(m.apply_transpose_reference(&w).unwrap(), want_t, "{}: reference transpose", c.name);

            let (nu_r, nu_c) = (nr.trailing_zeros() as usize, nc.trailing_zeros() as usize);
            let (x, y) = (point(300 + trial, nu_r), point(400 + trial, nu_c));
            let (eq_x, eq_y) = (eq_table(&x), eq_table(&y));

            // Operation 3, against the dense transpose of the materialized
            // eq(x): the factored input in the finest form.
            let f = Factored::eq(&x, &c.rows);
            let got = m.apply_transpose_factored(&f).unwrap().to_dense();
            assert_eq!(got, m.apply_transpose(&eq_x).unwrap(), "{}: factored transpose", c.name);

            // Operation 4 against eqᵀ M eq.
            let mle = eq_x.iter().zip(&d).fold(F128::ZERO, |a, (&l, row)| a + l * dot(row, &eq_y));
            assert_eq!(m.mle_at(&x, &y).unwrap(), mle, "{}: mle", c.name);

            // ... and the factored default on the same point.
            assert_eq!(m.apply_transpose_factored(&f).unwrap().dot_eq(&y), mle, "{}: factored dot eq", c.name);
        }
        // The stored entries, where a kind stores them, are the matrix's.
        let mut stored = vec![vec![F128::ZERO; m.local_cols() as usize]; m.local_rows() as usize];
        if m.walk_local(|r, c, v| stored[r as usize][c as usize] += v).is_ok() {
            // Instance 0's local indices, placed in the full ones.
            let place = |local: u64, blocks: &[(u32, u32)]| {
                let (mut out, mut at) = (0u64, 0u32);
                for &(off, w) in blocks {
                    out |= ((local >> at) & ((1u64 << w) - 1)) << off;
                    at += w;
                }
                out as usize
            };
            for (i, row) in stored.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    let (fi, fj) = (place(i as u64, m.row_bits().local), place(j as u64, m.col_bits().local));
                    assert_eq!(*v, d[fi][fj], "{}: walk at ({i},{j})", c.name);
                }
            }
        }
    });
}

fn csr_small(b: &mut Builder, rows: u32, n: u32, seed: u64) -> NodeId {
    let mut r = Xorshift::seeded(seed);
    let mut by_row = vec![Vec::new(); 1usize << rows];
    for row in by_row.iter_mut() {
        if r.point(1)[0].lo & 3 == 0 {
            continue;
        }
        for _ in 0..3 {
            let col = (r.point(1)[0].lo % (1u64 << n)) as u32;
            let v = if r.point(1)[0].lo & 1 == 0 { F128::ONE } else { r.point(1)[0] };
            row.push((col, v));
        }
    }
    b.csr(rows, &by_row)
}

/// `offset 3, x ∈ [1, 3) at stride 9, y ∈ [0, 5) at stride 1` into 32
/// rows: a ragged, lower-bounded, non-dyadic map.
fn affine_map() -> Affine {
    Affine::Map(AffineMap::new(5, 3, vec![Field::range(2, 1, 3, 9), Field::new(3, 5, 1)]).unwrap())
}

fn cases() -> Vec<Case> {
    let replicate = || vec![Repl { row_block: 0, col_block: 0 }];
    let w = |v: &[u32]| v.to_vec();
    vec![
        Case { name: "id", rows: w(&[2, 3]), cols: w(&[2, 3]), repls: vec![], build: |b| b.id() },
        Case { name: "outer", rows: w(&[4]), cols: w(&[3]), repls: vec![], build: |b| b.outer(&[(1, 5), (9, 16)], &[(2, 4), (6, 7)]) },
        Case {
            name: "outer.vector",
            rows: w(&[3, 2]),
            cols: w(&[0]),
            repls: vec![],
            build: |b| {
                let lo = b.outer(&[(0, 2), (5, 8)], &[(0, 1)]);
                let hi = b.outer(&[(1, 3)], &[(0, 1)]);
                b.kron(hi, lo, 1, 0)
            },
        },
        Case { name: "runs", rows: w(&[4]), cols: w(&[4]), repls: vec![], build: |b| b.run_list(&[(1, 3, 4), (6, 2, 0), (10, 4, 9)]) },
        Case { name: "runs.aligned", rows: w(&[3]), cols: w(&[5]), repls: vec![], build: |b| b.run_list(&[(0, 4, 8), (4, 2, 20)]) },
        Case { name: "rot.constant", rows: w(&[2, 4]), cols: w(&[2, 4]), repls: vec![], build: |b| b.rot(1, 5) },
        Case { name: "rot.table", rows: w(&[3, 2]), cols: w(&[3, 2]), repls: vec![], build: |b| b.rot_table(0, &[0, 1, 2, 3]) },
        Case { name: "csr.pairs", rows: w(&[5, 2]), cols: w(&[3, 4]), repls: vec![], build: |b| csr_small(b, 7, 7, 11) },
        Case {
            name: "csr.dense_rows",
            rows: w(&[2, 1]),
            cols: w(&[4]),
            repls: vec![],
            build: |b| {
                let rows: Vec<Vec<(u32, F128)>> = (0..8).map(|i| vec![(i, F128::ONE), ((i * 3) % 16, f(i as u64 + 2))]).collect();
                b.csr(3, &rows)
            },
        },
        Case { name: "csr.empty", rows: w(&[3]), cols: w(&[3]), repls: vec![], build: |b| b.csr(3, &[]) },
        Case { name: "ntt", rows: w(&[5]), cols: w(&[3]), repls: vec![], build: |b| b.ntt(3, 5, NttDomain::StandardCoset).unwrap() },
        Case { name: "affine.map", rows: w(&[5]), cols: w(&[2, 3]), repls: vec![], build: |b| b.affine(&affine_map()).unwrap() },
        Case {
            name: "affine.pair.same",
            rows: w(&[5]),
            cols: w(&[5]),
            repls: vec![],
            build: |b| {
                let fields = vec![Field::new(2, 3, 1), Field::range(2, 1, 4, 4)];
                let (x, y) = (AffineMap::new(5, 0, fields.clone()).unwrap(), AffineMap::new(5, 7, fields).unwrap());
                b.affine(&Affine::Pair(x, y)).unwrap()
            },
        },
        Case {
            name: "affine.pair.wide",
            rows: w(&[5]),
            cols: w(&[4]),
            repls: vec![],
            build: |b| {
                let x = AffineMap::new(5, 1, vec![Field::new(2, 3, 1), Field::new(2, 3, 9)]).unwrap();
                let y = AffineMap::new(4, 2, vec![Field::new(2, 3, 4), Field::new(2, 3, 1)]).unwrap();
                b.affine(&Affine::Pair(x, y)).unwrap()
            },
        },
        Case {
            name: "affine.kron",
            rows: w(&[2, 5]),
            cols: w(&[2, 5]),
            repls: vec![],
            build: |b| {
                let (hi, lo) = (b.affine(&affine_map()).unwrap(), b.id());
                b.kron(hi, lo, 1, 1)
            },
        },
        Case { name: "affine.repl", rows: w(&[2, 5]), cols: w(&[2, 5]), repls: replicate(), build: |b| b.affine(&affine_map()).unwrap() },
        Case { name: "phi128", rows: w(&[7]), cols: w(&[7]), repls: vec![], build: |b| b.phi() },
        Case { name: "duals128", rows: w(&[7]), cols: w(&[7]), repls: vec![], build: |b| b.untwisted_duals() },
        Case {
            name: "kron",
            rows: w(&[2, 3]),
            cols: w(&[3, 2]),
            repls: vec![],
            build: |b| {
                let lo = b.run_list(&[(0, 1, 5), (2, 2, 1)]);
                let hi = b.csr(3, &[vec![(0, f(7)), (3, F128::ONE)], vec![], vec![(2, f(2))]]);
                b.kron(hi, lo, 1, 1)
            },
        },
        Case {
            name: "sum",
            rows: w(&[3]),
            cols: w(&[3]),
            repls: vec![],
            build: |b| {
                let i = b.id();
                let c = b.csr(3, &[vec![(4, f(9))], vec![(1, F128::ONE)]]);
                b.sum(i, c)
            },
        },
        Case {
            name: "relabel.runs",
            rows: w(&[2, 3]),
            cols: w(&[5]),
            repls: vec![],
            build: |b| {
                let body = csr_small(b, 5, 5, 21);
                let p = b.run_list(&[(0, 1, 3), (1, 1, 0), (2, 1, 7), (3, 2, 1)]);
                b.relabel(p, body, 1, 1)
            },
        },
        Case {
            name: "relabel.rot",
            rows: w(&[3, 2]),
            cols: w(&[5]),
            repls: vec![],
            build: |b| {
                let body = csr_small(b, 5, 5, 22);
                let p = b.rot(0, 3);
                b.relabel(p, body, 0, 1)
            },
        },
        Case {
            name: "frob.csr",
            rows: w(&[3]),
            cols: w(&[7, 1]),
            repls: vec![],
            build: |b| {
                let inner = b.csr(3, &[vec![(0, f(3)), (129, F128::ONE)], vec![(1, f(5))], vec![], vec![(255, F128::ONE)]]);
                b.frob(inner)
            },
        },
        Case { name: "repl.ntt", rows: w(&[2, 4]), cols: w(&[2, 3]), repls: replicate(), build: |b| b.ntt(3, 4, NttDomain::Subspace).unwrap() },
        Case { name: "repl.runs", rows: w(&[1, 3, 2]), cols: w(&[1, 4]), repls: replicate(), build: |b| b.run_list(&[(0, 3, 2), (8, 4, 7), (16, 2, 0)]) },
        Case {
            name: "repl.high",
            rows: w(&[3, 2]),
            cols: w(&[3, 2]),
            repls: vec![Repl { row_block: 1, col_block: 1 }],
            build: |b| b.run_list(&[(0, 2, 3), (4, 3, 0)]),
        },
        Case {
            // Lowered to runs on the slice path (`Matrix::runs`): a ragged
            // two-field pair and a one-field pair.
            name: "repl.affine.sum",
            rows: w(&[1, 3, 2]),
            cols: w(&[1, 4]),
            repls: replicate(),
            build: |b| {
                let grid = AffineMap::new(5, 0, vec![Field::new(2, 3, 1), Field::new(2, 2, 8)]).unwrap();
                let into = AffineMap::new(4, 0, vec![Field::new(2, 3, 1), Field::new(2, 2, 4)]).unwrap();
                let x = b.affine(&Affine::Pair(grid, into)).unwrap();
                let line = |o: usize, bits: usize| AffineMap::new(bits, o, vec![Field::new(1, 2, 1)]).unwrap();
                let y = b.affine(&Affine::Pair(line(16, 5), line(12, 4))).unwrap();
                b.sum(x, y)
            },
        },
    ]
}

#[test]
fn the_five_operations_agree_with_the_reference_on_every_kind() {
    for c in cases() {
        check_case(&c);
    }
}

/// A composite of the shape keccak.m takes: a relabelling of a relabelling
/// of a sum of Kronecker products, over three blocks.
#[test]
fn a_nested_expression_agrees_with_the_reference() {
    check_case(&Case {
        name: "nested",
        rows: vec![2, 2, 2],
        cols: vec![2, 2, 2],
        repls: vec![],
        build: |b| {
            let live = b.run_list(&[(0, 3, 0), (4, 3, 4)]);
            let iz = b.id();
            let k1 = b.kron(live, iz, 1, 1);
            let c = b.run_list(&[(0, 2, 1), (2, 1, 0)]);
            let rot = b.rot(0, 1);
            let inner = b.kron(c, rot, 1, 1);
            let o = b.outer(&[(0, 3)], &[(0, 3)]);
            let k2 = b.kron(o, inner, 2, 2);
            let s = b.sum(k1, k2);
            let table = b.rot_table(0, &(0..16).map(|t| t % 4).collect::<Vec<_>>());
            let rho = b.relabel(table, s, 0, 3);
            let pi = b.run_list(&[(0, 1, 5), (1, 1, 2), (5, 1, 0)]);
            b.relabel(pi, rho, 1, 2)
        },
    });
}

/// The factored transpose passes untouched blocks through unmaterialized and
/// falls back when a factor straddles a split: both are the dense answer.
#[test]
fn factored_inputs_of_every_partition_are_the_dense_answer() {
    use morps_cart::Factor;
    let bytes = {
        let mut b = Builder::new();
        let r = b.space("r", &[("a", 2), ("b", 3)]).unwrap();
        let c = b.space("c", &[("a", 2), ("b", 3)]).unwrap();
        let lo = b.run_list(&[(0, 2, 1), (3, 1, 0)]);
        let hi = b.csr(3, &[vec![(1, f(3))], vec![], vec![(5, F128::ONE), (0, f(2))]]);
        let m = b.kron(hi, lo, 1, 1);
        b.matrix("m", r, c, &[], m).unwrap();
        b.build()
    };
    with_file(&bytes, |a| {
        let m = a.matrix(0).unwrap();
        let x = point(7, 5);
        let want = m.apply_transpose(&eq_table(&x)).unwrap();
        let pts = [
            // finest
            Factored::eq(&x, &[2, 3]),
            // one table over both blocks: straddles the Kronecker split
            Factored::dense(2, eq_table(&x)),
            // eq low, table high
            Factored(vec![Factor::Eq { blocks: 1, point: x[..2].to_vec() }, Factor::Table { blocks: 1, table: eq_table(&x[2..]) }]),
        ];
        for f in pts {
            assert_eq!(m.apply_transpose_factored(&f).unwrap().to_dense(), want);
        }
    });
}

/// A run's start and column are `u32`s; its group may be wider than 32 bits,
/// so an aligned run's closed form reads their bits past the word.
#[test]
fn an_aligned_run_in_a_group_wider_than_a_word() {
    let mut b = Builder::new();
    let r = b.space("r", &[("i", 40)]).unwrap();
    let c = b.space("c", &[("j", 40)]).unwrap();
    let body = b.run_list(&[(5, 1, 6)]);
    b.matrix("m", r, c, &[], body).unwrap();
    with_file(&b.build(), |a| {
        let m = a.matrix(0).unwrap();
        let (x, y) = (point(1, 40), point(2, 40));
        let bit = |p: &[F128], v: u64| p.iter().enumerate().fold(F128::ONE, |acc, (k, &q)| acc * if (v >> k) & 1 == 1 { q } else { F128::ONE + q });
        assert_eq!(m.mle_at(&x, &y).unwrap(), bit(&x, 5) * bit(&y, 6));
    });
}
