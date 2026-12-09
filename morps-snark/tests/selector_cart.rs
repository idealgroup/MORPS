//! **The selector's fixed structure as CART `Affine` expressions**, proved
//! the same as the hand-written closed forms. Nothing here is read by the
//! prover or the verifier: no level's matrix table names these files.
//!
//! The selector pipeline's verifier evaluates, in closed form, the
//! multilinear extension of three kinds of fixed 0/1 matrix
//! (`morps_iop::keccak::region`): a tile piece's accessor `M[idx(x)][x]` (flat
//! index by local index), split at the block boundary into its in-block
//! half and its instance half (`Accessor::eval`); a lifted tile's pair
//! `M[local(x)][high(x)]` (`Path.Children`, `Accessor::eval_pair`); and the block
//! successor `M[src(x)][dst(x)]`, a sum of one pair per class
//! (`region::shift::successor_eval`). Each is written here as one CART
//! file: an `Affine::Map` node, an `Affine::Pair` node, and a balanced `Sum`
//! of `Affine::Pair` nodes. For every piece of every tile the layouts
//! express, at the deployed fixed points `S` and `S₂`, this checks
//!
//! * **entries**: the file's stored entries (`walk_local`) and its entry
//!   operation are the accessor's cells exactly;
//! * **values**: the file's MLE (`Matrix::mle_at`), the node's
//!   value-generic MLE (`Matrix::mle_in`) and the decider's native
//!   `matrix_mle` equal the closed form, at random points and at the
//!   pipeline's structured ones (the packing point's constants, a lane's
//!   bits, zero coordinates);
//! * **gates**: over [`Traced`] values, with the tape audited
//!   (`morps_core::audit`), the node's MLE costs exactly the closed form's
//!   parent gates, matrix by matrix and in total.
//!
//! The walk both run is one (`morps_cart::affine::eval`): `Accessor::eval`
//! is the node's operation 4 at the accessor's map. Run with
//!
//! ```text
//! cargo test --release -p morps-snark --test all selector_cart:: -- --nocapture
//! ```

use morps_artifact::mode::Pads;
use std::collections::BTreeSet;

use morps_cart::affine::{Affine, AffineMap, Native};
use morps_cart::{AlignedBytes, Artifact, Builder, Matrix, NodeId};
use morps_core::F128;
use morps_core::audit::audit;
use morps_core::mle::packing_point;
use morps_core::sym::ArithOps;
use morps_core::sym::Ring;
use morps_core::testing::SplitMix;
use morps_core::trace::{Trace, Traced};
use morps_iop::keccak::region::Accessor;
use morps_iop::keccak::region::layout::{HashLayout, Side, local_side};
use morps_iop::keccak::region::shift::{successor_eval, successor_pairs};
use morps_snark::recursion::cache;
use morps_snark::recursion::setup::ProverSetup;

/// The fixed-point chain's label (`tests/fixed_point.rs`).
const LABEL: &[u8] = b"morps-chain";

/// The in-block index's width.
const STATE: usize = 12;

/// The packed coordinates a packed-point claim fixes.
const PACK: usize = 7;

/// A point's coordinates: `Some(v)` a constant, `None` a fresh input.
type Spec = Vec<Option<F128>>;

fn free(n: usize) -> Spec {
    vec![None; n]
}

/// The packed claim's local point on an in-block half: the packing point
/// on its low seven coordinates, the rest free.
fn packed(n: usize) -> Spec {
    let beta = packing_point(PACK);
    (0..n).map(|k| if k < PACK { Some(beta[k]) } else { None }).collect()
}

/// The chain's output layer's state point for lane `x` (`output_call`,
/// `StateFold::at_lane`): `z`, `y` free, the three `x` slots the lane's bits.
fn lane(x: usize) -> Spec {
    (0..STATE).map(|i| if (6..9).contains(&i) { Some(F128::from_u128(((x >> (i - 6)) & 1) as u128)) } else { None }).collect()
}

/// Every other coordinate the constant zero.
fn zeros(n: usize) -> Spec {
    (0..n).map(|k| (k % 2 == 0).then_some(F128::ZERO)).collect()
}

/// The `Affine` expression as a one-matrix file over one row block of `r`
/// bits and one column block of `c`.
fn file_of(r: usize, c: usize, emit: impl FnOnce(&mut Builder) -> NodeId) -> Vec<u8> {
    let mut b = Builder::new();
    let rs = b.space("rows", &[("i", r as u32)]).unwrap();
    let cs = b.space("cols", &[("j", c as u32)]).unwrap();
    let root = emit(&mut b);
    b.matrix("m", rs, cs, &[], root).unwrap();
    b.build()
}

/// A balanced `Sum` of `nodes`: the format bounds a body's depth.
fn sum_all(b: &mut Builder, mut v: Vec<NodeId>) -> NodeId {
    while v.len() > 1 {
        v = v.chunks(2).map(|p| if let [x, y] = p { b.sum(*x, *y) } else { p[0] }).collect();
    }
    v[0]
}

/// The accessor's map, as the node holds it.
fn map(a: &Accessor) -> AffineMap {
    (**a).clone()
}

/// Parent gates (`Audit::muls`) of `f` at `(a, b)`, the `None` coordinates
/// inputs drawn from `rng`, and the value.
fn gates(mut rng: SplitMix, a: &Spec, b: &Spec, f: impl FnOnce(&[Traced], &[Traced]) -> Traced) -> (usize, F128) {
    let mut t = Trace::new();
    let mut lift = |s: &Spec, t: &mut Trace| -> Vec<Traced> {
        s.iter()
            .map(|c| match c {
                Some(v) => Traced::from_f128(*v),
                None => t.input(rng.point(1)[0]),
            })
            .collect()
    };
    let (x, y) = (lift(a, &mut t), lift(b, &mut t));
    let out = f(&x, &y);
    let v = out.value();
    t.output(&out);
    (audit(&t.take_tape()).muls, v)
}

/// The same point over the field, `None` from `rng`.
fn concrete(mut rng: SplitMix, a: &Spec, b: &Spec) -> (Vec<F128>, Vec<F128>) {
    let mut lift = |s: &Spec| -> Vec<F128> { s.iter().map(|c| c.unwrap_or_else(|| rng.point(1)[0])).collect() };
    let x = lift(a);
    (x, lift(b))
}

/// One matrix's evidence: its name, the hand and node gates at the
/// pipeline's point, the expression's nodes and bytes (its `NODE` records
/// and `U32S` words), and the whole file's bytes.
struct Row {
    what: String,
    hand: usize,
    node: usize,
    nodes: usize,
    expr: usize,
    bytes: usize,
}

/// The payload bytes of the sections `tags` name.
fn section_bytes(bytes: &[u8], tags: &[&[u8; 4]]) -> usize {
    let (mut off, mut total) = (0usize, 0usize);
    while off + 16 <= bytes.len() {
        let len = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap()) as usize;
        if tags.iter().any(|t| bytes[off..off + 4] == t[..]) {
            total += len;
        }
        off = (off + 16 + len).next_multiple_of(16);
    }
    total
}

/// **The check**: the file's entries are `cells`; its MLE (file, generic,
/// decider) is `hand` at random points and at every spec; and over
/// `Traced` its gates are `hand`'s at every spec. Returns the gates at
/// `specs[0]`, the pipeline's point.
fn check(
    rng: &mut SplitMix,
    what: String,
    bytes: Vec<u8>,
    cells: &BTreeSet<(u64, u64)>,
    hand: &dyn Fn(&[Traced], &[Traced]) -> Traced,
    hand_f: &dyn Fn(&[F128], &[F128]) -> F128,
    specs: &[(Spec, Spec)],
) -> Row {
    let aligned = AlignedBytes::from_slice(&bytes);
    let art = Artifact::parse(&aligned).expect("the expression's file loads");
    let m: Matrix<'_> = art.matrix_named("m").expect("the matrix");
    let (r, c) = (m.num_rows().trailing_zeros() as usize, m.num_cols().trailing_zeros() as usize);

    // Entries: every stored one is a cell, once, and every cell is stored.
    let mut got = BTreeSet::new();
    m.walk_local(|i, j, v| {
        assert_eq!(v, F128::ONE, "{what}: a 0/1 matrix");
        assert!(got.insert((i, j)), "{what}: ({i}, {j}) stored twice");
    })
    .unwrap();
    assert_eq!(&got, cells, "{what}: the file's entries are the accessor's cells");
    // The entry operation: one at a sample of cells, zero at a sample of
    // index pairs that are not cells.
    for &(i, j) in cells.iter().step_by(cells.len().div_ceil(48).max(1)) {
        assert_eq!(m.entry(i, j), F128::ONE, "{what}: entry ({i}, {j})");
    }
    for _ in 0..48 {
        let (i, j) = (rng.word() % m.num_rows(), rng.word() % m.num_cols());
        let want = if cells.contains(&(i, j)) { F128::ONE } else { F128::ZERO };
        assert_eq!(m.entry(i, j), want, "{what}: entry ({i}, {j})");
    }

    // Values and gates.
    let mut at_pipe = (0, 0);
    let random = (free(r), free(c));
    for (k, (a, b)) in specs.iter().chain(std::iter::once(&random)).enumerate() {
        for trial in 0..2u64 {
            let seed = SplitMix(rng.word() ^ trial);
            let (x, y) = concrete(seed.clone(), a, b);
            let want = hand_f(&x, &y);
            assert_eq!(m.mle_at(&x, &y).unwrap(), want, "{what}: the file's MLE is the closed form at spec {k}");
            assert_eq!(m.mle_in(&Native, &x, &y).unwrap(), want, "{what}: the generic MLE at spec {k}");
            assert_eq!(morps_decider::matrix_mle(&m, &x, &y).unwrap(), want, "{what}: the decider at spec {k}");
            let (gh, vh) = gates(seed.clone(), a, b, hand);
            let (gn, vn) = gates(seed, a, b, |x, y| m.mle_in(&ArithOps, x, y).unwrap());
            assert_eq!((vh, vn), (want, want), "{what}: the traced runs' values at spec {k}");
            assert_eq!(gn, gh, "{what}: the node's parent gates are the closed form's at spec {k}");
            if k == 0 {
                at_pipe = (gh, gn);
            }
        }
    }
    let expr = section_bytes(&bytes, &[b"NODE", b"U32S"]);
    Row { what, hand: at_pipe.0, node: at_pipe.1, nodes: node_count(&m), expr, bytes: bytes.len() }
}

/// The body's node count, from its expression text: one per clause.
fn node_count(m: &Matrix<'_>) -> usize {
    let d = m.describe();
    d.matches("Affine::").count() + d.matches("Sum(").count()
}

/// The deployed layouts: `S`'s and `S₂`'s, from their artifacts and CART
/// files (keygen's cache, `cache::keygen`).
fn layouts() -> Vec<(&'static str, HashLayout)> {
    let s =
        ProverSetup::<1>::from_key(&cache::keygen::<1, Pads>(LABEL, Default::default()).0, LABEL).expect("S's setup").case().lowered.hashes.as_ref().clone();
    let s2 =
        ProverSetup::<2>::from_key(&cache::keygen::<2, Pads>(LABEL, Default::default()).0, LABEL).expect("S₂'s setup").case().lowered.hashes.as_ref().clone();
    vec![("S", s), ("S2", s2)]
}

/// `(flat, local)` cells of an accessor as `(row, col)`.
fn map_cells(a: &Accessor) -> BTreeSet<(u64, u64)> {
    a.cells().map(|(l, f)| (f as u64, l as u64)).collect()
}

/// A pair's cells, `(idx_a, idx_b)` over the shared box.
fn pair_cells(a: &Accessor, b: &Accessor) -> BTreeSet<(u64, u64)> {
    a.cells()
        .zip(b.cells())
        .map(|((la, x), (lb, y))| {
            assert_eq!(la, lb, "one box");
            (x as u64, y as u64)
        })
        .collect()
}

/// One accessor as an `Affine::Map` file, checked against `Accessor::eval`.
fn map_row(rng: &mut SplitMix, what: String, a: &Accessor, pipe: (Spec, Spec)) -> Row {
    let (r, c) = (a.bits, a.local_bits());
    let bytes = file_of(r, c, |b| b.affine(&Affine::Map(map(a))).unwrap());
    let mut specs = vec![pipe, (zeros(r), zeros(c))];
    if r == STATE {
        // The output layer's five lanes, each a structured state point.
        let rho = specs[0].1.clone();
        specs.extend((1..5).map(|x| (lane(x), rho.clone())));
    }
    check(rng, what, bytes, &map_cells(a), &|x, y| a.eval(y, x), &|x, y| a.eval(y, x), &specs)
}

/// **Every selector matrix at `S` and `S₂`** as an `Affine` expression:
/// entries, values and parent gates equal to the hand-written closed form,
/// matrix by matrix; the totals printed.
#[test]
fn the_selector_structure_is_the_affine_expressions() {
    for (name, l) in layouts() {
        let mut rng = SplitMix(0xCA27 ^ l.bits as u64);
        let nu = l.lay.nu;
        let mut rows = Vec::new();
        for region in l.ids() {
            if !l.expressible(region) {
                continue;
            }
            let lift = l.lift(region).unwrap();
            let mut highs: Vec<Accessor> = Vec::new();
            for (i, p) in l.pieces(region).unwrap().iter().enumerate() {
                let (lo, hi) = p.split(STATE).unwrap();
                // The in-block half: at the pipeline's point the claim's
                // low seven coordinates are the packing point (a packed
                // tile) and, on Hashes, the state point's x slots are a
                // lane's bits (`output_call`); on Preimages the split's
                // state point is free (`weight_call`).
                let rho = if l.spec(region).bit_granular { free(lo.local_bits()) } else { packed(lo.local_bits()) };
                let state = match l.spec(region).side {
                    Side::Hashes => lane(0),
                    Side::Preimages => free(STATE),
                };
                rows.push(map_row(&mut rng, format!("{} p{i} in-block", l.spec(region).name), &lo, (state, rho)));
                if highs.contains(&hi) {
                    continue;
                }
                highs.push(hi.clone());
                if lift == 0 {
                    let pipe = (free(hi.bits), free(hi.local_bits()));
                    rows.push(map_row(&mut rng, format!("{} p{i} instance", l.spec(region).name), &hi, pipe));
                } else {
                    // The lifted pair: rows the lifted local index (the
                    // claim's point), columns the instance (the landing).
                    let (_, local) = local_side(p, lift).unwrap().split(lo.local_bits()).unwrap();
                    let (r, c) = (local.bits, hi.bits);
                    let bytes = file_of(r, c, |b| b.affine(&Affine::Pair(map(&local), map(&hi))).unwrap());
                    let specs = [(free(r), free(c)), (zeros(r), zeros(c))];
                    let what = format!("{} p{i} lifted pair", l.spec(region).name);
                    rows.push(check(
                        &mut rng,
                        what,
                        bytes,
                        &pair_cells(&local, &hi),
                        &|x, y| local.eval_pair(&hi, x, y),
                        &|x, y| local.eval_pair(&hi, x, y),
                        &specs,
                    ));
                }
            }
        }

        // The successor: one `Affine::Pair` a class, summed; rows the
        // source (`r_m`), columns the target (`r`).
        let pairs = successor_pairs(&l);
        let mut cells = BTreeSet::new();
        for (s, d) in &pairs {
            for e in pair_cells(s, d) {
                assert!(cells.insert(e), "the classes' cells are disjoint");
            }
        }
        let bytes = file_of(nu, nu, |b| {
            let nodes = pairs.iter().map(|(s, d)| b.affine(&Affine::Pair(map(s), map(d))).unwrap()).collect();
            sum_all(b, nodes)
        });
        let specs = [(free(nu), free(nu)), (zeros(nu), zeros(nu))];
        let what = format!("successor ({} classes)", pairs.len());
        rows.push(check(&mut rng, what, bytes, &cells, &|x, y| successor_eval(&l, y, x), &|x, y| successor_eval(&l, y, x), &specs));

        println!("\n=== {name}: parent gates of one MLE evaluation at the pipeline's point");
        println!("{:<34} {:>6} {:>6} {:>6} {:>7} {:>7}", "matrix", "hand", "node", "nodes", "expr B", "file B");
        for r in &rows {
            println!("{:<34} {:>6} {:>6} {:>6} {:>7} {:>7}", r.what, r.hand, r.node, r.nodes, r.expr, r.bytes);
        }
        let total = |f: fn(&Row) -> usize| rows.iter().map(f).sum::<usize>();
        let t = (total(|r| r.hand), total(|r| r.node), total(|r| r.nodes), total(|r| r.expr), total(|r| r.bytes));
        println!("{:<34} {:>6} {:>6} {:>6} {:>7} {:>7}", "TOTAL", t.0, t.1, t.2, t.3, t.4);
        assert_eq!(total(|r| r.node), total(|r| r.hand), "{name}: the totals");
    }
}
