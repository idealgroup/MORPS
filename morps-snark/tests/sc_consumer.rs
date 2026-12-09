//! **The SC consumer on the deployed child** (`docs/recursion.md`
//! §3): the child verifier's gate zerocheck, the `ũ` stream and the
//! vector riders on the same rounds, and the short sumcheck with the `ũ`
//! term (`morps_snark::recursion::sc`), run over the deployed workload's child —
//! its compiled tape extracted in its padded meaning, decided and placed on
//! its transcript, its witness filled from its own proof — against the
//! workload's own tiles.
//!
//! These tests run the consumer on its own, outside a level, so they
//! check its claims against the child's objects directly: the row of the
//! views matrix against the child's `Aux`, the point of `R` against the
//! matrix, the tile claims against the tables, a rider on
//! `V` against `V`, and the committed block against the child's witness
//! (`docs/recursion.md` §3.2). Outside a level nothing
//! commits the block, so the deciding domain is handed its values and the
//! run's claim on it is checked against them, as the level's opening
//! would.

use std::sync::OnceLock;

use morps_core::channel::{Prover, Verifier};
use morps_core::claim::MapVal;
use morps_core::claim::MatClaim;
use morps_core::claim::coords_in_host_order;
use morps_core::leaf::Role;
use morps_core::sym::{Fixed, Native, Plain, Ring};
use morps_core::testing::SplitMix;
use morps_core::trace::{Trace, Traced};
use morps_core::{F128, VerifyError};
use morps_snark::recursion::sc::{self, ScChildren, ScPoint, ScTables};
use morps_snark::wiring::padded::{AppRows, Block, Col, Views};
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::fold::{Rider, RiderIn, in_host_order};
use morps_sumcheck::matrix::{FoldMatrixProver, FrobeniusExpanded};
// Both sides run under the workload's key, which its child absorbed and
// its zero rows tie to the key its parent supplies
// (`docs/recursion.md` §7.2).
use morps_core::channel::{key_elements, public_elems, state_elements};
use morps_core::transcript::Keyed;
use morps_iop::keccak::region::layout::TileId;
use morps_iop::keccak::region::tables::HashTables;
use morps_snark::recursion::consumer::{Sc, ScChecked, ScChecking, ScProving};

const LABEL: &[u8] = b"morps-sc-consumer";

use crate::workload::deployed as workload;

/// The workload's tables, the consumer over the child, and `R`.
struct Case {
    tables: HashTables,
    sc: Sc,
    views: Views,
    rest: Views,
}

fn case() -> &'static Case {
    static C: OnceLock<Case> = OnceLock::new();
    C.get_or_init(|| {
        let w = workload();
        let (inputs, _) = morps_iop::keccak::sponge::witness_states(&w.layout.lay, &w.absorbed);
        let tables = HashTables::new(w.layout.clone(), morps_iop::keccak::witness::Permuted::new(&inputs));
        let row = Sc::row_map(&w.children[0].plan, &w.layout, 0).expect("the child's row map");
        let sc = Sc::of(&w.layout, 0, &Default::default(), &w.children[0].plan, row).expect("the consumer");
        let c = &w.children[0];
        let [views, rest] = morps_snark::recursion::honest::views(&c.artifact, &c.plan, &sc.shape.rest, &AppRows::default()).expect("V and R");
        Case { tables, sc, views, rest }
    })
}

/// **The SC file reads back as the deployed child's `V` and `R`**
/// (`docs/setup-phase.md` §3.1).
#[test]
fn the_sc_file_reads_back_as_the_extraction() {
    let w = workload();
    let c = &w.children[0];
    let sc = morps_snark::recursion::case::deployed_sc_over(
        &w.layout,
        0,
        &Default::default(),
        (&c.artifact, &c.plan),
        c.files.system.as_ref().expect("level.system"),
    )
    .expect("the consumer");
    let Case { views, rest, .. } = case();
    crate::sc_file::agrees(&sc.mats, views, rest, 0x5CF1);
}

/// `Σ_i eq(r, i)·v[i]`, `r` LSB-first, `v` zero past its end: the SC
/// tests' reference MLE.
pub(crate) fn mle(v: &[F128], r: &[F128]) -> F128 {
    morps_field::eq_table(r).iter().zip(v).fold(F128::ZERO, |a, (e, x)| a + *e * *x)
}

/// `R_bits`' leaf, under a stand-in digest.
fn rest_leaf<'a>(bits: &'a FrobeniusExpanded<'a>) -> MatrixMleLeaf<'a> {
    MatrixMleLeaf { matrix: bits, digest: [0x5C; 32] }
}

/// The tiles the prover reads.
fn tables() -> (Vec<u64>, Vec<u64>) {
    let c = case();
    let words = |r: TileId| c.tables.bits(r).expect("an SC tile").into_words();
    (words(c.tables.layout.groups[0].reads.duplex_msgs), words(c.tables.layout.groups[0].reads.duplex_challenges))
}

/// The accumulator pair the prover reads: `SC.Accs` and `SC.Digests`.
fn link() -> [Vec<u64>; 2] {
    let c = case();
    let r = &c.tables.layout.groups[0].reads;
    [r.duplex_accs, r.duplex_digests].map(|t| c.tables.bits(t).expect("an SC tile").into_words())
}

/// **The child's interpreter run again over `z`'s inputs**: its inputs,
/// flag and calls' outputs read off `z`, its node values evaluated again
/// (a linear map's outputs from its arguments) and gathered
/// ([`morps_snark::wiring::padded::Plan::gathered`]), its `Msg` block kept:
/// a witness whose inputs moved, carried through.
fn refill(z: &mut [F128]) {
    use morps_core::trace::{Arg, Node};
    let child = &workload().children[0];
    let (plan, tape) = (&child.plan, &child.artifact.tape);
    let w = &plan.widths;
    let cell = |c: Col| z[w.at(c) as usize];
    let mut atoms = child.run().atoms.clone();
    for (c, call) in plan.calls.iter().enumerate().filter(|(_, c)| !c.outs.is_empty()) {
        atoms.leaves[c] = call.outs.iter().map(|&o| cell(o)).collect();
    }
    let inputs: Vec<F128> = (0..w.p.inputs).map(|i| cell(Col::new(Block::P, i))).collect();
    let live = cell(Col::new(Block::P, w.p.flag()));
    let duals = morps_artifact::leaf::untwisted_duals_leaf();
    // Call `c`'s outputs over the values so far: a linear map's its rows
    // over its arguments, any other's the atoms'.
    fn outs(tape: &morps_core::trace::Tape, atoms: &morps_core::interp::Atoms<F128>, m: &morps_core::sym::LinearMap, c: usize, vals: &[F128]) -> Vec<F128> {
        if tape.calls[c].id != morps_core::leaf::LINEAR_MAP {
            return atoms.leaves[c].clone();
        }
        let ins: Vec<F128> = tape.calls[c]
            .inputs
            .iter()
            .flat_map(|a| match *a {
                Arg::Node(n) => vec![vals[n.index()]],
                Arg::Span { call, from, to } => outs(tape, atoms, m, call as usize, vals)[from as usize..to as usize].to_vec(),
            })
            .collect();
        m.rows().iter().map(|r| r.iter().zip(&ins).fold(F128::ZERO, |a, (x, y)| a + *x * *y)).collect()
    }
    let vals = tape
        .dag
        .values(|n, vals: &[F128]| -> Result<F128, String> {
            Ok(match n {
                Node::Const(c) => tape.dag.value(c),
                Node::Input(i) => inputs[i as usize],
                Node::Challenge(j) => atoms.challenges[j as usize],
                Node::Msg(m) => atoms.msgs[m as usize],
                Node::Leaf { call, out } => outs(tape, &atoms, &duals, call as usize, vals)[out as usize],
                n => return Err(format!("{n:?} has no value")),
            })
        })
        .expect("the child's tape runs");
    let mut again = plan.gathered(tape, &vals, &atoms, &inputs, live).expect("the child's witness");
    let msg = w.offset(Block::Msg) as usize..(w.offset(Block::Msg) + w.msg) as usize;
    again[msg.clone()].copy_from_slice(&z[msg]);
    z.copy_from_slice(&again);
}

/// The last `Msg` cell the child's placement leaves empty, and that no row
/// of `R` but a zero row reads it.
fn last_empty_slot() -> Col {
    let (w, c) = (workload(), case());
    let child = &w.children[0];
    let tape = &child.artifact.tape;
    let image = morps_core::absorb::place(tape.transcript().map(|(_, e)| e), Keyed::new(&w.label, &child.public));
    let place = morps_snark::wiring::padded::Placement::of(tape, &image).expect("placed");
    let e = place.empty().last().expect("the zero fill");
    let (plan, nu) = (&child.plan, c.rest.nu_view);
    let zeros = plan.rows.constrained as usize - place.zeros() - plan.points.len();
    let col = (c.sc.shape.rest.msg(e).expect("in R") << 7) as usize;
    for (r, _, _) in c.rest.entries().filter(|e| e.1 == col) {
        assert!(r >> nu == 0 && (zeros..zeros + place.zeros()).contains(&(r & ((1 << nu) - 1))), "the empty slot is read by row {r} of R, no zero row");
    }
    Col::new(Block::Msg, e)
}

/// **The parent's public input**, as a level's walk reads it: the
/// workload's key, then the parent's state.
fn public() -> [F128; public_elems(0)] {
    let w = workload();
    let [a, b] = key_elements(&w.key);
    let [s0, s1] = state_elements(&w.state);
    [a, b, s0, s1]
}

/// [`Sc::check`] at `Native` over a committed block, a public input and
/// claims the test hands in (`ctx`, assumed fixed: a level reads them under
/// its cap and its key), its claims read out.
fn native_check(sc: &Sc, v: &mut Verifier<Native>, ctx: &ScChecking<'_, F128>, leaf: &dyn morps_core::sym::Leaf) -> Result<ScChecked<F128>, VerifyError> {
    let (block, public, riders, rest) = (ctx.block.assume_fixed(), ctx.public.assume_fixed(), ctx.riders.assume_fixed(), ctx.rest.assume_fixed());
    let c = sc_check(sc, v, &ScChecking { block: &block, public: &public, riders: &riders, rest: &rest, joins: ctx.joins, alphas: &[] }, leaf)?;
    Ok(ScChecked { claims: c.claims.read_out(), tiles: c.tiles.read_out() })
}

/// [`sc::check`] over `sc`'s one group, and its tile claims.
fn sc_check<D: morps_core::sym::Domain>(
    sc: &Sc,
    v: &mut Verifier<D>,
    ctx: &ScChecking<'_, D::Val>,
    leaf: &dyn morps_core::sym::Leaf,
) -> Result<ScChecked<D::Val>, VerifyError> {
    let claims = sc::check(v, &sc::Stack::of([&sc.shape])?, ctx, leaf)?;
    let tiles = sc.claims(&claims, 0, std::iter::empty());
    Ok(ScChecked { claims, tiles })
}

/// [`sc::prove`] over `sc`'s one group, its tiles' tables off `tables`
/// (no application), and its tile claims.
fn sc_prove<S: morps_core::sym::Sinks>(
    sc: &Sc,
    p: &mut Prover<S>,
    children: ScChildren<'_>,
    rest: &Views,
    tables: &HashTables,
    ctx: &mut ScProving<'_>,
) -> Result<(sc::ScClaims<F128>, Vec<morps_iop::keccak::region::tables::RegionClaim>), String> {
    let t = &sc.tiles;
    let (msg, ch, accs, digests) = (tables.bits(t.msg)?, tables.bits(t.ch)?, tables.bits(t.accs)?, tables.bits(t.digests)?);
    let t = ScTables { msg: msg.words(), ch: ch.words(), link: [accs.words(), digests.words()], app: [&[]; 3] };
    let claims = sc::prove(p, &sc::Stack::of([&sc.shape])?, &[children], rest, &[t], ctx)?;
    let tiles = sc.claims(&claims, 0, std::iter::empty());
    Ok((claims, tiles))
}

/// Why a run is refused: by the check, or by a claim the check hands on,
/// false of its object.
#[derive(Debug, PartialEq)]
pub(crate) enum Refused {
    /// The check refuses the stream.
    Check(VerifyError),
    /// A claim the check hands on is false: the committed block's (which
    /// a level's opening proves), `V`'s or a tile's.
    Claim(&'static str),
}

/// `Reject { at, index }`, as [`Refused`].
fn reject(at: &'static str, index: usize) -> Refused {
    Refused::Check(VerifyError::Reject { at, index })
}

/// The no-rider prover's log over the child's witness `z` and its committed
/// block `point`, reading the messages tile `msg`: honest when they are
/// the child's, a lying prover's otherwise (its honesty checks off,
/// `testing::dishonest`).
fn log_of(z: &[F128], point: &ScPoint<F128>, msg: &[u64]) -> Vec<u8> {
    let (w, c) = (workload(), case());
    let ((_, ch), [accs, digests]) = (tables(), link());
    let mut p = Prover::keyed(Keyed::new(LABEL, &w.public()), Plain);
    let t = ScTables { msg, ch: &ch, link: [&accs, &digests], app: [&[]; 3] };
    let children = ScChildren { widths: &w.children[0].plan.widths, z: &[z], views: &c.views };
    let stack = sc::Stack::of(std::slice::from_ref(&c.sc.shape)).expect("one group");
    let _ = morps_core::honesty::dishonest(|| {
        sc::prove(&mut p, &stack, &[children], &c.rest, &[t], &mut ScProving { points: std::slice::from_ref(point), ..ScProving::none() })
    })
    .expect("a lying prover still runs");
    p.log().to_vec()
}

/// A run's whole verdict at the deciding domain, over the child's witness
/// `z` and the committed block `point` makes, by a parent whose public
/// input is `public`: the check, the stream read whole, and every claim it
/// hands on true of its object — the block's, `V`'s row (`z`'s `Aux`),
/// each tile's. Its claim on `R` is the value of `R`'s leaf, which the
/// check calls at that point, and its owed claims are the block's own
/// cells at its point cells: the stream moves neither.
fn verdict(stream: &[u8], z: &[F128], point: &ScPoint<F128>, public: &[F128; public_elems(0)]) -> Result<(), Refused> {
    let c = case();
    let w = &workload().children[0].plan.widths;
    let bits = FrobeniusExpanded::new(&c.rest);
    let block = point.block(&c.sc.shape);
    let mut v = Verifier::keyed(Keyed::new(LABEL, &workload().public()), Native, morps_core::wire::ProofReader::new(stream));
    let ScChecked { claims: got, tiles } =
        native_check(&c.sc, &mut v, &ScChecking { block: &block, public, ..ScChecking::none() }, &rest_leaf(&bits)).map_err(Refused::Check)?;
    v.finish().map_err(Refused::Check)?;
    let aux = &z[w.offset(Block::Aux) as usize..][..w.aux as usize];
    let claims = [
        ("the block", mle(&block, &got.block[0].point) == got.block[0].eval),
        ("V", mle(&c.views.on_cells(aux), &got.views.point) == got.views.eval),
        ("a tile", tiles.iter().all(|t| c.tables.claim(t.region, &t.point).is_ok_and(|x| x.value == t.value))),
    ];
    claims.into_iter().find(|(_, holds)| !holds).map_or(Ok(()), |(what, _)| Err(Refused::Claim(what)))
}

/// **The SC consumer proves the deployed child.** The honest run checks,
/// with one claim on `V` riding its rows and one on `R` riding its rows and
/// its short sumcheck, and the two sides hold one set of claims; a false
/// claim on `R` is refused. Each is the child's: the row of `V` is its `Aux` block's
/// extension through the four views, the rider lands on `V` at the row
/// point, the point of `R` is the matrix's, every tile claim is the
/// tables', and the committed block is the child's parent scalars, its
/// deferred outputs and their point cells. The zero
/// rows fit the gates' cube. Each owed claim is the child's call — its
/// point the call's inputs, its value the `Z` cell — and holds of the
/// object the call reads. The rounds, messages and the parent verifier's cost (the check
/// traced) are printed.
#[test]
fn the_sc_consumer_proves_the_child() {
    let (w, c) = (workload(), case());
    let child = &w.children[0];
    let (plan, z) = (&child.plan, child.z());
    let sc = &c.sc;
    let point = sc.point(&plan.widths, z, &[key_elements(&w.key), state_elements(&w.state)].concat()).expect("the child's committed block");
    let block = point.block(&sc.shape);

    // One claim on V, at a random point, riding the rows.
    let views = &c.views;
    let vb = FrobeniusExpanded::new(views);
    let mut s = SplitMix(0x5C0);
    let (rp, cp) = (s.point(vb.nu_rows()), s.point(vb.nu_cols()));
    let value = vb.mle_rows(&[&rp], &cp)[0];
    let order = sc::host_order(sc.shape.nu);
    let betas = coords_in_host_order(&rp, &order);
    let mut riders = vec![Rider::new(in_host_order(&vb.apply_eq(&cp), &order), betas.clone(), value)];
    let riders_in = vec![RiderIn { betas, sigma: value }];

    // One claim on R, riding its rows and then the short sumcheck.
    let rb = FrobeniusExpanded::new(&c.rest);
    let (rr, rc) = (s.point(rb.nu_rows()), s.point(rb.nu_cols()));
    let r_value = rb.mle_rows(&[&rr], &rc)[0];
    let rest_in = vec![MatClaim::tensor(morps_core::claim::MatPoint::new(&rr, &rc), r_value)];
    let rest_claims = vec![MatClaim::tensor(morps_core::claim::MatPoint::new(&rr, &rc), r_value)];

    let mut p = Prover::keyed(Keyed::new(LABEL, &workload().public()), Plain);
    let points = [sc.point(&plan.widths, z, &[p.key(), p.state()].concat()).expect("the child's point")];
    let (proved, sent) = morps_core::testing::tamper::record(|| {
        sc_prove(
            sc,
            &mut p,
            ScChildren { widths: &plan.widths, z: &[z], views: &c.views },
            &c.rest,
            &c.tables,
            &mut ScProving { points: &points, riders: &mut riders, rest: &rest_in, ..ScProving::none() },
        )
    });
    let (made, tiles) = proved.expect("the SC consumer proves");
    // The wire: one rider on `V`'s rows and one claim on `R`.
    let rounds = landing::hadamard_rounds(&sent);
    let round_pair = <morps_core::channel::RoundPair as morps_core::channel::Message>::TAG;
    let vectors = rounds.iter().flatten().filter(|&&t| t == round_pair).count();
    assert_eq!(sc.shape.vectors().len(), 2, "p̃ and x̃");
    assert_eq!(vectors, 2 * (sc.shape.nu + sc.shape.lg_arity()), "one rider a vector, every Hadamard round");
    // The short sumcheck's rounds: the pairs after the Hadamard rounds'.
    let short = sent.locator().count(round_pair) - vectors;
    let mut v = Verifier::keyed(Keyed::new(LABEL, &workload().public()), Native, morps_core::wire::ProofReader::new(p.log()));
    let ScChecked { claims: got, tiles: got_tiles } = native_check(
        sc,
        &mut v,
        &ScChecking { block: &block, public: &public(), riders: &riders_in, rest: &rest_claims, ..ScChecking::none() },
        &rest_leaf(&rb),
    )
    .expect("the honest run checks");
    v.finish().expect("the stream is the SC consumer's");
    assert_eq!(got, made, "both sides hold one set of claims");
    assert_eq!(got_tiles, tiles, "and one set of tile claims");
    // The claim on the committed block, which a level's opening proves: the
    // block's extension at the short sumcheck's landing.
    assert_eq!(block.len(), sc.shape.block_len());
    assert_eq!(1usize << got.block[0].point.len(), block.len().next_power_of_two(), "a claim over the whole block");
    assert_eq!(mle(&block, &got.block[0].point), got.block[0].eval, "the block claim holds of the committed block");

    // The row of V, and the rider on it.
    assert_eq!(got.views.point.len(), 2 + views.nu_view, "a row of V");
    assert_eq!(mle(&views.on_cells(child.aux()), &got.views.point), got.views.eval, "V's row is the child's Aux");
    assert_eq!(got.riders, vec![vb.mle_rows(&[&got.views.point], &cp)[0]], "the rider lands on V at r ‖ v*");
    // The point of R.
    let (rr, rc) = got.rest.point.split_at(rb.nu_rows());
    assert_eq!(rb.mle_rows(&[rr], rc)[0], got.rest.eval, "R's point, which the claim on R rode to");
    // A false claim on R is refused.
    let lying = vec![MatClaim { value: r_value + F128::ONE, ..rest_claims[0].clone() }];
    let mut v = Verifier::keyed(Keyed::new(LABEL, &workload().public()), Native, morps_core::wire::ProofReader::new(p.log()));
    assert_eq!(
        native_check(sc, &mut v, &ScChecking { block: &block, public: &public(), riders: &riders_in, rest: &lying, ..ScChecking::none() }, &rest_leaf(&rb))
            .err(),
        Some(VerifyError::Reject { at: "sc: tiles", index: 1 }),
        "a false claim on R"
    );
    // The tile claims — the short sumcheck's two, and the accumulator
    // pair's two at one point and one value — each true of the tables.
    // The cell point `α‖ξ` has none of its own: its coordinates are
    // point cells the child's zero rows tie to its challenges
    // (`docs/recursion.md` §3.2). Nor has the key: the child's zero rows tie
    // the key it absorbed to its inputs, which the parent supplies as its
    // own (§7.2).
    assert_eq!(tiles.len(), 4);
    assert_eq!((&tiles[2].point, tiles[2].value), (&tiles[3].point, tiles[3].value), "SC.Accs and SC.Digests: one point, one value");
    for (b, &j) in sc.shape.plan.cell.iter().enumerate() {
        assert_eq!(point.points[j as usize], point.cell[b], "α‖ξ coordinate {b} is its point cell");
    }
    for t in &tiles {
        assert_eq!(c.tables.claim(t.region, &t.point).expect("a tile claim").value, t.value, "{}", c.tables.layout.spec(t.region).name);
    }
    assert_eq!(got.points, std::slice::from_ref(&point), "the committed block is the child's");

    // **The row is the child's messages** (`docs/recursion.md`
    // §3.5): `PCS.Row`'s element `i` is `SC.Messages`' element `at + i`,
    // whole transcript blocks from the row's first, and `U` is the row at
    // the committed `ξ_c` through the column map — what the `ũ` term's
    // weight re-indexes.
    let (msg, _) = tables();
    let row = c.tables.packed(c.tables.layout.groups[0].reads.u).expect("PCS.Row");
    let map = &sc.shape.row;
    assert_eq!(map.at % 8, 0, "the row starts a transcript block");
    for (i, x) in row.iter().enumerate() {
        let e = map.at as usize + i;
        assert_eq!(*x, F128::from_u128(u128::from(msg[2 * e]) | (u128::from(msg[2 * e + 1]) << 64)), "row element {i}");
    }
    let eq_xi = morps_field::eq_table(&point.cell[sc.shape.plan.cell.len() - map.nu_c..]);
    let u = map
        .pieces
        .iter()
        .flat_map(|q| (0..q.len).map(move |i| (q.col + i, q.elem + i)))
        .fold(F128::ZERO, |acc, (col, e)| acc + eq_xi[col as usize] * row[e as usize]);
    assert_eq!(u, point.u, "U is the row at ξ_c");
    println!("the row: SC.Messages elements {} + {}, {} pieces, ν_c {}", map.at, row.len(), map.pieces.len(), map.nu_c);

    // The gated row: the decided terminal, which the child's flag gates
    // (`docs/recursion.md` §8). The zero rows: the transcript's zero fill,
    // the public item's four ties to its inputs — the duplex child reads
    // its key and state as every proof does (§7.2) — then one a point cell. All below the gates in the one row cube.
    let tape = &child.artifact.tape;
    let image = morps_core::absorb::place(tape.transcript().map(|(_, e)| e), Keyed::new(&w.label, &child.public));
    let place = morps_snark::wiring::padded::Placement::of(tape, &image).expect("placed");
    let fill = place.zeros() - (public_elems(0) - place.keyed());
    assert_eq!(plan.widths.p.inputs as usize, public_elems(0), "the child reads its key and state");
    assert_eq!(tape.checks.len(), 1, "one decided relation, the row half's terminal");
    assert_eq!((place.keyed(), place.nulled()), (2, 3), "the key's two ties gated; a dummy's two state cells and its flag");
    let products = (plan.widths.aux - plan.rows.ties) as usize;
    assert_eq!(
        plan.rows.constrained as usize,
        products + 1 + 3 + fill + public_elems(0) + plan.points.len(),
        "the zero fill, the public item's ties and the points' copies"
    );
    let cells = morps_snark::wiring::padded::Placement::public_cells(&image, 0).expect("the public item's cells").collect::<Vec<_>>();
    for i in 0..2 {
        assert_eq!(z[plan.widths.at(cells[i]) as usize], key_elements(&w.key)[i], "the child absorbed the key at element {i}");
        assert_eq!(point.key[i], key_elements(&w.key)[i], "and its parent supplies the same");
    }
    assert!(plan.rows.constrained_cube() + plan.rows.vrows as usize <= 1usize << sc.shape.nu, "the rows fit the row cube");

    // The owed claims (`docs/recursion.md` §4.2): one a `Z`
    // cell, at the child's own point, each the object's value there.
    assert_eq!(got.owed.len(), plan.widths.z as usize, "one owed claim a deferred output");
    let deferred: Vec<_> = plan.calls.iter().filter(|l| l.role == Role::Deferred).collect();
    assert!(
        deferred.iter().any(|l| l.id == "level.matrix_mle") && plan.owed.iter().any(|o| o.digest == child.files.system.as_ref().expect("its system").1),
        "the child's own level.system among the owed"
    );
    let calls = morps_snark::recursion::owed::calls(&sc.shape.owed);
    child
        .files
        .with(&calls, |objects| {
            for (k, (cl, l)) in got.owed.iter().zip(&deferred).enumerate() {
                assert_eq!(cl.eval, point.z[k], "owed claim {k}: its value is the Z cell committed");
                let at: Vec<F128> = l
                    .point
                    .iter()
                    .map(|c| match *c {
                        morps_snark::wiring::padded::Coord::Const(x) => x,
                        morps_snark::wiring::padded::Coord::Cell(j) => z[plan.widths.at(Col::new(Block::P, plan.widths.p.point(j))) as usize],
                    })
                    .collect();
                assert_eq!(cl.point, at, "owed claim {k}: its point is the call's point cells'");
                let o = calls.iter().position(|c| *c == sc.shape.owed[k].call).expect("its object");
                assert_eq!(objects[o].leaf.eval(&cl.point), vec![cl.eval], "owed claim {k}: the object's value there");
            }
        })
        .expect("the child's objects");
    println!("owed: {} claims on {} objects, {} point cells", got.owed.len(), calls.len(), plan.points.len());

    // The parent verifier's cost: the check, traced.
    let mut tv = Verifier::keyed(Keyed::new(LABEL, &workload().public()), Trace::new(), morps_core::wire::ProofReader::new(p.log()));
    // The block and the claims are handed in, as constants: assumed fixed.
    let lift = |x: &F128| morps_core::sym::assume_fixed(Traced::from_f128(*x));
    let block_t: Vec<Fixed<Traced>> = block.iter().map(lift).collect();
    let riders_t = vec![RiderIn { betas: riders_in[0].betas.iter().map(lift).collect(), sigma: lift(&value) }];
    let rest_t: Vec<MatClaim<Fixed<Traced>>> = rest_claims
        .iter()
        .map(|c| MatClaim::tensor(morps_core::claim::MatPoint::from_betas(c.at.betas().iter().map(lift).collect(), rb.nu_cols()), lift(&c.value)))
        .collect();
    let public_t: Vec<Fixed<Traced>> = tv.key().into_iter().chain(tv.state()).collect();
    let _ = sc_check(sc, &mut tv, &ScChecking { block: &block_t, public: &public_t, riders: &riders_t, rest: &rest_t, ..ScChecking::none() }, &rest_leaf(&rb))
        .expect("the check records");
    let tape = tv.domain_mut().take_tape();
    let audit = morps_core::audit::audit(&tape);
    // A padded parent compiles its checks: every relation of hidden degree
    // at most two (`docs/zk-pads.md` §3.4).
    assert!(audit.worst().msg_z <= 2, "a relation of hidden degree {} in the parent's messages and cells", audit.worst().msg_z);
    println!(
        "SC consumer on the child (Aux {} gates, {} zero rows = {fill} zero fill + 1 decided + {} point, {} vector riders): ν_view {}, \
         R {:?}; {} rounds ({} shared + 2 view + {} short), {} field elements sent ({} FoldScalar; {} committed), \
         {} challenges; the check: {} multiplications, {} squares, {} relations, {} leaf calls",
        plan.widths.aux,
        fill + public_elems(0) + plan.points.len(),
        plan.points.len(),
        sc.shape.vectors().len(),
        sc.shape.nu,
        sc.shape.rest,
        rounds.len() + 1 + 2 + short,
        rounds.len() + 1,
        short,
        sent.elements(),
        sent.locator().count(<morps_sumcheck::fold::FoldScalar as morps_core::channel::Message>::TAG),
        sc.shape.block_len(),
        tape.challenges,
        audit.muls,
        audit.sqs,
        tape.checks.len(),
        tape.calls.len(),
    );
}

/// **A lie is refused.** A prover that claims another `ũ(ξ)`, another vector MLE, another
/// deferred output or another point for one, or commits the child's cell
/// point off its challenges; one whose transcript's row is not the one its
/// `U` evaluates; one whose `Aux` breaks a gate; one whose transcript
/// fills an empty slot; and one whose child's verdict is false — each runs
/// to a wire the check refuses at the relation that names it: a vector MLE
/// at its rider's landing (`sc: landing`, 2 and 3), a gate, an empty slot
/// or the child's verdict at the gate landing (`sc: landing`, 1), the rest
/// at the short sumcheck's terminal (`sc: tiles`, 0). These are lies about
/// the committed block and the tiles, which the tamper harness does not
/// make ([`the_sc_consumer_s_wire_and_its_lies_are_refused`]).
/// **The constrained rows' cube is smaller than the row index**: a child
/// with no virtual row and no vector block fills it, and its shape is
/// refused. Every fixture's shape passes the same check, in
/// [`sc::ScShape::of`].
#[test]
fn a_shape_whose_constrained_rows_fill_the_index_is_refused() {
    let (w, shape) = (workload(), &case().sc.shape);
    assert!(shape.n_c < 1u64 << shape.nu, "the fixture's constrained rows leave room");
    let mut plan = (*w.children[0].plan).clone();
    plan.rows.vrows = 0;
    plan.vblocks = Box::default();
    assert_eq!(plan.rows.constrained_cube(), 1usize << plan.nu_view_with(&AppRows::default()), "no row past the cube");
    let err = sc::ScShape::of(&std::sync::Arc::new(plan), shape.rest, shape.row.clone(), shape.arity, shape.app.clone()).expect_err("the cube fills the index");
    assert!(err.contains("fills the row index"), "{err}");
}

#[test]
fn the_sc_consumer_refuses_a_lie() {
    let (w, c) = (workload(), case());
    let (plan, z) = (&w.children[0].plan, w.children[0].z());
    let point = c.sc.point(&plan.widths, z, &[key_elements(&w.key), state_elements(&w.state)].concat()).expect("the child's point");
    let (msg, _) = tables();
    let run = |z: &[F128], point: &ScPoint<F128>| log_of(z, point, &msg);
    // Refused, and why.
    let why = |z: &[F128], point: &ScPoint<F128>| verdict(&run(z, point), z, point, &public()).expect_err("a lie is refused");
    assert_eq!(verdict(&run(z, &point), z, &point, &public()), Ok(()), "the honest run");

    // Another U, another deferred output.
    let lie = ScPoint { u: point.u + F128::ONE, ..point.clone() };
    assert_eq!(why(z, &lie), reject("sc: tiles", 0), "a wrong ũ(ξ)");
    for i in 0..point.vectors.len() {
        let mut lie = point.clone();
        lie.vectors[i] += F128::ONE;
        assert_eq!(why(z, &lie), reject("sc: landing", 2 + i), "vector MLE {i} moved");
    }
    let mut zs = point.z.clone();
    zs[0] += F128::ONE;
    let lie = ScPoint { z: zs, ..point.clone() };
    assert_eq!(why(z, &lie), reject("sc: tiles", 0), "a wrong deferred output");
    // Another point for an owed claim: the point cell's zero row fails.
    let mut pts = point.points.clone();
    pts[0] += F128::ONE;
    let lie = ScPoint { points: pts, ..point.clone() };
    assert_eq!(why(z, &lie), reject("sc: tiles", 0), "a point cell not the child's challenge");
    // The first and the top coordinates of the cell point `α‖ξ` committed off
    // the child's: their point cells' zero rows fail
    // (`docs/recursion.md` §2.3).
    let shape = &c.sc.shape;
    for (j, what) in [(shape.plan.cell[0], "α's first coordinate"), (*shape.plan.cell.last().expect("ξ"), "ξ's top coordinate")] {
        let mut block = point.block(shape);
        block[shape.block_len() - shape.plan.widths.p.points as usize + j as usize] += F128::ONE;
        let lie = ScPoint::of_block(shape, &block, &[point.key, point.own].concat()).expect("the shape's block");
        assert_eq!(why(z, &lie), reject("sc: tiles", 0), "{what} committed off the child's challenge");
    }

    // **The transcript's row off `U`** (`docs/recursion.md`
    // §3.5): `SC.Messages` with one element of the row moved — a witness
    // column's, and the last live column's, a mask cell — while the
    // committed `U` is the old row's. The short sumcheck's `ũ` term reads
    // the row off the same tile its one claim there values, so the prover
    // runs over the moved tile and the check refuses.
    let map = &shape.row;
    let last = map.pieces.last().expect("a live column");
    for (i, what) in [(map.pieces[0].elem + 1, "a witness element"), (last.elem + last.len - 1, "the last mask cell")] {
        let mut moved = msg.clone();
        moved[2 * (map.at + i) as usize] ^= 1;
        assert_eq!(
            verdict(&log_of(z, &point, &moved), z, &point, &public()),
            Err(reject("sc: tiles", 0)),
            "the transcript's row moved at {what} under the old U"
        );
    }

    // One gate's product moved.
    let mut bad = z.to_vec();
    let at = plan.widths.offset(Block::Aux) as usize + plan.widths.aux as usize / 2;
    bad[at] += F128::ONE;
    assert_eq!(why(&bad, &point), reject("sc: landing", 1), "a gate that does not hold");

    // An empty transcript slot that is not zero: its zero row fails, and
    // no gate reads it.
    let empty = last_empty_slot();
    let mut filled = z.to_vec();
    filled[plan.widths.at(empty) as usize] = F128::ONE;
    assert_eq!(why(&filled, &point), reject("sc: landing", 1), "a nonzero empty slot");

    // The child's verdict: `ũ(ξ)` moved in the witness and every gate
    // refilled from it, so the gates hold and the decided terminal does
    // not.
    let mut false_child = z.to_vec();
    let u = shape.plan.widths.p.inputs as usize + shape.p.iter().position(|s| *s == sc::Scalar::RowMle).expect("U");
    false_child[plan.widths.at(Col::new(Block::P, u as u32)) as usize] += F128::ONE;
    refill(&mut false_child);
    // Every row but the decided ones: the system at a flag of zero, which
    // asks nothing of them (the child's state is the null one).
    let gates_hold = |z: &[F128]| {
        let mut z = z.to_vec();
        z[plan.widths.at(Col::new(Block::P, shape.plan.widths.p.flag())) as usize] = F128::ZERO;
        w.children[0].gates(&z).is_ok()
    };
    assert!(gates_hold(&false_child), "only the decided terminal fails");
    assert!(matches!(w.children[0].gates(&false_child), Err(e) if e.ends_with("does not vanish")), "the decided terminal fails");
    let lying = c.sc.point(&plan.widths, &false_child, &[key_elements(&w.key), state_elements(&w.state)].concat()).expect("the lying child's block");
    assert_eq!(why(&false_child, &lying), reject("sc: landing", 1), "a child whose verdict is false");

    // **A parent under another key** (`docs/recursion.md`
    // §7.2): the child absorbed the workload's key, and the parent
    // supplies it another as its key inputs. The child's zero rows tie the
    // two, the key's ungated: refused for a real child, and for a dummy too,
    // whose flag asks nothing else.
    let state = state_elements(&w.state);
    let [s0, s1] = state;
    let mut z0 = z.to_vec();
    let cell = |i: usize| plan.widths.at(Col::new(Block::P, i as u32)) as usize;
    z0[cell(shape.plan.widths.p.flag() as usize)] = F128::ZERO;
    refill(&mut z0);
    w.children[0].gates(&z0).expect("the child holds as a dummy");
    for (zi, what) in [(z, "a real child"), (z0.as_slice(), "a dummy")] {
        for i in 0..2 {
            let mut other = key_elements(&w.key);
            other[i] += F128::ONE;
            let [a, b] = other;
            let off = c.sc.point(&plan.widths, zi, &[other, state].concat()).expect("the child's block under another key");
            assert_eq!(verdict(&run(zi, &off), zi, &off, &[a, b, s0, s1]), Err(reject("sc: tiles", 0)), "{what} under another key at element {i}");
        }
    }
    // The same child as a dummy under its own key checks: the key rows hold,
    // and the flag asks nothing of its terminal.
    let base = c.sc.point(&plan.widths, &z0, &[key_elements(&w.key), state].concat()).expect("the child's block as a dummy");
    let [a, b] = key_elements(&w.key);
    assert_eq!(verdict(&run(&z0, &base), &z0, &base, &[a, b, s0, s1]), Ok(()), "a dummy under the child's key");
    // A dummy must have the null state: with a nonzero one its nulled row
    // fails, and its state cell's tie to what it absorbed fails unless both
    // move, so the row is the check.
    let mut dummy = z0.clone();
    dummy[cell(2)] += F128::ONE;
    refill(&mut dummy);
    assert!(matches!(w.children[0].gates(&dummy), Err(e) if e.ends_with("does not vanish")), "a dummy with a nonzero state");
    let off = c.sc.point(&plan.widths, &dummy, &[key_elements(&w.key), state].concat()).expect("the dummy's block");
    assert_ne!(verdict(&run(&dummy, &off), &dummy, &off, &[a, b, s0, s1]), Ok(()), "a dummy with a nonzero state is refused");
}

/// **Every element of the wire and every lie on it is refused**
/// (`morps_core::testing::tamper`): the no-rider run's stream moved cell by
/// cell, cut and extended, and the prover run again with a message moved
/// as it is sent, each through the whole [`verdict`]; sampled (each
/// group's first and last), as a verdict evaluates `R` once.
#[test]
fn the_sc_consumer_s_wire_and_its_lies_are_refused() {
    use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
    let (w, c) = (workload(), case());
    let (plan, z) = (&w.children[0].plan, w.children[0].z());
    let point = c.sc.point(&plan.widths, z, &[key_elements(&w.key), state_elements(&w.state)].concat()).expect("the child's point");
    let (msg, _) = tables();
    let prove = || log_of(z, &point, &msg);
    let verify = |b: &[u8]| verdict(b, z, &point, &public());
    let (log, rec) = record(prove);
    sweep("SC consumer wire", &log, &Cells::sent(&rec, 0), Plan::Sample { random: 0, seed: 0x5C1F }, verify).assert_sound();
    lie_sweep("SC consumer lies", Plan::Sample { random: 0, seed: 0x5C1E }, &[], prove, |b: &Vec<u8>| verify(b)).assert_sound();
}

/// **The landing, at any arity** (S14, `docs/zk-pads.md` §12.2): `A`, `B`,
/// `C`, `P = A·B` and four shares, every Hadamard round a `GateRound`. The
/// padding sink sends each landing element as its value plus its own pad.
/// Shared by the one-child tests here and the two-child ones
/// (`two_to_one.rs`).
pub(crate) mod landing {
    use morps_core::F128;
    use morps_core::channel::{ClaimedSum, Message};
    use morps_core::channel::{Prover, Verifier, public_elems};
    use morps_core::claim::MapVal;
    use morps_core::sym::{Leaf, Native, PadCursor, Padding, Plain};
    use morps_core::testing::tamper::{Record, record};
    use morps_core::transcript::Keyed;
    use morps_core::wire::{Locator, element_at};
    use morps_snark::recursion::consumer::{ScChecking, ScProving};
    use morps_snark::recursion::sc::{self, ScChildren, ScClaims, ScPoint, ScShape, ScTables};

    use super::Refused;

    /// One SC consumer's inputs: no rider, no incoming claim on `R`.
    pub(crate) struct Run<'a> {
        pub keyed: Keyed<'a>,
        pub shape: &'a ScShape,
        pub children: ScChildren<'a>,
        pub rest: &'a morps_snark::wiring::padded::Views,
        pub tables: ScTables<'a>,
        pub points: &'a [ScPoint<F128>],
        pub public: [F128; public_elems(0)],
        pub leaf: &'a dyn Leaf,
    }

    impl Run<'_> {
        /// The run's one group.
        pub fn stack(&self) -> sc::Stack<'_> {
            sc::Stack::of(std::slice::from_ref(self.shape)).expect("one group")
        }

        /// The children's committed blocks, stacked.
        pub fn block(&self) -> Vec<F128> {
            let blocks: Vec<Vec<F128>> = self.points.iter().map(|q| q.block(self.shape)).collect();
            self.shape.stack(&blocks).expect("the stack")
        }

        /// The plain prover's log, its claims and where its messages sit.
        pub fn plain(&self) -> (Vec<u8>, ScClaims<F128>, Locator) {
            let mut p = Prover::keyed(self.keyed, Plain);
            let (made, sent) = record(|| {
                sc::prove(&mut p, &self.stack(), &[self.children], self.rest, &[self.tables], &mut ScProving { points: self.points, ..ScProving::none() })
            });
            (p.log().to_vec(), made.expect("the prover runs"), sent.locator())
        }

        /// The padded prover's log, one pad an element (`pads`), and its
        /// claims.
        pub fn padded(&self, pads: &[F128]) -> (Vec<u8>, ScClaims<F128>) {
            let mut mask = PadCursor::new(pads.to_vec());
            let mut p = Prover::keyed(self.keyed, Padding::new(&mut mask));
            let made =
                sc::prove(&mut p, &self.stack(), &[self.children], self.rest, &[self.tables], &mut ScProving { points: self.points, ..ScProving::none() })
                    .expect("the prover runs");
            (p.log().to_vec(), made)
        }

        /// The textbook verifier's verdict on a plain `log`: the stream
        /// read whole, the claims `made` and true of the stacked block.
        pub fn verdict(&self, log: &[u8], made: &ScClaims<F128>) -> Result<(), Refused> {
            use morps_core::sym::assume_fixed;
            let block = self.block();
            let block_v: Vec<_> = block.iter().map(|x| assume_fixed(*x)).collect();
            let public = self.public.each_ref().map(|x| assume_fixed(*x));
            let mut v = Verifier::keyed(self.keyed, Native, morps_core::wire::ProofReader::new(log));
            let got =
                sc::check(&mut v, &self.stack(), &ScChecking { block: &block_v, public: &public, ..ScChecking::none() }, self.leaf).map_err(Refused::Check)?;
            v.finish().map_err(Refused::Check)?;
            let got = MapVal::map(&got, |x| *x.get());
            if got != *made {
                return Err(Refused::Claim("the prover's"));
            }
            if super::mle(&block, &got.block[0].point) != got.block[0].eval {
                return Err(Refused::Claim("the block"));
            }
            Ok(())
        }
    }

    /// **The Hadamard rounds' sends**, a recorded SC consumer's: per round
    /// (its `GateRound` first), the tags of the messages it sends up to the
    /// next round's or the landing's.
    pub(crate) fn hadamard_rounds(sent: &Record) -> Vec<Vec<u8>> {
        let mut rounds: Vec<Vec<u8>> = Vec::new();
        for s in sent.sent.iter().take_while(|s| s.tag != ClaimedSum::TAG) {
            if s.tag == morps_core::channel::Tag::GateRound as u8 {
                rounds.push(Vec::new());
            }
            rounds.last_mut().expect("a Hadamard round first").push(s.tag);
        }
        rounds
    }

    /// Where the landing sits in the wire: the element index of `A`, the
    /// first value the landing phase sends.
    fn landing_at(loc: &Locator) -> usize {
        loc.locate_in("sc.landing", ClaimedSum::TAG, 0).expect("the landing") / 16
    }

    /// **Every landing element is bound, and `P` is on the wire**, on
    /// `run`: the honest run verifies, sends `P = A·B` after `C`, and each
    /// of `A`, `B`, `C`, `P`, moved, is refused, `C` by the terminal
    /// (`sc: landing`, 1) and the others by `P + A·B` (0); a landing without
    /// `P` (the seven-element landing of the masked extensions) is refused
    /// by `P + A·B` and does not decode.
    pub(crate) fn the_landing_binds_its_elements(run: &Run<'_>) {
        let (plain, made, loc) = run.plain();
        assert_eq!(plain.len(), loc.len(), "the log is the recorded sends");
        assert_eq!(run.verdict(&plain, &made), Ok(()), "the honest run is refused");
        assert_eq!(loc.count_in("sc.landing", ClaimedSum::TAG), 8, "A, B, C, P and four shares");
        let landing = landing_at(&loc);
        let at = |e: usize| element_at(&plain, 16 * e);
        assert_eq!(at(landing + 3), at(landing) * at(landing + 1), "P is A·B");
        let refused = |index| Err(Refused::Check(morps_core::VerifyError::Reject { at: "sc: landing", index }));
        for (e, (what, index)) in (landing..landing + 4).zip([("A", 0), ("B", 0), ("C", 1), ("P", 0)]) {
            let mut bad = plain.clone();
            bad[16 * e] ^= 1;
            assert_eq!(run.verdict(&bad, &made), refused(index), "{what}, element {e}, moved");
        }
        // The landing without `P`: one element fewer after `C`.
        let p_at = 16 * (landing + 3);
        let without: Vec<u8> = plain[..p_at].iter().chain(&plain[p_at + 16..]).copied().collect();
        assert_eq!(run.verdict(&without, &made), refused(0), "a landing without P");
    }

    /// **The clear mode** (`docs/zk-pads.md` §8): the plain prover's
    /// transcript is the padded one at zero pads, byte for byte.
    pub(crate) fn the_clear_landing(run: &Run<'_>) {
        let (plain, _, loc) = run.plain();
        let (zero, _) = run.padded(&vec![F128::ZERO; loc.len() / 16]);
        assert_eq!(zero, plain, "the clear transcript is the padded one at zero pads");
    }

    /// **The padded landing hides the true one** (hiding smoke test): over
    /// `runs` fresh pad vectors at one witness, each sent `A`, `B`, `C`, `P`
    /// less its own pad is a landing whose `P` is `A·B` (each element padded
    /// by its own pad, nothing else), every sent value is fresh, and sent
    /// and true agree on about half their bits.
    pub(crate) fn the_padded_landing_hides_the_true_one(run: &Run<'_>, runs: u64) {
        let (_, _, loc) = run.plain();
        let n = loc.len() / 16;
        let landing = landing_at(&loc);
        let (mut agree, mut total, mut seen) = (0u32, 0u32, std::collections::BTreeSet::new());
        for k in 0..runs {
            let mut s = morps_core::testing::SplitMix(0x1000 + k);
            let m: Vec<F128> = (0..n).map(|_| s.f128()).collect();
            let (log, _) = run.padded(&m);
            assert_eq!(log.len(), 16 * n, "the padded log is the plain one's shape");
            let sent: Vec<F128> = (0..4).map(|i| element_at(&log, 16 * (landing + i))).collect();
            let truth: Vec<F128> = (0..4).map(|i| sent[i] + m[landing + i]).collect();
            assert_eq!(truth[3], truth[0] * truth[1], "run {k}: the true landing's P is its A·B");
            assert_ne!(sent[3], sent[0] * sent[1], "run {k}: the sent landing's P is its A·B");
            for (x, t) in sent.iter().zip(&truth) {
                agree += 128 - (x.to_u128() ^ t.to_u128()).count_ones();
                total += 128;
                assert!(seen.insert(x.to_u128()), "run {k}: a sent landing element repeated");
            }
        }
        let frac = f64::from(agree) / f64::from(total);
        assert!((frac - 0.5).abs() < 0.05, "sent and true landing agree on {frac:.4} of their bits");
    }
}

/// The one-child consumer of the deployed child, as [`landing::Run`] takes it.
fn with_one_child_run(f: impl FnOnce(&landing::Run<'_>)) {
    let (w, c) = (workload(), case());
    let child = &w.children[0];
    let (plan, z) = (&child.plan, child.z());
    let point = c.sc.point(&plan.widths, z, &[key_elements(&w.key), state_elements(&w.state)].concat()).expect("the child's point");
    let ((msg, ch), [accs, digests]) = (tables(), link());
    let bits = FrobeniusExpanded::new(&c.rest);
    let leaf = rest_leaf(&bits);
    let public_item = workload().public();
    let zs: [&[F128]; 1] = [z];
    f(&landing::Run {
        keyed: Keyed::new(LABEL, &public_item),
        shape: &c.sc.shape,
        children: ScChildren { widths: &plan.widths, z: &zs, views: &c.views },
        rest: &c.rest,
        tables: ScTables { msg: &msg, ch: &ch, link: [&accs, &digests], app: [&[]; 3] },
        points: std::slice::from_ref(&point),
        public: public(),
        leaf: &leaf,
    });
}

/// **The landing at one child** (S14): the last Hadamard round is the last
/// shared round, which carries the `ũ` stream's scalar when `ν_c = ν`
/// ([`landing::the_landing_binds_its_elements`]).
#[test]
fn the_landing_at_one_child() {
    with_one_child_run(|run| {
        assert_eq!(run.shape.arity, 1);
        landing::the_landing_binds_its_elements(run);
    });
}

/// [`landing::the_clear_landing`] and
/// [`landing::the_padded_landing_hides_the_true_one`] at one child.
#[test]
fn the_clear_landing_at_one_child_and_its_hiding() {
    with_one_child_run(|run| {
        landing::the_clear_landing(run);
        landing::the_padded_landing_hides_the_true_one(run, 24);
    });
}
