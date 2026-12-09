//! **Two-to-one recursion** (`docs/recursion.md` §10): one
//! level over two children of one shape.
//!
//! Every fixture here runs over **distinct** children — two proofs of one
//! shape under two seeds, whose transcripts, positions and values differ —
//! and a tamper reaches one child alone, so a bug that reads child 0's
//! cells as child 1's is caught rather than hidden by two equal copies.

use morps_core::F128;
use morps_core::channel::{NULL_STATE, state_elements};
use morps_core::claim::MapVal;
use morps_core::transcript::Keyed;
use morps_iop::keccak::classes::{LEAVES, PATH_NODES, TRANSCRIPT};
use morps_iop::keccak::dense::DenseLayout;
use std::sync::OnceLock;

use morps_snark::recursion::case::DeployedWorkload;
use morps_snark::recursion::consumer::{Consumer, ScChecking, ScProving};
use morps_snark::recursion::fixtures::{DEPLOYED_CHILD_LABEL, DEPLOYED_KEY, base_child, stand_in_proof, workload_over};
use morps_snark::recursion::honest::Child;
use morps_snark::wiring::padded::AppRows;

/// The label the stand-in parent runs under.
const LABEL: &[u8] = b"morps-two-to-one";

/// **Two distinct base children**: the deployed workload's child, proved
/// under two seeds, both filled as real.
fn two_children() -> [Child; 2] {
    [0, 1].map(|seed| base_child(DEPLOYED_CHILD_LABEL, &DEPLOYED_KEY, F128::ONE, seed))
}

/// **The workload of [`two_children`]**, built once a process for the
/// tests that only read it; [`a_proof_of_two_children_proves_and_verifies`]
/// consumes its own. The one-child workload beside it is
/// `crate::workload::deployed`: child 0 under the same key and state.
fn two() -> &'static DeployedWorkload<2> {
    static W: OnceLock<DeployedWorkload<2>> = OnceLock::new();
    W.get_or_init(|| workload_over(two_children(), DEPLOYED_CHILD_LABEL, &DEPLOYED_KEY, NULL_STATE))
}

/// **The stand-in parent of `w`**, over its hashes `absorbed`: every tile
/// claimed at a squeezed point, every fixed cell pinned — both children's
/// framing and label among them — committed with a hiding Ligero shape
/// large enough for two children's openings.
fn stand_in_parent(w: &DeployedWorkload<2>, absorbed: &[Vec<morps_iop::keccak::sponge::Absorbed>]) -> Result<Child, morps_core::VerifyError> {
    let pcs = morps_snark::recursion::case::recipe_pcs(&morps_pcs::ZkShape::ligero(23, 5, 4, 16, 100.0).expect("the shape"));
    stand_in_proof::<morps_artifact::mode::Pads>(pcs, &w.layout, absorbed, morps_snark::recursion::proof::ELL, (LABEL, &w.key), F128::ONE, 7)
}

/// **The workload of two children** (`docs/recursion.md`
/// §10.1): the two openings side by side — two copies of one child's axis,
/// each child's classes in its own, `D` twice one child's — and a stand-in
/// level over it proves and verifies.
/// A framing byte changed on either child's transcript alone is refused.
#[test]
fn a_stand_in_proof_over_two_children_proves() {
    let (one, w) = (crate::workload::deployed(), two());
    assert_ne!(w.children[0].after(), w.children[1].after(), "two distinct children");
    let (l1, l2) = (&one.layout, &w.layout);
    assert_eq!(l2.groups[0].arity, 2);
    assert_eq!((l2.lay.groups[0].copies, l2.lay.groups[0].lg_copy), (2, l1.lay.nu), "two copies of one child's axis");
    for class in [PATH_NODES, LEAVES, TRANSCRIPT] {
        let (a, b, b1) = (&l1.lay.classes[class], &l2.lay.classes[class], &l2.lay.classes[l2.lay.region(0, class, 1)]);
        assert_eq!((b.base, b.real, b.blocks), (a.base, a.real, a.blocks), "class {class}: child 0's copy is the one-child class");
        assert_eq!((b1.base, b1.real, b1.blocks), (a.base + (1 << l1.lay.nu), a.real, a.blocks), "class {class}: child 1's copy, one axis on");
    }
    assert_eq!(l2.lay.nu, l1.lay.nu + 1, "one more instance bit");
    let (d1, d2) = (DenseLayout::with_transcript(&l1.lay, TRANSCRIPT), DenseLayout::with_transcript(&l2.lay, TRANSCRIPT));
    assert_eq!(d2.n_bits(), 2 * d1.n_bits(), "D is two children's");
    // Child 0's hashes are the one-child workload's own, in its copy;
    // child 1's are in the next.
    for class in [PATH_NODES, LEAVES, TRANSCRIPT] {
        assert!(w.absorbed[class] == one.absorbed[class], "class {class}: child 0's copy");
        assert!(w.absorbed[l2.lay.region(0, class, 1)] != one.absorbed[class], "class {class}: child 1 is another child");
    }
    let positions = |c: usize| w.layout.groups[0].query.queries.clone().map(|k| w.children[c].run().atoms.challenges[k as usize]).collect::<Vec<_>>();
    assert_ne!(positions(0), positions(1), "the children's queries differ");

    stand_in_parent(w, &w.absorbed).unwrap_or_else(|e| panic!("the stand-in parent: {e}"));

    // Either child's transcript reframed alone, at a block past its grind:
    // a consistent sponge whose framing is not the schedule's.
    let f = &l2.groups[0].framing.fixed;
    let j = f.iter().rposition(|b| b[morps_hash::RATE - 1] == 0x80).expect("a closing block");
    let grind = l2.groups[0].zeros.iter().find(|z| z.side == morps_iop::keccak::region::layout::Side::Hashes).expect("a grind").blocks.start;
    assert!(j > grind, "a closing block after the grind");
    // The level's prover runs over the reframed child on purpose: a
    // dishonest scope, so the verifier is the one to refuse it.
    for c in 0..2 {
        let bad = w.absorbed_reframed(c, |fixed| fixed[j][morps_hash::RATE - 1] ^= 0x80);
        let err = morps_core::honesty::dishonest(|| stand_in_parent(w, &bad)).err().unwrap_or_else(|| panic!("child {c}'s framing changed was accepted"));
        assert_eq!(err, morps_core::VerifyError::Reject { at: "opening", index: 0 }, "child {c}: refused for another reason");
    }
}

/// **The stacked child witness** (`docs/recursion.md` §10.2):
/// the SC consumer of two distinct children is one child's shape at arity
/// two — `R`'s blocks one child's, the transcript tiles' child coordinate
/// on top — whose committed block is the two children's blocks stacked,
/// child 1's at `2^lg_f`, and whose `Aux` run holds child 1's cells one
/// column bit above child 0's, where the stacked views' one claim row
/// reads them: the row is `Σ_c eq(r_c, c)·(V·aux_c)(x)`.
#[test]
fn the_stacked_child_witness() {
    use morps_core::F128;
    use morps_core::testing::SplitMix;
    use morps_field::eq_table;
    use morps_snark::recursion::consumer::Sc;
    use morps_sumcheck::matrix::FoldMatrixProver;
    let (w, one) = (two(), crate::workload::deployed());
    let c0 = &w.children[0];
    let row = Sc::row_map(&c0.plan, &w.layout, 0).expect("the row map");
    let sc = Sc::of(&w.layout, 0, &Default::default(), &c0.plan, row).expect("the consumer of two");
    let row1 = Sc::row_map(&one.children[0].plan, &one.layout, 0).expect("the row map");
    let sc1 = Sc::of(&one.layout, 0, &Default::default(), &one.children[0].plan, row1).expect("the consumer of one");
    let (s2, s1) = (&sc.shape, &sc1.shape);
    assert_eq!((s2.arity, s1.arity), (2, 1));
    assert_eq!(s2.rest, s1.rest, "R's blocks are one child's");
    assert_eq!(s2.stacked_len(), (1 << s2.rest.lg_f) + s2.block_len(), "two blocks, the first padded");
    assert_eq!(s1.stacked_len(), s1.block_len(), "one child's block is the block");
    let blocks: Vec<Vec<F128>> = w.children.iter().map(|c| sc.block(&c.plan.widths, c.z())).collect();
    assert_ne!(blocks[0], blocks[1], "two distinct children's blocks");
    let stacked = s2.stack(&blocks).expect("the stack");
    for (c, b) in blocks.iter().enumerate() {
        assert_eq!(s2.child_block(&stacked, c), &b[..], "child {c}'s block");
    }
    assert!(matches!(s2.stack(&blocks[..1]), Err(e) if e.contains("1 blocks for 2 children")), "one block for two children");

    // The Aux run: child 1's cells one column bit above child 0's.
    let (_, [views, _]) = c0.own_views();
    let auxes: Vec<&[F128]> = w.children.iter().map(|c| c.aux()).collect();
    let nu_cells = views.nu_cells;
    let lens: Vec<usize> = auxes.iter().map(|a| a.len()).collect();
    let run_of = |cap: usize| morps_snark::recursion::proof::AuxRun::of(&[(nu_cells, 2)], &lens, &[cap]).and_then(|r| r.place(&auxes));
    let run = run_of(auxes[1].len()).expect("the run");
    assert_eq!(&run[1 << nu_cells..], auxes[1], "child 1 at the stride");
    assert!(matches!(run_of((1 << nu_cells) + 1), Err(e) if e.contains("the last at")), "a capacity past the stride");
    // The stacked views' one claim row against the run, as bits.
    let bits: Vec<F128> = run
        .iter()
        .flat_map(|x| {
            let v = x.to_u128();
            (0..128).map(move |u| F128::from_u128((v >> u) & 1))
        })
        .collect();
    let vb = morps_snark::wiring::padded::ViewsBits::new(&views);
    let (vr, vc) = (vb.nu_rows() + 2, vb.nu_cols() + 2);
    let stack = morps_sumcheck::matrix::Stacked::new(morps_sumcheck::matrix::OffsetLifted::new(&vb, vr, vc, 0), 2).expect("the stack");
    let mut s = SplitMix(0x2C0);
    let (x, r_c) = (s.point(vb.nu_rows()), s.f128());
    let point: Vec<F128> = x.iter().copied().chain([r_c, F128::ZERO]).collect();
    let mut wit = bits.clone();
    wit.resize(1 << vc, F128::ZERO);
    let dot = |a: &[F128], b: &[F128]| a.iter().zip(b).fold(F128::ZERO, |acc, (p, q)| acc + *p * *q);
    let got = dot(&stack.apply_transpose(&eq_table(&point)), &wit);
    let per_child = |c: usize| {
        let lo = (c << nu_cells) * 128;
        dot(&vb.apply_transpose(&eq_table(&x)), &wit[lo..lo + (128 << nu_cells)])
    };
    assert_eq!(got, (F128::ONE + r_c) * per_child(0) + r_c * per_child(1), "one row of V against the blocks folded at r_c");
}

/// **The batched SC consumer over two distinct children**
/// (`docs/recursion.md` §10.3): one Hadamard sumcheck over the children's
/// stacked rows, the child bound last, one `ũ` stream a child, and the
/// short sumcheck on `ẑ` folded at `r_c`. The honest pair checks and every
/// claim is the children's: the one claim row on the stacked views is the
/// children's `Aux` folded at `r_c`, the tile claims are the tables' at the
/// child coordinate, the block claim is the stacked block's. A lie in
/// **either child alone** is refused — its `ũ(ξ)`, a deferred output, an
/// owed point cell, a cell point — and so is the two children's `U`
/// swapped. The landing, its last round the child round: every landing
/// element is bound and `P` is on the wire, the clear mode is the padded
/// one at zero pads, and the padded landing hides the true one.
#[test]
fn the_batched_sc_consumer_checks_two_children() {
    use morps_core::F128;
    use morps_core::channel::{Prover, Verifier, key_elements, public_elems};
    use morps_core::sym::{Native, Plain};
    use morps_snark::recursion::consumer::Sc;
    use morps_snark::recursion::sc::{self as sc_check, ScChildren, ScPoint, ScTables};
    use morps_sumcheck::accumulate::MatrixMleLeaf;
    use morps_sumcheck::matrix::FrobeniusExpanded;

    use morps_iop::keccak::region::tables::HashTables;

    let w = two();
    let (inputs, _) = morps_iop::keccak::sponge::witness_states(&w.layout.lay, &w.absorbed);
    let tables = HashTables::new(w.layout.clone(), morps_iop::keccak::witness::Permuted::new(&inputs));
    let c0 = &w.children[0];
    let row = Sc::row_map(&c0.plan, &w.layout, 0).expect("the row map");
    let sc = Sc::of(&w.layout, 0, &Default::default(), &c0.plan, row).expect("the consumer of two");
    let shape = &sc.shape;
    let [views, rest] = morps_snark::recursion::honest::views(&c0.artifact, &c0.plan, &shape.rest, &AppRows::default()).expect("V and R");
    let mats = morps_snark::recursion::case::deployed_sc_over(
        &w.layout,
        0,
        &Default::default(),
        (&c0.artifact, &c0.plan),
        c0.files.system.as_ref().expect("level.system"),
    )
    .expect("the consumer of two")
    .mats;
    crate::sc_file::agrees(&mats, &views, &rest, 0x5CF2);
    let rb = FrobeniusExpanded::new(&rest);
    let leaf = MatrixMleLeaf { matrix: &rb, digest: [0x5C; 32] };
    let (msg, ch) =
        (tables.bits(tables.layout.groups[0].reads.duplex_msgs).expect("msg"), tables.bits(tables.layout.groups[0].reads.duplex_challenges).expect("ch"));
    let (accs, digests) =
        (tables.bits(tables.layout.groups[0].reads.duplex_accs).expect("accs"), tables.bits(tables.layout.groups[0].reads.duplex_digests).expect("digests"));
    let t = ScTables { msg: msg.words(), ch: ch.words(), link: [accs.words(), digests.words()], app: [&[]; 3] };
    let public: [F128; public_elems(0)] = {
        let [a, b] = key_elements(&w.key);
        let [s0, s1] = state_elements(&w.state);
        [a, b, s0, s1]
    };
    let zs: Vec<&[F128]> = w.children.iter().map(|c| c.z()).collect();
    let honest: Vec<ScPoint<F128>> = w
        .children
        .iter()
        .map(|c| sc.point(&c0.plan.widths, c.z(), &[key_elements(&w.key), state_elements(&w.state)].concat()).expect("a child's point"))
        .collect();
    assert_ne!(honest[0].u, honest[1].u, "two distinct children");
    // The prover's wire, decoded, its claims, and its log: the stream the
    // verifier reads.
    let run = |points: &[ScPoint<F128>]| {
        let mut p = Prover::keyed(Keyed::new(LABEL, &w.public()), Plain);
        let (made, sent) = morps_core::testing::tamper::record(|| {
            sc_check::prove(
                &mut p,
                &sc_check::Stack::of(std::slice::from_ref(shape)).expect("one group"),
                &[ScChildren { widths: &c0.plan.widths, z: &zs, views: &views }],
                &rest,
                std::slice::from_ref(&t),
                &mut ScProving { points, ..ScProving::none() },
            )
        });
        (crate::sc_consumer::landing::hadamard_rounds(&sent), made.expect("the prover runs"), p.log().to_vec())
    };
    let check = |stream: &[u8], points: &[ScPoint<F128>]| {
        let blocks: Vec<Vec<F128>> = points.iter().map(|q| q.block(shape)).collect();
        let stacked = shape.stack(&blocks).expect("the stack");
        let mut v = Verifier::keyed(Keyed::new(LABEL, &w.public()), Native, morps_core::wire::ProofReader::new(stream));
        // The stacked block and the public input are handed in: assumed fixed.
        sc_check::check(
            &mut v,
            &sc_check::Stack::of(std::slice::from_ref(shape)).expect("one group"),
            &ScChecking { block: &stacked.assume_fixed(), public: &public.assume_fixed(), ..ScChecking::none() },
            &leaf,
        )
        .ok()
        .map(|got| got.read_out())
        .filter(|got| mle(&stacked, &got.block[0].point) == got.block[0].eval)
    };
    let (rounds, made, stream) = run(&honest);
    assert_eq!(rounds.len(), shape.nu + 1, "the shared rounds and one child round");
    // No rider: a shared round's scalars are the `ũ` streams', on the first
    // `ν_c`.
    let scalar = <morps_sumcheck::fold::FoldScalar as morps_core::channel::Message>::TAG;
    let u_scalars = rounds[0].iter().filter(|&&t| t == scalar).count();
    assert_eq!(u_scalars, if shape.row.nu_c > 0 { 2 } else { 0 }, "one ũ stream a child");
    let got = check(&stream, &honest).expect("the honest pair checks");
    assert_eq!(got, made, "both sides hold one set of claims");
    // The stacked views' one claim row: the children's Aux folded at r_c.
    let r_c = *got.views.point.last().expect("the child coordinate");
    let x = &got.views.point[..got.views.point.len() - 1];
    let row_of = |c: usize| mle(&views.on_cells(w.children[c].aux()), x);
    assert_eq!(got.views.eval, (F128::ONE + r_c) * row_of(0) + r_c * row_of(1), "one row of V, the children's Aux folded");
    // The tiles at the child coordinate, the tables'.
    let r = &tables.layout.groups[0].reads;
    for (claim, region) in [(&got.msg[0], r.duplex_msgs), (&got.ch[0], r.duplex_challenges), (&got.link[0], r.duplex_accs), (&got.link[0], r.duplex_digests)] {
        let bits = tables.bits(region).expect("a tile");
        let lg = claim.point.len();
        let want = morps_core::mle::eval_bits(bits.words(), lg, &claim.point);
        assert_eq!(want, claim.eval, "{}", tables.layout.spec(region).name);
    }
    assert_eq!(got.owed.len(), 2 * shape.owed.len(), "each child's owed claims");

    // A lie in either child alone.
    for bad in 0..2 {
        let lie = |edit: &dyn Fn(&mut ScPoint<F128>)| {
            let mut points = honest.clone();
            edit(&mut points[bad]);
            let (_, _, stream) = run(&points);
            check(&stream, &points).is_none()
        };
        assert!(lie(&|q| q.u += F128::ONE), "child {bad}'s ũ(ξ)");
        assert!(lie(&|q| q.z[0] += F128::ONE), "child {bad}'s deferred output");
        assert!(lie(&|q| q.points[0] += F128::ONE), "child {bad}'s owed point cell");
        assert!(
            lie(&|q| {
                let mut block = q.block(shape);
                block[shape.block_len() - shape.plan.widths.p.points as usize + shape.plan.cell[0] as usize] += F128::ONE;
                *q = ScPoint::of_block(shape, &block, &[q.key, q.own].concat()).expect("the block");
            }),
            "child {bad}'s cell point"
        );
    }
    // The two children's `ũ(ξ)` swapped.
    let mut swapped = honest.clone();
    (swapped[0].u, swapped[1].u) = (honest[1].u, honest[0].u);
    let (_, _, stream) = run(&swapped);
    assert!(check(&stream, &swapped).is_none(), "the two children's U swapped");

    // **The landing at two children** (S14): the last Hadamard round is
    // the child round, which carries nothing but the vector riders.
    let public_item = w.public();
    let run = crate::sc_consumer::landing::Run {
        keyed: Keyed::new(LABEL, &public_item),
        shape,
        children: ScChildren { widths: &c0.plan.widths, z: &zs, views: &views },
        rest: &rest,
        tables: t,
        points: &honest,
        public,
        leaf: &leaf,
    };
    crate::sc_consumer::landing::the_landing_binds_its_elements(&run);
    crate::sc_consumer::landing::the_clear_landing(&run);
    crate::sc_consumer::landing::the_padded_landing_hides_the_true_one(&run, 8);
}

use crate::sc_consumer::mle;

/// **The batched Query and Path over two distinct children**
/// (`docs/recursion.md` §10.4), on their real tiles: the path
/// steering is one run over the query axis `(q, c)`; the query check is
/// one run whose outer phase lands on the stacked row, whose one lookup
/// reads each child's own cap, whose column folds are one stream a child
/// at its own committed `α_c`, and whose query-axis sum carries the
/// child's weight. Every tile claim is the tables', and
/// a lie about either child alone is refused: a column symbol, a position
/// bit, a cap entry, an element of its row, its `α`.
#[test]
fn the_batched_query_and_path_check_two_children() {
    use morps_core::F128;
    use morps_core::channel::{Prover, Verifier, key_elements};
    use morps_core::sym::{Native, Plain};
    use morps_iop::keccak::region::tables::HashTables;
    use morps_iop::lookup_encode::{query, steering};
    use morps_snark::recursion::consumer::{Path, Query, Sc};

    let w = two();
    let (inputs, _) = morps_iop::keccak::sponge::witness_states(&w.layout.lay, &w.absorbed);
    let tables = HashTables::new(w.layout.clone(), morps_iop::keccak::witness::Permuted::new(&inputs));
    let layout = &w.layout;
    let true_of = |c: &morps_iop::keccak::region::tables::RegionClaim| tables.claim(c.region, &c.point).map(|t| t.value == c.value).unwrap_or(false);

    // The plan of the children's query half: the query set, then the path.
    let c0 = &w.children[0];
    let [Consumer::Query(step), Consumer::Path(pd)] = &morps_snark::recursion::lower::of(layout, 0).expect("the plan")[..] else {
        panic!("the plan is the query set, then the path")
    };
    // The path steering over both children's queries.
    let mut sp = Prover::new(LABEL, Plain);
    let sclaims = Path::prove(&mut sp, &tables, &tables.layout.groups[0].reads, pd).expect("the steering proves");
    let p = pd.path;
    let got = steering::run_steering(&mut Verifier::new(LABEL, Native, morps_core::wire::ProofReader::new(sp.log())), p.log_bits, p.log_levels, p.log_queries)
        .expect("the steering verifies");
    let vclaims = Path::claims(&tables.layout.groups[0].reads, pd, got).read_out();
    assert_eq!(vclaims, sclaims, "both sides hold one set of path claims");
    for c in &vclaims {
        assert!(true_of(c), "{} is the tables'", tables.layout.spec(c.region).name);
    }

    // The query check: each child's α off its committed block, by index.
    let row = Sc::row_map(&c0.plan, layout, 0).expect("the row map");
    let sc = Sc::of(layout, 0, &Default::default(), &c0.plan, row).expect("the consumer of two");
    let alpha: Vec<Vec<F128>> = w
        .children
        .iter()
        .map(|c| {
            let point = sc.point(&c0.plan.widths, c.z(), &[key_elements(&w.key), state_elements(&w.state)].concat()).expect("a point");
            sc.shape.challenges_of(&point.block(&sc.shape), &step.alphas).expect("the fold's α are point cells")
        })
        .collect();
    assert_ne!(alpha[0], alpha[1], "two distinct children's α");
    let alphas: Vec<&[F128]> = alpha.iter().map(Vec::as_slice).collect();
    let dims = step.dims;
    assert_eq!(dims.lg_k, 1);
    let honest = Query::tables(&tables, &layout.groups[0], &dims).expect("the query tables");
    // The prover runs over a lie on purpose: a dishonest scope.
    let run = |t: &morps_snark::recursion::consumer::QueryTables, alphas: &[&[F128]]| {
        let log = morps_core::honesty::dishonest(|| {
            let mut qp = Prover::new(LABEL, Plain);
            Query::prove_on(&mut qp, &layout.groups[0], &dims, t, alphas).map(|_| qp.log().to_vec())
        })
        .expect("the prover runs");
        let mut v = Verifier::new(LABEL, Native, morps_core::wire::ProofReader::new(&log));
        // The children's α are handed in: assumed fixed (a level reads them
        // off the committed blocks).
        let fa: Vec<Vec<morps_core::sym::Fixed<F128>>> = alpha.iter().map(|a| a.assume_fixed()).collect();
        let refs: Vec<&[morps_core::sym::Fixed<F128>]> = fa.iter().map(Vec::as_slice).collect();
        let got = query::run_query(&mut v, &dims, &refs).ok()?;
        let tiles = Query::claims(&layout.groups[0], v.constants(), &dims, got).ok()?.read_out();
        tiles.iter().all(true_of).then_some(tiles)
    };
    let tiles = run(&honest, &alphas).expect("the honest pair checks and every claim is true");
    assert_eq!(tiles.iter().filter(|c| c.region == layout.groups[0].reads.payload).count(), 2, "one PCS.Cols claim a child");
    // A lie in either child alone.
    let (k, rows) = (dims.log_queries, 1usize << dims.nu);
    for c in 0..2 {
        let q = c << k;
        let mut t = honest.clone();
        t.cols[q * rows + 1] += F128::ONE;
        assert!(run(&t, &alphas).is_none(), "child {c}'s column symbol");
        let mut t = honest.clone();
        t.positions[q] ^= 1;
        assert!(run(&t, &alphas).is_none(), "child {c}'s position bit");
        let mut t = honest.clone();
        let half = t.cap.len() / 2;
        t.cap[c * half] += F128::ONE;
        assert!(run(&t, &alphas).is_none(), "child {c}'s cap entry");
        let mut t = honest.clone();
        let half = t.row.len() / 2;
        t.row[c * half + 1] += F128::ONE;
        assert!(run(&t, &alphas).is_none(), "child {c}'s row");
        let mut lie = alpha.clone();
        *lie[c].last_mut().expect("a row round") += F128::ONE;
        let lying: Vec<&[F128]> = lie.iter().map(Vec::as_slice).collect();
        assert!(run(&honest, &lying).is_none(), "child {c}'s α");
    }
}

/// **A level of arity two proves, verifies, records and extracts**
/// (`docs/recursion.md` §10): the deployed level's statement
/// over two distinct base children — its SC consumer batched over both,
/// its query check and path steering over both children's queries, its
/// committed run both children's `Aux` then `D` — and both sides hold one
/// accumulator: five matrix claims, whatever the children owe.
///
/// The proof is made at a shape stated here: `2^10` full columns, 40
/// committed rows (36 `P`-rows in a box of `2^6`, 3 `L`-rows), a `2^16`
/// domain, 31 queries, a 15-bit query grind and a 1-bit fold grind, the
/// children's `Aux` at the last one's width.
#[test]
fn a_proof_of_two_children_proves_and_verifies() {
    use morps_snark::recursion::chain::proof_in;
    use morps_snark::recursion::fixtures::deployed_case_in;
    let w = workload_over(two_children(), DEPLOYED_CHILD_LABEL, &DEPLOYED_KEY, NULL_STATE);
    let shape = morps_pcs::geometry::PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1 << 6, committed: 36, l_rows: 3, log_wit_cols: 10 },
        log_domain: 16,
        n_queries: 31,
        grind: morps_artifact::security::Grind::new(15, 1),
    };
    let case = deployed_case_in::<2, morps_artifact::mode::Pads>(&w, &shape, w.children[1].aux().len());
    let l = proof_in(w, case, (DEPLOYED_CHILD_LABEL, &[morps_artifact::family::RoleId(0)]), F128::ONE, 0x2C2);
    l.verify().unwrap_or_else(|e| panic!("the level of two: {e}"));
    assert_eq!(l.acc().claims.len(), 5, "one claim a matrix");
    let stats = l.stats();
    eprintln!(
        "a level of two base children: dims {:?}, Aux {} cells, D {} bits, own Aux {}, {} FS blocks, proof {} B, accumulator {:?}",
        l.case().case.cfg.dims,
        l.case().aux.len(),
        l.case().case.unpack.dense.n_bits(),
        stats.own_aux,
        stats.fs_blocks,
        stats.proof_bytes,
        stats.acc
    );
}

/// **The base child's artifact admits at the decider** from its own files
/// (`docs/family-key.md` §15, R1): family admission admits every role, and
/// the base child is a role of the deployed and the two-group families.
#[test]
fn the_base_childs_artifact_admits_at_the_decider() {
    use morps_artifact::artifact::Artifact;
    use morps_artifact::mode::Pads;
    let b = base_child(DEPLOYED_CHILD_LABEL, &DEPLOYED_KEY, F128::ONE, 0);
    let c = &b.artifact;
    let bytes = Artifact::<Pads>::assemble_canonical(&morps_core::artifact::Canonical::of(&c.tape), &c.groups, c.application, &c.walk, &c.geometry);
    assert_eq!(morps_core::artifact::hash(&bytes), c.hash, "the bytes are B's");
    let dir = morps_snark::recursion::cache::carts(&b.files).expect("the files emit");
    let store =
        morps_cart::store::MatrixStore::from_files(dir.0.into_iter().map(|(n, x)| (n.into(), morps_cart::AlignedBytes::from_slice(&x)))).expect("the store");
    let mut d = morps_decider::Decider::new(store, morps_snark::recursion::leaf_table());
    assert_eq!(d.admit(&bytes).expect("B admits"), c.hash);
}
