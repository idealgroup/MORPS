//! **A lift is declared, never inferred.** A level holds a smaller matrix
//! placed in its cubes (`morps_sumcheck::matrix::OffsetLifted`), and a decider
//! reads the file the digest names — which is the smaller matrix. What
//! joins the two is the declaration: a `level.matrix_mle` call spells the
//! placement in its param (`morps_sumcheck::accumulate::MatrixMleLeaf`), and an
//! accumulator's claims are placed as the level's configuration declares
//! every matrix, at the low corner of its cubes
//! (`Decider::decide_claims`).
//!
//! So a call wider than its file with no placement is refused rather than
//! read as the low-corner lift, and a declared placement — at a nonzero
//! column block too — evaluates to the placed matrix's extension.

use morps_cart::format::write::Builder;
use morps_cart::store::MatrixStore;
use morps_cart::{AlignedBytes, Artifact as CartArtifact};
use morps_core::artifact;
use morps_core::claim::MatClaim;
use morps_core::claim::Placement;
use morps_core::claim::{Accumulator, ProofConfig};
use morps_core::sym::Leaf;
use morps_core::testing::SplitMix;
use morps_core::trace::{Arg, Build, LeafCall, Tape};
use morps_core::transcript::Transcript;
use morps_core::wire::ProofReader;
use morps_core::{F128, VerifyError};
use morps_decider::{Decider, Error, Request};
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::fold::lift_claim;
use morps_sumcheck::matrix::{DenseMatrix, FoldMatrixProver, OffsetLifted};

use crate::support::{kinds, read_point, setup, stream_of};

/// A matrix as a CART file, entry by entry, and its content hash.
fn cart_of(name: &str, m: &dyn FoldMatrixProver) -> (Vec<u8>, [u8; 32]) {
    let (nr, nc) = (m.nu_rows(), m.nu_cols());
    let mut rows: Vec<Vec<(u32, F128)>> = vec![Vec::new(); 1 << nr];
    for c in 0..1usize << nc {
        let mut e = vec![F128::ZERO; 1 << nc];
        e[c] = F128::ONE;
        for (r, v) in m.apply(&e).into_iter().enumerate() {
            if v != F128::ZERO {
                rows[r].push((c as u32, v));
            }
        }
    }
    let mut b = Builder::new();
    let rs = b.space("row", &[("row", nr as u32)]).unwrap();
    let cs = b.space("col", &[("col", nc as u32)]).unwrap();
    let body = b.csr(nr as u32, &rows);
    b.matrix(name, rs, cs, &[], body).unwrap();
    let bytes = b.build();
    let hash = CartArtifact::parse(&AlignedBytes::from_slice(&bytes)).unwrap().matrix(0).unwrap().content_hash();
    (bytes, hash)
}

/// The inner matrix, `2^2 × 2^3`, and a store holding it and a second,
/// wider one — so a wrong reference has somewhere to land.
struct World {
    m: DenseMatrix,
    other: DenseMatrix,
    store: MatrixStore,
    digest: [u8; 32],
    other_digest: [u8; 32],
}

fn world() -> World {
    let mut r = SplitMix(0x9_1ACE);
    let m = DenseMatrix { nu_rows: 2, nu_cols: 3, entries: r.point(1 << 5) };
    let other = DenseMatrix { nu_rows: 3, nu_cols: 3, entries: r.point(1 << 6) };
    let (fm, digest) = cart_of("m", &m);
    let (fo, other_digest) = cart_of("other", &other);
    let mut store = MatrixStore::new();
    store.add("m.cart".into(), AlignedBytes::from_slice(&fm)).unwrap();
    store.add("other.cart".into(), AlignedBytes::from_slice(&fo)).unwrap();
    World { m, other, store, digest, other_digest }
}

/// A tape whose one call is `level.matrix_mle` with `param` on the
/// matrix `digest` names, over a point of `n` elements read from the proof
/// ([`read_point`]), its output the tape's.
fn one_call(digest: [u8; 32], param: Vec<F128>, n: usize) -> morps_core::artifact::TapeArtifact {
    call_of("level.matrix_mle", digest, param, n)
}

/// [`one_call`] with the call's id `id`.
fn call_of(id: &str, digest: [u8; 32], param: Vec<F128>, n: usize) -> morps_core::artifact::TapeArtifact {
    let nb = Build::default();
    let (reads, point) = read_point(&nb, n);
    let tape = Tape {
        msgs: n as u32,
        challenges: 0,
        inputs: 0,
        z_cells: 0,
        events: reads,
        marks: Vec::new(),
        calls: vec![LeafCall { id: id.into(), param, inputs: point.into_iter().map(Arg::Node).collect(), outs: 1, matrix: Some(0) }],
        checks: vec![],
        relations: Vec::new(),
        outputs: vec![nb.leaf(0, 0)],
        matrices: vec![digest],
        deferred: vec![],
        query_sets: vec![],
        dag: nb.dag(),
    };
    artifact::decode(&artifact::encode_tape(&tape)).expect("the artifact validates")
}

fn run(store: MatrixStore, art: &morps_core::artifact::TapeArtifact, point: &[F128]) -> Result<Vec<F128>, Error> {
    Decider::new(store, kinds()).run(art, &Request { supplied: &[None] }, &mut Transcript::new(b"placement"), ProofReader::new(&stream_of(point)))
}

fn param(v: &[usize]) -> Vec<F128> {
    v.iter().map(|&x| F128::from_u128(x as u128)).collect()
}

/// **A call wider than its file, declaring no placement, is refused** —
/// at the level's cubes it could be the low-corner lift, a block at
/// another offset or another matrix altogether, and the decider does not
/// guess. The same call at the file's own cubes runs.
#[test]
fn an_undeclared_wider_call_is_refused() {
    let w = world();
    let mut r = SplitMix(1);
    let wide = one_call(w.digest, param(&[4, 6]), 10);
    let err = run(w.store, &wide, &r.point(10)).unwrap_err();
    assert!(matches!(err, Error::Shape { .. }), "{err}");
    assert!(err.to_string().contains("no placement is declared"), "{err}");

    let w = world();
    let own = one_call(w.digest, MatrixMleLeaf { matrix: &w.m, digest: w.digest }.param(), 5);
    let (x, y) = (r.point(2), r.point(3));
    let got = run(w.store, &own, &[x.clone(), y.clone()].concat()).expect("its own cubes");
    assert_eq!(got, vec![w.m.mle(&x, &y)]);
}

/// **A call whose point is not its cubes' is refused before it runs**: the
/// matrix's own param, `2 × 3` variables, over a point of four elements.
/// The artifact validates; the decider's input count refuses it.
#[test]
fn a_call_whose_point_is_not_its_cubes_is_refused() {
    let w = world();
    let short = one_call(w.digest, MatrixMleLeaf { matrix: &w.m, digest: w.digest }.param(), 4);
    let err = run(w.store, &short, &SplitMix(4).point(4)).unwrap_err();
    assert_eq!(err, Error::Shape { what: "call 0 has 4 inputs for 2 x 3 variables".into() });
}

/// **A contraction's vector is checked against its call before it runs**
/// (`keccak.fixed_contract`, registered here as `morps-iop` registers it):
/// a vector of two columns, and a vector of `2^5` rows where the call's
/// index spans `2^6`, are refused as shapes.
#[test]
fn a_contraction_of_a_vector_of_another_shape_is_refused() {
    use morps_core::leaf::{EvalShape, LeafKind, LeafTable, Role};
    const CONTRACT: &[LeafKind] = &[LeafKind { id: "keccak.fixed_contract", role: Some(Role::Deferred), shape: Some(EvalShape::Contract) }];
    // A cut of 3 low bits and a high box of 2 local bits over 3 index bits:
    // five inputs, an index of 2^6 (`sparse_mle`'s
    // `a_contraction_reads_the_stored_entries`).
    let param = param(&[3, 1, 3, 0, 1, 1, 7, 3, 1, 3, 0, 1, 1, 4, 2, 2]);
    for (what, m, want) in [
        ("two columns", DenseMatrix { nu_rows: 6, nu_cols: 1, entries: SplitMix(5).point(1 << 7) }, "call 0 contracts a vector, its matrix has 2 columns"),
        ("2^5 rows", DenseMatrix { nu_rows: 5, nu_cols: 0, entries: SplitMix(6).point(1 << 5) }, "call 0 contracts over 2^6 entries, its vector has 32"),
    ] {
        let (file, digest) = cart_of("v", &m);
        let mut store = MatrixStore::new();
        store.add("v.cart".into(), AlignedBytes::from_slice(&file)).unwrap();
        let art = call_of("keccak.fixed_contract", digest, param.clone(), 5);
        let leaves = LeafTable::new(&[morps_core::leaf::KINDS, morps_artifact::leaf::KINDS, CONTRACT]);
        let point = stream_of(&SplitMix(7).point(5));
        let err =
            Decider::new(store, leaves).run(&art, &Request { supplied: &[None] }, &mut Transcript::new(b"placement"), ProofReader::new(&point)).unwrap_err();
        assert_eq!(err, Error::Shape { what: want.into() }, "{what}");
    }
}

/// **A declared placement is evaluated exactly**, at the low corner and
/// at a nonzero column block: the call's param is the one the level's
/// leaf declares for the placed matrix, and the decider's value is the
/// placed matrix's extension — which a low-corner reading of the same
/// file would not give at a nonzero block.
#[test]
fn a_declared_lift_is_evaluated_at_its_offset() {
    let mut r = SplitMix(2);
    for block in [0usize, 1, 5] {
        let w = world();
        let placed = OffsetLifted::new(&w.m, 4, 6, block << 3);
        let leaf = MatrixMleLeaf { matrix: &placed, digest: w.digest };
        assert_eq!(leaf.param(), param(&[4, 6, 2, 3, block << 3]), "block {block}: the declaration");
        let art = one_call(w.digest, leaf.param(), 10);
        let (x, y) = (r.point(4), r.point(6));
        let want = placed.mle_rows(&[&x], &y)[0];
        assert_eq!(leaf.eval(&[x.clone(), y.clone()].concat()), vec![want], "block {block}: the level's value");
        let got = run(w.store, &art, &[x.clone(), y.clone()].concat()).expect("a declared lift runs");
        assert_eq!(got, vec![want], "block {block}: the file placed as declared");
        let low = OffsetLifted::new(&w.m, 4, 6, 0).mle_rows(&[&x], &y)[0];
        assert_eq!(block == 0, low == want, "block {block}: the low corner is another object");
    }

    // Lifts compose: a low-corner lift of a placed matrix declares the
    // file and the sum of the offsets.
    let w = world();
    let inner = OffsetLifted::new(&w.m, 3, 5, 3 << 3);
    let nested = OffsetLifted::new(&inner, 4, 6, 0);
    assert_eq!(nested.placement(), Placement::Lifted { inner: (2, 3), col_offset: 24 });
    let leaf = MatrixMleLeaf { matrix: &nested, digest: w.digest };
    let (x, y) = (r.point(4), r.point(6));
    let got = run(w.store, &one_call(w.digest, leaf.param(), 10), &[x.clone(), y.clone()].concat()).unwrap();
    assert_eq!(got, vec![nested.mle_rows(&[&x], &y)[0]], "the composed placement");
    // And a placement that moves nothing is the matrix's own.
    assert_eq!(OffsetLifted::new(&w.m, 2, 3, 0).placement(), Placement::Own);
}

/// **A declaration the file does not fit is refused**: a placement of a
/// matrix of other cubes than the file's (the call names the wrong one),
/// a block off its alignment or past the cube, and a placement spelled
/// out that moves nothing.
#[test]
fn a_declaration_the_file_does_not_fit_is_refused() {
    let mut r = SplitMix(3);
    let cases: [(&str, bool, Vec<F128>); 5] = [
        ("the wrong matrix", true, param(&[4, 6, 2, 3, 0])),
        ("another file's cubes", false, param(&[4, 6, 3, 3, 0])),
        ("a misaligned block", false, param(&[4, 6, 2, 3, 4])),
        ("a block past the cube", false, param(&[4, 6, 2, 3, 64])),
        ("a lift that moves nothing", false, param(&[2, 3, 2, 3, 0])),
    ];
    for (what, other, p) in cases {
        let w = world();
        let n = (p[0].to_u128() + p[1].to_u128()) as usize;
        let digest = if other { w.other_digest } else { w.digest };
        let err = run(w.store, &one_call(digest, p, n), &r.point(n)).unwrap_err();
        assert!(matches!(err, Error::Shape { .. }), "{what}: {err}");
    }
    // A param of neither form.
    let w = world();
    let err = run(w.store, &one_call(w.digest, param(&[2]), 5), &r.point(5)).unwrap_err();
    assert!(setup(&err).contains("[rows, cols] or"), "{err}");
}

/// **An accumulator's claims decide at the configuration's placement**:
/// each matrix's file at the low corner of the level's cubes, each claim
/// zero-extended there — one matrix at the level's own cubes, one lifted,
/// both true and decided, a false one refused, and a claim or a file
/// wider than the level refused as a shape.
#[test]
fn claims_decide_at_the_declared_placement() {
    let mut r = SplitMix(4);
    let w = world();
    let cfg = ProofConfig::at_master_dims(vec![w.other_digest, w.digest], (4, 6));
    let claim = |m: &DenseMatrix, r: &mut SplitMix| {
        let (rp, cp) = (r.point(m.nu_rows), r.point(m.nu_cols));
        let value = m.mle(&rp, &cp);
        MatClaim::tensor(morps_core::claim::MatPoint::new(&rp, &cp), value)
    };
    // The first at its own cubes, the second lifted to the level's.
    let lifted = lift_claim(&claim(&w.m, &mut r), cfg.dims);
    let acc = Accumulator { claims: vec![claim(&w.other, &mut r), lifted.clone()], owed: Vec::new() };
    let d = Decider::new(w.store, kinds());
    d.decide_claims(&cfg, &acc).expect("both claims are the files'");
    // A lifted point off the corner: the value is the placed matrix's.
    let (rp, cp) = (r.point(4), r.point(6));
    let placed = OffsetLifted::new(&w.m, 4, 6, 0);
    let off = MatClaim { at: morps_core::claim::MatPoint::new(&rp, &cp), value: placed.mle_rows(&[&rp], &cp)[0], ..lifted };
    let acc2 = Accumulator { claims: vec![acc.claims[0].clone(), off], owed: Vec::new() };
    d.decide_claims(&cfg, &acc2).expect("a claim anywhere on the level's cubes");

    let mut bad = acc2.clone();
    bad.claims[1].value += F128::ONE;
    assert_eq!(d.decide_claims(&cfg, &bad), Err(VerifyError::Reject { at: "matrix claim", index: 1 }.into()), "a false claim");
    let mut wide = acc2.clone();
    let at = &wide.claims[1].at;
    wide.claims[1].at = morps_core::claim::MatPoint::new(at.rows(), &[at.cols(), &[F128::ONE]].concat());
    assert!(matches!(d.decide_claims(&cfg, &wide), Err(Error::Shape { .. })), "a claim wider than the level");
    let narrow = ProofConfig { dims: (2, 3), ..cfg.clone() };
    assert!(matches!(d.decide_claims(&narrow, &acc), Err(Error::Shape { .. })), "a file wider than the level");
    // And the store evaluates only what a placement declares.
    let at_own = morps_decider::leaf::mle(d.store(), &w.digest, Placement::Own, &rp, &cp);
    assert!(matches!(at_own, Err(Error::Shape { .. })), "an undeclared lift");
}

/// **A matrix carried at its own cubes decides there, whatever the
/// level's** (`docs/recursion.md` §3.7): `other`, 3 × 3, in
/// a level of 2 × 6 — wider than the level's rows, which the low-corner
/// placement refuses — declared `Placed::Own(3, 3)`, its claim at its own
/// cubes, decided; a false one refused; the same claim under a declaration
/// of other cubes, or with a point of other cubes, refused as a shape.
#[test]
fn a_matrix_carried_at_its_own_cubes_decides_there() {
    use morps_core::claim::Placed;
    let mut r = SplitMix(5);
    let w = world();
    let mut cfg = ProofConfig::at_master_dims(vec![w.other_digest, w.digest], (2, 6));
    cfg.placed[0] = Placed::Own(3, 3);
    let (rp, cp) = (r.point(3), r.point(3));
    let own = MatClaim::tensor(morps_core::claim::MatPoint::new(&rp, &cp), w.other.mle(&rp, &cp));
    let (rp, cp) = (r.point(2), r.point(6));
    let placed = OffsetLifted::new(&w.m, 2, 6, 0);
    let low = MatClaim::tensor(morps_core::claim::MatPoint::new(&rp, &cp), placed.mle_rows(&[&rp], &cp)[0]);
    let acc = Accumulator { claims: vec![own, low], owed: Vec::new() };
    let d = Decider::new(w.store, kinds());
    d.decide_claims(&cfg, &acc).expect("the own-cube claim and the lifted one");
    let mut bad = acc.clone();
    bad.claims[0].value += F128::ONE;
    assert_eq!(d.decide_claims(&cfg, &bad), Err(VerifyError::Reject { at: "matrix claim", index: 0 }.into()), "a false own-cube claim");
    let mut other = cfg.clone();
    other.placed[0] = Placed::Own(3, 4);
    assert!(matches!(d.decide_claims(&other, &acc), Err(Error::Shape { .. })), "a declaration of other cubes");
    let at_master_dims = ProofConfig::at_master_dims(cfg.digests.clone(), cfg.dims);
    assert!(matches!(d.decide_claims(&at_master_dims, &acc), Err(Error::Shape { .. })), "the same matrix at the level's dims");
}
