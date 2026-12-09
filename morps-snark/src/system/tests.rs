//! The system protocol as a standalone fragment (`docs/zk-pads.md` §5):
//! a toy committed vector `(m, z, d, h)` held in memory, random
//! sparse systems over `u = (p ‖ x ‖ m ‖ z ‖ d)` that a witness satisfies
//! or violates, and the verifier's three hand-ons — the rows `K₁`, `K₂`
//! and the hidden half's claim — discharged by direct evaluation against
//! the in-memory vector (the opening's job in a level).

use super::*;
#[path = "../../tests/support/toy.rs"]
mod toy;
use morps_core::channel::{Message, Tag};
use morps_core::honesty::dishonest;
use morps_core::mle::Bound;
use morps_core::sym::{Affine, Fixed, Native, PadCursor, Padded, Padding, Plain, Slot, Unit, Zero};
use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
use morps_core::testing::{SplitMix, bound};
use morps_core::trace::{Event, Trace};
use morps_core::wire::ProofReader;
use morps_sumcheck::accumulate::MatrixMleLeaf;
use toy::{Toy, ToyShape};

const LABEL: &[u8] = b"morps-system-fragment";
/// Stands for `level.system`'s CART content hash (the compile step's).
const DIGEST: [u8; 32] = [0x5A; 32];

const SMALL: ToyShape = ToyShape { n_g: 4, l_p: 3, l_x: 4, n_pads: 11, log_block: 2 };
/// The deployed shapes' boxes (`docs/zk-pads.md` §2.3): `n_g = 12`, `n_y = 14`.
const DEPLOYED: ToyShape = ToyShape { n_g: 12, l_p: 12, l_x: 12, n_pads: 2_784, log_block: 10 };
const SHAPES: [ToyShape; 4] =
    [SMALL, ToyShape { n_g: 6, l_p: 5, l_x: 6, n_pads: 45, log_block: 3 }, ToyShape { n_g: 9, l_p: 8, l_x: 7, n_pads: 100, log_block: 6 }, DEPLOYED];

/// The stacked matrix's leaf over a toy's data, and the public half's
/// vectors as one domain's values: public inputs of the run (named, not
/// baked, on a recording, so a tape is the shape's).
struct ToyLeaves<'a> {
    system: MatrixMleLeaf<'a>,
    toy: &'a Toy,
}

impl<'a> ToyLeaves<'a> {
    fn of(toy: &'a Toy) -> Self {
        Self { system: MatrixMleLeaf { matrix: toy.stack.matrix(), digest: DIGEST }, toy }
    }

    /// `p` and `x` as `v`'s values.
    fn vectors<D: morps_core::sym::Domain>(&self, v: &mut Verifier<'_, D>) -> (Vec<D::Val>, Vec<D::Val>) {
        let mut wrap = |xs: &[F128]| -> Vec<D::Val> { xs.iter().map(|&x| morps_core::sym::assume_input(v.domain_mut(), x)).collect() };
        (wrap(&self.toy.p), wrap(&self.toy.x))
    }

    /// Verify `v`'s stream against the toy.
    fn verify<D: morps_core::sym::Domain>(&self, v: &mut Verifier<'_, D>) -> Result<Landed<D::Val>, VerifyError> {
        let (p, x) = self.vectors(v);
        verify(v, &self.toy.layout, &Terminal { system: &self.system, p: &p, x: &x })
    }
}

/// Prove over `u` with the system pads `h` (a padded run), the statement
/// bound first.
fn prove_padded(toy: &Toy, u: &[F128], h: &[F128]) -> (Vec<u8>, Landed<F128>) {
    let mut pads = PadCursor::new(h.to_vec());
    let mut pr = Prover::over(bound(LABEL, &toy.statement()), Padding::new(&mut pads));
    let out = prove(&mut pr, &toy.stack, &toy.layout, u);
    let log = pr.log().to_vec();
    assert_eq!(pads.next_slot() as usize, toy.layout.slots(), "the fragment claims its slots");
    (log, out)
}

/// Prove in the clear (`Plain`): the textbook values on the wire.
fn prove_plain(toy: &Toy) -> (Vec<u8>, Landed<F128>) {
    let mut pr = Prover::over(bound(LABEL, &toy.statement()), Plain);
    let out = prove(&mut pr, &toy.stack, &toy.layout, &toy.u());
    (pr.log().to_vec(), out)
}

/// The committed vector the opening would hold: the system pads `h` (by
/// slot), the IOP pads `m`, the block `z`, the free cells `d`.
struct Committed<'a> {
    h: &'a [F128],
    m: &'a [F128],
    z: &'a [F128],
    d: [F128; 2],
}

impl Committed<'_> {
    fn of<'a>(toy: &'a Toy, h: &'a [F128]) -> Committed<'a> {
        Committed { h, m: &toy.m, z: &toy.z, d: toy.d }
    }

    fn slot(&self, s: &Slot) -> F128 {
        match s {
            Slot::Msg(t) => self.h[*t as usize],
            other => panic!("system rows name system pads only, not {other:?}"),
        }
    }

    /// The hidden half's evaluation at `r′`, through its field tensors over
    /// the runs, each read off the committed cells.
    fn hidden_at(&self, layout: &ULayout, r: &[F128]) -> F128 {
        layout.hidden_tensors(r).iter().fold(F128::ZERO, |acc, t| {
            let cells: Vec<F128> = (0..1usize << t.run.log_len)
                .map(|c| match t.run.of {
                    RunOf::Pads { first } => self.m.get(first + c).copied().unwrap_or(F128::ZERO),
                    RunOf::Block => self.z.get(c).copied().unwrap_or(F128::ZERO),
                    RunOf::Free => self.d[c],
                })
                .collect();
            acc + t.coeff * morps_core::mle::eval_mle(&cells, &t.point)
        })
    }
}

/// Why a padded proof is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Refusal {
    Walk(String),
    K1,
    K2,
    Hidden,
}

/// The whole verdict on a padded proof: the walk under the padded meaning,
/// the end of the stream, the rows `K₁`, `K₂` at the committed pads, and
/// the hidden half's claim against the committed runs.
fn verify_padded(toy: &Toy, proof: &[u8], cm: &Committed<'_>) -> Result<Landed<Fixed<Affine<F128>>>, Refusal> {
    let lv = ToyLeaves::of(toy);
    let mut v = Verifier::over(bound(LABEL, &toy.statement()), Padded::<F128, Unit>::at_scale(), ProofReader::new(proof));
    let landed = lv.verify(&mut v).map_err(|e| Refusal::Walk(format!("{e:?}")))?;
    v.finish().map_err(|e| Refusal::Walk(format!("{e:?}")))?;
    let rows = v.domain().rows().to_vec();
    assert_eq!(rows.len(), 2, "the fragment states K₁ and K₂");
    for (row, refusal) in rows.iter().zip([Refusal::K1, Refusal::K2]) {
        assert!(row.linear_part().iter().all(|(s, _)| matches!(s, Slot::Msg(_))), "rows over system pads only");
        if row.eval(|s| cm.slot(s)) != F128::ZERO {
            return Err(refusal);
        }
    }
    let point = public(&landed.hidden.point);
    if landed.hidden.eval.get().eval(|s| cm.slot(s)) != cm.hidden_at(&toy.layout, &point) {
        return Err(Refusal::Hidden);
    }
    Ok(landed)
}

/// The whole verdict on an unpadded proof at `Native`: `K₁`, `K₂` decided,
/// the hidden claim's value `y_hid` against the committed runs.
fn verify_native(toy: &Toy, proof: &[u8]) -> Result<Landed<Fixed<F128>>, Refusal> {
    let lv = ToyLeaves::of(toy);
    let mut v = Verifier::over(bound(LABEL, &toy.statement()), Native, ProofReader::new(proof));
    let landed = lv.verify(&mut v).map_err(|e| Refusal::Walk(format!("{e:?}")))?;
    v.finish().map_err(|e| Refusal::Walk(format!("{e:?}")))?;
    let cm = Committed::of(toy, &[]);
    let point: Vec<F128> = landed.hidden.point.iter().map(|x| *x.get()).collect();
    if *landed.hidden.eval.get() != cm.hidden_at(&toy.layout, &point) {
        return Err(Refusal::Hidden);
    }
    Ok(landed)
}

fn public(v: &[Fixed<Affine<F128>>]) -> Vec<F128> {
    v.iter().map(|x| x.public().expect("a public value")).collect()
}

// ------------------------------------------------------------ completeness

/// The layout's own arithmetic: the hidden tensors sum to `ũ_hid`, `ũ_pub`
/// is the public half's extension, and the halves recombine to `ũ`; the
/// runs are aligned, descending and disjoint; at the deployed boxes
/// `n_y = 14` (§2.3).
#[test]
fn the_layout_splits_u_into_its_halves() {
    for shape in SHAPES {
        let toy = Toy::new(shape, 7);
        let l = &toy.layout;
        let u = toy.u();
        let mut rng = SplitMix(11);
        let r: Vec<F128> = (0..l.n_y).map(|_| rng.f128()).collect();
        let (rp, top) = (&r[..l.n_y - 1], r[l.n_y - 1]);
        let cm = Committed::of(&toy, &[]);
        let hid = cm.hidden_at(l, rp);
        assert_eq!(hid, morps_core::mle::eval_mle(&u[l.half()..], rp), "{shape:?}: the tensors are ũ_hid");
        let with = |v: &[F128], k: usize| -> Vec<F128> { v.iter().chain(&rp[..k]).copied().collect() };
        let p_at = CoeffMle { l_p: l.l_p, len: toy.p.len() }.eval(&with(&toy.p, l.l_p))[0];
        let x_at = SentMle { l_x: l.l_x, len: toy.x.len() }.eval(&with(&toy.x, l.l_x))[0];
        let pubv = l.u_pub(rp, &p_at, &x_at);
        assert_eq!(pubv, morps_core::mle::eval_mle(&u[..l.half()], rp), "{shape:?}: ũ_pub from p̃, x̃");
        assert_eq!((F128::ONE + top) * pubv + top * hid, morps_core::mle::eval_mle(&u, &r), "{shape:?}: ũ");
        let mut end = 0;
        for w in l.runs.windows(2) {
            assert!(w[0].log_len >= w[1].log_len, "descending");
        }
        for run in &l.runs {
            assert_eq!(run.at % (1 << run.log_len), 0, "aligned");
            assert_eq!(run.at, end, "contiguous");
            end += 1 << run.log_len;
        }
        assert!(end <= l.half());
    }
    let deployed = ULayout::new(12, 12, 12, 2_784, Some(10)).unwrap();
    assert_eq!((deployed.n_g, deployed.n_y, deployed.system_pads(), deployed.slots()), (12, 14, 65, 68), "§5.7's counts");
    let sizes: Vec<usize> = deployed.runs.iter().map(|r| 1 << r.log_len).collect();
    assert_eq!(sizes, [2048, 1024, 512, 256, 2], "§2.3's runs at 2,784 pads, covered as 2,816: three runs for six, 32 cells");
}

/// Honest padded runs at several sizes, up to the deployed boxes: the walk
/// passes, `K₁` and `K₂` hold at the committed pads, the hidden claim holds
/// on the committed runs, and the verifier's view agrees with the prover's.
#[test]
fn honest_padded_runs_verify() {
    for (i, shape) in SHAPES.into_iter().enumerate() {
        let toy = Toy::new(shape, 100 + i as u64);
        let h = toy.pads(200 + i as u64);
        let (proof, out) = prove_padded(&toy, &toy.u(), &h);
        assert_eq!(proof.len(), 16 * toy.layout.slots());
        let landed = verify_padded(&toy, &proof, &Committed::of(&toy, &h)).unwrap_or_else(|e| panic!("{shape:?}: {e:?}"));
        assert_eq!(public(&landed.r_x), out.r_x);
        assert_eq!(public(&landed.r_y), out.r_y);
        assert_eq!(public(&landed.landing), out.landing);
        assert_eq!(landed.matrix.public(), Some(out.matrix), "the deferred evaluation is the prover's");
        assert_eq!(landed.hidden.eval.get().eval(|s| Committed::of(&toy, &h).slot(s)), out.hidden.eval);
        // q is public: (U·p)~(r_x), computable from p and r_x alone.
        let q = morps_core::mle::eval_mle(&toy.stack.apply_block(0, &toy.u()), &out.r_x);
        assert_eq!(q, out.landing[0], "{shape:?}: q = (U·p)~(r_x)");
    }
}

/// The standalone fragment at `Native` on an unpadded proof: `K₁`, `K₂`
/// decided on the spot.
#[test]
fn honest_clear_runs_verify_natively() {
    for (i, shape) in SHAPES.into_iter().enumerate() {
        let toy = Toy::new(shape, 300 + i as u64);
        let (proof, _) = prove_plain(&toy);
        let _ = verify_native(&toy, &proof).unwrap_or_else(|e| panic!("{shape:?}: {e:?}"));
    }
}

/// **The clear mode** (`docs/zk-pads.md` §8): zero pads send the textbook
/// values, byte for byte the `Plain` prover's; the padded meaning at
/// [`Zero`] states `K₁`, `K₂` as constant rows, both zero; the hidden
/// claim is `y_hid` against the runs.
#[test]
fn the_clear_mode_sends_the_textbook_values() {
    let toy = Toy::new(SHAPES[1], 400);
    let zeros = vec![F128::ZERO; toy.layout.slots()];
    let (padded, _) = prove_padded(&toy, &toy.u(), &zeros);
    let (plain, _) = prove_plain(&toy);
    assert_eq!(padded, plain, "zero pads are the textbook proof");
    let lv = ToyLeaves::of(&toy);
    let mut v = Verifier::over(bound(LABEL, &toy.statement()), Padded::<F128, Zero>::at_scale(), ProofReader::new(&plain));
    let landed = lv.verify(&mut v).unwrap();
    v.finish().unwrap();
    let rows = v.domain().rows().to_vec();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.linear_part().is_empty() && r.constant_part().is_zero()), "K₁, K₂ decided at pad scale zero");
    assert!(landed.hidden.eval.get().linear_part().is_empty());
    let point = public(&landed.hidden.point);
    assert_eq!(landed.hidden.eval.public(), Some(Committed::of(&toy, &[]).hidden_at(&toy.layout, &point)));
}

/// Proving is a function of its inputs: the same pads give the same bytes,
/// fresh pads different ones.
#[test]
fn the_transcript_is_deterministic() {
    let toy = Toy::new(SMALL, 500);
    let h = toy.pads(1);
    let (a, _) = prove_padded(&toy, &toy.u(), &h);
    let (b, _) = prove_padded(&toy, &toy.u(), &h);
    assert_eq!(a, b);
    let (c, _) = prove_padded(&toy, &toy.u(), &toy.pads(2));
    assert_ne!(a, c);
}

/// `0x38` is the landing's tag, arity three, registered; the phases'
/// shapes are the schedule §3.2 names.
#[test]
fn the_landing_is_registered_at_0x38() {
    assert_eq!((SystemLanding::TAG, SystemLanding::ARITY), (0x38, 3));
    assert_eq!(Tag::from_u8(0x38), Some(Tag::SystemLanding));
    assert_eq!(Tag::SystemLanding.name(), "SystemLanding");
    assert!(Tag::ALL.contains(&Tag::SystemLanding));
    let l = ULayout::new(12, 12, 12, 2_784, Some(10)).unwrap();
    assert_eq!(PHASE_ONE.len(l.n_g) + PHASE_TWO.len(l.n_y), 12 + 1 + 14 + 1);
    assert_eq!(PHASE_ONE.elements(l.n_g) + PHASE_TWO.elements(l.n_y), l.slots());
}

// ------------------------------------------------------------ soundness

/// A wrong product in the witness makes the claim `0` false: the run is
/// refused, padded and clear.
#[test]
fn a_wrong_product_is_refused() {
    for (i, shape) in SHAPES[..3].iter().copied().enumerate() {
        let honest = Toy::new(shape, 600 + i as u64);
        for r in [0, honest.outputs.len() - 1] {
            let toy = honest.with_wrong_product(r, F128::from_u128(0x1234 + r as u128));
            assert_ne!(toy.stack.gate_sum(&toy.u()), F128::ZERO);
            let h = toy.pads(7);
            let (proof, _) = dishonest(|| prove_padded(&toy, &toy.u(), &h));
            assert_eq!(verify_padded(&toy, &proof, &Committed::of(&toy, &h)).unwrap_err(), Refusal::K1, "{shape:?}");
            let (proof, _) = dishonest(|| prove_plain(&toy));
            assert_eq!(
                verify_native(&toy, &proof).err(),
                Some(Refusal::Walk(format!("{:?}", morps_core::VerifyError::Reject { at: "system: phase one", index: 0 }))),
                "{shape:?}"
            );
        }
    }
}

/// The tamper harness over the padded proof: every bit of every element
/// moved on the wire, and every message lied about with the later ones
/// honest on the re-derived transcript (each round coefficient, each
/// landing value, `y_hid`), all refused; every message bound.
#[test]
fn every_tampered_element_is_refused() {
    let toy = Toy::new(SMALL, 700);
    let h = toy.pads(8);
    let cm = Committed::of(&toy, &h);
    let ((proof, _), rec) = record(|| prove_padded(&toy, &toy.u(), &h));
    sweep("system wire", &proof, &Cells::sent(&rec, 0), Plan::Full, |b| verify_padded(&toy, b, &cm).map(|_| ())).assert_sound();
    lie_sweep("system lies", Plan::Full, &[], || prove_padded(&toy, &toy.u(), &h).0, |p| verify_padded(&toy, p, &cm).map(|_| ())).assert_sound();
}

/// A committed cell other than the prover's: each system pad moves `K₁`
/// or `K₂`, each IOP pad, block cell and free cell the hidden claim.
#[test]
fn a_tampered_committed_cell_is_refused() {
    let toy = Toy::new(SMALL, 800);
    let h = toy.pads(9);
    let (proof, _) = prove_padded(&toy, &toy.u(), &h);
    let landing = toy.layout.landing_slots();
    let n_one = 3 * toy.layout.n_g;
    for t in (0..toy.layout.slots()).filter(|t| !landing.contains(t)) {
        let mut h2 = h.clone();
        h2[t] += F128::ONE;
        let want = if t < n_one { Refusal::K1 } else { Refusal::K2 };
        assert_eq!(verify_padded(&toy, &proof, &Committed::of(&toy, &h2)).unwrap_err(), want, "system pad {t}");
    }
    let bump = |v: &[F128], i: usize| {
        let mut w = v.to_vec();
        w[i] += F128::ONE;
        w
    };
    for t in [0, toy.m.len() - 1] {
        let m = bump(&toy.m, t);
        let cm = Committed { h: &h, m: &m, z: &toy.z, d: toy.d };
        assert_eq!(verify_padded(&toy, &proof, &cm).unwrap_err(), Refusal::Hidden, "IOP pad {t}");
    }
    for k in [0, toy.z.len() - 1] {
        let z = bump(&toy.z, k);
        let cm = Committed { h: &h, m: &toy.m, z: &z, d: toy.d };
        assert_eq!(verify_padded(&toy, &proof, &cm).unwrap_err(), Refusal::Hidden, "block cell {k}");
    }
    for w in 0..2 {
        let mut d = toy.d;
        d[w] += F128::ONE;
        let cm = Committed { h: &h, m: &toy.m, z: &toy.z, d };
        assert_eq!(verify_padded(&toy, &proof, &cm).unwrap_err(), Refusal::Hidden, "free cell {w}");
    }
}

/// Phase one by hand, its landing chosen by `land` from the honest one and
/// the chain the verifier will hold (`σ₁` on the coefficients as sent from
/// claim `0`): what a dishonest prover controls.
fn phase_one_landing<S: Sinks>(
    pr: &mut Prover<S>,
    layout: &ULayout,
    mut t: [Vec<F128>; 3],
    land: impl FnOnce(&[F128], [F128; 3], F128) -> [F128; 3],
) -> (Vec<F128>, [F128; 3]) {
    let n_g = layout.n_g;
    pr.run_phase(PHASE_ONE, n_g, |ph| {
        let (rs, sigma) = ph.sum_rounds::<GateRound>("dishonest phase one", n_g, F128::ZERO, |_, prev, _| {
            if let Some(r) = prev {
                t.iter_mut().for_each(|x| fold_top(x, r));
            }
            let [k0, _, k2, k3] = round_sums(t[0].len(), t.each_ref().map(Vec::as_slice), &Cubic);
            (GateRound::new([k0, k2, k3]), None)
        });
        let r = *rs.last().unwrap();
        t.iter_mut().for_each(|x| fold_top(x, r));
        let r_x = rs.into_point_top_first();
        let landing = land(&r_x, [t[0][0], t[1][0], t[2][0]], sigma);
        ph.clear_message(SystemLanding::new(landing));
        (r_x, landing)
    })
}

/// **Choosing `d` does not help** (`docs/zk-pads.md` §13.3 step 6): over a
/// false witness, a prover that picks `a` after `r_x` so that `K₁` holds —
/// as if it had chosen `d_A` — and then runs phase two honestly over the
/// `u` that `d_A` would give passes `K₁` and `K₂`, and is refused by the
/// hidden claim, which reads the committed `d_A`.
#[test]
fn choosing_the_free_cell_after_r_x_is_refused() {
    let toy = Toy::new(SHAPES[1], 900).with_wrong_product(0, F128::from_u128(77));
    let h = toy.pads(10);
    let j_a = toy.stack.free_gates()[0];
    let (proof, _) = dishonest(|| {
        let mut pads = PadCursor::new(h.clone());
        let mut pr = Prover::over(bound(LABEL, &toy.statement()), Padding::new(&mut pads));
        let u = toy.u();
        let tables = [0, 1, 2].map(|k| toy.stack.apply_block(k, &u));
        let mut chosen = None;
        let (r_x, landing) = phase_one_landing(&mut pr, &toy.layout, tables, |r_x, [q, a, b], sigma| {
            let a2 = sigma * (q * b).invert().unwrap();
            let e = morps_field::eq_table(r_x)[j_a];
            chosen = Some(toy.d[0] + (a2 + a) * e.invert().unwrap());
            [q, a2, b]
        });
        let mut u2 = u.clone();
        u2[toy.layout.col_d(0)] = chosen.unwrap();
        assert_eq!(morps_core::mle::eval_mle(&toy.stack.apply_block(1, &u2), &r_x), landing[1], "the chosen d_A lands on a");
        let out = phase_two(&mut pr, &toy.stack, &toy.layout, &u2, r_x, landing);
        (pr.log().to_vec(), out)
    });
    assert_eq!(verify_padded(&toy, &proof, &Committed::of(&toy, &h)).unwrap_err(), Refusal::Hidden);
}

/// **A wrong `q`** with `a` rescaled so that `q·a·b` (and `K₁`) is kept:
/// phase two then starts from a false claim, and `K₂` refuses it.
#[test]
fn a_wrong_q_is_refused() {
    let toy = Toy::new(SHAPES[1], 1000);
    let h = toy.pads(11);
    let (proof, _) = dishonest(|| {
        let mut pads = PadCursor::new(h.clone());
        let mut pr = Prover::over(bound(LABEL, &toy.statement()), Padding::new(&mut pads));
        let u = toy.u();
        let tables = [0, 1, 2].map(|k| toy.stack.apply_block(k, &u));
        let (r_x, landing) = phase_one_landing(&mut pr, &toy.layout, tables, |_, [q, a, b], _| {
            let q2 = q + F128::from_u128(5);
            [q2, q * a * q2.invert().unwrap(), b]
        });
        let out = phase_two(&mut pr, &toy.stack, &toy.layout, &u, r_x, landing);
        (pr.log().to_vec(), out)
    });
    assert_eq!(verify_padded(&toy, &proof, &Committed::of(&toy, &h)).unwrap_err(), Refusal::K2);
}

// ------------------------------------------------------------ zero knowledge

/// **The free cells** (`docs/zk-pads.md` §5.2): at the run's `r_x`, moving
/// `d_A` by `Δ` moves `a = (A·u)~(r_x)` by exactly `eq(r_x, j_A)·Δ` and `q`,
/// `b` not at all; `d_B` likewise moves `b` alone. The gate sum does not
/// move (the free gates' products are zero whatever the cells hold), so the
/// moved `u` is as honest a witness: proved over it, the landing is the
/// shifted one and the run verifies against the moved committed cell.
#[test]
fn a_free_cell_moves_its_landing_value_by_eq_times_delta() {
    let toy = Toy::new(SHAPES[2], 1100);
    let h = toy.pads(12);
    let (_, out) = prove_padded(&toy, &toy.u(), &h);
    let e = morps_field::eq_table(&out.r_x);
    let landing_at = |u: &[F128], r_x: &[F128]| [0, 1, 2].map(|k| morps_core::mle::eval_mle(&toy.stack.apply_block(k, u), r_x));
    assert_eq!(landing_at(&toy.u(), &out.r_x), out.landing);
    for (w, delta) in [(0usize, F128::from_u128(0xd1)), (1, F128::from_u128(0xd2))] {
        let mut u = toy.u();
        u[toy.layout.col_d(w)] += delta;
        assert_eq!(toy.stack.gate_sum(&u), F128::ZERO, "the free gates add nothing to the sum");
        let j = toy.stack.free_gates()[w];
        assert_ne!(e[j], F128::ZERO);
        let mut want = out.landing;
        want[1 + w] += e[j] * delta;
        assert_eq!(landing_at(&u, &out.r_x), want, "free cell {w}: the landing moves by eq(r_x, j)·Δ in its value alone");
        let (proof, out2) = prove_padded(&toy, &u, &h);
        assert_eq!(landing_at(&u, &out2.r_x), out2.landing);
        let mut d = toy.d;
        d[w] += delta;
        let _ = verify_padded(&toy, &proof, &Committed { h: &h, m: &toy.m, z: &toy.z, d }).unwrap();
    }
}

/// **Lemma Z's budget**: over fresh system pads and free cells, the witness
/// fixed, every element the fragment sends is new each run (no repeat at
/// any position across runs) and its bits are balanced; `q` alone is
/// derived, and it is `(U·p)~(r_x)` of the run's public `r_x`.
#[test]
fn every_sent_element_looks_uniform() {
    let toy = Toy::new(SHAPES[1], 1200);
    let runs = 48;
    let slots = toy.layout.slots();
    let q_slot = toy.layout.landing_slots().start;
    let mut seen: Vec<Vec<F128>> = vec![Vec::new(); slots];
    for k in 0..runs {
        let mut rng = SplitMix(5_000 + k);
        let h = toy.pads(10_000 + k);
        let mut u = toy.u();
        u[toy.layout.col_d(0)] = rng.f128();
        u[toy.layout.col_d(1)] = rng.f128();
        let (proof, out) = prove_padded(&toy, &u, &h);
        let elems = morps_core::channel::bytes_as_elements(&proof);
        assert_eq!(elems.len(), slots);
        assert_eq!(elems[q_slot], morps_core::mle::eval_mle(&toy.stack.apply_block(0, &u), &out.r_x), "q is public");
        for (t, e) in elems.into_iter().enumerate() {
            seen[t].push(e);
        }
    }
    for (t, vals) in seen.iter().enumerate() {
        let mut uniq = vals.clone();
        uniq.sort_by_key(|x| x.to_u128());
        uniq.dedup();
        assert_eq!(uniq.len(), runs as usize, "slot {t}: a value repeats across runs");
        if t == q_slot {
            continue;
        }
        let ones: u32 = vals.iter().map(|x| x.to_u128().count_ones()).sum();
        let (n, mean) = (128 * runs as u32, 64 * runs as u32);
        // Five standard deviations of a fair coin over n bits.
        let tol = 5 * ((n / 4) as f64).sqrt() as u32;
        assert!(ones.abs_diff(mean) <= tol, "slot {t}: {ones} ones of {n}");
    }
}

/// **The simulator** (`docs/zk-pads.md` §13.2, Theorem Z): every padded
/// element, `a` and `b` uniform, `q` computed from `p` at the run's `r_x`,
/// the challenges forwarded. The walk accepts the simulated stream, and the
/// three constraints it hands on are satisfied by a committed vector the
/// simulator picks after the fact — each has a pad the others do not
/// share at a nonzero coefficient (`h_y` for the hidden claim, phase two's
/// last `c₀` for `K₂`, phase one's last `c₀` for `K₁`) — which is what the
/// opening's own simulator needs.
#[test]
fn the_simulated_transcript_is_accepted() {
    let toy = Toy::new(SHAPES[1], 1300);
    let l = &toy.layout;
    let mut rng = SplitMix(1301);
    let mut pr = Prover::over(bound(LABEL, &toy.statement()), Plain);
    let (n_g, n_y) = (l.n_g, l.n_y);
    let pu = toy.stack.apply_block(0, &toy.u());
    pr.run_phase(PHASE_ONE, n_g, |ph| {
        let mut rs = Bound::with_capacity(n_g);
        for _ in 0..n_g {
            ph.message(GateRound::new([rng.f128(), rng.f128(), rng.f128()]));
            rs.push(ph.challenge());
        }
        let q = morps_core::mle::eval_mle(&pu, &rs.into_point_top_first());
        ph.clear_message(SystemLanding::new([q, rng.f128(), rng.f128()]));
    });
    pr.challenge();
    pr.run_phase(PHASE_TWO, n_y, |ph| {
        for _ in 0..n_y {
            ph.message(RoundPair::new([rng.f128(), rng.f128()]));
            ph.challenge();
        }
        ph.message(Scalar::new([rng.f128()]));
    });
    let proof = pr.log().to_vec();
    // The walk, under the padded meaning, reads it to the end.
    let lv = ToyLeaves::of(&toy);
    let mut v = Verifier::over(bound(LABEL, &toy.statement()), Padded::<F128, Unit>::at_scale(), ProofReader::new(&proof));
    let landed = lv.verify(&mut v).unwrap();
    v.finish().unwrap();
    let rows = v.domain().rows().to_vec();
    // A committed vector chosen after the fact: any hidden cells (here the
    // toy's), all pads random but three, solved one constraint at a time.
    let mut h = toy.pads(1302);
    let solve = |row: &Affine<F128>, h: &mut Vec<F128>, slot: usize| {
        let coeff = row.linear_part().iter().find(|(s, _)| *s == Slot::Msg(slot as u32)).map(|(_, c)| *c).unwrap();
        h[slot] = F128::ZERO;
        let rest = row.eval(|s| match s {
            Slot::Msg(t) => h[*t as usize],
            Slot::Z(_) => unreachable!(),
        });
        h[slot] = rest * coeff.invert().unwrap();
    };
    let y_slot = l.slots() - 1;
    let point = public(&landed.hidden.point);
    let target = Committed::of(&toy, &[]).hidden_at(l, &point);
    let hidden_row = landed.hidden.eval.get().add(&Affine::constant(target));
    solve(&hidden_row, &mut h, y_slot);
    solve(&rows[1], &mut h, l.slots() - 3);
    solve(&rows[0], &mut h, 3 * (n_g - 1));
    let _ = verify_padded(&toy, &proof, &Committed::of(&toy, &h)).expect("the simulated view is consistent with a committed vector");
}

// ------------------------------------------------------------ recording

/// At `Trace` the fragment's verifier records §3.2 steps 5–10: `n_g`
/// padded `GateRound` reads (kind 0) and squeezes, the landing unpadded
/// (kind 6), `g`, `n_y` padded `RoundPair` reads and squeezes, `y_hid`, and
/// the three leaf calls; its checks are `K₁` and `K₂`, and its tape is a
/// function of the shape alone (two systems, witnesses and pads of one
/// layout, one tape).
#[test]
fn the_traced_fragment_records_the_schedule() {
    let tape_of = |toy: &Toy, h: &[F128]| {
        let mut pads = PadCursor::new(h.to_vec());
        let mut pr = Prover::new(LABEL, Padding::new(&mut pads));
        let _ = prove(&mut pr, &toy.stack, &toy.layout, &toy.u());
        let proof = pr.log().to_vec();
        let lv = ToyLeaves::of(toy);
        let mut v = Verifier::new(LABEL, Trace::new(), ProofReader::new(&proof));
        let _ = lv.verify(&mut v).unwrap();
        v.finish().unwrap();
        v.into_domain().take_tape()
    };
    let a = Toy::new(SMALL, 1400);
    let b = Toy::new(SMALL, 1401);
    let tape = tape_of(&a, &a.pads(1));
    assert_eq!(tape, tape_of(&b, &b.pads(2)), "the tape is the shape's");
    let (n_g, n_y) = (a.layout.n_g, a.layout.n_y);
    let mut want = Vec::new();
    for _ in 0..n_g {
        want.extend([Event::ReadMsg { tag: 0x0B, arity: 3 }, Event::Squeeze]);
    }
    want.extend([Event::ReadClear { tag: 0x38, arity: 3 }, Event::Squeeze, Event::Squeeze]);
    for _ in 0..n_y {
        want.extend([Event::ReadMsg { tag: 0x0C, arity: 2 }, Event::Squeeze]);
    }
    want.push(Event::ReadMsg { tag: 0x0D, arity: 1 });
    assert_eq!(tape.schedule(), want);
    assert_eq!(tape.checks.len(), 2, "K₁ and K₂");
    let ids: Vec<&str> = tape.calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, ["level.matrix_mle", "level.coeff_mle", "level.sent_mle"]);
    assert_eq!(tape.matrices, [DIGEST], "the stacked matrix by its content hash");
    assert_eq!(tape.msgs as usize, a.layout.slots());
}

/// The native verifier's arithmetic at the deployed boxes (`n_g = 12`,
/// `n_y = 14`), leaves aside: measured, and bounded so a regression shows.
#[test]
fn the_native_verifier_s_multiplications() {
    let toy = Toy::new(DEPLOYED, 1500);
    let (proof, _) = prove_plain(&toy);
    let lv = ToyLeaves::of(&toy);
    let mut v = Verifier::over(bound(LABEL, &toy.statement()), morps_core::sym::Counting, ProofReader::new(&proof));
    morps_core::sym::Counting::reset();
    let _ = lv.verify(&mut v).unwrap();
    let muls = morps_core::sym::Counting::total();
    println!("system verifier at n_g = 12, n_y = 14: {muls} multiplications");
    assert!(muls <= 110, "{muls}");
}

/// **The reverse pass is the native row** (`docs/zk-pads.md` §5.5): the
/// fragment's traced checks stated as relations ([`morps_core::relate::relate`]) round-trip the
/// encoding, and a run of them gives the rows the padded domain collects on
/// the same proof, coefficient by coefficient: zero at the committed pads, on
/// the honest proof and with every element moved. At the scale zero the
/// relations carry no term, and the padded domain at that scale, on an
/// unpadded proof, has the same constants.
#[test]
fn the_reverse_pass_is_the_native_row() {
    use morps_core::interp::{Instance, assume_fixed};
    let toy = Toy::new(SMALL, 1600);
    let h = toy.pads(1601);
    let mut pads = PadCursor::new(h.clone());
    let mut pr = Prover::new(LABEL, Padding::new(&mut pads));
    let _ = prove(&mut pr, &toy.stack, &toy.layout, &toy.u());
    let proof = pr.log().to_vec();
    let lv = ToyLeaves::of(&toy);
    let traced = |rh_padded: bool, proof: &[u8]| {
        let mut v = Verifier::new(LABEL, Trace::new(), ProofReader::new(proof));
        let _ = lv.verify(&mut v).unwrap();
        let mut dom = v.into_domain();
        if rh_padded {
            morps_core::relate::relate::<Unit, _>(&mut dom).unwrap();
        } else {
            morps_core::relate::relate::<Zero, _>(&mut dom).unwrap();
        }
        let bytes = morps_core::artifact::encode_tape(&dom.take_tape());
        morps_core::artifact::decode_tape(&bytes).expect("the fragment decodes").0
    };
    let tape = traced(true, &proof);
    assert_eq!(tape.checks.len(), 0);
    let (n_g, n_y) = (toy.layout.n_g, toy.layout.n_y);
    let slots: Vec<Vec<u32>> = tape.relations.iter().map(|r| r.terms.iter().map(|(s, _)| *s).collect()).collect();
    let (one, two) = (3 * n_g as u32, 3 * n_g as u32 + 3);
    assert_eq!(slots[0], (0..one).collect::<Vec<_>>(), "K₁ names phase one's elements");
    assert_eq!(slots[1], (two..two + 2 * n_y as u32 + 1).collect::<Vec<_>>(), "K₂ names phase two's and y_hid");
    let inputs: Vec<F128> = toy.p.iter().chain(&toy.x).copied().collect();
    let (coeff, sent) = (CoeffMle { l_p: toy.layout.l_p, len: toy.p.len() }, SentMle { l_x: toy.layout.l_x, len: toy.x.len() });
    let leaves: Vec<&dyn morps_core::sym::Leaf> = vec![&lv.system, &coeff, &sent];
    let inst = Instance { leaves: &leaves, inputs: &inputs };
    let run = |proof: &[u8]| {
        let mut sponge = morps_core::transcript::Transcript::new(LABEL);
        assume_fixed::run_proof(&tape, &inst, &mut sponge, ProofReader::new(proof)).map(|(r, _)| r.rows)
    };
    let native = |proof: &[u8]| {
        let mut dom = Verifier::new(LABEL, Padded::<F128, Unit>::at_scale(), ProofReader::new(proof));
        let _ = lv.verify(&mut dom).unwrap();
        dom.domain().rows().to_vec()
    };
    let rows = run(&proof).expect("the honest proof runs");
    assert_eq!(rows, native(&proof), "the relations' rows are the padded domain's");
    let cm = Committed::of(&toy, &h);
    assert!(rows.iter().all(|r| r.eval(|s| cm.slot(s)) == F128::ZERO), "zero at the committed pads");
    // Every element moved: the same rows as the domain's, and some row off
    // zero at the committed pads.
    for e in 0..toy.layout.slots() {
        if toy.layout.landing_slots().contains(&e) {
            continue;
        }
        let mut bad = proof.clone();
        bad[16 * e] ^= 1;
        let rows = run(&bad).expect("a tampered proof still runs");
        assert_eq!(rows, native(&bad), "element {e}: the relations' rows are the padded domain's");
        assert!(rows.iter().any(|r| r.eval(|s| cm.slot(s)) != F128::ZERO), "element {e} moved and every row holds");
    }
    // The clear mode: no term, the constants the domain's at the scale zero.
    let mut pr = Prover::new(LABEL, Plain);
    let _ = prove(&mut pr, &toy.stack, &toy.layout, &toy.u());
    let plain = pr.log().to_vec();
    let clear = traced(false, &plain);
    assert!(clear.relations.iter().all(|r| r.terms.is_empty()), "the clear mode writes no coefficient");
    let mut sponge = morps_core::transcript::Transcript::new(LABEL);
    let (zero, _) = assume_fixed::run_proof(&clear, &inst, &mut sponge, ProofReader::new(&plain)).unwrap();
    let mut dom = Verifier::new(LABEL, Padded::<F128, Zero>::at_scale(), ProofReader::new(&plain));
    let _ = lv.verify(&mut dom).unwrap();
    assert_eq!(zero.rows, dom.domain().rows().to_vec(), "the constants are the clear domain's");
    assert!(zero.rows.iter().all(|r| *r.constant_part() == F128::ZERO), "each decided at zero pads");
}
