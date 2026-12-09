use morps_field::PACKING;
const KAPPA: usize = morps_field::LOG_PACKING;
/// The row half's terminal refusing.
const ROW_HALF: VerifyError = VerifyError::Reject { at: "the opening's row half", index: 0 };
use super::super::layout::PAD_CELLS;

use super::reference::*;
use super::*;
use morps_field::ZipEq;

use crate::ligero::commit::commit;
use morps_core::sym::{Fixed, Leaf, Native, assume_fixed};
use morps_core::testing::{SplitMix, tamper};
use morps_core::transcript::Transcript;
use morps_hash::Digest as Hash;
use morps_hash::prg::ProverSeed;

/// What the tests' caller binds before `λ`, on the tests' label: the cap,
/// then every claimed value (`crate::testing::opening_prover`'s binding,
/// with the cap bound rather than sent).
fn bind(cap: &[Hash], sources: &[&dyn ConstraintSource]) -> Transcript {
    let mut t = Transcript::new(b"zkligero-test");
    t.absorb_bytes(cap.as_flattened());
    t.absorb_slice(&sources.iter().flat_map(|s| (0..s.len()).map(|i| s.value(i))).collect::<Vec<F128>>());
    t
}

/// The tests' verifier at `Native`: binds the cap and the claimed values
/// ([`bind`]) from the verifier's constraints, then verifies
/// from the prover's log ([`Opened::log`], possibly [`Opened::moved`]) and
/// the typed proof's trailer ([`trailer`]).
fn verify(layout: &Layout, sources: &[&dyn ConstraintSource], opened: &Opened, n_queries: usize, grind: impl Into<Grind>) -> Result<(), VerifyError> {
    let grind = grind.into();
    let mut v = bound_verifier(&opened.log, &opened.cap, sources);
    let rows = row_half(layout, &dyns(&native(sources)), grind.fold, &mut v)?;
    query_half(layout, opened, n_queries, grind, &rows, v)
}

/// The commitment's sample read ([`morps_core::cs::read_sample`]), then the
/// row half: the tests' verifier after its bind.
fn row_half<D: morps_core::sym::Domain>(
    layout: &Layout,
    sources: &[&dyn ConstraintSource<D::Val>],
    fold: u32,
    v: &mut Verifier<D>,
) -> Result<RowHalf<D::Val>, VerifyError> {
    let sample = morps_core::cs::read_sample(sample_shape(), v)?;
    verify_row_half(layout, &sample, sources, fold, v)
}

/// A public value at `Native`.
fn lit(x: F128) -> Fixed<F128> {
    verifier(&[]).constants().constant(x)
}

/// The query half on `v`, reading `opened`'s cap as constants (the tests'
/// [`bind`] absorbed it) and its trailer as the handle's advice.
fn query_half<'r>(
    layout: &Layout,
    opened: &'r Opened,
    n_queries: usize,
    grind: Grind,
    rows: &RowHalf<Fixed<F128>>,
    v: Verifier<'r, Native>,
) -> Result<(), VerifyError> {
    let mut v = v.with_advice(opened.proof.opened.advice());
    let cap: Vec<Fixed<F128>> = opened.cap.iter().flat_map(|d| morps_core::channel::bytes_as_elements(d)).map(lit).collect();
    let code = morps_core::code::OpeningCode::new(layout.log_domain, morps_core::mle::log2_ceil(layout.msg_len())).expect("the encoder");
    verify_query_half(layout, &code, &cap, n_queries, grind, rows, &mut v)
}

/// An opening as the tests hold it: the commitment's cap
/// beside the proof and the prover's log, the stream a verifier
/// reads. It reads as the typed proof, so a test that tampers with a
/// trailer field writes `bad.opened` rather than `bad.proof.opened`.
#[derive(Clone, Debug)]
struct Opened {
    cap: Vec<Hash>,
    proof: Proof,
    log: Vec<u8>,
    /// `ν`, the row rounds: the first `ν` of `proof.rounds`.
    nu: usize,
}

impl Opened {
    /// Element `k` of the stream, in send order (`docs/proof-format.md` §3.2):
    /// the commitment's sample's answers, `t`, each row round's pair
    /// (followed by its nonce when the fold grinds, then the next round's
    /// answers), `ū`, each column round's pair, then the nonce.
    fn orbit(&self, i: usize) -> usize {
        ANSWERS + i
    }
    fn round(&self, r: usize, e: usize) -> usize {
        let after_row = if r < self.nu { 0 } else { self.proof.u_bar.len() };
        ANSWERS + self.proof.orbit.len() + 2 * r + r.min(self.proof.fold_nonces.len()) + ANSWERS * r.min(self.nu - 1) + after_row + e
    }
    fn u_bar(&self, i: usize) -> usize {
        ANSWERS + self.proof.orbit.len() + 2 * self.nu + self.proof.fold_nonces.len() + ANSWERS * (self.nu - 1) + i
    }
    /// Round `j`'s (1-based) answer `k`: round 1's the commitment's.
    fn answer(&self, j: usize, k: usize) -> usize {
        if j == 1 { k } else { self.round(j - 2, 2) + usize::from(!self.proof.fold_nonces.is_empty()) + k }
    }
    /// `ū` as the stream carries it.
    fn row(&self) -> Vec<F128> {
        let k = self.u_bar(0);
        self.log.as_chunks::<16>().0[k..k + self.proof.u_bar.len()].iter().map(|b| F128::from_le_bytes(*b)).collect()
    }
    /// This opening with stream element `k` moved by one.
    fn moved(&self, k: usize) -> Self {
        let mut o = self.clone();
        morps_core::wire::add(&mut o.log, 16 * k, 0, F128::ONE);
        o
    }
}

impl std::ops::Deref for Opened {
    type Target = Proof;
    fn deref(&self) -> &Proof {
        &self.proof
    }
}

impl std::ops::DerefMut for Opened {
    fn deref_mut(&mut self) -> &mut Proof {
        &mut self.proof
    }
}

/// Commit, bind the cap and the claimed values, and open: the mirror of
/// [`verify`].
fn prove(
    layout: &Layout,
    witness: &[F128],
    sources: &[&dyn ConstraintSource],
    n_queries: usize,
    grind: impl Into<Grind>,
    seed: ProverSeed,
    p: &mut Prover<Plain>,
) -> Opened {
    let grind = grind.into();
    let cmt: Committed = commit(layout, witness, n_queries, &seed);
    *p = Prover::over(bind(&cmt.cap, sources), Plain);
    let start = p.log().len();
    let sample = send_sample(&cmt, p);
    let proof = prove_decoded(&cmt, &sample, sources, n_queries, grind, p);
    Opened { cap: cmt.cap, proof, log: p.log()[start..].to_vec(), nu: layout.nu() }
}

/// A fresh prover handle on the tests' label.
fn prover() -> Prover<Plain> {
    Prover::new(b"zkligero-test", Plain)
}
/// Its mirror, reading `bytes`.
fn verifier(bytes: &[u8]) -> Verifier<'_, Native> {
    Verifier::new(b"zkligero-test", Native, morps_core::wire::ProofReader::new(bytes))
}
/// Its mirror over a transcript that bound `cap` and `sources` ([`bind`]).
fn bound_verifier<'a>(bytes: &'a [u8], cap: &[Hash], sources: &[&dyn ConstraintSource]) -> Verifier<'a, Native> {
    Verifier::over(bind(cap, sources), Native, morps_core::wire::ProofReader::new(bytes))
}

/// An application constraint: explicit per-cell slot weights over the
/// witness region, with an honestly computed (or lied-about) value.
struct TestSource {
    cells: Vec<(usize, usize, Vec<F128>)>,
    value: F128,
}
impl ConstraintSource for TestSource {
    fn len(&self) -> usize {
        1
    }
    fn value(&self, _i: usize) -> F128 {
        self.value
    }
    fn for_each_weight(&self, _i: usize, sink: &mut dyn FnMut(usize, usize, &[F128])) {
        for (r, c, w) in &self.cells {
            sink(*r, *c, w);
        }
    }
}

/// A uniform witness of `n` cells.
fn rand_cells(rng: &mut SplitMix, n: usize) -> Vec<F128> {
    (0..n).map(|_| rng.f128()).collect()
}

fn test_layout() -> Layout {
    Layout::hiding(10, 3, 6, 4)
}

/// The same witness grid with the mask region empty: 10 committed rows,
/// cube = K = 8 (a plain `K` fills whole `UBar` messages), `phys` the
/// identity, no salts.
fn plain_test_layout() -> Layout {
    Layout::plain(10, 8, 6)
}

/// A row-box layout (`docs/zk-lincheck.md` §1): `base` with its `P`-rows the
/// committed prefix of a `2^log_box`-row box, and the row half of a rank-1
/// point over it: the logical grid's row cube (the box's `P`-rows, then the
/// support rows past them), which may exceed ν.
fn row_box_layout(base: Layout, log_box: usize) -> (Layout, usize) {
    base.validate();
    let rest = base.support_rows() - base.p_rows();
    let grid = morps_core::cs::Grid { p_rows: 1 << log_box, committed: base.p_rows(), l_rows: rest, log_wit_cols: base.wit_cols.trailing_zeros() as usize };
    (base, grid.log_row_cube())
}

fn build_instance(seed: u64) -> (Layout, Vec<F128>, TestSource, TestSource) {
    build_instance_at(test_layout(), seed)
}

fn build_instance_at(layout: Layout, seed: u64) -> (Layout, Vec<F128>, TestSource, TestSource) {
    let mut rng = SplitMix(seed);
    let witness = rand_cells(&mut rng, layout.support_rows() * layout.wit_cols);
    // Two constraints with random weights over scattered witness cells,
    // values computed honestly from the witness bits.
    let mk = |rng: &mut SplitMix, witness: &[F128], layout: &Layout| {
        let mut cells = Vec::new();
        let mut value = F128::ZERO;
        for r in 0..layout.support_rows() {
            for c in 0..layout.wit_cols {
                if rng.word().is_multiple_of(2) {
                    let w: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
                    let f = witness[r * layout.wit_cols + c];
                    for (u, wu) in w.iter().enumerate() {
                        if f.bit(u) {
                            value += *wu;
                        }
                    }
                    cells.push((r, c, w));
                }
            }
        }
        TestSource { cells, value }
    };
    let s1 = mk(&mut rng, &witness, &layout);
    let s2 = mk(&mut rng, &witness, &layout);
    (layout, witness, s1, s2)
}

const NQ: usize = 4;
/// Elements a sampled round's answers take.
const ANSWERS: usize = <morps_core::cs::SampleAnswers as morps_core::channel::Message>::ARITY;

/// The cell rounds against the plain tables: the full-height witness and
/// weight tables folded by `fold_column` round by round, with the sums by
/// `round_column`. [`cell_sums`] must give both cell rounds' sums (and the
/// debug `g₁`), and [`fold_weight_columns`] + [`compact_weight_columns`] +
/// [`gather_folded`] the twice-folded tables and the next round's sums,
/// for every column live and for a filtered subset.
#[test]
fn cell_rounds_match_the_folded_tables() {
    let mut rng = SplitMix(0x6A7E);
    // 10 of 16 rows (a ghost tail) and 15 of 16 (every block row stored).
    for layout in [test_layout(), plain_test_layout(), Layout::plain(15, 8, 6)] {
        let witness: Vec<F128> = (0..layout.support_rows() * layout.wit_cols).map(|_| rng.f128()).collect();
        let cmt = commit(&layout, &witness, NQ, &ProverSeed::pinned(rng.word()));
        let h = layout.n_rows;
        let cube = 1usize << layout.nu();
        assert!(layout.nu() > CELL_ROUNDS, "the test layout has a round past the cell rounds");
        let wtab: Vec<F128> = (0..layout.cube_cols() * h).map(|_| rng.f128()).collect();
        let all: Vec<usize> = (0..layout.cube_cols()).filter(|&c| layout.is_live(c)).collect();
        let some: Vec<usize> = all.iter().copied().filter(|c| c % 2 == 1).collect();
        for cols in [all, some] {
            // The reference: full-height tables, folded column by column.
            let mut f: Vec<Vec<F128>> = cols.iter().map(|&c| (0..h).map(|r| cmt.cells.get(r, layout.phys(c))).collect()).collect();
            let mut w: Vec<Vec<F128>> = cols.iter().map(|&c| wtab[c * h..(c + 1) * h].to_vec()).collect();
            // `[c₀, lead, g₁]` of the reference tables at `size`.
            let sums_at = |f: &[Vec<F128>], w: &[Vec<F128>], size: usize| {
                f.iter().zip_eq(w).fold([F128::ZERO; 3], |acc, (f, w)| {
                    let len = f.len().min(size);
                    let s = round_column(&f[..len], &w[..len], size / 2);
                    let g1 = (size / 2..len).fold(F128::ZERO, |g, x| g + f[x] * w[x]);
                    [acc[0] + s[0], acc[1] + s[1], acc[2] + g1]
                })
            };
            let got = cell_sums(&layout, &cmt.cells, &wtab, &cols, cube);
            let mut size = cube;
            let mut alphas = Vec::new();
            for round in 0..CELL_ROUNDS {
                let want = sums_at(&f, &w, size);
                let have = if round == 0 { got.round0() } else { got.round1(alphas[0]) };
                // `g₁` (the third entry) is accumulated by debug builds alone.
                let n = if cfg!(debug_assertions) { 3 } else { 2 };
                assert_eq!(have[..n], want[..n], "{} columns, round {round}: the cell round's sums", cols.len());
                let a = rng.f128();
                alphas.push(a);
                for (fc, wc) in f.iter_mut().zip_eq(&mut w) {
                    let len = fc.len().min(size);
                    fold_column(&mut fc[..len], size / 2, a);
                    fold_column(&mut wc[..len], size / 2, a);
                    fc.truncate(size / 2);
                    wc.truncate(size / 2);
                }
                size /= 2;
            }
            let mut wt = wtab.clone();
            let weighted: Vec<bool> = (0..layout.cube_cols()).map(|c| cols.contains(&c)).collect();
            fold_weight_columns(&mut wt, h, &weighted, cube, alphas[0], alphas[1]);
            compact_weight_columns(&mut wt, h, &cols, size);
            let (ft, sums) = gather_folded(&layout, &cmt.cells, &wt, &cols, &eq_table_bound_order(&alphas), size, true);
            assert_eq!(ft, f.concat(), "{} columns: the folded witness", cols.len());
            assert_eq!(wt, w.concat(), "{} columns: the compacted weights", cols.len());
            let want = sums_at(&f, &w, size);
            assert_eq!(sums, [want[0], want[1]], "{} columns: the next round's sums", cols.len());
        }
    }
}

#[test]
fn end_to_end_completeness() {
    let (layout, witness, s1, s2) = build_instance(0xE2E);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let mut rng = SplitMix(0xAAAA);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);
    verify(&layout, &sources, &proof, NQ, 0).expect("honest proof must verify");
}

/// `Res = B + F + v` of `sources` on the commitment at `seed`, read off this
/// run: `λ`, the true orbit values, and the residual sum at `r'' = 0`, whose
/// weight is `A_0 + G`, so `Res = orbit_check(t) + h₀ + v` and `t*_0` cancels
/// (`docs/zk-lincheck.md` §3.3, "Soundness of the derivation").
fn residue_of(layout: &Layout, witness: &[F128], sources: &[&dyn ConstraintSource], lambda: F128, seed: u64) -> F128 {
    let cmt = commit(layout, witness, NQ, &ProverSeed::pinned(seed));
    let get_f = |r: usize, c: usize| cmt.cells.get(r, layout.phys(c));
    let orbit = orbit_for(layout, sources, lambda, &mut |r, c| get_f(r, c));
    let v = batched_value(layout, sources, lambda);
    let eq0 = eq_table(&[F128::ZERO; morps_field::LOG_PACKING]);
    let w0 = residual_weight_table(layout, sources, lambda, &eq0, &lambda_map(&eq0));
    let height = layout.n_rows;
    let h0 = (0..layout.cube_cols())
        .flat_map(|c| (0..height).map(move |r| (r, c)))
        .filter(|&(r, c)| !w0[c * height + r].is_zero())
        .fold(F128::ZERO, |a, (r, c)| a + get_f(r, c) * w0[c * height + r]);
    orbit_check(&morps_cart::affine::Native, &orbit) + h0 + v
}

/// Each sent orbit value's `(message, element)` in a recorded run: position
/// `p` is orbit index `p + 1`.
fn switch_sites(rec: &tamper::Record) -> Vec<(usize, usize)> {
    let sites: Vec<(usize, usize)> = rec
        .sent
        .iter()
        .enumerate()
        .filter(|(_, s)| s.tag == SHatHead::TAG || s.tag == SHat::TAG)
        .flat_map(|(k, s)| (0..s.arity as usize).map(move |e| (k, e)))
        .collect();
    assert_eq!(sites.len(), PACKING - 1, "the switch sends 127 values");
    sites
}

/// A refusal at the row half's one relation: the terminal check. A parse or
/// arity error would be a different refusal, and does not count.
fn assert_refused_at_the_relation(got: Result<(), VerifyError>, what: &str) {
    assert!(matches!(got, Err(VerifyError::Reject { index: 0, .. })), "{what}: {got:?}");
}

/// **The ring-switch forgery, kept as a
/// negative test** (`docs/zk-lincheck.md` §3.3): a false constraint value,
/// every sent orbit value shifted by the `Δ` solving the old verifier's
/// equation `Δ + T(Δ) = Res`, the rounds honest. The retired opening
/// accepted this; with index 0 off the wire and at weight 1
/// the shift moves the claim by `(1 + eq(r'', 0))·Δ`, nonconstant in `r''`.
///
/// **The adaptive attacks** (`docs/zk-lincheck.md` §3.3, "Soundness of the derivation") beside it: a
/// constant shift on a true batch, and each single-coordinate shift solved
/// for the residue, `d_i = Res^{2^i}`, which zeroes `C` and leaves the
/// nonzero `Q = eq(r'', i)·d_i`.
fn forged_shifts_are_refused(built: (Layout, Vec<F128>, TestSource, TestSource)) {
    let (layout, witness, s1, s2) = built;
    let honest: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let lying = TestSource { cells: s2.cells.clone(), value: s2.value + F128::ONE };
    let checked: Vec<&dyn ConstraintSource> = vec![&s1, &lying];
    let seed = 0xBBBB;
    let what = format!("masks {}", layout.masks());
    let open = |sources: &[&dyn ConstraintSource]| prove(&layout, &witness, sources, NQ, 0, ProverSeed::pinned(seed), &mut prover());

    let good = open(&honest);
    verify(&layout, &honest, &good, NQ, 0).expect("the honest opening verifies");

    let (_, rec) = tamper::record(|| morps_core::honesty::dishonest(|| open(&checked)));
    let sites = switch_sites(&rec);
    let res = residue_of(&layout, &witness, &checked, rec.squeezes[0], seed);
    assert!(!res.is_zero(), "the batch is false");

    // `T(x) = x + orbit_check(x, …, x)`; `T⁶ = 0`, so `Σ_k T^k` inverts
    // `1 + T`.
    let tw = |x: F128| x + orbit_check(&morps_cart::affine::Native, &vec![x; PACKING - 1]);
    let (mut term, mut delta) = (res, res);
    for _ in 0..6 {
        term = tw(term);
        delta += term;
    }
    assert_eq!(delta + tw(delta), res, "Δ solves x + T(x) = Res");

    let lie = |moved: &[(usize, usize, F128)], sources: &[&dyn ConstraintSource]| tamper::lies(moved, || open(sources)).0;
    let shift = |d: F128| sites.iter().map(|&(k, e)| (k, e, d)).collect::<Vec<_>>();
    assert_refused_at_the_relation(verify(&layout, &checked, &lie(&shift(delta), &checked), NQ, 0), &format!("{what}: the forged shift"));
    let d = F128::new(0x1234_5678, 0x9ABC);
    assert_refused_at_the_relation(verify(&layout, &honest, &lie(&shift(d), &honest), NQ, 0), &format!("{what}: a constant shift on a true batch"));
    for i in [1, 2, 7, 8, 9, PACKING / 2, PACKING - 1] {
        let (k, e) = sites[i - 1];
        let moved = [(k, e, res.frobenius(i as u32))];
        assert_refused_at_the_relation(verify(&layout, &checked, &lie(&moved, &checked), NQ, 0), &format!("{what}: index {i} solved for the residue"));
    }
}

#[test]
fn the_forged_orbit_shifts_are_refused_at_every_configuration() {
    forged_shifts_are_refused(build_instance(0x11ED));
    forged_shifts_are_refused(build_instance_at(plain_test_layout(), 0x11EE));
}

#[test]
fn lied_constraint_value_is_rejected() {
    // The realistic attack shape: an honest proof for one statement,
    // checked against a statement whose claimed value differs. (Proving
    // the false statement directly trips prove()'s honesty
    // debug_assert, by design.)
    let (layout, witness, s1, s2) = build_instance(0x11ED);
    let honest: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let mut rng = SplitMix(0xBBBB);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &honest, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);

    let lying = TestSource { cells: s2.cells.clone(), value: s2.value + F128::ONE };
    let checked: Vec<&dyn ConstraintSource> = vec![&s1, &lying];
    // The value is bound before λ, and the row half's terminal (relation
    // 0) is the first check on it.
    assert_eq!(verify(&layout, &checked, &proof, NQ, 0), Err(ROW_HALF), "mismatched claimed value must be rejected at the terminal");
}

/// An opening as one byte string for the tamper harness
/// ([`morps_core::testing::tamper`]): the stream, then the trailer — each
/// opened column's salt (where the layout salts) and symbols, the siblings
/// — then the cap the statement binds; and the map of it, the stream's
/// cells by the prover's segments.
fn flat(layout: &Layout, proof: &Opened, rec: &tamper::Record) -> (Vec<u8>, tamper::Cells) {
    let mut cells = tamper::Cells::sent(rec, 0);
    assert_eq!(16 * rec.elements(), proof.log.len(), "the recorded prover sent the log");
    let mut b = proof.log.clone();
    let put = |b: &mut Vec<u8>, cells: &mut tamper::Cells, seg: &'static str, kind: &'static str, bytes: &[u8]| {
        cells.push(seg, kind, b.len(), bytes.len());
        b.extend_from_slice(bytes);
    };
    for c in &proof.opened.columns {
        if layout.salt_bytes > 0 {
            put(&mut b, &mut cells, "trailer", "salt", &c.salt);
        }
        for s in &c.symbols {
            put(&mut b, &mut cells, "trailer", "symbol", &s.to_le_bytes());
        }
    }
    for d in &proof.opened.siblings {
        put(&mut b, &mut cells, "trailer", "sibling", d);
    }
    for d in &proof.cap {
        put(&mut b, &mut cells, "statement", "cap", d);
    }
    (b, cells)
}

/// [`flat`]'s inverse against the honest opening's shape: the trailer and
/// the cap are fixed lengths, the stream whatever is left before them.
fn unflat(layout: &Layout, honest: &Opened, bytes: &[u8]) -> Result<Opened, VerifyError> {
    let salt = layout.salt_bytes;
    let tail = honest.opened.columns.iter().map(|c| salt + 16 * c.symbols.len()).sum::<usize>() + 32 * (honest.opened.siblings.len() + honest.cap.len());
    let log_len = bytes.len().checked_sub(tail).ok_or_else(|| VerifyError::Setup("short".into()))?;
    let mut o = honest.clone();
    o.log = bytes[..log_len].to_vec();
    let mut at = log_len;
    let mut take = |n: usize| {
        at += n;
        &bytes[at - n..at]
    };
    for c in &mut o.proof.opened.columns {
        c.salt[..salt].copy_from_slice(take(salt));
        for s in &mut c.symbols {
            *s = F128::from_le_bytes(take(16).try_into().expect("16 bytes"));
        }
    }
    for d in &mut o.proof.opened.siblings {
        d.copy_from_slice(take(32));
    }
    for d in &mut o.cap {
        d.copy_from_slice(take(32));
    }
    Ok(o)
}

/// Both tamper sweeps over an opening of `layout` at `grind`: every
/// stream element, column salt and symbol, sibling and cap entry moved, the
/// stream cut and extended, and a dishonest prover lying at every message.
/// At a zero query grind the nonce is the prover's to choose: a lie there
/// opens other columns honestly, and is accepted. A fold nonce is sent only
/// when the fold grinds, so it is never free. The wire sweep runs at
/// `wire`; a verification is some milliseconds, so the variants sample.
fn sweep_opening(layout: Layout, seed: u64, grind: Grind, wire: tamper::Plan) {
    let (layout, witness, s1, s2) = build_instance_at(layout, seed);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let run = || prove(&layout, &witness, &sources, NQ, grind, ProverSeed::pinned(seed ^ 0xCCCC), &mut prover());
    let (proof, rec) = tamper::record(run);
    let (bytes, cells) = flat(&layout, &proof, &rec);
    let g = format!("grind {}/{}", grind.query, grind.fold);
    let title = format!("opening wire ({} rows, salt {}, {g})", layout.n_rows, layout.salt_bytes);
    tamper::sweep(&title, &bytes, &cells, wire, |b| verify(&layout, &sources, &unflat(&layout, &proof, b)?, NQ, grind)).assert_sound();
    let free: &[u8] = if grind.query == 0 { &[crate::msg::PowNonce::TAG] } else { &[] };
    let title = format!("opening lies ({} rows, salt {}, {g})", layout.n_rows, layout.salt_bytes);
    tamper::lie_sweep(&title, tamper::Plan::Full, free, run, |o: &Opened| verify(&layout, &sources, o, NQ, grind)).assert_sound();
}

#[test]
fn tampered_messages_are_rejected() {
    sweep_opening(test_layout(), 0x7A3, Grind::default(), tamper::Plan::Full);
}

/// The sweeps with a grind, the query phase's and every row round's: no
/// nonce is free, and the harness tries each round's. A lied nonce that
/// still clears its grind is another valid nonce, at `2^{−g}` a try, so the
/// fold grinds 12 bits here.
#[test]
fn tampered_messages_are_rejected_under_a_grind() {
    sweep_opening(test_layout(), 0x7A4, Grind::new(4, 12), tamper::Plan::Sample { random: 2, seed: 0x7A4 });
}

/// Replay an opening's head natively and return what the terminal is built
/// from: `λ`, `r''`, `α` and `ξ` (binding order), the final claim, the
/// dense weight vector `w`, and every round's sample points and batches,
/// for `the_column_rounds_end_in_one_evaluation`.
#[allow(clippy::type_complexity, reason = "a test helper's pieces, read once by its one caller")]
fn head_pieces(
    layout: &Layout,
    sources: &[&dyn ConstraintSource],
    proof: &Opened,
) -> (F128, Vec<F128>, Vec<F128>, Vec<F128>, F128, Vec<F128>, Vec<[F128; 2]>, Vec<[F128; 2]>) {
    let v = &mut bound_verifier(&proof.log, &proof.cap, sources);
    let sample = morps_core::cs::read_sample(sample_shape(), v).expect("the commitment's sample");
    let mut current = super::beep::RoundSamples::read(&sample).expect("two points, four answers");
    let (nu, nu_c) = (layout.nu(), layout.nu_cols());
    let stated = Stated::of(sources);
    let lambda = *v.challenge();
    let n_masks = ConstraintSource::<F128>::len(&MaskConstraints { layout });
    let pows = batch_coefficients(&lambda, stated.slots.len(), n_masks).app;
    let value = stated.slots.iter().zip(&pows).fold(F128::ZERO, |a, (sl, p)| a + *p * stated.elems[sl.value]);
    let (rpp, s0) = v
        .run_phase(OPENING_SWITCH, 0, |src| {
            let mut orbit: Vec<Fixed<F128>> = Vec::with_capacity(PACKING - 1);
            let head = src.clear_message::<SHatHead>()?;
            orbit.extend_from_slice(&head[..SHatHead::ARITY]);
            for _ in 0..crate::msg::shat_msgs(PACKING) {
                let m = src.clear_message::<SHat>()?;
                orbit.extend_from_slice(&m[..SHat::ARITY]);
            }
            let v_field = *src.formula(&OrbitCheck, &orbit).expect("leaf")[0] + value;
            let rpp = src.challenges(morps_field::LOG_PACKING);
            let eq = src.formula(&EqTable, &rpp).expect("leaf");
            let mut s0 = F128::ZERO;
            for (e, ti) in eq[1..].iter().zip(&orbit) {
                s0 += **e * **ti;
            }
            Ok((rpp.iter().map(|x| **x).collect::<Vec<F128>>(), s0 + v_field))
        })
        .expect("head replays");
    // No fold grind: each row round a pair and a challenge. The claim is
    // the replay's own arithmetic on what it read: fixed as those are.
    let mut claim = assume_fixed(s0);
    let mut alphas = Vec::with_capacity(nu);
    let (mut zs, mut gammas) = (Vec::new(), Vec::new());
    for j in 0..nu {
        let mut a = assume_fixed(F128::ZERO);
        claim = v
            .run_phase(ROW_ROUND, 0, |src| {
                let pair = src.clear_message::<RoundPair>()?;
                a = src.challenge();
                alphas.push(*a);
                Ok(morps_core::round::sum_round(&claim, &pair[..2], &a).1)
            })
            .expect("a row round replays");
        let (next, gamma) = if j + 1 < nu {
            v.run_phase(morps_core::cs::SAMPLE, 1, |src| {
                let z = [src.challenge(), src.challenge()];
                let m = src.clear_message::<morps_core::cs::SampleAnswers>()?;
                Ok((Some(super::beep::RoundSamples::of(z, &m[..4])), [src.challenge(), src.challenge()]))
            })
        } else {
            let chunks = crate::msg::ubar_msgs(layout.msg_len());
            v.run_phase(OPENING_ROW, chunks, |src| {
                (0..chunks).try_for_each(|_| src.clear_message::<UBar>().map(drop))?;
                Ok((None, [src.challenge(), src.challenge()]))
            })
        }
        .expect("the samples replay");
        claim = claim.add(&current.claim(&a, &gamma));
        zs.push(current.z.map(|z| *z));
        gammas.push(gamma.map(|g| *g));
        if let Some(n) = next {
            current = n;
        }
    }
    let (xis, claim) = v
        .run_phase(COLUMN_ROUNDS, nu_c, |src| {
            let (xs, claim) = src.clear_sum_rounds::<RoundPair>("columns", nu_c, claim)?;
            Ok((xs.as_bound().iter().map(|x| **x).collect::<Vec<F128>>(), *claim))
        })
        .expect("the column rounds replay");
    let w = terminal_weight_vector(layout, sources, lambda, &rpp, &alphas);
    (lambda, rpp, alphas, xis, claim, w, zs, gammas)
}

/// The terminal, recomputed from scratch (`docs/zk-lincheck.md` §3.3 step
/// 3):
///
/// 1. `μ̃(ξ) = Σ_{j<cube_cols} eq(ξ,j)·w_j` is the MLE of the residual
///    weight table at `(α ‖ ξ)`;
/// 2. `ũ(ξ)` is the MLE of `ū` laid on the cube, the `q` block at
///    `cube_cols` (`docs/beep-opening.md` §3.4);
/// 3. `B̃(ξ)` ([`b_tilde`]) is the direct sum `Σ_c eq(ξ,c)·Σ γ·R·z^c`, `R`
///    the row weights `zrow^k` folded by the later `α` (§3.1);
/// 4. `(μ̃(ξ) + B̃(ξ))·ũ(ξ)` is the sumcheck's final claim.
///
/// Then the tampers: any single `ū` entry, which must fail at relation 0
/// (the terminal) rather than at the queries, and a column round's message.
#[test]
fn the_column_rounds_end_in_one_evaluation() {
    use morps_core::mle::eval_mle;
    use morps_field::eq_table as mle_eq_table;

    let (layout, witness, s1, s2) = build_instance(0xC01D_5EED);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let (nu, nu_c) = (layout.nu(), layout.nu_cols());
    assert!(nu_c > 1, "the column cube must have variables to bind");

    let mut rng = SplitMix(0xC0C0);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);
    assert_eq!(proof.rounds.len(), nu + nu_c, "ν row rounds then ν_c column rounds");

    verify(&layout, &sources, &proof, NQ, 0).expect("the honest opening verifies");

    let (lambda, rpp, alphas, xis, claim, w, zs, gammas) = head_pieces(&layout, &sources, &proof);
    assert_eq!(xis.len(), nu_c);
    assert_eq!(w.len(), layout.cube_cols());

    // ξ as a point, LSB-first: the column rounds bind the top column
    // bit first, so the point is the challenges reversed.
    let xi_lsb: Vec<F128> = xis.iter().rev().copied().collect();
    let eq_xi = mle_eq_table(&xi_lsb);
    assert_eq!(eq_xi.len(), 1usize << nu_c);

    // (1) μ̃(ξ), and the MLE of the residual table at (α ‖ ξ).
    let mut mu = F128::ZERO;
    for c in 0..layout.cube_cols() {
        mu += eq_xi[c] * w[c];
    }
    let mut rpp_arr = [F128::ZERO; KAPPA];
    rpp_arr.copy_from_slice(&rpp);
    let mut eq_arr = eq_table(&rpp_arr);
    eq_arr[0] = F128::ONE;
    let wtab = residual_weight_table(&layout, &sources, lambda, &eq_arr, &lambda_map(&eq_arr));
    // The table stores the committed rows; the ghost rows past them
    // are zero and add nothing.
    let height = layout.n_rows;
    let row_coeffs = eq_table_bound_order(&alphas);
    let mut want_mu = F128::ZERO;
    for c in 0..layout.cube_cols() {
        for x in 0..height {
            want_mu += row_coeffs[x] * eq_xi[c] * wtab[c * height + x];
        }
    }
    assert_eq!(mu, want_mu, "μ̃(ξ) is the residual table's MLE at (α ‖ ξ)");

    // (2) ũ(ξ), by hand over the zero-extended cube. An idle
    // alignment column is zero here exactly as a column past the cube
    // is: it has no coefficient to read.
    let mut u_tilde = F128::ZERO;
    let mut cube_u = vec![F128::ZERO; 1usize << nu_c];
    for pc in 0..layout.msg_len() {
        let c = layout.position(pc);
        u_tilde += eq_xi[c] * proof.u_bar[pc];
        cube_u[c] = proof.u_bar[pc];
    }
    assert_eq!(u_tilde, eval_mle(&cube_u, &xi_lsb), "ũ(ξ) is ū's MLE over the cube");
    let leaf = row_mle(&layout, &proof.u_bar);
    assert_eq!(leaf.row(), &cube_u[..], "pcs.row_mle lays ū at the positions");

    // (3) B̃(ξ) by hand: each sample's row weights folded by the later
    // challenges, then its column weights summed against eq(ξ, ·).
    let zrow = |z: F128| (0..nu_c).fold(z, |x, _| x.square());
    let mut b_direct = F128::ZERO;
    for (j, (z, g)) in zs.iter().zip_eq(&gammas).enumerate() {
        for (&z, &g) in z.iter().zip_eq(g) {
            let coeffs = eq_table_bound_order(&alphas[j + 1..]);
            let (mut r, mut x) = (F128::ZERO, F128::ONE);
            for c in &coeffs {
                r += *c * x;
                x *= zrow(z);
            }
            let mut zc = F128::ONE;
            for e in &eq_xi {
                b_direct += g * r * zc * *e;
                zc *= z;
            }
        }
    }
    let fixed = |v: &[F128]| v.iter().map(|&x| assume_fixed(x)).collect::<Vec<_>>();
    let pairs = |v: &[[F128; 2]]| v.iter().map(|p| p.map(assume_fixed)).collect::<Vec<_>>();
    assert_eq!(*b_tilde(&pairs(&zs), &pairs(&gammas), &fixed(&alphas), &fixed(&xi_lsb)), b_direct, "B̃(ξ)'s closed form is the direct sum");

    // (4) the terminal itself.
    assert_eq!((mu + b_direct) * u_tilde, claim, "the terminal: (μ(ξ) + B(ξ))·u(ξ) is the final claim");

    // Every entry of `ū`, the padding's included, is inside the
    // terminal, and a tamper of any one of them is caught there —
    // relation 0 of the tail, ahead of the grind (1) and the queries (2).
    for pc in 0..layout.msg_len() {
        let bad = proof.moved(proof.u_bar(pc));
        assert_eq!(verify(&layout, &sources, &bad, NQ, 0), Err(ROW_HALF), "a tampered ū entry {pc} must fail the terminal");
    }

    // A column round's message: the first and the last of the run.
    for r in [nu, nu + nu_c - 1] {
        let bad = proof.moved(proof.round(r, 1));
        assert_eq!(verify(&layout, &sources, &bad, NQ, 0), Err(ROW_HALF), "a tampered column round {r} must be rejected");
    }
}

/// An honest plain opening verifies and both tamper sweeps reject
/// ([`sweep_opening`]); with no salt in the leaf preimage, a symbol
/// substitution must still be caught by the Merkle check.
#[test]
fn a_plain_layout_opens_and_rejects_tampering() {
    sweep_opening(plain_test_layout(), 0x51A2, Grind::default(), tamper::Plan::Sample { random: 2, seed: 0x51A2 });
}

/// The masks engage exactly when the layout hides: under [`Layout::hiding`]
/// the staircase holds ([`the_staircase_under`]); under [`Layout::plain`]
/// the batch has no mask constraint and the weights stay in the witness
/// region. Dropping the mask constraints would pass every completeness and
/// tamper test and lose zero knowledge; this catches it.
#[test]
fn masks_engage_exactly_when_the_layout_hides() {
    the_staircase_under(test_layout());
    no_mask_cells_under(plain_test_layout());
}

/// The mask block has full rank (`docs/zk-lincheck.md` §4.5, step 2): on the
/// R2/R3 kernel, the mask cells and the random row's cells at the mask
/// columns reach `128·(2ν + 1)` `F₂`-dimensions of the `ν` row-round pairs
/// and `ū` at the two mask columns, at fixed challenges
/// ([`mask_rank::mask_block_rank`]). §4.5's theorem proves it outside a
/// challenge set of probability `≤ (2ν² + 2)/2^{128}`; this checks the
/// code's map agrees at random challenges. Shapes: the layout
/// `masks_engage…` runs on and `ν = 3 … 6` at two supports each.
#[test]
fn the_mask_block_has_full_rank() {
    let mut layouts = vec![test_layout()];
    for rows in [4usize, 6, 8, 14, 16, 30, 32, 62] {
        layouts.push(Layout::hiding(rows, 64, 12, 4));
    }
    for l in layouts {
        l.validate();
        let r = mask_rank::mask_block_rank(&l, 0x4A5C_0000 ^ l.n_rows as u64 ^ (128 << 16));
        assert_eq!(r.rank, r.target, "ν = {}, n_rows = {}, p_rows = {}: the mask block's rank after {} samples", l.nu(), l.n_rows, l.p_rows(), r.samples);
    }
}

/// The specialization of §4.5's theorem (`docs/zk-lincheck.md`): at `w = 128`
/// and row challenges `α = 0` the mask block has full rank `2ν + 1` at every
/// admitted support. The theorem proves it for every `ν ≥ 2` and every
/// `n ∈ [2^{ν−1} + 2, 2^ν]` by an elimination over the cells; this runs the
/// same map through the prover's residual table and row-round kernel at every
/// such `n` for `ν = 3 … 7` and at three supports for `ν = 8` (the layout
/// refuses `ν = 2`), so the nonzero
/// minor the Schwartz–Zippel step needs is checked in code at the point the
/// proof names. `λ` is any value off `{0, 1}`.
///
/// The point is not arbitrary: at `α = (1, 0, …, 0)` the rank drops (the
/// last assertion), so the check can fail.
#[test]
fn the_mask_block_is_full_at_the_origin() {
    let lambda = F128::new(0x0A11_0CA7, 0x5EED);
    for nu in 3usize..=8 {
        // `rows` witness rows commit as `rows + 1` (the random row) exactly
        // when `rows > 2^{ν−1}`: every admitted `n` once.
        let all: Vec<usize> = ((1usize << (nu - 1)) + 1..1 << nu).collect();
        let rows_list = if nu < 8 { all } else { vec![all[0], all[all.len() / 2], all[all.len() - 1]] };
        for rows in rows_list {
            let l = Layout::hiding(rows, 64, 12, 4);
            l.validate();
            assert_eq!((l.nu(), l.n_rows), (nu, rows + 1), "the shape the loop means");
            let r = mask_rank::mask_block_rank_at(&l, lambda, &vec![F128::ZERO; nu], rows as u64);
            assert_eq!(r.rank, r.target, "ν = {nu}, n = {}: the mask block at α = 0 after {} samples", l.n_rows, r.samples);
        }
    }
    let l = Layout::hiding(9, 64, 12, 4);
    let mut alphas = vec![F128::ZERO; l.nu()];
    alphas[0] = F128::ONE;
    let r = mask_rank::mask_block_rank_at(&l, lambda, &alphas, 9);
    assert!(r.rank < r.target, "α₁ = 1 loses rank at ν = 4, n = 10: {r:?}");
}

/// The plain half: nothing outside the witness region carries weight.
fn no_mask_cells_under(layout: Layout) {
    assert!(!layout.masks(), "this half is about the empty region");
    let sources: Vec<&dyn ConstraintSource> = vec![];
    let lambda = F128::new(0x5EED_F00D, 0x9A6E);
    let (wmap, v) = batch_weights(&layout, &sources, lambda);
    assert_eq!(v, F128::ZERO, "an empty batch has value zero");
    assert!(wmap.is_empty(), "an empty mask region must contribute no constraint cells, got {}", wmap.len());
    // The count itself, at the source: `MaskConstraints::len()` is
    // what `for_each_constraint` walks, so read it directly.
    let masks = MaskConstraints { layout: &layout };
    assert_eq!(ConstraintSource::<F128>::len(&masks), 0, "no mask constraints without a region");
    assert_eq!(ConstraintSource::<F128>::len(&MaskConstraints { layout: &test_layout() }), MASK_CONSTRAINTS, "a region carries all three");
    // **No ζ under `Plain`**: the mask region is what carries it, so
    // an empty region names no field cell and the derivation is
    // arithmetic (`docs/zk-lincheck.md` §2). There is no mask
    // constraint at all here, so the walk below has nothing to walk,
    // which is the point — asserted through the source rather than
    // through `len() == 0` alone.
    let mut zeta_cells = 0usize;
    for i in 0..ConstraintSource::<F128>::len(&masks) {
        ConstraintSource::<F128>::for_each_field_cell(&masks, i, &mut |_, _, _| zeta_cells += 1);
    }
    assert_eq!(zeta_cells, 0, "an empty mask region has no ζ");
    // And the λ walk still runs — over the application sources
    // alone, with the same powers it would have started with.
    let mut w = [F128::ZERO; PACKING];
    w[3] = F128::generator();
    let src = TestSource { cells: vec![(0, 0, w.to_vec())], value: F128::ZERO };
    let sources: Vec<&dyn ConstraintSource> = vec![&src];
    let (wmap, _) = batch_weights(&layout, &sources, lambda);
    assert_eq!(wmap.len(), 1, "the application constraint alone");
    for &(row, col) in wmap.keys() {
        assert!(row < layout.n_rows && col < layout.wit_cols, "cell ({row},{col}) escapes the witness region");
    }
}

/// The hiding half (`docs/packing-field.md` §3.1): no mask constraint
/// has a bit weight, and
///
/// - R2 names every support-row cell of `Z₁` as a field cell, effective
///   weight its batch coefficient `L = eq(y, n + 1)`
///   (`docs/zk-lincheck.md` §4.4, [`batch_coefficients`]);
/// - R3 the same on `Z₂`'s odd-parity rows, `L·g_x = eq(y, n + 2)·g_x`;
/// - R1′ names the pad cells `j ≥ 1` as orbit cells, weight `eq(r'', j)`,
///   and `ζ` at position 0 as a field cell, at batching coefficient 1.
fn the_staircase_under(layout: Layout) {
    assert!(layout.masks(), "this half is about the mask region");
    let sources: Vec<&dyn ConstraintSource> = vec![];
    let lambda = F128::new(0x5EED_F00D, 0x9A6E);
    let (wmap, v) = batch_weights(&layout, &sources, lambda);
    assert_eq!(v, F128::ZERO, "mask values are all zero");
    assert!(wmap.is_empty(), "no mask constraint has a bit weight since P1, got {} cells", wmap.len());

    let pad_cells = layout.pad_cells_count();
    let mut rng = SplitMix(0x51A1);
    let rpp: Vec<F128> = (0..morps_field::LOG_PACKING).map(|_| rng.f128()).collect();
    let eq = eq_table(&rpp);
    let eq_map = lambda_map(&eq);
    let masks = MaskConstraints { layout: &layout };

    // The batching coefficients, from the one place the rule lives:
    // with no application sources the batch spans indices 0..3, so
    // `y = (λ, λ²)`, R1′ is 1, R2 is `eq(y, 1) = λ·(1 + λ²)` and R3 is
    // `eq(y, 2) = (1 + λ)·λ²`.
    let pows = batch_coefficients(&lambda, 0, ConstraintSource::<F128>::len(&masks)).masks;
    let (l2, one) = (lambda * lambda, F128::ONE);
    assert_eq!(pows, vec![one, lambda * (one + l2), (one + lambda) * l2]);

    // Each constraint's whole residual weight, as the prover's table
    // takes it (`for_each_residual_weight` — all three species).
    let residual = |i: usize| -> std::collections::BTreeMap<(usize, usize), F128> {
        let mut m: std::collections::BTreeMap<(usize, usize), F128> = Default::default();
        ConstraintSource::<F128>::for_each_residual_weight(&masks, i, pows[i], &eq, &eq_map, &mut |r, c, w| *m.entry((r, c)).or_insert(F128::ZERO) += w);
        m
    };

    // **Z₁ (R2)**: the effective weight of its column is `L` exactly, on
    // every support row and nowhere else.
    let z1 = layout.z1_col();
    let r2 = residual(1);
    for r in 0..layout.support_rows() {
        assert_eq!(r2.get(&(r, z1)), Some(&pows[1]), "Z₁'s weight is L (row {r})");
    }
    assert_eq!(r2.len(), layout.support_rows(), "R2 touches Z₁ and nothing else");
    assert!(!r2.contains_key(&(layout.random_row().expect("hiding"), z1)), "the random row must carry no constraint weight");

    // **Z₂ (R3)**: `L·g_x` — support exactly the odd-parity rows.
    let z2 = layout.z2_col();
    let r3 = residual(2);
    for r in 0..layout.support_rows() {
        let want = super::super::commit::row_parity(r).then_some(pows[2]);
        assert_eq!(r3.get(&(r, z2)), want.as_ref(), "Z₂'s weight is L·g_x (row {r})");
    }
    assert_eq!(
        r3.len(),
        (0..layout.support_rows()).filter(|&r| super::super::commit::row_parity(r)).count(),
        "R3 touches the odd-parity rows of Z₂ and nothing else"
    );

    // **R1′**: pad cell `π_j` carries `eq(r'', j)` at its cell, and
    // `ζ` carries 1.
    let r1 = residual(0);
    let zeta = layout.zeta_cell();
    for (j, e) in eq[..=pad_cells].iter().enumerate().skip(1) {
        let (r, c) = layout.pad_cell(j);
        assert_ne!((r, c), zeta, "ζ is position 0, not a pad cell");
        assert_eq!(r1.get(&(r, c)), Some(e), "pad cell {j} carries eq(r'', {j})");
    }
    assert_eq!(r1.get(&zeta), Some(&F128::ONE), "ζ's coefficient is 1, not a λ power");
    assert_eq!(r1.len(), pad_cells + 1, "R1′ is the pad block and ζ");

    // The orbit cells, read as such: cell `(row, col)` ↦ `j`, the
    // orbit value it pads. The pad block and nothing else.
    let mut orbit_cells: Vec<(usize, (usize, usize))> = Vec::new();
    for i in 0..ConstraintSource::<F128>::len(&masks) {
        ConstraintSource::<F128>::for_each_orbit_cell(&masks, i, &mut |r, c, j| {
            assert_eq!(i, 0, "only R1′ has orbit cells");
            orbit_cells.push((j, (r, c)));
        });
    }
    assert_eq!(orbit_cells, (1..=pad_cells).map(|j| (j, layout.pad_cell(j))).collect::<Vec<_>>(), "R1′'s orbit cells are the pad block, in orbit order");

    // The field cells, read as such: `ζ`, then `Z₁`'s support rows,
    // then `Z₂`'s odd-parity ones, all at coefficient one.
    let mut named: Vec<(usize, (usize, usize), F128)> = Vec::new();
    for i in 0..ConstraintSource::<F128>::len(&masks) {
        ConstraintSource::<F128>::for_each_field_cell(&masks, i, &mut |r, c, g| named.push((i, (r, c), g)));
    }
    let mut want: Vec<(usize, (usize, usize), F128)> = vec![(0, zeta, F128::ONE)];
    want.extend((0..layout.support_rows()).map(|r| (1usize, (r, z1), F128::ONE)));
    want.extend((0..layout.support_rows()).filter(|&r| super::super::commit::row_parity(r)).map(|r| (2usize, (r, z2), F128::ONE)));
    assert_eq!(named, want, "every mask cell is read whole, at coefficient one");

    // ζ and the pad block are mask cells, past the witness columns.
    assert!(zeta.1 >= layout.wit_cols && zeta.1 < layout.cube_cols());
    assert!(zeta.0 < layout.support_rows(), "ζ is on the support, not the random row");
    assert!(layout.is_live(zeta.1), "ζ's column is committed");
}

/// D3's isolation rule is enforced.
#[test]
#[should_panic(expected = "non-witness cell")]
fn isolation_rejects_mask_touching_source() {
    let layout = test_layout();
    let mut w = [F128::ZERO; PACKING];
    w[0] = F128::ONE;
    let src = TestSource { cells: vec![(0, layout.z1_col(), w.to_vec())], value: F128::ZERO };
    let sources: Vec<&dyn ConstraintSource> = vec![&src];
    batch_weights(&layout, &sources, F128::generator());
}

/// Changing a constraint's weights while keeping its value: the claim check
/// sees only values, so the terminal check (the verifier recomputes the
/// residual weights from its own statement) is what rejects it.
#[test]
fn changed_weights_same_value_is_rejected() {
    let (layout, witness, s1, s2) = build_instance(0x3E16);
    let honest: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let mut rng = SplitMix(0xDDDD);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &honest, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);

    let mut cells = s2.cells.clone();
    cells[0].2[7] += F128::generator();
    let twisted = TestSource { cells, value: s2.value };
    let checked: Vec<&dyn ConstraintSource> = vec![&s1, &twisted];
    assert_eq!(verify(&layout, &checked, &proof, NQ, 0), Err(ROW_HALF), "weight substitution with unchanged value must be rejected at the terminal");
}

/// Proof-shape mismatches are rejected before the half that reads
/// them runs: the rounds and `ū` before the row half squeezes λ, the
/// query count before the query half reads the nonce.
#[test]
fn shape_mismatch_is_rejected() {
    let (layout, witness, s1, s2) = build_instance(0x5AFE);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let mut rng = SplitMix(0xEEEE);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);

    // One element more than the schedule: every read succeeds and the
    // stream is not exhausted after the nonce.
    let mut long = proof.log.clone();
    long.extend([0u8; 16]);
    let mut v = bound_verifier(&long, &proof.cap, &sources);
    let rows = row_half(&layout, &dyns(&native(&sources)), 0, &mut v).expect("the row half reads its own count");
    assert_eq!(
        query_half(&layout, &proof, NQ, Grind::default(), &rows, v),
        Err(morps_core::StreamError::Trailing.into()),
        "a trailing element after the nonce"
    );

    // n_queries beyond the layout's padding budget q violates D1: the
    // query half's shape. The whole verifier refuses it too, at the
    // query half.
    assert_eq!(verify(&layout, &sources, &proof, layout.q + 1, 0), Err(VerifyError::Setup("shape".into())));
    let rows = RowHalf {
        alphas: vec![<Fixed<F128> as Arith>::zero(); layout.nu()],
        fold_nonces: Vec::new(),
        fold_grinds: Vec::new(),
        u_bar: proof.row().into_iter().map(lit).collect(),
    };
    assert_eq!(query_half(&layout, &proof, layout.q + 1, Grind::default(), &rows, verifier(&proof.log)), Err(VerifyError::Setup("shape".into())));
}

/// The smallest ragged layout `validate()` admits: n = 2^{ν−1} + 2
/// (support 9 rows, one above the half-cube of ν = 4).
#[test]
fn minimum_ragged_layout() {
    let layout = Layout::hiding(9, 2, 6, 4);
    assert_eq!(layout.n_rows, 10);
    let mut rng = SplitMix(0x310);
    let witness: Vec<F128> = (0..layout.support_rows() * layout.wit_cols).map(|_| rng.f128()).collect();
    let mut w = [F128::ZERO; PACKING];
    w[9] = F128::generator();
    let src = TestSource { cells: vec![(8, 0, w.to_vec())], value: if witness[8 * layout.wit_cols].bit(9) { F128::generator() } else { F128::ZERO } };
    let sources: Vec<&dyn ConstraintSource> = vec![&src];
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);
    verify(&layout, &sources, &proof, NQ, 0).expect("minimum ragged layout");
}

/// Query-phase grinding: honest roundtrip, wrong nonce rejected, and a
/// verifier expecting different bits rejects.
#[test]
fn grinding_roundtrip_and_rejection() {
    let (layout, witness, s1, s2) = build_instance(0x9819);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let mut rng = SplitMix(0x6106);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 8, ProverSeed::pinned(rng.word()), &mut chp);

    verify(&layout, &sources, &proof, NQ, 8).expect("ground proof verifies");

    // A losing nonce fails the grind's `bits.zero`, named `pcs grind`.
    // The nonce, the stream's last element: its `u64` in the low eight
    // bytes, one more.
    let mut bad = proof.clone();
    let at = bad.log.len() - 16;
    let nonce = u64::from_le_bytes(bad.log[at..at + 8].try_into().expect("eight bytes"));
    bad.log[at..at + 8].copy_from_slice(&nonce.wrapping_add(1).to_le_bytes());
    assert_eq!(verify(&layout, &sources, &bad, NQ, 8), Err(VerifyError::Reject { at: "pcs grind", index: 0 }), "a losing nonce: the grind");
    // A nonce element with a high half is no `u64` (`docs/proof-format.md`
    // §3.3): refused before the grind is checked.
    let mut high = proof.clone();
    high.log[at + 8] ^= 1;
    assert_eq!(verify(&layout, &sources, &high, NQ, 8), Err(VerifyError::Reject { at: "pcs nonce", index: 0 }), "a high half");

    // The grind is the verifier's own parameter (a level's key fixes
    // it), not a bound statement: a verifier asking for more refuses.
    assert_eq!(verify(&layout, &sources, &proof, NQ, 16), Err(VerifyError::Reject { at: "pcs grind", index: 0 }), "a proof ground to 8 bits does not meet 16");
}

/// **A fold grind** (`docs/pcs-interface.md` §9): a nonce after every row
/// round's pair, and each round's second challenge has its grind bits clear.
/// A nonce one more fails that round's grind (the relation the query half
/// checks), a nonce with a high half is refused by the query half, and a
/// verifier asking for more fold grind, or none, refuses.
#[test]
fn a_fold_grind_roundtrips_and_rejects() {
    let (layout, witness, s1, s2) = build_instance(0x9820);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let grind = Grind::new(2, 8);
    let mut rng = SplitMix(0x6107);
    let proof = prove(&layout, &witness, &sources, NQ, grind, ProverSeed::pinned(rng.word()), &mut prover());
    assert_eq!(proof.fold_nonces.len(), layout.nu(), "a nonce a row round");
    verify(&layout, &sources, &proof, NQ, grind).expect("a ground proof verifies");

    // Round 0's nonce: its `u64` in the low eight bytes, one more. It moves
    // `α_0` and the grind's challenge both; whatever else then fails, the
    // round's grind has odds 2^-8 of holding.
    let at = 16 * (proof.round(0, 0) + 2);
    let mut bad = proof.clone();
    let nonce = u64::from_le_bytes(bad.log[at..at + 8].try_into().expect("eight bytes"));
    assert_eq!(nonce, proof.fold_nonces[0]);
    bad.log[at..at + 8].copy_from_slice(&nonce.wrapping_add(1).to_le_bytes());
    assert_eq!(verify(&layout, &sources, &bad, NQ, grind), Err(ROW_HALF), "a moved fold nonce");
    let mut high = proof.clone();
    high.log[at + 8] ^= 1;
    assert_eq!(verify(&layout, &sources, &high, NQ, grind), Err(ROW_HALF), "a high half");
    // The query half names the refusal: a nonce whose high half is not
    // zero is no `u64`, whatever its grind (`docs/proof-format.md` §3.3).
    let mut v = bound_verifier(&proof.log, &proof.cap, &sources);
    let mut rows = row_half(&layout, &dyns(&native(&sources)), grind.fold, &mut v).expect("the honest row half");
    rows.fold_nonces[1] = lit(F128::from_u128(rows.fold_nonces[1].get().to_u128() | (1 << 64)));
    assert_eq!(query_half(&layout, &proof, NQ, grind, &rows, v), Err(VerifyError::Reject { at: "pcs fold nonce", index: 1 }), "a high half, named");
    assert_eq!(
        verify(&layout, &sources, &proof, NQ, Grind::new(2, 16)),
        Err(VerifyError::Reject { at: "pcs grind", index: 1 }),
        "a fold ground to 8 bits does not meet 16"
    );
    assert_eq!(verify(&layout, &sources, &proof, NQ, Grind::query(2)), Err(ROW_HALF), "a verifier with no fold grind reads no fold nonce");
}

/// The per-source orbit fast paths equal the dense batched computation; the
/// dense side adds R1′'s orbit cells term by term.
#[test]
fn orbit_fast_paths_match_dense() {
    let (layout, _witness, s1, s2) = build_instance(0x5A57);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let lambda = F128::new(0xDEAD_BEEF, 0x1234_5678);
    let get_f = |r: usize, c: usize| F128::new((r * 1009 + c * 17 + 5) as u64, 3);

    let fast = orbit_for(&layout, &sources, lambda, &mut { get_f });

    let (wmap, _v) = batch_weights(&layout, &sources, lambda);
    let cells: Vec<WeightedCell> = wmap.iter().map(|(&(row, col), w)| WeightedCell { f: get_f(row, col), w_slots: w.clone() }).collect();
    let bits = orbit_values(PACKING, cells.iter());
    let omap = batch_orbit_cells(&layout, &sources, lambda);
    assert_eq!(omap.len(), PAD_CELLS, "the pad block, and nothing else, pads `t`");
    let mut dense = bits.clone();
    for (&(r, c), js) in &omap {
        for &j in js {
            dense[j] += get_f(r, c);
        }
    }
    assert_eq!(fast, dense[1..], "per-source orbit values must equal the dense path");
    assert_ne!(bits, dense, "the pad is load-bearing: it moves every orbit value");
}

/// Full-support (power-of-two rows) also works: n_rows = 2^ν.
#[test]
fn full_support_rows() {
    let layout = Layout::hiding(15, 2, 6, 4);
    assert_eq!(layout.n_rows, 16);
    let mut rng = SplitMix(0xF011);
    let witness: Vec<F128> = (0..layout.support_rows() * layout.wit_cols).map(|_| rng.f128()).collect();
    let src = TestSource {
        cells: vec![(3, 1, {
            let mut w = vec![F128::ZERO; PACKING];
            w[5] = F128::generator();
            w
        })],
        value: if witness[3 * layout.wit_cols + 1].bit(5) { F128::generator() } else { F128::ZERO },
    };
    let sources: Vec<&dyn ConstraintSource> = vec![&src];
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);
    verify(&layout, &sources, &proof, NQ, 0).expect("full support");
}

/// A rank-1 tensor row over the ragged test layout: dense weights streamed
/// from the tensor plus the [`RankOne`] declaration, so prove takes the
/// dense paths and verify the succinct terminal.
struct RankOneTestSource {
    row_point: Vec<F128>,
    col_point: Vec<F128>,
    w: Vec<F128>,
    n_rows: usize,
    value: F128,
}
impl RankOneTestSource {
    fn build(seed: u64, layout: &Layout, row_vars: usize, witness: &[F128], cbits: usize) -> Self {
        let mut rng = SplitMix(seed);
        let mut rf = || rng.f128();
        // Under a row box the point spans the logical row cube, `row_vars`,
        // which can outrun ν ([`row_box_layout`]): its extra coordinates
        // weigh the committed rows through their zero high bits.
        let row_point: Vec<F128> = (0..row_vars).map(|_| rf()).collect();
        let col_point: Vec<F128> = (0..cbits).map(|_| rf()).collect();
        let w: Vec<F128> = (0..PACKING).map(|_| rf()).collect();
        // **Isolation by alphabet**: a rank-1 tensor is a
        // bit-weighted species, so its row table stops at the
        // `P`-rows (`docs/packing-field.md` §2). Under `Plain` that is
        // the whole support.
        let n_rows = layout.p_rows();
        let mut src = Self { row_point, col_point, w, n_rows, value: F128::ZERO };
        // Honest value from the witness bits, via the same streamed
        // weights the prover consumes.
        let mut value = F128::ZERO;
        src.for_each_weight(0, &mut |r, c, ws| {
            let f = witness[r * layout.wit_cols + c];
            for (u, wu) in ws.iter().enumerate() {
                if f.bit(u) {
                    value += *wu;
                }
            }
        });
        src.value = value;
        src
    }
    fn eq_lsb(point: &[F128], idx: usize) -> F128 {
        morps_core::mle::eq_at(point, idx as u64)
    }
    /// Committed columns the block covers: the claim's own cube.
    fn n_cols(&self) -> usize {
        1usize << self.col_point.len()
    }
}
impl ConstraintSource for RankOneTestSource {
    fn len(&self) -> usize {
        1
    }
    fn value(&self, _i: usize) -> F128 {
        self.value
    }
    fn for_each_weight(&self, _i: usize, sink: &mut dyn FnMut(usize, usize, &[F128])) {
        let n_cols = self.n_cols();
        for r in 0..self.n_rows {
            let er = Self::eq_lsb(&self.row_point, r);
            for c in 0..n_cols {
                let a = er * Self::eq_lsb(&self.col_point, c);
                let ws: Vec<F128> = self.w.iter().map(|&wu| a * wu).collect();
                sink(r, c, &ws);
            }
        }
    }
    fn rank_one(&self, _i: usize) -> Option<RankOneGeometry> {
        Some(RankOneGeometry { n_row_vars: self.row_point.len(), n_col_vars: self.col_point.len(), n_rows: self.n_rows, n_cols: self.n_cols() })
    }
    fn values(&self, _i: usize) -> Vec<F128> {
        [&self.col_point[..], &self.row_point, &self.w].concat()
    }
}

#[test]
fn rank_one_succinct_terminal_end_to_end() {
    // Ragged rows (support_rows = 10 inside the 16-cube), cbits = 1
    // (columns {0,1} ⊂ wit_cols = 3): the prover runs the dense
    // paths, the verifier's terminal takes the twist route — an
    // honest proof must verify, alongside a dense TestSource in the
    // same batch.
    let (layout, witness, s1, _s2) = build_instance(0x0A11);
    let r1 = RankOneTestSource::build(0x0A12, &layout, layout.nu(), &witness, 1);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &r1];
    let mut rng = SplitMix(0x0A13);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);
    verify(&layout, &sources, &proof, NQ, 0).expect("rank-1 succinct terminal must accept an honest proof");
    // And it still rejects a lied-about value through that path.
    let lying = RankOneTestSource { value: r1.value + F128::ONE, ..r1 };
    let checked: Vec<&dyn ConstraintSource> = vec![&s1, &lying];
    assert_eq!(verify(&layout, &checked, &proof, NQ, 0), Err(ROW_HALF));
}

#[test]
fn rank_one_terminal_matches_dense_walk() {
    // The species check in isolation: at random challenges, the
    // succinct contribution Σ_i c̄_i·R_i·C_i equals the dense
    // Σ_cells coeffs[row]·W′(row,col)·ū[col] walk for the same row.
    let layout = test_layout();
    let mut rng = SplitMix(0x0A21);
    let mut rf = || rng.f128();
    let witness: Vec<F128> = (0..layout.support_rows() * layout.wit_cols).map(|_| rf()).collect();
    let src = RankOneTestSource::build(0x0A22, &layout, layout.nu(), &witness, 1);
    let pow = rf();
    let mut rpp = [F128::ZERO; KAPPA];
    for r in rpp.iter_mut() {
        *r = rf();
    }
    let eq = eq_table(&rpp);
    let eq_map = lambda_map(&eq);
    let nu = layout.nu();
    let alphas: Vec<F128> = (0..nu).map(|_| rf()).collect();
    let u_bar: Vec<F128> = (0..layout.msg_len()).map(|_| rf()).collect();

    // Dense walk (the audited reference path).
    let coeffs = eq_table_bound_order(&alphas);
    let mut dense = F128::ZERO;
    src.for_each_residual_weight(0, pow, &eq, &eq_map, &mut |row, col, wp| {
        dense += coeffs[row] * wp * u_bar[layout.phys(col)];
    });

    // Succinct twist route, exactly as verify() computes it.
    let alpha_lsb: Vec<F128> = alphas.iter().rev().copied().collect();
    let cbar = effective(&coefficients(&twist::kappa_of(&src.w), &eq), pow);
    let r_side = orbit_pair_prefix(&src.row_point, &alpha_lsb, src.n_rows);
    let mut succinct = F128::ZERO;
    let mut col_pt = src.col_point.clone();
    for i in 0..PACKING {
        let mut c_side = F128::ZERO;
        for c in 0..(1usize << col_pt.len()) {
            c_side += morps_core::mle::eq_at(&col_pt, c as u64) * u_bar[layout.phys(c)];
        }
        succinct += cbar[i] * r_side[i] * c_side;
        for pc in col_pt.iter_mut() {
            *pc = pc.square();
        }
    }
    assert_eq!(succinct, dense, "twist terminal diverged from the dense walk");
}

/// A constraint carrying field cells, with or without a rank-1 tensor
/// beside them; the field cells do not withdraw the rank-1 declaration
/// (`docs/zk-lincheck.md` §7.3).
struct FieldTestSource {
    r1: Option<RankOneTestSource>,
    field: Vec<(usize, usize, F128)>,
    /// The claimed value: zero where nothing proves the batch, honest where an
    /// opening is run.
    value: F128,
}
impl FieldTestSource {
    /// The honest claimed value over a witness grid: the rank-1
    /// half's bit sum plus `Σ g·cell` over the field cells.
    fn honest(mut self, layout: &Layout, witness: &[F128]) -> Self {
        let mut v = self.r1.as_ref().map_or(F128::ZERO, |r| r.value);
        for &(r, c, g) in &self.field {
            v += g * witness[r * layout.wit_cols + c];
        }
        self.value = v;
        self
    }
}
impl ConstraintSource for FieldTestSource {
    fn len(&self) -> usize {
        1
    }
    fn value(&self, _i: usize) -> F128 {
        self.value
    }
    fn for_each_weight(&self, _i: usize, sink: &mut dyn FnMut(usize, usize, &[F128])) {
        if let Some(r1) = &self.r1 {
            r1.for_each_weight(0, sink);
        }
    }
    fn for_each_field_cell(&self, _i: usize, sink: &mut dyn FnMut(usize, usize, F128)) {
        for &(r, c, g) in &self.field {
            sink(r, c, g);
        }
    }
    fn rank_one(&self, _i: usize) -> Option<RankOneGeometry> {
        self.r1.as_ref().and_then(|r| r.rank_one(0))
    }
    fn values(&self, _i: usize) -> Vec<F128> {
        self.r1.as_ref().map_or(Vec::new(), |r| r.values(0))
    }
}

/// For a batch with a rank-1 part beside field cells, a field-only
/// constraint and a plain rank-1 claim, the column vector `W̃′_j(α)` built
/// by the dense reference (`reference::TwistWeights` for the bit weights and
/// the masks' field species, then [`add_field_species`] in the domain)
/// equals the dense walk `ConstraintSource::for_each_residual_weight`, the
/// prover's reading.
#[test]
fn field_species_and_twist_assemble_the_dense_terminal() {
    let layout = test_layout();
    let mut rng = SplitMix(0x0A31);
    let mut rf = || rng.f128();
    let witness: Vec<F128> = (0..layout.support_rows() * layout.wit_cols).map(|_| rf()).collect();

    // Field cells scattered over the witness region, with repeats —
    // consumers accumulate, on both routes.
    let cells = |seed: u64, n: usize| -> Vec<(usize, usize, F128)> {
        let mut r = SplitMix(seed);
        (0..n).map(|k| ((r.word() as usize) % layout.support_rows(), (k + r.word() as usize) % layout.wit_cols, r.f128())).collect()
    };
    let mixed = FieldTestSource { r1: Some(RankOneTestSource::build(0x0A32, &layout, layout.nu(), &witness, 1)), field: cells(0x0A33, 5), value: F128::ZERO };
    let field_only = FieldTestSource { r1: None, field: cells(0x0A34, 4), value: F128::ZERO };
    let plain = FieldTestSource { r1: Some(RankOneTestSource::build(0x0A35, &layout, layout.nu(), &witness, 1)), field: Vec::new(), value: F128::ZERO };
    // The declarations are what the assembly is about.
    assert!(mixed.rank_one(0).is_some(), "field cells keep the declaration");
    assert!(field_only.rank_one(0).is_none(), "no tensor, nothing to declare");
    let sources: Vec<&dyn ConstraintSource> = vec![&mixed, &field_only, &plain];

    let lambda = rf();
    let mut rpp = [F128::ZERO; KAPPA];
    for r in rpp.iter_mut() {
        *r = rf();
    }
    let nu = layout.nu();
    let alphas: Vec<F128> = (0..nu).map(|_| rf()).collect();

    // The succinct route, exactly as `verify_row_half` runs it.
    let mut weight_in = rpp.to_vec();
    weight_in.extend(alphas.iter().copied());
    weight_in.push(lambda);
    weight_in.extend(sources.iter().flat_map(|s| s.values(0)));
    let mut succinct = TwistWeights::<F128> { layout: &layout, sources: &sources }.eval(&weight_in);
    // One coefficient per **application** constraint: R1′'s `ζ` is a
    // field cell too, but the leaf above has already accounted for it.
    let n_masks = ConstraintSource::<F128>::len(&MaskConstraints { layout: &layout });
    let batch = batch_coefficients(&lambda, sources.iter().map(|s| s.len()).sum::<usize>(), n_masks);
    let pows = batch.app.clone();
    add_field_species(&layout, &sources, &pows, &alphas, &mut succinct);

    // The dense walk: every cell of every constraint, both halves of
    // `W′`, eq-summed over the rows.
    let mut eq_tab = eq_table(&rpp);
    eq_tab[0] = F128::ONE;
    let eq_map = lambda_map(&eq_tab);
    let coeffs = eq_table_bound_order(&alphas);
    let mut dense = vec![F128::ZERO; layout.cube_cols()];
    for_each_constraint(&layout, &sources, lambda, &mut |s, i, pow, _| {
        s.for_each_residual_weight(i, pow, &eq_tab, &eq_map, &mut |row, col, wp| {
            dense[col] += coeffs[row] * wp;
        });
    });

    assert_eq!(succinct, dense, "the succinct terminal diverged from the dense walk");
    // And the field species is load-bearing: dropping it moves the
    // vector (so the equality above is not vacuous).
    let bare = TwistWeights::<F128> { layout: &layout, sources: &sources }.eval(&weight_in);
    assert_ne!(bare, dense, "the field cells must reach the terminal");

    // **The mask region's species, pinned bit for bit against the
    // layout.** `bare` is the dense reference alone: every
    // constraint's bit half plus — since the mask constraints'
    // non-bit species are the layout's and are computed natively in
    // there — R1′'s pad block and `ζ`, R2's `Z₁` column and R3's
    // `Z₂` column. No mask constraint has a *bit* weight, so
    // differencing `bare` against the dense bit walk leaves exactly
    // the mask region, column by column. `test_layout` hides, so it
    // is really there.
    assert!(layout.masks(), "the mask-species pin needs a mask region");
    let mut bits = vec![F128::ZERO; layout.cube_cols()];
    for_each_constraint(&layout, &sources, lambda, &mut |s, i, pow, _| {
        s.for_each_bit_residual_weight(i, pow, &eq_map, &mut |row, col, wp| {
            bits[col] += coeffs[row] * wp;
        });
    });
    // The mask region, assembled here from the layout and the
    // batching rule: R1′ at coefficient 1, then R2 and R3 at the two
    // indices after the application constraints.
    let (l_r2, l_r3) = (batch.masks[1], batch.masks[2]);
    let mut want_masks = vec![F128::ZERO; layout.cube_cols()];
    for (j, &e) in eq_tab[..=PAD_CELLS].iter().enumerate().skip(1) {
        let (r, c) = layout.pad_cell(j);
        want_masks[c] += e * coeffs[r];
    }
    let (zeta_row, zeta_col) = layout.zeta_cell();
    want_masks[zeta_col] += coeffs[zeta_row];
    for (r, &cr) in coeffs[..layout.support_rows()].iter().enumerate() {
        want_masks[layout.z1_col()] += l_r2 * cr;
        if super::super::commit::row_parity(r) {
            want_masks[layout.z2_col()] += l_r3 * cr;
        }
    }
    for (c, (b, bit)) in bare.iter().zip(&bits).enumerate() {
        // Characteristic two: the difference is the sum.
        assert_eq!(*b + *bit, want_masks[c], "the dense reference's mask species at column {c}");
    }
    // Not vacuous: the pad block, `ζ` and both mask columns are all
    // nonzero, and the witness columns carry no mask weight.
    for (c, w) in want_masks[..layout.wit_cols].iter().enumerate() {
        assert!(w.is_zero(), "witness column {c} carries mask weight");
    }
    assert!(!want_masks[layout.z1_col()].is_zero());
    assert!(!want_masks[layout.z2_col()].is_zero());
    assert!(!want_masks[layout.pad_col0()].is_zero());
}

/// An `F128` source read in another value ring through `1`, as
/// `zk::lift_batch` lifts a `Constraint` batch: a test's sources are handed
/// in, so a verifier's domain takes them through `assume_fixed`.
struct Lifted<'a, V>(&'a dyn ConstraintSource<F128>, fn(F128) -> V);
impl<V: Arith> ConstraintSource<V> for Lifted<'_, V> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn value(&self, i: usize) -> V {
        (self.1)(self.0.value(i))
    }
    fn for_each_weight(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[F128])) {
        self.0.for_each_weight(i, sink)
    }
    fn for_each_field_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, V)) {
        self.0.for_each_field_cell(i, &mut |r, c, g| sink(r, c, (self.1)(g)))
    }
    fn for_each_row_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, V)) {
        self.0.for_each_row_cell(i, &mut |r, c, g| sink(r, c, (self.1)(g)))
    }
    fn values(&self, i: usize) -> Vec<V> {
        self.0.values(i).into_iter().map(self.1).collect()
    }
    fn rank_one(&self, i: usize) -> Option<RankOneGeometry> {
        self.0.rank_one(i)
    }
    fn for_each_bit_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[F128], Option<usize>)) {
        self.0.for_each_bit_cell(i, sink)
    }
}

/// The tests' `F128` sources as the native verifier reads them: handed in,
/// so assumed fixed (the tests' [`bind`] absorbs them before `λ`).
fn native<'a>(sources: &[&'a dyn ConstraintSource]) -> Vec<Lifted<'a, Fixed<F128>>> {
    sources.iter().map(|s| Lifted(*s, assume_fixed)).collect()
}

/// [`Lifted`] sources as the verifier takes them.
fn dyns<'a, V: Arith>(l: &'a [Lifted<'_, V>]) -> Vec<&'a dyn ConstraintSource<V>> {
    l.iter().map(|s| s as &dyn ConstraintSource<V>).collect()
}

/// A source's values as a recording reads them: constants, assumed fixed.
fn traced(x: F128) -> Fixed<morps_core::trace::Traced> {
    assume_fixed(<morps_core::trace::Traced as Ring>::from_f128(x))
}

/// The batches `μ̃(ξ)`'s species are checked over: every shape
/// `docs/zk-lincheck.md` §7.3 names.
fn species_batches(layout: &Layout, row_vars: usize, witness: &[F128]) -> Vec<(&'static str, TestSource, FieldTestSource, FieldTestSource, FieldTestSource)> {
    // Field cells anywhere on the support's witness columns.
    let cells = |seed: u64, n: usize| -> Vec<(usize, usize, F128)> {
        let mut r = SplitMix(seed);
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let row = (r.word() as usize) % layout.support_rows();
            let col = (out.len() + r.word() as usize) % layout.wit_cols;
            let g = r.f128();
            out.push((row, col, g));
        }
        out
    };
    // `TestSource` streams explicit per-cell slot vectors with no
    // coefficient of their own — `CellShape::Explicit`'s species.
    //
    // Bit-weighted cells live on the `P`-rows only (isolation by
    // alphabet); under `Plain` that is the whole support.
    let mut rng = SplitMix(0x0B01);
    let mut explicit_cells = Vec::new();
    let mut value = F128::ZERO;
    for r in 0..layout.p_rows() {
        for c in 0..layout.wit_cols {
            if rng.word().is_multiple_of(3) {
                let w: Vec<F128> = (0..PACKING).map(|_| rng.f128()).collect();
                let f = witness[r * layout.wit_cols + c];
                for (u, wu) in w.iter().enumerate() {
                    if f.bit(u) {
                        value += *wu;
                    }
                }
                explicit_cells.push((r, c, w));
            }
        }
    }
    vec![(
        "every species",
        TestSource { cells: explicit_cells, value },
        // A rank-1 part with transcript-derived slot weights *and*
        // field cells: the masked chain's shape.
        FieldTestSource { r1: Some(RankOneTestSource::build(0x0B02, layout, row_vars, witness, 1)), field: cells(0x0B03, 5), value: F128::ZERO }
            .honest(layout, witness),
        // Field cells alone: `P̂`'s rows.
        FieldTestSource { r1: None, field: cells(0x0B04, 4), value: F128::ZERO }.honest(layout, witness),
        // A plain rank-1 claim.
        FieldTestSource { r1: Some(RankOneTestSource::build(0x0B05, layout, row_vars, witness, 1)), field: Vec::new(), value: F128::ZERO }
            .honest(layout, witness),
    )]
}

/// `μ̃(ξ)` in the verifier's domain is the dense contraction
/// (`docs/zk-lincheck.md` §7.3): on an honest opening's challenges,
/// `ligero::mu`'s closed forms at `Native` equal `Σ_j eq(ξ,j)·w_j` over
/// the dense reference's weight vector plus the in-domain field species.
/// Over both modes, ragged rows, a batch carrying every `docs/zk-lincheck.md`
/// §7.3 species, and row maps.
#[test]
fn mu_in_domain_matches_the_dense_contraction() {
    let mut layouts: Vec<(Layout, usize)> = [test_layout(), plain_test_layout()].into_iter().map(|l| (l.clone(), l.nu())).collect();
    // **The row map** (`docs/zk-lincheck.md` §1, "the box is
    // virtual"), `Plain` and `Hiding`, with and without `L`-rows: 7
    // committed `P`-rows of a 16-row box under 3 `L`-rows and 10 of 16
    // under none (the logical cubes are 19 and 16 rows, so the first puts
    // a fifth coordinate past ν = 4 and the second does not), and the
    // hiding layout's 6 of 16.
    layouts.push(row_box_layout(plain_test_layout().with_p_rows(7), 4));
    layouts.push(row_box_layout(plain_test_layout(), 4));
    layouts.push(row_box_layout(test_layout().with_p_rows(6), 4));
    let mut tails = 0usize;
    for (layout, row_vars) in layouts {
        tails += usize::from(row_vars > layout.nu());
        assert!(layout.support_rows() < 1 << layout.nu(), "ragged rows in every mode");
        let mut rng = SplitMix(0x0B00);
        let witness = rand_cells(&mut rng, layout.support_rows() * layout.wit_cols);
        for (name, explicit, mixed, field_only, plain) in species_batches(&layout, row_vars, &witness) {
            let sources: Vec<&dyn ConstraintSource> = vec![&explicit, &mixed, &field_only, &plain];
            assert!(sources.iter().any(|s| s.rank_one(0).is_some()), "{name}: the batch must declare a rank-1 term");
            let mut rng = SplitMix(0x0B10);
            let mut chp = prover();
            let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);
            verify(&layout, &sources, &proof, NQ, 0).unwrap_or_else(|e| panic!("{name}: the honest opening must verify: {e}"));

            // The dense reference, at the transcript's own values.
            let (lambda, rpp, alphas, xis, _claim, w, _, _) = head_pieces(&layout, &sources, &proof);
            let xi_lsb: Vec<F128> = xis.iter().rev().copied().collect();
            let alpha_lsb: Vec<F128> = alphas.iter().rev().copied().collect();
            let eq_xi = morps_field::eq_table(&xi_lsb);
            let dense = (0..layout.cube_cols()).fold(F128::ZERO, |a, c| a + eq_xi[c] * w[c]);
            assert_eq!(rpp.len(), morps_field::LOG_PACKING, "r'' is 7 challenges");
            assert_eq!(
                mu_native(&layout, &sources, lambda, &rpp, &alpha_lsb, &xi_lsb),
                dense,
                "{name}: μ̃(ξ) in the domain diverged from the dense contraction \
                 (masks = {})",
                layout.masks()
            );
            assert!(!dense.is_zero(), "{name}: not vacuous");
        }
    }
    assert!(tails > 0, "no row-map layout ran a row point past ν: the tail is untested");
}

/// The tape decides what `Native` decides, with `μ̃(ξ)` in the tape and
/// `ũ(ξ)` behind `pcs.row_mle`: the interpreter (`morps_core::interp::run`)
/// reproduces the arithmetic on the same leaves over a sponge that absorbed
/// the same cap and values. Honest: both accept. A tampered `ū` inside the cube, a
/// moved `ū` element, a tampered column round and a tampered ring-switch
/// message: both reject.
#[test]
fn the_opening_tape_decides_what_native_decides() {
    let layout = test_layout();
    let mut rng = SplitMix(0x0B20);
    let witness: Vec<F128> = (0..layout.support_rows() * layout.wit_cols).map(|_| rng.f128()).collect();
    let (name, explicit, mixed, field_only, plain) = species_batches(&layout, layout.nu(), &witness).pop().expect("one batch");
    let sources: Vec<&dyn ConstraintSource> = vec![&explicit, &mixed, &field_only, &plain];
    let mut rng = SplitMix(0x0B21);
    let mut chp = prover();
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(rng.word()), &mut chp);

    // One tape, from the honest proof, at the recording domain.
    let lifted: Vec<Lifted<Fixed<morps_core::trace::Traced>>> = sources.iter().map(|s| Lifted(*s, traced)).collect();
    let traced: Vec<&dyn ConstraintSource<Fixed<morps_core::trace::Traced>>> = lifted.iter().map(|s| s as &dyn ConstraintSource<_>).collect();
    let tape = {
        // The cap and values bound, then the walk recorded over that sponge.
        let primed = bind(&proof.cap, &sources);
        let mut tt = Verifier::over(primed, morps_core::trace::Trace::new(), morps_core::wire::ProofReader::new(&proof.log));
        // The row half alone: these tests' cap is absorbed, not read, so
        // it is no run of reads a query set can name, so its query half is decided
        // natively here and recorded on a level's tape (`morps_snark`).
        row_half(&layout, &traced, 0, &mut tt).expect("traced row half");
        tt.into_domain().take_tape()
    };
    // Three leaf calls: the orbit derivation and the eq table are the
    // tape's nodes (formulas). The rank-1 species' `κ_i[w]` is a
    // `core.linear_map` call (`docs/zk-lincheck.md` §7.4) on
    // `pcs.untwisted_duals` — **one per rank-1 constraint**, which this batch
    // has two of (`mixed` and `plain`), in the λ order `mu::mu_at` walks the
    // species in.
    let ids: Vec<&str> = tape.calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec!["pcs.row_mle", "core.linear_map", "core.linear_map"], "{name}: the census the interpreter instantiates");
    // And the matrix table is the one map, interned once however many
    // calls name it.
    assert_eq!(tape.matrices, vec![morps_artifact::leaf::untwisted_duals_hash()], "{name}: the opening's one constant matrix, by content hash");

    // The row half's verdict: the native one through its terminal, the
    // tape's over the stream less the query half's nonce.
    let native = |p: &Opened| {
        let mut v = bound_verifier(&p.log, &p.cap, &sources);
        row_half(&layout, &dyns(&native(&sources)), 0, &mut v).is_ok()
    };
    let interp = |p: &Opened| {
        let u_bar = p.row();
        // The interpreter is handed the leaves in call order, and
        // `core.linear_map` is instantiated like any other: the
        // decider resolves the same call by its matrix hash
        // (`morps-decider/tests/linear_map.rs`), which is the route
        // an artifact takes.
        let map = morps_artifact::leaf::untwisted_duals();
        let row = row_mle(&layout, &u_bar);
        let leaves: Vec<&dyn Leaf> = vec![&row, map, map];
        // The interpreter continues the caller's sponge, which has
        // absorbed this proof's cap and values the way the prover did.
        let mut sponge = bind(&p.cap, &sources);
        morps_core::interp::run(
            &tape,
            &morps_core::interp::Instance { leaves: &leaves, inputs: &[] },
            &mut morps_core::interp::Queries::none(),
            &mut sponge,
            morps_core::wire::ProofReader::new(&p.log[..p.log.len() - 16]),
        )
        .is_ok()
    };
    let agree = |p: &Opened, what: &str| {
        let (n, i) = (native(p), interp(p));
        assert_eq!(n, i, "{what}: native = {n}, interpreted = {i}");
        n
    };
    assert!(agree(&proof, "honest"), "the honest opening must verify both ways");

    assert!(!agree(&proof.moved(proof.u_bar(0)), "tampered ū inside the cube"));
    let mut bad = proof.clone();
    let (u0, u1) = (16 * bad.u_bar(0), 16 * bad.u_bar(1));
    bad.log[u0..u1 + 16].rotate_left(16);
    assert_ne!(bad.row(), proof.row(), "the two entries differ");
    assert!(!agree(&bad, "a moved ū element"));
    assert!(!agree(&proof.moved(proof.round(proof.rounds.len() - 1, 0)), "tampered last column round"));
    assert!(!agree(&proof.moved(proof.orbit(3)), "tampered ring-switch message"));
}

/// `pcs.row_mle`'s value pinned for the Python side
/// (`python/morpsa/test_kats.py`, `test_row_mle_kat`) on a
/// formula-generated row of eight and point of three; then the leaf over a
/// layout: the row on the column cube, the query padding at `cube_cols`
/// (`docs/beep-opening.md` §3.4), idle and past-the-end columns zero, and at
/// a Boolean point one entry of `ū`.
#[test]
fn row_mle_kat() {
    let f = |a: u64, b: u64, i: u64| F128::from_u128(u128::from(a.wrapping_mul(i + 1)) | (u128::from(b.wrapping_mul(i + 1)) << 64));
    let row: Vec<F128> = (0..8).map(|c| f(0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, c)).collect();
    let xi: Vec<F128> = (0..3).map(|k| f(0xD1B5_4A32_D192_ED03, 0x94D0_49BB_1331_11EB, k)).collect();
    let param: Vec<F128> = [3, 0, 0, 8].map(F128::from_u128).to_vec();
    let leaf = RowMle::from_param(&param, &row).expect("one piece over the cube");
    assert_eq!(leaf.param(), param);
    assert_eq!(leaf.eval(&xi), vec![F128::from_u128(0xFE6E_28E3_86A6_95BD_06C0_55B6_7CA0_F663)]);

    let layout = test_layout();
    let mut rng = SplitMix(0x20E);
    let u_bar: Vec<F128> = (0..layout.msg_len()).map(|_| rng.f128()).collect();
    let leaf = row_mle(&layout, &u_bar);
    assert_eq!(leaf.row().len(), 1 << layout.nu_cols(), "the row fills its column cube");
    for c in 0..leaf.row().len() {
        let pad = c.checked_sub(layout.cube_cols()).filter(|&p| p < layout.q_len());
        let want = match pad {
            Some(p) => u_bar[layout.q_block_start() + p],
            None if c < layout.cube_cols() && layout.is_live(c) => u_bar[layout.phys(c)],
            None => F128::ZERO,
        };
        assert_eq!(leaf.row()[c], want, "column {c}");
        let at: Vec<F128> = (0..layout.nu_cols()).map(|k| F128::from_u128(((c >> k) & 1) as u128)).collect();
        assert_eq!(leaf.eval(&at), vec![want], "a Boolean point reads column {c}");
    }
    let back = RowMle::from_param(&leaf.param(), &u_bar).expect("the layout's param reads back");
    assert_eq!(back.row(), leaf.row(), "the param lays the row the layout lays");
}

/// **`B̃(ξ)` and the claim updates cost what `docs/beep-opening.md` §3.3
/// models** (AGENTS §7): recorded at `Trace` over fresh challenges at `S`'s
/// `ν = 6`, `ν_c = 10` and `S₂`'s `ν_c = 11`, the products are
/// `Σ_j 2·(2(ν − j) + 2ν_c + 2)`: 324 and 348.
#[test]
fn the_samples_verifier_products_are_the_model() {
    use morps_core::trace::Trace;
    for (nu_c, want) in [(10usize, 324usize), (11, 348)] {
        let nu = 6;
        let mut v = Verifier::new(b"beep-muls", Trace::new(), morps_core::wire::ProofReader::new(&[]));
        let pair = |v: &mut Verifier<Trace>| [v.challenge(), v.challenge()];
        let (z, gamma): (Vec<_>, Vec<_>) = (0..nu).map(|_| (pair(&mut v), pair(&mut v))).unzip();
        let alphas = v.challenges(nu);
        let xi = v.challenges(nu_c);
        let b: Vec<_> = (0..nu).map(|_| [pair(&mut v), pair(&mut v)]).collect();
        let mut out = b_tilde(&z, &gamma, &alphas, &xi);
        for (j, [b1, b2]) in b.into_iter().enumerate() {
            let r = super::beep::RoundSamples { z: z[j].clone(), b: [[b1[0].clone(), b1[1].clone()], [b2[0].clone(), b2[1].clone()]] };
            out = out.add(&r.claim(&alphas[j], &gamma[j]));
        }
        let dom = v.domain_mut();
        dom.output(out.get());
        let muls = morps_core::audit::audit(&dom.take_tape()).muls;
        assert_eq!(muls, want, "ν_c = {nu_c}");
    }
}

/// **The reduction of `docs/beep-opening.md` §5.1, through the prover's
/// tables** (§8, owed before §5 is relied on): at the opening's own
/// challenges,
///
/// - every sent row round is the round of the same commitment opened
///   without samples (the weight `μ` alone, folded from the residual
///   table) plus the sample terms (item 2);
/// - the sample terms computed from the whole weight on every committed
///   coefficient equal those computed from the row values `E_y(z)` alone
///   (item 2's linearity);
/// - and the 12 fold relations `Σ_x eq(α, x)·E_x(z) = Σ_c ū_c·z^{π(c)}`
///   hold (item 4).
#[test]
fn the_rounds_are_the_unsampled_rounds_and_the_row_values() {
    let (layout, witness, s1, s2) = build_instance(0xBEE9);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(0xBEE9), &mut prover());
    let cmt = commit(&layout, &witness, NQ, &ProverSeed::pinned(0xBEE9));
    let (lambda, rpp, alphas, _, _, _, zs, gammas) = head_pieces(&layout, &sources, &proof);
    let (nu, nu_c, n, k) = (layout.nu(), layout.nu_cols(), layout.n_rows, layout.msg_len());
    let cube = 1usize << nu;
    let column = |pc: usize| -> Vec<F128> { (0..cube).map(|x| if x < n { cmt.cells.get(x, pc) } else { F128::ZERO }).collect() };
    let folded = |mut v: Vec<F128>, by: &[F128]| {
        for &a in by {
            let h = v.len() / 2;
            fold_column(&mut v, h, a);
            v.truncate(h);
        }
        v
    };
    let pair = |f: &[F128], w: &[F128]| round_column(f, w, f.len() / 2);
    let pow = |z: F128, e: usize| (0..e).fold(F128::ONE, |x, _| x * z);
    let add = |a: [F128; 2], b: [F128; 2]| [a[0] + b[0], a[1] + b[1]];
    let mut rpp_arr = [F128::ZERO; KAPPA];
    rpp_arr.copy_from_slice(&rpp);
    let mut eq_arr = eq_table(&rpp_arr);
    eq_arr[0] = F128::ONE;
    let wtab = residual_weight_table(&layout, &sources, lambda, &eq_arr, &lambda_map(&eq_arr));
    let mu_cols: Vec<(Vec<F128>, Vec<F128>)> = (0..layout.cube_cols())
        .filter(|&c| layout.is_live(c))
        .map(|c| {
            let mut w = wtab[c * n..(c + 1) * n].to_vec();
            w.resize(cube, F128::ZERO);
            (column(layout.phys(c)), w)
        })
        .collect();
    let zrow = |z: F128| (0..nu_c).fold(z, |x, _| x.square());
    for i in 0..nu {
        let unsampled = mu_cols.iter().fold([F128::ZERO; 2], |acc, (f, w)| add(acc, pair(&folded(f.clone(), &alphas[..i]), &folded(w.clone(), &alphas[..i]))));
        let (mut direct, mut by_rows) = ([F128::ZERO; 2], [F128::ZERO; 2]);
        for j in 0..i {
            for (&z, &g) in zs[j].iter().zip_eq(&gammas[j]) {
                // The sample's weight on `g_{j+1}`'s rows, then on each coefficient.
                let rows: Vec<F128> = (0..cube >> (j + 1)).map(|y| g * pow(zrow(z), y)).collect();
                for pc in 0..k {
                    let w: Vec<F128> = rows.iter().map(|&x| x * pow(z, layout.position(pc))).collect();
                    direct = add(direct, pair(&folded(column(pc), &alphas[..i]), &folded(w, &alphas[j + 1..i])));
                }
                let mut e = super::beep::row_values(&layout, &cmt.cells, z);
                e.resize(cube, F128::ZERO);
                by_rows = add(by_rows, pair(&folded(e, &alphas[..i]), &folded(rows, &alphas[j + 1..i])));
            }
        }
        assert_eq!(direct, by_rows, "round {}: the sample terms are the row values' (§5.1 item 2)", i + 1);
        assert_eq!(proof.rounds[i], add(unsampled, by_rows), "round {}: the sent round is the unsampled round plus the sample terms", i + 1);
    }
    let coeffs = eq_table_bound_order(&alphas);
    for &z in zs.iter().flatten() {
        let e = super::beep::row_values(&layout, &cmt.cells, z);
        let lhs = e.iter().zip(&coeffs).fold(F128::ZERO, |a, (&v, &c)| a + v * c);
        let rhs = (0..k).fold(F128::ZERO, |a, pc| a + proof.u_bar[pc] * pow(z, layout.position(pc)));
        assert_eq!(lhs, rhs, "a fold relation (§5.1 item 4)");
    }
}

/// **Every answer is bound, at `ν = 6`** (`docs/beep-opening.md` §3.2):
/// the tamper sweeps over an opening of six row rounds — every message,
/// the 24 answers among them (round 1's after the cap, rounds 2–6's after
/// each row round), lied about by the prover and moved on the wire — and,
/// placed by hand, each of the 24 answers moved, and a round's answers
/// read after the next round's pair instead of before it, each refused.
#[test]
fn every_answer_is_bound_at_nu_six() {
    let layout = Layout::hiding(40, 32, 7, NQ);
    assert_eq!(layout.nu(), 6);
    sweep_opening(layout.clone(), 0xB6, Grind::default(), tamper::Plan::Sample { random: 2, seed: 0xB6 });
    let (layout, witness, s1, s2) = build_instance_at(layout, 0xB6);
    let sources: Vec<&dyn ConstraintSource> = vec![&s1, &s2];
    let proof = prove(&layout, &witness, &sources, NQ, 0, ProverSeed::pinned(0xB6), &mut prover());
    verify(&layout, &sources, &proof, NQ, 0).expect("the honest opening verifies");
    assert_eq!(proof.answers.len(), 5, "rounds 2 … 6 answer in the opening");
    for j in 1..=6 {
        for k in 0..ANSWERS {
            assert!(verify(&layout, &sources, &proof.moved(proof.answer(j, k)), NQ, 0).is_err(), "round {j}'s answer {k} moved");
        }
    }
    // Round 3's answers after round 3's pair: the same elements, reordered.
    let mut bad = proof.clone();
    let (a, p) = (16 * proof.answer(3, 0), 16 * proof.round(2, 0));
    assert_eq!(a + 16 * ANSWERS, p, "round 3's answers lead its pair");
    bad.log[a..p + 32].rotate_left(16 * ANSWERS);
    assert!(verify(&layout, &sources, &bad, NQ, 0).is_err(), "answers after the pair they precede");
}
