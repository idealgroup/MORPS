//! The PCS's wire formats are pinned: the zk and plain openings, and the
//! one verifier body under both layouts.
//!
//! The differential tests prove the prover and verifier agree with each
//! other, so a change that moves both — a different sponge framing, an
//! extra prefix, a reordered absorb — passes them silently while
//! invalidating every proof. These tests pin the bytes. Moving them is a
//! deliberate protocol change: re-pin them in the same commit (each pin is
//! an `expect!` literal, rewritten by a run under `UPDATE_EXPECT=1`) and
//! say so in the message.

use expect_test::{Expect, expect};
use morps_core::F128;
use morps_core::channel::Verifier;
use morps_core::cs::Pcs as _;
use morps_core::cs::lift_batch;
use morps_core::sym::Native;
use morps_core::transcript::Keyed;
use morps_pcs::testing::{opening_prover, opening_verifier};

/// An opening pin's three quantities, as one line: the round digest, the
/// `Ŝ` digest and the verifier's first four sponge bytes.
fn opening_line(rounds: u128, orbit: u128, sponge: &[u8]) -> String {
    format!("rounds {rounds:#034x}, Ŝ {orbit:#034x}, sponge {:02x?}", &sponge[..4])
}
// ------------------------------------------------------ the zk opening

/// **Pin: the zk-Ligero opening's wire format.**
///
/// The typed opening: `Ŝ` as sixteen `SHat` messages, the row-then-column
/// sumcheck as `ν + ν_c` shared `RoundPair`s carrying `[c₀, c₂]`, the
/// samples' `SampleAnswers` (the commitment's after the cap, then one after
/// each row round but the last), `ū` as `K/8` `UBar` messages, and the
/// grind nonce as a `PowNonce` message.
///
/// Three quantities per vector, chosen so a change to any part of the
/// opening moves at least one: a Horner digest over the round pairs
/// (the sumcheck's wire), a Horner digest over `Ŝ` (the ring switch's),
/// and the verifier's sponge state at the end — which is the rest of
/// it: the test caller's cap and value, the labels, the `r''` and query squeezes,
/// the framing tags, and the `ū` chunking. `ν`, `ν_c` and `K` are pinned
/// beside them, so a geometry change and a protocol change cannot be
/// confused. `K` is a multiple of eight at both vectors (the hiding
/// layout's query padding rounds it up), so `ū` carries no pad.
#[test]
fn zk_opening_wire_format_is_stable() {
    use morps_core::cs::Constraint;
    use morps_core::cs::LinearClaim;
    use morps_core::testing::SplitMix;

    const M: usize = 13;
    const N0: usize = M - 7;
    let mult = F128::from_u128(0x9E37_79B9_7F4A_7C15);
    let horner = |vals: &[F128]| vals.iter().fold(F128::ZERO, |a, &v| a * mult + v).to_u128();

    // (log_rows, seed, ν, ν_c, K, the digests and sponge bytes)
    let vectors: [(usize, u64, usize, usize, usize, Expect); 2] = [
        (2, 0x5EED_0F01, 3, 7, 72, expect!["rounds 0xdfc6f751567241189e13d029ec59efde, Ŝ 0x0a28032f721dcc503c3db26bdb2b6736, sponge [c1, 2a, 75, e7]"]),
        (3, 0x5EED_0F02, 4, 6, 48, expect!["rounds 0x9cea9a3cbeb46e37f8b88be4522bc7f9, Ŝ 0xd13beb1c723853c3330df38d79197a27, sponge [3e, c7, 88, 47]"]),
    ];

    for (log_rows, seed, want_nu, want_nu_c, want_k, want) in vectors {
        let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(1 << log_rows, M - 7 - log_rows), 7, 4).expect("shape");
        let mut rng = SplitMix(seed);
        let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
        let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));

        let point: Vec<F128> = (0..N0).map(|_| rng.f128()).collect();
        let weights: Vec<F128> = (0..128).map(|_| rng.f128()).collect();
        // The claim's honest value, evaluated on the cells directly.
        let probe = LinearClaim { point: point.clone(), weights: weights.clone(), value: F128::ZERO };
        let value = morps_core::cs::evaluate(&pcs.grid(), &packed, &[Constraint::linear(&probe, &pcs.grid()).expect("shape")]).expect("shape")[0];
        let claim = LinearClaim { point, weights, value };
        let batch = [Constraint::linear(&claim, &pcs.grid()).expect("shape")];

        let (mut tp, sampled) = opening_prover(&pcs, b"zk-opening-wire", &commitment, &pd, &batch);
        let start = tp.log().len();
        let opened = pcs.open(&pd, &sampled, &batch, &[], &mut tp);
        let proof = pcs.proof_of(&tp.log()[start..], &opened).expect("the opening decodes");

        // The geometry, pinned as numbers rather than recomputed.
        assert_eq!(proof.rounds.len(), want_nu + want_nu_c, "log_rows={log_rows}: ν + ν_c");
        assert_eq!(proof.orbit.len(), 127, "the orbit values are the whole ring switch");
        assert_eq!(proof.u_bar.len(), want_k, "log_rows={log_rows}: K");

        let rounds: Vec<F128> = proof.rounds.iter().flatten().copied().collect();
        let (mut tv, cap) = opening_verifier(&pcs, b"zk-opening-wire", Native, tp.log(), &batch).expect("the cap");
        pcs.verify(&cap, &lift_batch(&batch, &tv), &proof.opened, &mut tv).expect("verifies");
        let st = tv.into_parts().0.into_state();
        want.assert_eq(&opening_line(horner(&rounds), horner(&proof.orbit), &st));
    }
}

// ------------------------------------------------- the two layouts
//
// `docs/pcs-interface.md` §5: the mode is a `Layout`, not a
// parameter of the protocol. These three pins are what say so in a way
// a refactor can fail.

/// The shared fixture: a `Pcs<M>` over the given geometry, a random
/// witness, and one honest linear claim over it.
mod two_layouts {
    use morps_core::F128;
    use morps_core::cs::Constraint;
    use morps_core::cs::LinearClaim;
    use morps_core::cs::Pcs as _;
    use morps_core::testing::SplitMix;
    use morps_pcs::mode::Mode;
    use morps_pcs::zk::{Pcs, ZkProof};

    pub struct Opened {
        pub commitment: Vec<morps_hash::Digest>,
        pub proof: ZkProof,
        pub batch: Vec<Constraint>,
        /// The prover's log: the cap's messages, then the opening's.
        pub stream: Vec<u8>,
    }

    impl Opened {
        /// The opening's own messages: the stream past the cap.
        pub fn opening(&self) -> &[u8] {
            &self.stream[32 * self.commitment.len()..]
        }
    }

    /// Commit a witness off the fixed stream `seed` and open one claim
    /// on a test caller's transcript at `label`
    /// ([`morps_pcs::testing::opening_prover`]).
    pub fn open<M: Mode>(pcs: &Pcs<M>, seed: u64, label: &'static [u8]) -> Opened {
        let grid = pcs.grid();
        let mut rng = SplitMix(seed);
        let packed: Vec<F128> = (0..grid.packed_len()).map(|_| rng.f128()).collect();
        let point: Vec<F128> = (0..grid.log_wit_cols + grid.log_row_cube()).map(|_| rng.f128()).collect();
        let weights: Vec<F128> = (0..128).map(|_| rng.f128()).collect();
        let probe = LinearClaim { point: point.clone(), weights: weights.clone(), value: F128::ZERO };
        let value = morps_core::cs::evaluate(&grid, &packed, &[Constraint::linear(&probe, &grid).expect("shape")]).expect("shape")[0];
        let claim = LinearClaim { point, weights, value };
        let batch = vec![Constraint::linear(&claim, &grid).expect("shape")];

        let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));
        let (mut tp, sampled) = morps_pcs::testing::opening_prover(pcs, label, &commitment, &pd, &batch);
        let start = tp.log().len();
        let opened = pcs.open(&pd, &sampled, &batch, &[], &mut tp);
        let proof = pcs.proof_of(&tp.log()[start..], &opened).expect("the opening decodes");
        Opened { commitment, proof, batch, stream: tp.log().to_vec() }
    }
}

/// **Pin: one verifier body, two layouts.**
///
/// What it proves, precisely. (1) A plain opening and a hiding opening
/// of the same witness grid run the *identical* verifier: the same
/// `verify_row_half`/`verify_query_half` walk, the same `OPENING_HEAD`/`OPENING_ROW`/`OPENING_QUERY` phase
/// shapes, the same leaf census in the same order, and the same four
/// emitted relations — read off the recorded tape, which is exactly the
/// call sequence and nothing else. (2) They differ only in the
/// geometry: `K`, the mask count, the committed row count and hence ν,
/// and `cube_cols` and hence ν_c.
/// (3) The two are not interchangeable — a plain proof is rejected by a
/// hiding instance and a hiding proof by a plain one, because each
/// checks the proof's shape against *its own* layout.
///
/// This is the pin that would fail if someone reintroduced a mode
/// branch in the protocol: a second code path shows up here as a
/// different tape, not as a comment.
#[test]
fn plain_and_hiding_share_one_verifier() {
    use morps_core::trace::{Tape, Trace};

    const M: usize = 13;
    const LOG_ROWS: usize = 2;
    let plain = morps_pcs::testing::pcs::<morps_artifact::mode::Plain>(morps_core::cs::Grid::new(1 << LOG_ROWS, M - 7 - LOG_ROWS), 6, 4).expect("plain shape");
    let hiding =
        morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(1 << LOG_ROWS, M - 7 - LOG_ROWS), 7, 4).expect("hiding shape");

    // (2) The geometries differ, and differ where the decision says.
    assert!(!plain.layout().masks(), "the plain layout's region is empty");
    assert!(hiding.layout().masks(), "the hiding layout's region is not");
    assert_eq!(plain.layout().n_rows, 1 << LOG_ROWS, "no extra row");
    assert!(hiding.layout().n_rows > plain.layout().n_rows, "random row + pad");
    assert!(hiding.layout().msg_len() > plain.layout().msg_len(), "K grows by the mask columns, the pad block and the q-block");
    assert_eq!(plain.layout().q, 0, "no query-padding block");
    assert_eq!(plain.layout().salt_bytes, 0, "no leaf salts");
    assert_eq!(plain.layout().cube_cols(), plain.layout().wit_cols);

    // (1) One body. Verify each opening twice — natively, then at the
    // recording domain — and compare the tapes' shapes.
    let census = |ids: &Tape| -> Vec<String> { ids.calls.iter().map(|c| c.id.clone()).collect() };
    let run =
        |name: &str, opened: &two_layouts::Opened, pcs: &dyn Fn(&mut Verifier<Trace>) -> Result<(), morps_core::VerifyError>, label: &'static [u8]| -> Tape {
            // Recorded on a keyed handle through `Pcs::verify_rows`, the same
            // walk from the opening's first message: the test caller's raw
            // absorb (the claimed value) has no event, so the recorder refuses
            // one. The row half alone: the query half is recorded on a level's
            // tape (`morps_snark::trace`).
            let mut tt = Verifier::keyed(Keyed::new(label, &[0u8; 32]), Trace::new(), morps_core::wire::ProofReader::new(opened.opening()));
            pcs(&mut tt).unwrap_or_else(|e| panic!("{name}: traced verify: {e:?}"));
            tt.into_domain().take_tape()
        };

    let p = two_layouts::open(&plain, 0x9A1_0001, b"two-layouts-plain");
    let h = two_layouts::open(&hiding, 0x9A1_0001, b"two-layouts-hiding");

    let (mut tn, cap) = opening_verifier(&plain, b"two-layouts-plain", Native, &p.stream, &p.batch).expect("the cap");
    plain.verify(&cap, &lift_batch(&p.batch, &tn), &p.proof.opened, &mut tn).expect("plain verifies");
    let (mut tn, cap) = opening_verifier(&hiding, b"two-layouts-hiding", Native, &h.stream, &h.batch).expect("the cap");
    hiding.verify(&cap, &lift_batch(&h.batch, &tn), &h.proof.opened, &mut tn).expect("hiding verifies");

    #[allow(clippy::type_complexity, reason = "one closure over either layout's verifier")]
    let rows = |pcs: &dyn Fn(&morps_core::cs::Sample<_>, &mut Verifier<Trace>) -> Result<(), morps_core::VerifyError>, v: &mut Verifier<Trace>| {
        let sample = morps_core::cs::read_sample(morps_core::cs::Pcs::sample_shape(&plain), v)?;
        pcs(&sample, v)
    };
    let tp = run("plain", &p, &|v| rows(&|s, v| plain.verify_rows(s, &lift_batch(&p.batch, v), v).map(drop), v), b"two-layouts-plain");
    let th = run("hiding", &h, &|v| rows(&|s, v| hiding.verify_rows(s, &lift_batch(&h.batch, v), v).map(drop), v), b"two-layouts-hiding");
    assert_eq!(census(&tp), census(&th), "one leaf census, in one order");
    assert_eq!(
        census(&tp),
        vec![
            // `ũ(ξ)`, one leaf over the proof's `ū`
            // (`docs/recursion.md` §11).
            "pcs.row_mle",
            // The rank-1 species' `κ_i[w]` through the one constant map
            // (`docs/zk-lincheck.md` §7.4) — one call per rank-1
            // constraint, and both instances open a single claim.
            "core.linear_map",
        ],
        "and it is the opening's census, unchanged by the empty region"
    );
    assert_eq!(tp.checks.len(), th.checks.len(), "one relation set");
    // The claim check is a derivation (`docs/zk-lincheck.md` §3.2):
    // `pcs.orbit_check` is called (the census above) and its output feeds
    // the residual claim instead of being emitted. An emitted relation
    // never touches the sponge, which the two digests below are the pin
    // for.
    assert_eq!(tp.checks.len(), 1, "the terminal");

    // The wire's shape is the same shape at a different `K` and ν.
    assert_eq!(p.proof.orbit.len(), 127, "the ring switch is the ring switch");
    assert_eq!(h.proof.orbit.len(), 127);
    assert_eq!(p.proof.rounds.len(), plain.layout().nu() + plain.layout().nu_cols());
    assert_eq!(h.proof.rounds.len(), hiding.layout().nu() + hiding.layout().nu_cols());
    assert_eq!(p.proof.u_bar.len(), plain.layout().msg_len());
    assert_eq!(h.proof.u_bar.len(), hiding.layout().msg_len());

    // (3) Not interchangeable: each instance checks the proof against
    // its own layout, so the other's opening does not have the shape.
    use morps_core::{StreamError, VerifyError};
    assert_eq!(
        opening_verifier(&hiding, b"two-layouts-plain", Native, &p.stream, &p.batch).and_then(|(mut tv, cap)| hiding.verify(
            &cap,
            &lift_batch(&p.batch, &tv),
            &p.proof.opened,
            &mut tv
        )),
        Err(VerifyError::Stream(StreamError::Exhausted { tag: 49 })),
        "a hiding instance must reject a plain opening"
    );
    assert_eq!(
        opening_verifier(&plain, b"two-layouts-hiding", Native, &h.stream, &h.batch).and_then(|(mut tv, cap)| plain.verify(
            &cap,
            &lift_batch(&h.batch, &tv),
            &h.proof.opened,
            &mut tv
        )),
        Err(VerifyError::Reject { at: "the opening's row half", index: 0 }),
        "a plain instance must reject a hiding opening"
    );
}

/// **Pin: the plain opening's wire format.**
///
/// The sibling of `zk_opening_wire_format_is_stable`, on the plain
/// layout. Same three quantities — the Horner digest over the round
/// pairs, the Horner digest over `Ŝ`, and the verifier's ending sponge
/// state, which carries the test caller's cap and value, the labels, the `r''` and
/// query squeezes, the framing tags and the `ū` chunking. A plain
/// layout's `cube_cols` is its witness width, so `ν_c = log_wit_cols`;
/// it has no query padding, so its row must fill whole `UBar` messages
/// and `K` is a multiple of eight.
///
/// Moving them is a deliberate protocol change: update them in the
/// same commit and say so in the message.
#[test]
fn plain_opening_wire_format_is_stable() {
    let mult = F128::from_u128(0x9E37_79B9_7F4A_7C15);
    let horner = |vals: &[F128]| vals.iter().fold(F128::ZERO, |a, &v| a * mult + v).to_u128();

    // (rows, log_wit_cols, seed, ν, ν_c, K, the digests and sponge bytes)
    let vectors: [(usize, usize, u64, usize, usize, usize, Expect); 2] = [
        (4, 4, 0x5EED_1F01, 2, 4, 16, expect!["rounds 0xed638d994cb0726fbdcb0c606ea57262, Ŝ 0x9c15eef32f6af503d01f48b5f7ced7c3, sponge [7c, bf, 5a, 8c]"]),
        (5, 3, 0x5EED_1F02, 3, 3, 8, expect!["rounds 0x4812dea3f10e8b2f1bdeee018af11092, Ŝ 0x9d0972f1d8029550183a06eb45aac8a4, sponge [c1, 9f, 2e, fb]"]),
    ];

    for (rows, log_wit_cols, seed, want_nu, want_nu_c, want_k, want) in vectors {
        let pcs = morps_pcs::testing::pcs::<morps_artifact::mode::Plain>(morps_core::cs::Grid::new(rows, log_wit_cols), 6, 4).expect("shape");
        assert!(!pcs.layout().masks(), "this pin is the empty-region one");
        let o = two_layouts::open(&pcs, seed, b"plain-opening-wire");

        assert_eq!(o.proof.rounds.len(), want_nu + want_nu_c, "rows={rows}: ν + ν_c");
        assert_eq!(o.proof.orbit.len(), 127, "the orbit values are the whole ring switch");
        assert_eq!(o.proof.u_bar.len(), want_k, "rows={rows}: K");

        let rounds: Vec<F128> = o.proof.rounds.iter().flatten().copied().collect();
        let (mut tv, cap) = opening_verifier(&pcs, b"plain-opening-wire", Native, &o.stream, &o.batch).expect("the cap");
        pcs.verify(&cap, &lift_batch(&o.batch, &tv), &o.proof.opened, &mut tv).expect("verifies");
        let st = tv.into_parts().0.into_state();
        want.assert_eq(&opening_line(horner(&rounds), horner(&o.proof.orbit), &st));
    }
}

/// **Pin: plain is not hiding, and hiding is.**
///
/// Two commitments to one witness under two independent randomness
/// streams: equal under the plain layout, different under the hiding
/// one. This is also the **salt pin** — `salt_bytes = 0` is what makes
/// the plain roots collide, since the salts are the only randomness a
/// commitment carries that survives into an *unqueried* leaf's hash —
/// and it is the test that would fail if the empty mask region were
/// ever handed to a caller that needs hiding.
#[test]
fn plain_is_not_hiding() {
    use morps_core::testing::SplitMix;

    const M: usize = 13;
    let plain = morps_pcs::testing::pcs::<morps_artifact::mode::Plain>(morps_core::cs::Grid::new(1 << 2, M - 7 - 2), 6, 4).expect("plain shape");
    let hiding = morps_pcs::testing::pcs::<morps_artifact::mode::Hiding>(morps_core::cs::Grid::new(1 << 2, M - 7 - 2), 7, 4).expect("hiding shape");

    let mut w = SplitMix(0x000B_1DE5);
    let packed: Vec<F128> = (0..plain.grid().packed_len()).map(|_| w.f128()).collect();
    assert_eq!(plain.grid(), hiding.grid(), "one witness grid, two layouts");

    let (a, _) = plain.commit(&packed, morps_hash::prg::ProverSeed::pinned(1));
    let (b, _) = plain.commit(&packed, morps_hash::prg::ProverSeed::pinned(2));
    assert_eq!(a, b, "the plain commitment is a function of the witness — not hiding");

    let (a, _) = hiding.commit(&packed, morps_hash::prg::ProverSeed::pinned(1));
    let (b, _) = hiding.commit(&packed, morps_hash::prg::ProverSeed::pinned(2));
    assert_ne!(a, b, "the hiding commitment must not repeat on a repeated witness");
}
