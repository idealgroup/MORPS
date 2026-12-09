//! **The layout `HashLayout::of` reads off a recorded tape is a live
//! opening's.**
//!
//! A child's transcript is its level's tape, which runs through the
//! opening on one duplex, the opening recorded as one query set.
//! `HashLayout::of` reads the classes, the path and the opening's items off
//! the set (`morps_core::query::QuerySet`) and places the
//! transcript from the schedule alone — the tape's events, the label and the
//! verifier key. Here the child is real: a `ZkPcs`, hiding or plain,
//! committed and opened inside a transcript that first sends the cap and
//! squeezes a challenge, as a level does, its verifier recorded. The
//! derivation's rules are checked against the PCS's own numbers: the leaf
//! class one instance a query, sixteen bytes a committed row, salted exactly
//! when the layout is hiding; the node class a query a path level; the zero
//! claims the nonce's high half and the grind bits. The runs are then checked against the live transcript,
//! through the sponge rather than through the placement: the duplex the
//! schedule describes, run over the proof's own elements, reaches the
//! challenge the live prover would draw next, and the cap, the row, the
//! nonce, the grind bits and the query positions sit in the blocks the
//! runs name.

use morps_artifact::mode::{Hiding, Plain as PlainMode};
use morps_core::F128;
use morps_core::absorb;
use morps_core::channel::Cap;
use morps_core::channel::{Prover, Verifier, bytes_as_elements};
use morps_core::cs::COMMITMENT;
use morps_core::cs::Pcs as _;
use morps_core::cs::{Constraint, LinearClaim};
use morps_core::query::{BitsOf, ZeroBits};
use morps_core::sym::Plain;
use morps_core::sym::Source;
use morps_core::testing::Xorshift;
use morps_core::trace::Tape;
use morps_core::trace::{Event, Trace};
use morps_core::transcript::{Keyed, grind_ok};
use morps_field::ELEM_BYTES;
use morps_iop::keccak::classes::{LEAVES, NODE_ABSORBED, PATH_NODES, TRANSCRIPT};
use morps_iop::keccak::region::layout::{HashLayout, Side, ZeroRun};
use morps_iop::keccak::region::opening::schedule;
use morps_iop::keccak::region::tables::HashTables;
use morps_iop::keccak::sponge::{Absorbed, Salt, witness_states};
use morps_pcs::ZkShape;
use morps_pcs::mode::Mode;
use morps_pcs::zk::Pcs;
use morps_pcs::zk::ZkProof;
use morps_snark::recursion::case::opening_commitment;

const LABEL: &[u8] = b"morps-opening-layout";
const KEY: [u8; 32] = [0x5A; 32];
/// Witness bits, `2^M`: wide enough that the query padding fits the
/// column cube past the live columns (`docs/beep-opening.md` §3.4).
const M: usize = 20;
/// Grind bits: few enough that the test finds the nonce by search.
const GRIND: u32 = 4;

/// Sixteen bytes of state `s` from byte `at`, as the element they encode.
fn read(s: &[u8], at: usize) -> F128 {
    F128::from_le_bytes(s[at..at + ELEM_BYTES].try_into().expect("sixteen bytes"))
}

#[test]
fn the_runs_are_a_live_width_128_openings() {
    let shape = ZkShape::ligero(M, 5, 4, GRIND, 100.0).expect("a hiding shape");
    live(Pcs::<Hiding>::build(&shape.pcs_shape()).expect("the shape builds"), Salt::Salted);
}

/// **A plain opening's leaf is unsalted**: its query half opens no salt, so
/// its `hash` record has none.
#[test]
fn a_plain_openings_leaf_is_unsalted() {
    let shape = morps_pcs::Shape::<PlainMode>::ligero(M, 5, 4, GRIND, 100.0).expect("a plain shape");
    live(Pcs::<PlainMode>::build(&shape.pcs_shape()).expect("the shape builds"), Salt::Unsalted);
}

/// **The hand-written schedule is a live opening's**, at a fold grind of
/// three bits: [`live`] checks it at none.
#[test]
fn the_schedule_is_a_fold_grinding_openings() {
    let shape = ZkShape::ligero(M, 5, 4, GRIND, 100.0).expect("a hiding shape");
    let pcs = Pcs::<Hiding>::build(&morps_pcs::geometry::PcsShape { grind: morps_artifact::security::Grind::new(shape.query_grind, 3), ..shape.pcs_shape() })
        .expect("the shape builds");
    let (_, _, _, tape, _) = record(&pcs);
    schedule_is_the_tapes(&pcs, &tape);
}

/// `opening::schedule` at `pcs`'s opening after a cap of `cap` entries and a
/// challenge is the recorded `tape`'s: its schedule ([`Tape::schedule`])
/// and the same query set, its matrix included.
fn schedule_is_the_tapes<M: Mode>(pcs: &Pcs<M>, tape: &Tape) {
    let sched = schedule(&opening_commitment(pcs), &pcs.opening_dims(), &morps_snark::testing::opening::commitment_reads(pcs));
    assert_eq!(sched.events, tape.schedule(), "the hand-written schedule's events are the opening's");
    assert_eq!(tape.query_sets, [sched.opening], "its query set");
}

/// A live opening of `pcs` inside a keyed transcript that first sends the cap
/// and squeezes a challenge, as a level does, and its verifier's tape: the
/// cap, the opening, the challenge the prover would draw next, the tape,
/// and the prover's stream.
#[allow(clippy::type_complexity, reason = "a test helper's pieces, read once by its callers")]
fn record<M: Mode>(pcs: &Pcs<M>) -> (Vec<[u8; 32]>, ZkProof, F128, Tape, Vec<u8>) {
    // The child: a commitment, a keyed transcript that sends the cap and
    // squeezes a challenge before the seam, as a level does, and the opening inside
    // it. The opening reads no header: inside a level every value it
    // proves is already on the transcript.
    let mut fixed = Xorshift(0x0FE7_1A40);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| fixed.f128()).collect();
    let point: Vec<F128> = (0..M - 7).map(|_| fixed.f128()).collect();
    let weights: Vec<F128> = (0..128).map(|_| fixed.f128()).collect();
    let probe = LinearClaim { point: point.clone(), weights: weights.clone(), value: F128::ZERO };
    let value = morps_core::cs::evaluate(&pcs.grid(), &packed, &[Constraint::linear(&probe, &pcs.grid()).expect("shape")]).expect("shape")[0];
    let claim = LinearClaim { point, weights, value };
    let batch = [Constraint::linear(&claim, &pcs.grid()).expect("shape")];
    let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(0x0FE7));
    let cap = commitment.clone();
    assert_eq!(cap.len(), pcs.commitment_len());

    let mut p = Prover::keyed(Keyed::new(LABEL, &KEY), Plain);
    morps_core::cs::send_commitment(&commitment, &mut p);
    let sampled = pcs.sample(&pd, &mut p);
    let _ = p.challenge();
    // The opening continues the level's transcript, which binds what it
    // proves: the level's path, with no header of its own.
    let start = p.log().len();
    let opened = pcs.open(&pd, &sampled, &batch, &[], &mut p);
    let proof = pcs.proof_of(&p.log()[start..], &opened).expect("the opening decodes");
    let next = p.snapshot().challenge();

    // The child's tape, recorded as a verifier records it: the cap, its sample and a challenge
    // up to the seam, then the opening, as a level's tape runs through it.
    let mut tv = Verifier::keyed(Keyed::new(LABEL, &KEY), Trace::new(), morps_core::wire::ProofReader::new(p.log()));
    let cap_reads = tv
        .run_phase(COMMITMENT, cap.len(), |src| {
            let mut out = Vec::new();
            for _ in 0..cap.len() {
                out.extend_from_slice(&src.clear_message::<Cap>()?[..2]);
            }
            Ok(out)
        })
        .expect("the cap reads back");
    let sample = morps_core::cs::read_sample(pcs.sample_shape(), &mut tv).expect("the commitment's sample");
    let _ = tv.challenge();
    let traced = morps_core::cs::lift_batch(&batch, &tv);
    let rows = pcs.verify_rows(&sample, &traced, &mut tv).expect("the row half records");
    pcs.verify_queries(&cap_reads, &rows, &mut tv).expect("the query half records");
    (cap, proof, next, tv.into_domain().take_tape(), p.log().to_vec())
}

/// The live opening of `pcs` and its layout, checked; its leaf class `salt`.
fn live<M: Mode>(pcs: Pcs<M>, salt: Salt) {
    let layout = pcs.layout();
    let (cap, proof, next, tape, stream) = record(&pcs);
    schedule_is_the_tapes(&pcs, &tape);
    let before = morps_snark::testing::opening::commitment_reads(&pcs);
    let c0 = absorb::squeezes(&before);

    let h = HashLayout::of(&tape, Keyed::new(LABEL, &KEY), 1).expect("a live opening's transcript places");
    let run = |id| h.spec(id).run.expect("a transcript operand's run");
    let (cap_run, row, sel, log_n) =
        (run(h.groups[0].reads.cap), run(h.groups[0].reads.u), run(h.groups[0].reads.positions), h.groups[0].query.log_domain as usize);

    // **The classes are the hash records'.** One leaf a query, sixteen
    // bytes a committed row, salted exactly when the layout salts; one
    // node a query a path level, two digests of payload.
    assert_eq!(layout.salt_bytes > 0, salt == Salt::Salted, "the layout's salt");
    let (nodes, leaves) = (&h.lay.classes[PATH_NODES], &h.lay.classes[LEAVES]);
    assert_eq!((leaves.real, leaves.payload_len, leaves.salt), (pcs.n_queries(), 16 * layout.n_rows, salt));
    assert_eq!(leaves.payload_len, layout.leaf_symbol_bytes(), "the leaf is the rows' symbols");
    assert_eq!((nodes.real, nodes.payload_len), (pcs.n_queries() * h.groups[0].dims().path_levels as usize, NODE_ABSORBED));
    assert_eq!(h.groups[0].dims().cap_depth as usize + h.groups[0].dims().path_levels as usize, layout.log_domain, "the tree is over the codeword");
    assert_eq!(h.lay.classes[TRANSCRIPT].blocks, h.groups[0].transcript_blocks);
    // **The zero claims are the set's**: the nonce's high half, the last
    // element the stream absorbs, and the grind bits, lane 1 of the first
    // query challenge.
    let [opening] = &tape.query_sets[..] else { panic!("one query set") };
    let nonce_at = absorb::elements(&tape.reads().collect::<Vec<_>>()) - 1;
    assert_eq!(
        opening.zeros(&morps_core::query::before(tape.schedule())).expect("placed"),
        [
            ZeroBits { of: BitsOf::Msg, atom: nonce_at, bits: 64..128 },
            ZeroBits { of: BitsOf::Challenge, atom: opening.queries.start as usize, bits: 64..64 + GRIND as usize },
        ]
    );
    // The nonce opens its step, at slot 2 after the accumulator's two.
    let (nonce, grind) = (&h.groups[0].zeros[0], &h.groups[0].zeros[1]);
    assert_eq!((nonce.side, nonce.bits.clone(), grind.side), (Side::Preimages, 320..384, Side::Hashes));
    assert_eq!(*grind, ZeroRun { side: Side::Hashes, blocks: sel.first..sel.first + 1, bits: 64..64 + GRIND as usize });
    // Every tile is expressible on a real child but `Path.Children` on a
    // one-level path (the hiding shape's: the cap takes all but the last
    // level), where no node has a child inside the path. `expressible` and
    // `local_bits` answer alike either way.
    for region in h.ids() {
        let want = region != h.groups[0].reads.node_child || h.groups[0].dims().path_levels > 1;
        assert_eq!(h.expressible(region), want, "{} on a real child", h.spec(region).name);
        assert_eq!(h.local_bits(region).is_ok(), want, "{}: local_bits agrees", h.spec(region).name);
    }

    // The runs' numbers are the live opening's, and the cap's the
    // commitment's.
    assert_eq!(cap_run.items, cap.len(), "the cap is the commitment's");
    assert_eq!(cap_run.first, h.groups[0].framing.key + 1, "the cap follows the key");
    assert_eq!(row.items, proof.u_bar.len(), "the row is ū");
    assert_eq!(row.items, layout.msg_len());
    assert_eq!(sel.items, pcs.n_queries());
    assert_eq!(log_n, layout.log_domain);

    // The live duplex. The image is the layout's, with one squeeze past
    // the schedule's last so it reaches `next`; the elements are the
    // proof's, in absorb order, and the nonce is found
    // the way the prover finds it — the smallest that clears the bits.
    let mut im = absorb::place(tape.transcript().map(|(_, e)| e).chain([Event::Squeeze]), Keyed::new(LABEL, &KEY));
    for (i, v) in im.values.iter_mut().enumerate() {
        v.cell = (i / ELEM_BYTES) as u32;
    }
    assert!(im.perms() >= h.groups[0].transcript_blocks, "one squeeze more moves nothing before it");
    // The stream is every absorbed element in order, the nonce last.
    let mut z: Vec<F128> = stream.as_chunks::<ELEM_BYTES>().0.iter().map(|b| F128::from_le_bytes(*b)).collect();
    assert_eq!(z[..2 * cap.len()], cap.iter().flat_map(|d| bytes_as_elements(d)).collect::<Vec<_>>()[..], "the stream opens with the cap");
    assert_eq!(nonce_at, z.len() - 1);
    z[nonce_at] = F128::ZERO;
    assert_eq!(z.len() * ELEM_BYTES, im.values.len(), "every absorbed element is accounted for");
    let chain = (0u64..)
        .find_map(|n| {
            z[nonce_at] = F128::from_u128(u128::from(n));
            let ch = absorb::chain(&im, &z);
            let lane1 = &ch.states[grind.blocks.start + 1][8..16];
            (u64::from_le_bytes(lane1.try_into().expect("a lane")).trailing_zeros() >= GRIND).then_some(ch)
        })
        .expect("a nonce clears the bits");
    let last = im.challenge(absorb::squeezes(&tape.schedule())).expect("the next challenge");
    assert_eq!(read(&chain.states[last.block as usize], last.byte as usize), next, "the duplex is the live one");

    // **The fold's point is the live opening's row rounds' challenges**:
    // the challenges squeezed straight after each of the first `ν`
    // `RoundPair`s (`λ`, the `log₂ w` of `r''`, then the rounds, each but
    // the last followed by two samples and two batches,
    // `docs/beep-opening.md` §3.2).
    assert_eq!(h.groups[0].query.point.len(), layout.nu(), "the fold's point");
    let first_round = 1 + morps_field::LOG_PACKING;
    for (i, &a) in h.groups[0].query.point.iter().rev().enumerate() {
        assert_eq!(a as usize, c0 + first_round + 5 * i, "round {i}'s challenge");
    }
    let mut absorbed: Vec<Vec<Absorbed>> = h
        .lay
        .classes
        .iter()
        .enumerate()
        .map(|(ci, r)| {
            (0..r.real)
                .map(|i| {
                    let body: Vec<u8> = (0..r.payload_len).map(|b| (b * 31 + i * 7 + ci) as u8).collect();
                    match r.salt {
                        Salt::Salted => Absorbed::salted(r.tag, body, [i as u8; 16]),
                        Salt::Unsalted => Absorbed::payload(r.tag, body),
                    }
                })
                .collect()
        })
        .collect();
    // The transcript class is the schedule's own permutations: the same
    // elements over the image without the extra squeeze.
    let mut own = absorb::place(tape.transcript().map(|(_, e)| e), Keyed::new(LABEL, &KEY));
    for (i, v) in own.values.iter_mut().enumerate() {
        v.cell = (i / ELEM_BYTES) as u32;
    }
    assert_eq!(own.perms(), h.groups[0].transcript_blocks);
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&absorb::chain(&own, &z))];
    let (states, _) = witness_states(&h.lay, &absorbed);
    let tables = HashTables::new(h.clone().into(), morps_iop::keccak::witness::Permuted::new(&states));

    // **`PCS.Caps` is the commitment's cap**, read off the transcript:
    // entry `i` is the digest's 256 bits at local `(bit, i)`.
    let caps = tables.bits(tables.layout.groups[0].reads.cap).expect("expressible");
    let bit = |at: usize| u8::from(caps.get(at));
    for (i, d) in cap.iter().enumerate() {
        let got: Vec<u8> = (0..32).map(|b| (0..8).fold(0u8, |acc, t| acc | bit((i << 8) | (8 * b + t)) << t)).collect();
        assert_eq!(got, d.to_vec(), "cap entry {i}");
    }

    // Everything below reads the runs and the sponge, not the image.
    // `Preimages` block `j` is what block `j` absorbed; `Hashes` block
    // `j` is the state after `j + 1` permutations.
    let deltas = im.deltas(&z);
    for (e, u) in proof.u_bar.iter().enumerate() {
        let block = &deltas[row.first + e / 8];
        assert_eq!(read(block, ELEM_BYTES * (e % 8)), *u, "row element {e} is at its run's slot");
    }
    assert_eq!(row.blocks().len() * 8, row.items, "the row fills its blocks");
    let (nb, ns) = (nonce.blocks.start, nonce.bits.start / 128);
    assert_eq!(read(&deltas[nb], ELEM_BYTES * ns), z[nonce_at], "the nonce is at its spot");
    assert!(grind_ok(read(&chain.states[grind.blocks.start + 1], 0), GRIND), "the grind bits are clear");

    // The query positions the runs name are the live opening's: the
    // proof opens each distinct one once.
    let mask = (1u64 << log_n) - 1;
    let mut positions: Vec<u64> = (0..sel.items)
        .map(|k| {
            let state = &chain.states[sel.first + k / 2 + 1];
            let low = u64::from_le_bytes(state[16 * (k % 2)..16 * (k % 2) + 8].try_into().expect("a lane"));
            low & mask
        })
        .collect();
    positions.sort_unstable();
    positions.dedup();
    let b = proof.breakdown();
    assert_eq!(positions.len(), b.columns / (16 + layout.leaf_symbol_bytes()), "the proof opens the distinct positions the runs name");
}

/// **Lemma A at `S` and `S₂`** (`docs/beep-opening.md` §5.3, §8): at the
/// deployed layouts of both targets the `(t + 12) × q_len` map from one row's query padding
/// to its `t` queried symbols and its `12` row values
/// ([`morps_pcs::testing::sample_padding_rank`]) has full row rank, at
/// random distinct positions and random points; a repeated point loses one,
/// and more queries than the padding has coefficients lose the excess.
#[test]
fn lemma_a_holds_at_s_and_s2() {
    use morps_artifact::mode::Pads;
    use morps_artifact::security::Target;
    use morps_pcs::testing::sample_padding_rank;
    use morps_snark::recursion::finder::Declared;
    fn at<const K: usize>(target: Target) {
        let d = Declared::deployed::<K, Pads>(target).expect("a pinned shape");
        let pcs = Pcs::<Hiding>::build(&d.pcs).expect("the deployed PCS builds");
        let (l, t) = (pcs.layout(), pcs.n_queries());
        let cube = if K == 1 { 518 } else { 1030 };
        assert_eq!((l.cube_cols(), l.q_len(), l.msg_len()), (cube, 66, cube + 66), "K = {K} at {target:?}: the padding past the cube (§3.4)");
        assert!(l.padding_fits_the_cube());
        let mut r = Xorshift(0x1E33_A000 + K as u64);
        let positions = |n: usize, r: &mut Xorshift| {
            let mut p: Vec<usize> = Vec::new();
            while p.len() < n {
                let x = (r.f128().lo as usize) & (l.codeword_len() - 1);
                if !p.contains(&x) {
                    p.push(x);
                }
            }
            p
        };
        let zs: Vec<F128> = (0..l.sample_values()).map(|_| r.f128()).collect();
        let (s, q_len) = (zs.len(), l.q_len());
        assert_eq!(s, 12, "K = {K}: two samples a round, six rounds");
        let queried = positions(t, &mut r);
        assert_eq!(sample_padding_rank(l, &queried, &zs), (t + s, t + s), "K = {K}: A has full row rank");
        let mut repeated = zs.clone();
        repeated[1] = repeated[0];
        assert_eq!(sample_padding_rank(l, &queried, &repeated).0, t + s - 1, "K = {K}: a repeated point loses a row");
        let crowded = positions(q_len - s + 1, &mut r);
        assert_eq!(sample_padding_rank(l, &crowded, &zs), (q_len, q_len + 1), "K = {K}: t + 12 > q_len cannot be full row rank");
    }
    for target in Target::ALL {
        at::<1>(target);
        at::<2>(target);
    }
}
