//! **A live child opening**, laid out as a parent reads it
//! ([`honest_opening_workload`]): the query and path consumers' workload.
//! Test code: it decodes the opening (`morps_pcs`'s `Pcs::proof_of`),
//! which the `fixtures` build does not carry.

use morps_core::F128;
use morps_core::absorb;
use morps_core::cs::Pcs as _;
use morps_core::testing::SplitMix;
use morps_core::transcript::Keyed;
use morps_field::ELEM_BYTES;

use morps_iop::keccak::classes::{LEAVES, PATH_NODES, TRANSCRIPT};
use morps_iop::keccak::region::fixtures::{MerkleOpening, Workload, random_payloads, workload_of};
use morps_iop::keccak::region::layout::HashLayout;
use morps_iop::keccak::region::opening::schedule;
use morps_iop::keccak::sponge::{Absorbed, Salt};

use crate::recursion::case::opening_commitment;
use crate::recursion::fixtures::deployed_child_shape;

/// The label the honest opening's child transcript opens with.
pub const OPENING_CHILD_LABEL: &[u8] = b"morps-honest-opening";

/// The verifier key the honest opening's child transcript absorbs after
/// its label. A stand-in, as [`crate::recursion::fixtures::DEPLOYED_KEY`] is.
pub const OPENING_CHILD_KEY: [u8; 32] = [0x0E; 32];

/// A level's first events over `pcs` (`morps_snark`'s driver): the cap,
/// one `Cap` read an entry, the commitment's sample (its points squeezed,
/// its answers read, `docs/beep-opening.md` §3.2), then the level's first
/// challenge.
pub fn commitment_reads<P: morps_core::cs::Pcs>(pcs: &P) -> Vec<morps_core::trace::Event> {
    use morps_core::channel::{Cap, Message as _};
    use morps_core::trace::Event;
    let (cap, s) = (Event::ReadClear { tag: Cap::TAG, arity: Cap::ARITY as u8 }, pcs.sample_shape());
    let answers = Event::ReadClear { tag: morps_core::cs::SampleAnswers::TAG, arity: morps_core::cs::SampleAnswers::ARITY as u8 };
    let mut e = vec![cap; pcs.commitment_len()];
    e.extend(std::iter::repeat_n(Event::Squeeze, s.points));
    e.extend(std::iter::repeat_n(answers, s.answers));
    e.push(Event::Squeeze);
    e
}

/// A live child opening, laid out as a parent level reads it: the query
/// and path consumers' workload.
pub struct HonestOpening {
    /// Both sides' tables over the child's layout, the child's opening
    /// in every class (`honest_opening_workload_with`).
    pub workload: Workload,
    /// The opening's query positions, in squeeze order, repeats
    /// included — what `PCS.Sel` yields.
    pub positions: Vec<usize>,
    /// The row rounds' challenges, the fold's `α`, in binding order: the
    /// low 128 bits of the state after each of the opening's first `ν`
    /// rounds.
    pub alphas: Vec<F128>,
}

/// [`honest_opening_workload_with`], unedited.
pub fn honest_opening_workload() -> HonestOpening {
    honest_opening_workload_with(|_| {})
}

/// A real child's opening, every piece where a parent reads it: a hiding
/// [`morps_pcs::ZkPcs`] at [`deployed_child_shape`] commits a random witness
/// and opens one claim after sending its cap and squeezing a challenge; the
/// transcript, the opened columns (in squeeze order, salted) and each
/// query's path fill the classes. Checks the grind bits, the positions and
/// every path's cap entry. `edit` is applied before hashing.
///
/// # Panics
///
/// If the child's shape does not build, or a check fails.
pub fn honest_opening_workload_with(edit: impl FnOnce(&mut MerkleOpening)) -> HonestOpening {
    use morps_core::channel::{Prover, bytes_as_elements};
    use morps_core::cs::{Constraint, LinearClaim};
    use morps_pcs::ZkPcs;

    let keyed = Keyed::new(OPENING_CHILD_LABEL, &OPENING_CHILD_KEY);
    let pcs = ZkPcs::build(&deployed_child_shape::<morps_artifact::mode::Hiding>().pcs_shape()).expect("the child's shape builds");
    let grid = pcs.grid();

    // The child: a random witness, one true claim about it, committed and
    // opened after the cap and a challenge.
    let mut rng = SplitMix(0x0E9E_0001);
    let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
    let point: Vec<F128> = (0..grid.log_wit_cols + grid.log_row_cube()).map(|_| rng.f128()).collect();
    let weights: Vec<F128> = (0..128).map(|_| rng.f128()).collect();
    let probe = LinearClaim { point: point.clone(), weights: weights.clone(), value: F128::ZERO };
    let value = morps_core::cs::evaluate(&grid, &packed, &[Constraint::linear(&probe, &grid).expect("shape")]).expect("shape")[0];
    let claim = LinearClaim { point, weights, value };
    let batch = [Constraint::linear(&claim, &grid).expect("shape")];
    let (commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(0x0E9E_0002));
    let cap = commitment.clone();
    let mut p = Prover::keyed(keyed, morps_core::sym::Plain);
    morps_core::cs::send_commitment(&commitment, &mut p);
    let points = pcs.sample(&pd, &mut p);
    let sampled = p.log()[cap.len() * 2 * ELEM_BYTES..].as_chunks::<ELEM_BYTES>().0.iter().map(|b| F128::from_le_bytes(*b)).collect::<Vec<_>>();
    let _ = p.challenge();
    // The opening continues the level's transcript, which binds what it
    // proves: the level's path, with no header of its own.
    let start = p.log().len();
    let opened = pcs.open(&pd, &points, &batch, &[], &mut p);
    let proof = pcs.proof_of(&p.log()[start..], &opened).expect("the opening decodes");

    // The child's tape is the cap, its sample and a challenge, then the opening's row half, as
    // a level's tape runs through it; the query half follows it on the
    // same duplex.
    let sched = schedule(&opening_commitment(&pcs), &pcs.opening_dims(), &commitment_reads(&pcs));
    let layout = HashLayout::of_query(&sched.opening, sched.events.iter().copied(), keyed, 1).expect("a live opening's transcript places");
    let mut image = absorb::place(sched.events.iter().copied(), keyed);
    for (i, v) in image.values.iter_mut().enumerate() {
        v.cell = (i / ELEM_BYTES) as u32;
    }
    let mut z: Vec<F128> = cap.iter().flat_map(|d| bytes_as_elements(d)).collect();
    z.extend(&sampled);
    z.extend(&proof.orbit);
    let (row_rounds, column_rounds) = proof.rounds.split_at(sched.dims.row_rounds);
    for (i, r) in row_rounds.iter().enumerate() {
        z.extend(r);
        z.extend(proof.answers.get(i).into_iter().flatten());
    }
    z.extend(&proof.u_bar);
    z.extend(column_rounds.iter().flatten());
    z.push(F128::from_u128(u128::from(proof.pow_nonce)));
    assert_eq!(z.len() * ELEM_BYTES, image.values.len(), "every absorbed element is the proof's");
    let chain = absorb::chain(&image, &z);
    let lane = |state: usize, byte: usize| u64::from_le_bytes(chain.states[state][byte..byte + 8].try_into().expect("a lane"));
    let at = |c: usize| image.challenge(c).map(|s| (s.block as usize, s.byte as usize)).expect("a challenge");
    let grind = image.challenge(sched.opening.queries.start as usize).expect("the grind challenge").block as usize;
    assert!(lane(grind, 8).trailing_zeros() >= sched.dims.grind_bits, "the grind bits are clear");

    // The positions, in squeeze order: challenge `k`'s low lane, masked.
    let mask = (1u64 << sched.opening.log_domain) - 1;
    let positions: Vec<usize> = sched.opening.queries.clone().map(|c| c as usize).map(|c| (lane(at(c).0, at(c).1) & mask) as usize).collect();
    let alphas: Vec<F128> = sched
        .opening
        .point
        .iter()
        .rev()
        .map(|&c| {
            let (state, byte) = at(c as usize);
            F128::from_le_bytes(chain.states[state][byte..byte + ELEM_BYTES].try_into().expect("an element"))
        })
        .collect();
    let mut wire = positions.clone();
    wire.sort_unstable();
    wire.dedup();
    let columns: Vec<(&[u8; 16], &[F128])> = proof.opened.columns().collect();
    assert_eq!(wire.len(), columns.len(), "the proof opens the distinct positions the transcript squeezes");

    // Each query's leaf and path, in squeeze order.
    let pl = layout.groups[0].dims().path_levels as usize;
    let paths = proof.opened.siblings();
    assert_eq!(paths.len(), wire.len() * pl, "a path a column");
    let leaf_class = &layout.lay.classes[LEAVES];
    assert_eq!(leaf_class.salt, Salt::Salted, "a hiding child's leaves are salted");
    let node_tag = layout.lay.classes[PATH_NODES].tag;
    let node = |l: &[u8; 32], r: &[u8; 32]| Absorbed::payload(node_tag, [l.as_slice(), r.as_slice()].concat());
    let mut opening = MerkleOpening { positions: positions.clone(), leaves: Vec::new(), nodes: Vec::new() };
    for &pos in &positions {
        let qi = wire.binary_search(&pos).expect("every squeezed position is on the wire");
        let (salt, symbols) = columns[qi];
        let body: Vec<u8> = symbols.iter().flat_map(|s| s.to_le_bytes()).collect();
        let leaf = Absorbed::salted(leaf_class.tag, body, *salt);
        let mut h = leaf.digest();
        opening.leaves.push(leaf);
        for (d, sib) in paths[qi * pl..(qi + 1) * pl].iter().enumerate() {
            let pair = if (pos >> d) & 1 == 0 { (h, *sib) } else { (*sib, h) };
            h = node(&pair.0, &pair.1).digest();
            opening.nodes.push(pair);
        }
        assert_eq!(h, cap[pos >> pl], "the path of position {pos} ends at its cap entry");
    }
    edit(&mut opening);

    let mut absorbed = random_payloads(&layout);
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&chain)];
    absorbed[LEAVES] = opening.leaves;
    absorbed[PATH_NODES] = opening.nodes.iter().map(|(l, r)| node(l, r)).collect();
    HonestOpening { workload: workload_of(layout, absorbed, |_, _| {}), positions, alphas }
}
