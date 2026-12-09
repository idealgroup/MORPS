//! The region fixtures: the shapes, tables and workloads the tests,
//! benches, examples and the fixed-point chain (`morps-snark`'s `fixed_point` test)
//! run over. Not protocol code; `pub` because integration tests and benches
//! are separate crates. Every layout carries a real padded-duplex
//! transcript ([`HashLayout::of_query`]); payloads are payload only, so
//! [`super::fixed`]'s claims hold of every fixture. No verifier recorded
//! these shapes, so each states its opening by hand ([`super::opening`]).
//! Test code: the module is behind the `testing` feature.
//!
//! * [`duplex_layout`]: the small shape, `ν = 6` — three queries over two
//!   levels, three ragged three-block leaves in a four-slot hash axis, a
//!   hand-driven schedule ([`duplex_events`], [`duplex_opening`]).
//!   [`small`], [`duplex_workload`] and [`merkle_workload`] fill it.
//! * [`measured_layout`]: the Ligero shape the workspace measures against
//!   ([`measured`]), its numbers stated ([`measured_commitment`],
//!   [`MEASURED_OPENING`]).
//!
//! The deployed proof's workload, and the live honest child opening, are
//! `morps_snark::recursion::fixtures`'.
//!
//! The small and measured shapes are unsalted; [`small_hiding_layout`] and
//! `morps_snark::recursion::fixtures::deployed_workload` are salted.

use morps_artifact::security::OpeningDims;
use morps_core::F128;
use morps_core::absorb::{self, Image};
use morps_core::testing::SplitMix;
use morps_core::trace::Event;
use morps_field::ELEM_BYTES;
use morps_field::ZipEq;

use crate::keccak::cart::MerkleDims;
use crate::keccak::classes::{LEAVES, NODE_ABSORBED, PATH_NODES, TRANSCRIPT};
use crate::keccak::sponge::{Absorbed, HashClass, Salt, witness_states};
use crate::keccak::{Lane, State};
use morps_hash::{RATE, domain};

use super::opening::{DUPLEX_KEYED, Duplex, OpeningCommitment, Schedule, cap_reads, duplex_tail, measured_layout_of, measured_schedule, schedule, wide_reads};

use super::layout::{HashLayout, Reads, Side, TileId};
use super::tables::{ClaimSet, HashTables};

/// The nine tiles [`HashLayout::pieces`] answers for (every piece factors
/// at the block boundary), in figure order; `PCS.Row` and `PCS.Sel` are
/// cut from the transcript's runs. [`expressible_on`] is a
/// given layout's list. `Path.Children` is lifted ([`HashLayout::lift`],
/// `InstanceFactor::Lifted`).
pub fn expressible(r: &Reads) -> [TileId; 9] {
    [r.node_digest, r.node_child, r.node_left, r.node_right, r.duplex_msgs, r.duplex_challenges, r.payload, r.cap, r.digest]
}

/// Every tile this layout can decompose, in figure order: [`expressible`]
/// and the opening's two tiles, less what the layout refuses
/// ([`HashLayout::expressible`]).
pub fn expressible_on(layout: &HashLayout) -> Vec<TileId> {
    layout.ids().filter(|&r| layout.expressible(r)).collect()
}

/// `n` pseudorandom bytes from `seed`.
pub fn rand_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = SplitMix(seed);
    (0..n).map(|_| s.word() as u8).collect()
}

/// The small shape's commitment, written by hand: three queries over two
/// levels, three seventeen-symbol leaves of 128-bit rows, a two-entry cap
/// (cap depth 1), no salt.
pub fn duplex_commitment() -> OpeningCommitment {
    OpeningCommitment {
        classes: [
            HashClass { hashes: 3 * 2, payload_len: NODE_ABSORBED, tag: domain::MERKLE_NODE, salt: Salt::Unsalted },
            // Seventeen 16-byte symbols: three blocks, and ragged on the
            // element axis as well as on the hash axis.
            HashClass { hashes: 3, payload_len: 17 * 16, tag: domain::MERKLE_LEAF, salt: Salt::Unsalted },
        ],
        dims: MerkleDims::new(1, 2, 3),
    }
}

/// [`duplex_layout`] with its leaf class salted, `leaf_bytes` long
/// (`leaf_bytes / 16` rows at width 128); below 385 bytes a salted leaf runs
/// four blocks.
pub fn small_hiding_layout(leaf_bytes: usize) -> HashLayout {
    let mut c = duplex_commitment();
    let leaf = &mut c.classes[LEAVES];
    leaf.payload_len = leaf_bytes;
    leaf.salt = Salt::Salted;
    duplex_layout_of(&c, &DUPLEX_OPENING)
}

/// [`small_hiding_layout`] with random payloads and salts and the duplex's
/// transcript, built into both sides' tables, `corrupt` applied to the
/// padded input table first ([`workload_with`]).
pub fn hiding_workload_with(leaf_bytes: usize, corrupt: impl FnOnce(&mut [State], &HashLayout)) -> Workload {
    let layout = small_hiding_layout(leaf_bytes);
    let absorbed = duplex_absorbed(&layout);
    workload_of(layout, absorbed, corrupt)
}

// ------------------------------------------------ the duplex fixture

/// The duplex fixture's Fiat–Shamir schedule up to the seam: the fewest
/// events that exercise every kind of framing `docs/hash-function.md` §4
/// writes. It opens as a level does, with the cap and then a challenge
/// ([`cap_reads`]); [`duplex_opening`] follows. Blocks are image states;
/// "a step" opens a chained call, the accumulator in slots 0–1 and
/// `TAG_CHAIN` at byte 128.
///
/// | block | absorbed | lane 16 |
/// | --- | --- | --- |
/// | 0 | the label, slots 0–1, then the verifier key, slots 2–3: the opening's call | `0x03`, the label's `u32` length, the key's byte count `0x20` |
/// | 1 | the cap's two entries, slots 0–1 and 2–3, the opening's call continued | the tag map `33 00 33`, then the call's `0x06` and `0x80` |
/// | 2 | a step: six of an eight-element message's elements, slots 2–7 | `TAG_CHAIN`, `07` at slot 2, the close |
/// | 3 | a step: the message's last two, a two-element message, a one-element one, and a two-element one beginning at slot 7 | `TAG_CHAIN`, tags at slots 4, 6 and (high bits) 7, the close `0x86` at 135 |
/// | 4 | a step: that message's second element at slot 2, then a one-element item at slot 3 | `TAG_CHAIN`, `0x00` at slot 2, the tag at slot 3, the close |
/// | 5–8 | nothing: the nine-challenge run reads states 5 to 9, two a state (`docs/hash-function.md` §4 rule 5) | each the accumulator alone: `TAG_CHAIN`, `0x06` at 129, `0x80` |
/// | 9 | a step: a three-element message, slots 2–4, after the half-read state 9 | `TAG_CHAIN`, `04` at slot 2, the close |
///
/// Its last squeeze reads half 0 of state 10. `region::layout`'s
/// `the_fixtures_runs_are_where_the_schedule_puts_them` pins the runs.
pub fn duplex_events() -> Vec<Event> {
    duplex_events_with_cap(1 << duplex_commitment().dims.cap_depth)
}

/// [`duplex_events`] with a cap of `entries` ([`duplex_layout_of`]).
pub fn duplex_events_with_cap(entries: usize) -> Vec<Event> {
    let mut e = cap_reads(entries);
    e.extend(wide_reads(10));
    e.extend(duplex_tail());
    e
}

/// The duplex fixture's opening shape: its [`schedule`] at
/// the smallest numbers that exercise every run (width 16, two rounds, an
/// eight-element row, three queries over `2^3` positions, four grind bits);
/// it starts at `λ` (`docs/transcript.md` rule 5). Its row rounds do not
/// grind; [`DUPLEX_FOLD`] is the same with a fold grind.
pub const DUPLEX_OPENING: OpeningDims =
    OpeningDims { width: 16, rounds: 2, row_rounds: 2, row: 8, log_domain: 3, n_queries: 3, grind_bits: 4, fold_grind_bits: 0 };

/// [`DUPLEX_OPENING`] with both row rounds ground three bits
/// (`docs/pcs-interface.md` §9): each round's step carries its nonce at
/// slot 4, after the accumulator and the round pair, and lane 3 of the
/// state its `α_i` is read from carries the bits.
pub const DUPLEX_FOLD: OpeningDims = OpeningDims { fold_grind_bits: 3, ..DUPLEX_OPENING };

/// [`DUPLEX_OPENING`]'s schedule, continuing [`duplex_events`]' transcript:
///
/// | block | absorbed |
/// | --- | --- |
/// | 10 | the accumulator alone: the first block of the ring switch's wide call (`λ` read the second half of state 10's digest) |
/// | 11, 12 | the ring switch, `SHatHead` at slots 0–6 and one `SHat` from slot 7 |
/// | 13 | the accumulator alone: the `r''` run reads states 13 and 14 |
/// | 14, 17 | a step each: a round message at slots 2–3 (and, at [`DUPLEX_FOLD`], its fold nonce at slot 4) |
/// | 15, 16 | round 2's samples between them: its points, its `SampleAnswers`, round 1's batch (`docs/beep-opening.md` §3.2) |
/// | 18 | the accumulator alone: the first block of `ū`'s wide call |
/// | 19 | the row `ū`, slots 0–7 — the whole block, no pad |
/// | 20 | a step: the proof-of-work nonce, slot 2 |
/// | 21 | the accumulator alone: the query run reads states 21 and 22 |
///
/// Twenty-two blocks. The queries are read from states 21 and 22 (`Hashes`
/// blocks 20 and 21), the grind bits from lane 1 of state 21; each round's
/// `α_i` from lanes 0–1 of states 15 and 18 (and, at [`DUPLEX_FOLD`], its
/// fold grind bits from lane 3). The shifted blocks are 1, 11–12 and 19
/// (`region::layout`'s `the_fixtures_runs_are_where_the_schedule_puts_them`).
pub fn duplex_opening() -> Schedule {
    schedule(&duplex_commitment(), &DUPLEX_OPENING, &duplex_events())
}

/// A transcript image of `events` followed by [`DUPLEX_OPENING`], its value
/// cells renumbered so element `k` of the stream is cell `k`.
pub fn duplex_image(events: Vec<Event>) -> Image {
    duplex_image_at(&schedule(&duplex_commitment(), &DUPLEX_OPENING, &events))
}

/// [`duplex_image`] of any schedule.
fn duplex_image_at(s: &Schedule) -> Image {
    let mut image = absorb::place(s.events.iter().copied(), DUPLEX_KEYED);
    for (i, v) in image.values.iter_mut().enumerate() {
        v.cell = (i / ELEM_BYTES) as u32;
    }
    image
}

/// [`duplex_events`] then [`duplex_opening`], placed and filled
/// ([`Duplex`]), the nonce ground (`docs/hash-function.md` §5.1) so the
/// grind claim holds.
pub fn duplex() -> Duplex {
    let image = duplex_image(duplex_events());
    let mut rng = SplitMix(0xD0B1E);
    let z: Vec<F128> = (0..image.values.len() / ELEM_BYTES).map(|_| rng.f128()).collect();
    ground(image, z)
}

/// [`duplex`] with `cap` as the cap its transcript absorbs, two elements
/// per digest ([`morps_core::channel::bytes_as_elements`]), the nonce
/// ground again.
///
/// # Panics
///
/// If `cap` is not the duplex commitment's two entries.
fn duplex_with_cap(cap: &[[u8; 32]]) -> Duplex {
    let Duplex { image, mut z } = duplex();
    assert_eq!(cap.len(), 1 << duplex_commitment().dims.cap_depth, "the duplex cap's entries");
    for (i, e) in cap.iter().flat_map(|d| morps_core::channel::bytes_as_elements(d)).enumerate() {
        z[i] = e;
    }
    ground(image, z)
}

/// [`duplex`] as child `c` of several: the same schedule over its own
/// stream (child 0's is [`duplex`]'s), its nonce ground.
fn duplex_child(c: usize) -> Duplex {
    if c == 0 {
        return duplex();
    }
    let image = duplex_image(duplex_events());
    let mut rng = SplitMix(0xD0B1E ^ ((c as u64) << 40));
    let z: Vec<F128> = (0..image.values.len() / ELEM_BYTES).map(|_| rng.f128()).collect();
    ground(image, z)
}

/// The small shape over `arity` children ([`duplex_layout_of_children`]),
/// random payloads, child `c`'s transcript [`duplex_child`]`(c)`'s chain
/// over the schedule's bytes after `edit(c, ·)`.
pub fn duplex_children_workload(arity: usize, edit: impl Fn(usize, &mut [[u8; RATE]])) -> Workload {
    let layout = duplex_layout_of_children(&duplex_commitment(), &DUPLEX_OPENING, arity);
    let mut absorbed = random_payloads(&layout);
    for c in 0..arity {
        let d = duplex_child(c);
        let mut fixed = d.image.fixed.clone();
        edit(c, &mut fixed);
        absorbed[layout.lay.region(0, TRANSCRIPT, c)] = vec![Absorbed::from_chain(&d.chain(&fixed))];
    }
    workload_of(layout, absorbed, |_, _| {})
}

/// [`duplex_children_workload`] with child `c`'s hash constants scaled by
/// `flags[c]` ([`crate::keccak::live::Live`]): a child scaled by zero
/// hashes zero to zero in every class, its pads too.
pub fn duplex_children_workload_scaled(flags: &[F128]) -> Workload {
    let (layout, absorbed) = children_scaled(flags);
    let live = crate::keccak::live::Live::of(flags.to_vec(), layout.lay.groups[0].lg_copy, layout.lay.unshared());
    scaled_workload(layout, absorbed, live)
}

/// [`duplex_children_workload_scaled`]'s layout and hashes.
fn children_scaled(flags: &[F128]) -> (HashLayout, Vec<Vec<Absorbed>>) {
    let layout = duplex_layout_of_children(&duplex_commitment(), &DUPLEX_OPENING, flags.len());
    let mut absorbed = random_payloads(&layout);
    for (c, flag) in flags.iter().enumerate() {
        if flag.is_zero() {
            for ci in 0..crate::keccak::classes::CLASS_COUNT {
                let r = layout.lay.region(0, ci, c);
                let class = &layout.lay.classes[r];
                absorbed[r] = vec![Absorbed::States(vec![State::default(); class.blocks]); class.real];
            }
        } else {
            let d = duplex_child(c);
            absorbed[layout.lay.region(0, TRANSCRIPT, c)] = vec![Absorbed::from_chain(&d.chain(&d.image.fixed))];
        }
    }
    (layout, absorbed)
}

/// A workload over `layout`'s hashes `absorbed` at the scale `live`.
fn scaled_workload(layout: HashLayout, absorbed: Vec<Vec<Absorbed>>, live: crate::keccak::live::Live<F128>) -> Workload {
    let perm = crate::keccak::witness::Permuted::from_records(&layout.lay, &absorbed, live);
    let inputs: Vec<State> = (0..1usize << layout.lay.nu).map(|h| State::from_packed(perm.input(h))).collect();
    let nu = layout.lay.nu;
    Workload { tables: HashTables::new(layout.into(), perm), inputs, nu, ell: 2.min(nu), absorbed }
}

/// **A workload of two groups** (`docs/lowering.md` §5.2): group 0 the
/// small hiding shape ([`small_hiding_layout`] at 512-byte leaves), group 1
/// the duplex's `flags.len()` children scaled by `flags`
/// ([`duplex_children_workload_scaled`]), stacked on one instance axis
/// ([`HashLayout::stacked`]).
///
/// # Panics
///
/// If the layouts do not stack.
pub fn two_groups_workload(flags: &[F128]) -> Workload {
    let hiding = small_hiding_layout(512);
    let mut absorbed = duplex_absorbed(&hiding);
    let (children, more) = children_scaled(flags);
    absorbed.extend(more);
    let (lg0, lg1) = (hiding.lay.groups[0].lg_copy, children.lay.groups[0].lg_copy);
    let layout = HashLayout::stacked(vec![hiding, children]).expect("two groups stack");
    let live = crate::keccak::live::Live::stacked(
        &layout.lay,
        vec![crate::keccak::live::Live::ones(1, lg0), crate::keccak::live::Live::of(flags.to_vec(), lg1, None)],
    );
    scaled_workload(layout, absorbed, live)
}

/// The duplex over `z`, its nonce ground.
fn ground(image: Image, mut z: Vec<F128>) -> Duplex {
    grind(&image, &mut z);
    Duplex { image, z }
}

/// The fixture's grinds, in transcript order: each row round's nonce, the
/// smallest clearing the low [`DUPLEX_OPENING`]`.fold_grind_bits` bits of
/// lane 1 of the challenge after its `α_i`, then the query nonce, clearing
/// [`DUPLEX_OPENING`]`.grind_bits` of the first query challenge's; each
/// written into `z`.
fn grind(image: &Image, z: &mut [F128]) {
    grind_opening(image, &duplex_opening(), z);
}

/// [`grind`] over any schedule.
fn grind_opening(image: &Image, s: &Schedule, z: &mut [F128]) {
    for &(e, c) in &s.folds {
        grind_at(image, e, c, s.dims.fold_grind_bits, z);
    }
    grind_at(image, s.nonce, s.opening.queries.start as usize, s.dims.grind_bits, z);
}

/// The smallest value of element `e` of `z` that clears the low `bits` bits
/// of lane 1 of challenge `c` of `image`, written into `z`, the whole chain
/// rerun a candidate: for small grinds.
fn grind_at(image: &Image, e: usize, c: usize, bits: u32, z: &mut [F128]) {
    let at = image.challenge(c).expect("the grind challenge is in the image");
    let (s, b) = (at.block as usize, at.byte as usize + 8);
    for n in 0u64.. {
        z[e] = F128::from_u128(u128::from(n));
        let st = absorb::chain(image, z).states[s];
        let lane1 = u64::from_le_bytes(st[b..b + 8].try_into().expect("a lane"));
        if lane1.trailing_zeros() >= bits {
            return;
        }
    }
}

/// The small shape with [`duplex`] as its transcript class: eighteen
/// transcript blocks, `ν = 6`.
pub fn duplex_layout() -> HashLayout {
    duplex_layout_at(&DUPLEX_OPENING)
}

/// [`duplex_layout`]'s shape with the opening at `dims`, the layout alone
/// (the transcript class and `ν` grow with the image), built by
/// [`HashLayout::of_query`] over [`duplex_events`]; its path runs from the
/// positions to the fixture's cap.
pub fn duplex_layout_at(dims: &OpeningDims) -> HashLayout {
    let mut c = duplex_commitment();
    let (levels, q) = (dims.log_domain - c.dims.cap_depth as usize, dims.n_queries);
    (c.dims, c.classes[PATH_NODES].hashes, c.classes[LEAVES].hashes) = (MerkleDims::new(c.dims.cap_depth as usize, levels, q), levels * q, q);
    duplex_layout_of(&c, dims)
}

/// `commitment`'s hashes with the duplex fixture's transcript
/// ([`duplex_events_with_cap`], then the opening at `dims`), placed by
/// [`HashLayout::of_query`].
pub fn duplex_layout_of(commitment: &OpeningCommitment, dims: &OpeningDims) -> HashLayout {
    duplex_layout_of_children(commitment, dims, 1)
}

/// [`duplex_layout_of`] over `arity` children, their openings side by side
/// ([`HashLayout::of_query`], `docs/recursion.md` §10.1).
pub fn duplex_layout_of_children(commitment: &OpeningCommitment, dims: &OpeningDims, arity: usize) -> HashLayout {
    let s = schedule(commitment, dims, &duplex_events_with_cap(1 << commitment.dims.cap_depth));
    HashLayout::of_query(&s.opening, s.events.iter().copied(), DUPLEX_KEYED, arity).expect("the fixture's transcript places its framing and its runs")
}

/// [`duplex_layout`] over a path of one level: `Path.Children` is empty.
pub fn one_level_layout() -> HashLayout {
    let mut c = duplex_commitment();
    (c.dims, c.classes[PATH_NODES].hashes) = (MerkleDims::new(2, 1, 3), 3);
    duplex_layout_of(&c, &DUPLEX_OPENING)
}

/// A random payload (and salt, for a salted class) for every real
/// fresh-sponge hash of `layout`, and [`duplex`]'s chain as the
/// transcript, which must be the duplex fixture's.
fn duplex_absorbed(layout: &HashLayout) -> Vec<Vec<Absorbed>> {
    let d = duplex();
    let mut absorbed = random_payloads(layout);
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&d.chain(&d.image.fixed))];
    absorbed
}

/// The small shape, filled: random payloads in every fresh-sponge class,
/// the duplex's chain in the transcript's, built into both sides' tables.
pub fn duplex_workload() -> Workload {
    workload_with(|_, _| {})
}

/// [`duplex_workload`] with the padded input table handed to `corrupt`
/// before either side's tables are built, so a broken witness is
/// consistent: only a fixed-bytes claim disagrees with it.
pub fn workload_with(corrupt: impl FnOnce(&mut [State], &HashLayout)) -> Workload {
    let layout = duplex_layout();
    let absorbed = duplex_absorbed(&layout);
    workload_of(layout, absorbed, corrupt)
}

/// [`duplex_workload`] with the transcript's absorbed bytes edited first
/// ([`Duplex::chain`]) and the layout's framing the schedule's.
pub fn duplex_workload_with(edit: impl FnOnce(&mut [[u8; RATE]])) -> Workload {
    let layout = duplex_layout();
    let d = duplex();
    let mut fixed = d.image.fixed.clone();
    edit(&mut fixed);
    let mut absorbed = random_payloads(&layout);
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&d.chain(&fixed))];
    workload_of(layout, absorbed, |_, _| {})
}

/// [`duplex_workload`] with the transcript's nonce element set to `n`:
/// every claim but the grind's — and, when `n`'s high half is not zero, the
/// nonce's — as honest as the fixture's.
pub fn duplex_workload_with_nonce(n: u128) -> Workload {
    let layout = duplex_layout();
    let mut d = duplex();
    d.z[duplex_opening().nonce] = F128::from_u128(n);
    let mut absorbed = random_payloads(&layout);
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&d.chain(&d.image.fixed))];
    workload_of(layout, absorbed, |_, _| {})
}

/// [`duplex_layout_at`] at [`DUPLEX_FOLD`]: the duplex fixture whose row
/// rounds grind.
pub fn duplex_fold_layout() -> HashLayout {
    duplex_layout_at(&DUPLEX_FOLD)
}

/// [`duplex_workload`] at [`DUPLEX_FOLD`], every nonce ground — then
/// `edit` handed the opening's schedule, the image and the stream to move,
/// the query nonce ground again after it so that only what the edit breaks
/// is false.
pub fn duplex_fold_workload_with(edit: impl FnOnce(&Schedule, &Image, &mut [F128])) -> Workload {
    let layout = duplex_fold_layout();
    let s = schedule(&duplex_commitment(), &DUPLEX_FOLD, &duplex_events());
    let image = duplex_image_at(&s);
    let mut rng = SplitMix(0xF01D);
    let mut z: Vec<F128> = (0..image.values.len() / ELEM_BYTES).map(|_| rng.f128()).collect();
    grind_opening(&image, &s, &mut z);
    edit(&s, &image, &mut z);
    grind_at(&image, s.nonce, s.opening.queries.start as usize, s.dims.grind_bits, &mut z);
    let d = Duplex { image, z };
    let mut absorbed = random_payloads(&layout);
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&d.chain(&d.image.fixed))];
    workload_of(layout, absorbed, |_, _| {})
}

/// Whether challenge `c` of `image` over `z` has the low `bits` bits of its
/// lane 1 clear: a grind's predicate on the placed chain.
pub fn grind_holds(image: &Image, z: &[F128], c: usize, bits: u32) -> bool {
    let at = image.challenge(c).expect("the grind challenge is in the image");
    let (s, b) = (at.block as usize, at.byte as usize + 8);
    let st = absorb::chain(image, z).states[s];
    u64::from_le_bytes(st[b..b + 8].try_into().expect("a lane")).trailing_zeros() >= bits
}

/// [`duplex_layout`]'s tables with predictable payloads: a path node's
/// payload is its left and right digests; the transcript is [`duplex`].
pub struct Small {
    /// The tables themselves.
    pub tables: HashTables,
    /// The `(left, right)` each path node hashes, by hash index.
    pub nodes: Vec<([u8; 32], [u8; 32])>,
    /// The transcript: its placement and the elements it absorbed.
    pub transcript: Duplex,
    /// The padded input table the tables were built from.
    pub states: Vec<State>,
}

/// [`duplex_layout`] filled with structured payloads — see [`Small`].
pub fn small() -> Small {
    let h = duplex_layout();
    let nodes: Vec<([u8; 32], [u8; 32])> = (0..h.lay.classes[PATH_NODES].real)
        .map(|i| {
            let mut l = [0u8; 32];
            let mut r = [0u8; 32];
            l.copy_from_slice(&rand_bytes(0x11 + 2 * i as u64, 32));
            r.copy_from_slice(&rand_bytes(0x12 + 2 * i as u64, 32));
            (l, r)
        })
        .collect();
    let mut absorbed = duplex_absorbed(&h);
    let tag = h.lay.classes[PATH_NODES].tag;
    absorbed[PATH_NODES] = nodes
        .iter()
        .map(|(l, r)| {
            let mut body = l.to_vec();
            body.extend_from_slice(r);
            Absorbed::payload(tag, body)
        })
        .collect();
    let (states, _) = witness_states(&h.lay, &absorbed);
    Small { tables: HashTables::new(h.into(), crate::keccak::witness::Permuted::new(&states)), nodes, transcript: duplex(), states }
}

/// The measured shape's commitment: a `2^24`-bit plain Ligero shape at
/// rate 1/16 (`ligero(24, 6, 4, 16, 100)`), as its PCS commits it
/// (`morps_snark::recursion::case::opening_commitment`, which a test there checks
/// against this).
pub fn measured_commitment() -> OpeningCommitment {
    let q = MEASURED_OPENING.n_queries;
    // A cap of depth 8 over the 2^15 columns, seven path steps below it.
    let dims = MerkleDims::new(8, 7, q);
    OpeningCommitment {
        classes: [
            HashClass { hashes: q * dims.path_levels as usize, payload_len: NODE_ABSORBED, tag: domain::MERKLE_NODE, salt: Salt::Unsalted },
            // One 16-byte symbol for each of the 64 committed rows.
            HashClass { hashes: q, payload_len: 64 * 16, tag: domain::MERKLE_LEAF, salt: Salt::Unsalted },
        ],
        dims,
    }
}

/// The measured shape's opening numbers ([`measured_commitment`]'s shape,
/// `Pcs::opening_dims`).
pub const MEASURED_OPENING: OpeningDims =
    OpeningDims { width: 128, rounds: 17, row_rounds: 6, row: 2048, log_domain: 15, n_queries: 48, grind_bits: 15, fold_grind_bits: 0 };

/// The layout the workspace measures against: the measured shape
/// ([`measured_commitment`]), its transcript the cap, [`duplex_events`]'
/// messages stretched to 897 permutations, and the PCS's opening.
pub fn measured_layout() -> HashLayout {
    measured_layout_of(&measured_commitment(), &MEASURED_OPENING, 897)
}

/// An opening's layout with a real transcript of `perms` permutations
/// (the cap, then [`duplex_events`]' tail with its wide reads lengthened to
/// fit), filled with random elements, nonce ground.
///
/// # Panics
///
/// If no read length lands on `perms`.
fn measured_transcript(commitment: &OpeningCommitment, dims: &OpeningDims, perms: usize) -> (HashLayout, Duplex) {
    let (layout, image, s) = measured_schedule(commitment, dims, perms);
    let mut rng = SplitMix(0x3EA5 ^ perms as u64);
    let mut z: Vec<F128> = (0..image.values.len() / ELEM_BYTES).map(|_| rng.f128()).collect();
    // The row rounds' grinds first (each moves every later state), then
    // the query phase's, one permutation a candidate.
    for &(e, c) in &s.folds {
        grind_at(&image, e, c, s.dims.fold_grind_bits, &mut z);
    }
    grind_nonce(&image, &s, &mut z);
    (layout, Duplex { image, z })
}

/// [`measured_layout`] and its padded input axis (random payloads, the
/// transcript's chain).
fn measured_states() -> (HashLayout, Vec<State>) {
    let (h, d) = measured_transcript(&measured_commitment(), &MEASURED_OPENING, 897);
    let mut absorbed: Vec<Vec<Absorbed>> = h
        .lay
        .classes
        .iter()
        .enumerate()
        .map(|(ci, r)| {
            (0..r.real)
                .map(|i| {
                    let body = rand_bytes(0xB0B ^ ((ci as u64) << 20) ^ i as u64, r.payload_len);
                    Absorbed::payload(r.tag, body)
                })
                .collect()
        })
        .collect();
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&d.chain(&d.image.fixed))];
    let (states, _) = witness_states(&h.lay, &absorbed);
    (h, states)
}

// ------------------------------------------ an honest Merkle opening

/// An honest Merkle opening on the duplex shape: a whole tree over the
/// codeword, read at the positions the transcript squeezes; its cap is
/// written onto the transcript first ([`duplex_with_cap`]), out of an
/// edit's reach.
pub struct MerkleOpening {
    /// The query positions in squeeze order, repeats included.
    pub positions: Vec<usize>,
    /// Each query's leaf, in the same order, as the `LEAVES` class
    /// hashes it.
    pub leaves: Vec<Absorbed>,
    /// Node `(d, q)`'s `(left, right)`, at `path_levels · q + d`: the pair
    /// at tree level `d` on query `q`'s path.
    pub nodes: Vec<([u8; 32], [u8; 32])>,
}

/// [`merkle_workload_with`], unedited: the honest opening.
pub fn merkle_workload() -> Workload {
    merkle_workload_with(|_| {})
}

/// [`duplex_workload`] with an honest Merkle opening in its path and leaf
/// classes, `edit` applied first and every hash recomputed.
pub fn merkle_workload_with(edit: impl FnOnce(&mut MerkleOpening)) -> Workload {
    let layout = duplex_layout();
    let tree = merkle_tree(&layout);
    let d = duplex_with_cap(&tree[layout.groups[0].dims().path_levels as usize]);
    let mut absorbed = random_payloads(&layout);
    absorbed[TRANSCRIPT] = vec![Absorbed::from_chain(&d.chain(&d.image.fixed))];
    let mut opening = merkle_opening(&layout, &absorbed, &tree);
    edit(&mut opening);
    let node_tag = layout.lay.classes[PATH_NODES].tag;
    absorbed[PATH_NODES] = opening.nodes.iter().map(|(l, r)| Absorbed::payload(node_tag, [l.as_slice(), r.as_slice()].concat())).collect();
    absorbed[LEAVES] = opening.leaves;
    workload_of(layout, absorbed, |_, _| {})
}

/// The whole tree over `layout`'s codeword, level by level from the
/// leaves' digests up to level `path_levels` (the cap); leaf `p` is
/// [`merkle_leaf`].
fn merkle_tree(layout: &HashLayout) -> Vec<Vec<[u8; 32]>> {
    let node_tag = layout.lay.classes[PATH_NODES].tag;
    let node = |l: &[u8; 32], r: &[u8; 32]| Absorbed::payload(node_tag, [l.as_slice(), r.as_slice()].concat()).digest();
    let n = 1usize << layout.groups[0].query.log_domain;
    let mut tree: Vec<Vec<[u8; 32]>> = vec![(0..n).map(|p| merkle_leaf(layout, p).digest()).collect()];
    for d in 0..layout.groups[0].dims().path_levels as usize {
        let next = tree[d].as_chunks::<2>().0.iter().map(|pair| node(&pair[0], &pair[1])).collect();
        tree.push(next);
    }
    tree
}

/// Leaf `p` of [`merkle_tree`]: a payload seeded by `p`, and a salt too
/// when the leaf class is salted.
fn merkle_leaf(layout: &HashLayout, p: usize) -> Absorbed {
    let leaf_class = &layout.lay.classes[LEAVES];
    let seed = 0x1EAF_0000 ^ p as u64;
    let body = rand_bytes(seed, leaf_class.payload_len);
    match leaf_class.salt {
        Salt::Unsalted => Absorbed::payload(leaf_class.tag, body),
        Salt::Salted => {
            let mut salt = [0u8; 16];
            salt.copy_from_slice(&rand_bytes(seed ^ 0x5A17, 16));
            Absorbed::salted(leaf_class.tag, body, salt)
        }
    }
}

/// The honest opening of `tree` over `layout`: the positions read off
/// `PCS.Sel` in `absorbed`'s transcript, then each query's leaf and path.
fn merkle_opening(layout: &HashLayout, absorbed: &[Vec<Absorbed>], tree: &[Vec<[u8; 32]>]) -> MerkleOpening {
    let (states, _) = witness_states(&layout.lay, absorbed);
    let tables = HashTables::new(layout.clone().into(), crate::keccak::witness::Permuted::new(&states));
    let (n_queries, log_n) = (layout.groups[0].query.queries.len(), layout.groups[0].query.log_domain as usize);
    let lg_q = morps_core::mle::log2_ceil(n_queries);
    let sel_bits = layout.local_bits(layout.groups[0].reads.positions).expect("the duplex carries the opening's runs") - lg_q;
    let bits = tables.bits(layout.groups[0].reads.positions).expect("PCS.Sel");
    let positions: Vec<usize> = (0..n_queries).map(|q| (0..log_n).filter(|&b| bits.get(b | (q << sel_bits))).fold(0, |p, b| p | (1 << b))).collect();

    let path_levels = layout.groups[0].dims().path_levels as usize;
    let nodes = (0..n_queries)
        .flat_map(|q| (0..path_levels).map(move |d| (d, q)))
        .map(|(d, q)| {
            let at = positions[q] >> d;
            (tree[d][at & !1], tree[d][at | 1])
        })
        .collect();
    MerkleOpening { leaves: positions.iter().map(|&p| merkle_leaf(layout, p)).collect(), positions, nodes }
}

/// The measured shape's tables (2^23 bits a table).
pub fn measured() -> HashTables {
    let (h, states) = measured_states();
    HashTables::new(h.into(), crate::keccak::witness::Permuted::new(&states))
}

/// Every tile of [`expressible`] on one side that the layout expresses,
/// claimed at its own random point: the honest [`ClaimSet`] a selector run
/// batches. The opening's tiles are left out.
pub fn honest_set(t: &HashTables, side: Side, seed: u64) -> ClaimSet {
    let regions: Vec<TileId> =
        expressible(&t.layout.groups[0].reads).into_iter().filter(|&r| t.layout.spec(r).side == side && t.layout.expressible(r)).collect();
    claim_set(t, side, &regions, seed)
}

/// An honest claim set over `regions` (all of `side`), region `i`
/// claimed at its own random point, drawn at `seed ^ (i << 8)`.
pub fn claim_set(t: &HashTables, side: Side, regions: &[TileId], seed: u64) -> ClaimSet {
    let mut set = ClaimSet::new(side);
    for (i, &region) in regions.iter().enumerate() {
        let mut rng = SplitMix(seed ^ ((i as u64) << 8));
        let rho = rng.point(t.layout.local_bits(region).expect("an expressible region"));
        set.push(&t.layout, t.claim(region, &rho).unwrap()).unwrap();
    }
    set
}

/// The small shape seen from both sides: the region tables, the chain
/// tables, and the instance-axis width they share.
pub struct Workload {
    /// The region side's tables.
    pub tables: HashTables,
    /// The chain side's permutation inputs `A_0`, the same padded axis.
    pub inputs: Vec<State>,
    /// The instance axis's width, `6` at the small shape.
    pub nu: usize,
    /// The trit-phase depth the layer provers run at.
    pub ell: usize,
    /// The chains the tables were built from, class by class: what
    /// [`witness_states`] padded onto the axis. A level commits the dense
    /// inputs ([`crate::keccak::sponge::dense_inputs`] of these chains).
    pub absorbed: Vec<Vec<Absorbed>>,
}

/// A random payload for every real hash of every class, and a random
/// salt for every hash of a salted class.
pub fn random_payloads(layout: &HashLayout) -> Vec<Vec<Absorbed>> {
    layout
        .lay
        .classes
        .iter()
        .enumerate()
        .map(|(ci, r)| {
            (0..r.real)
                .map(|i| {
                    // Payload alone: the tag, the padding and the salt
                    // lane are the format's, placed by the statement
                    // from the class's own `tag`. No region reads any
                    // structure inside a payload, so it stays random.
                    let seed = 0xC0DE ^ ((ci as u64) << 8) ^ i as u64;
                    let body = rand_bytes(seed, r.payload_len);
                    match r.salt {
                        Salt::Unsalted => Absorbed::payload(r.tag, body),
                        Salt::Salted => {
                            let mut salt = [0u8; 16];
                            salt.copy_from_slice(&rand_bytes(seed ^ 0x5A17, 16));
                            Absorbed::salted(r.tag, body, salt)
                        }
                    }
                })
                .collect()
        })
        .collect()
}

/// Both sides' tables over `layout`, from `absorbed`, with `corrupt`
/// applied to the padded input table first.
pub fn workload_of(layout: HashLayout, absorbed: Vec<Vec<Absorbed>>, corrupt: impl FnOnce(&mut [State], &HashLayout)) -> Workload {
    let (mut states, _) = witness_states(&layout.lay, &absorbed);
    corrupt(&mut states, &layout);
    let nu = layout.lay.nu;
    Workload { tables: HashTables::new(layout.into(), crate::keccak::witness::Permuted::new(&states)), inputs: states, nu, ell: 2.min(nu), absorbed }
}

/// The grind, one permutation per candidate: the smallest nonce whose
/// block leaves the low `grind_bits` bits of lane 1 zero of the first query
/// challenge's state ([`morps_core::transcript::Transcript::grind`]),
/// written at the nonce's element of `z`.
///
/// # Panics
///
/// If the nonce's block is not the grind's, or the chain rerun at the
/// chosen nonce does not clear the bits.
fn grind_nonce(image: &Image, s: &Schedule, z: &mut [F128]) {
    let (at, n) = (s.nonce, image.element(s.nonce).expect("the nonce is placed"));
    let (block, slot) = (n.block as usize, n.byte as usize / ELEM_BYTES);
    let grind = image.challenge(s.opening.queries.start as usize).expect("the grind challenge is placed");
    assert_eq!((block + 1, grind.byte), (grind.block as usize, 0), "the grind bits are read from the nonce's own block");
    z[at] = F128::ZERO;
    let before = absorb::chain(image, z).states[block];
    let mut base = before;
    let delta = &image.deltas(z)[block];
    for (b, d) in base[..delta.len()].iter_mut().zip_eq(delta.iter()) {
        *b ^= d;
    }
    let bits = s.dims.grind_bits;
    let n = (0u64..)
        .find(|&n| {
            let mut st = base;
            for (b, x) in st[ELEM_BYTES * slot..ELEM_BYTES * (slot + 1)].iter_mut().zip_eq(u128::from(n).to_le_bytes()) {
                *b ^= x;
            }
            // Lane 1 of the permuted state, at `(x, y) = (1, 0)`.
            crate::keccak::keccak_f(State::from_le_bytes(&st))[Lane::xy(1, 0)].trailing_zeros() >= bits
        })
        .expect("a nonce clears the bits");
    z[at] = F128::from_u128(u128::from(n));
    let after = absorb::chain(image, z).states[block + 1];
    assert!(
        u64::from_le_bytes(after[8..16].try_into().expect("a lane")).trailing_zeros() >= bits,
        "the ground nonce does not clear the grind bits on the whole chain"
    );
}
