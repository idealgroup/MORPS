//! The full layered Keccak-f\[1600\] statement (keccak-gkr.tex §5–§6,
//! d = 24, c = 0): one output-layer sumcheck (masked eq weight, rc_23
//! offset, no pullback), 23 interior layers (the chi machinery with
//! per-layer P = m^T V and kappa = <V, m rc>), and the witness layer
//! (linear, with P_0, run to completion): d + 1 = 25 sumchecks in one
//! transcript, claims chained through the early-termination points. Every
//! layer below the output layer hands its claim about `m` to the chain's
//! accumulation (`docs/keccak-gkr.tex` §6.4, §7).

use morps_core::channel::{Prover, Verifier};
use morps_core::error::{VerifyError, at};
use morps_core::sym::{Arith, Domain, Sinks, Source};
use morps_field::ZipEq;

use morps_core::F128;

use crate::keccak::State;
use crate::keccak::layout::STATE_VARS;
use crate::keccak::layout::{self, BLOCK_CELLS, PACKED_BLOCK_WORDS, StateFold, coords_from_bound};
use crate::keccak::live::Live;
use crate::keccak::map::KeccakMap;
use crate::keccak::prover::verify::{run_deferred_layer, run_layer};
use crate::keccak::prover::{
    ChiBits, Classify, Grouped, Groups, InverseStep, LayerClaim, Slot, TailClaim, WitnessClaims, prove_layer_in, prove_witness_layer_restated,
};
use crate::keccak::region::select::Landed;
use crate::keccak::weight::{pullback, rc_offset, v_tensor};
use crate::keccak::witness::Permuted;
use morps_core::claim::{ColTerm, ColWeight, MatClaim, MatPoint, SparseTable, TermPoint};
use morps_hash::batch::RC;
use morps_sumcheck::fold::{self, FoldOutput, FoldStatement};

/// Rounds of Keccak-f\[1600\], hence χ layers in the chain: the output
/// layer and `D − 1` interior layers reduce a claim on `w_{D−1}` down
/// to one on `w_0`, and the witness layer is the `(D + 1)`-th sumcheck.
pub const D: usize = 24;

/// All layer tables, ghosted, ready for the provers.
#[cfg(any(test, feature = "testing"))]
pub struct KeccakTables {
    /// w_i = m(A_i) for i = 0..D-1, each in the χ layers' instance order
    /// (block `h` at [`layout::chi_position`]`(h, nu)`).
    pub w: Vec<Vec<u64>>,
    /// x_wit = A_0, in instance order.
    pub xwit: Vec<u64>,
    /// y_out = A_24 (plain blocks; only evaluated, never summed).
    pub yout: Vec<u64>,
}

/// Build every table from precomputed round states: `states[h]` is
/// instance `h`'s `A_0..A_24` ([`crate::keccak::witness::round_states`]). The
/// reference [`Stepped`] is tested against.
#[cfg(any(test, feature = "testing"))]
pub fn build_tables(states: &[Vec<State>]) -> KeccakTables {
    use crate::keccak::witness::m_state;
    assert!(states.len().is_power_of_two(), "a whole power-of-two instance axis");
    let nu = states.len().trailing_zeros() as usize;
    // Each table written in the χ order directly: position `p` holds the
    // instance `chi_position` reads it as.
    let w = (0..D)
        .map(|i| {
            let mut t = Vec::with_capacity(states.len() * PACKED_BLOCK_WORDS);
            for p in 0..states.len() {
                t.extend_from_slice(m_state(&states[layout::chi_position(p, nu)][i]).lanes());
            }
            t
        })
        .collect();
    let xwit: Vec<u64> = states.iter().flat_map(|st| *st[0].lanes()).collect();
    // Plain (ghost-free): yout is only used for MLE evaluation.
    let yout_packed: Vec<u64> = states.iter().flat_map(|st| *st[D].lanes()).collect();
    KeccakTables { w, xwit, yout: layout::expand_packed_plain(&yout_packed) }
}

/// The accumulation's statement: one matrix, the map's `(12, 12)`
/// cubes, `n` clear claims. Both sides build it from `n` alone.
fn m_statement(n_committed: usize, n: usize) -> FoldStatement {
    FoldStatement::one_matrix((STATE_VARS, STATE_VARS), n_committed, n, fold::PublicStream::Batched)
}

/// The interior layer's claim about `m`, both sides: row point the layer's
/// incoming state point `row`, column point its outgoing one's `z` and `y`
/// (`fold`) with the `x` block zero and the χ bracket's five real lanes as that
/// block's table, plus the round-constant offset as a second column term
/// (at the origin, `rc`'s set bits over the `z` block). `value` is handed
/// `A` and returns the claim's value: the prover's `σ + A·κ`, the
/// constant's scale at the layer's instance point in `A` (`scale`,
/// [`crate::keccak::live::Live::at`]), the
/// verifier's own running value. The arithmetic is in the verifier's order.
///
/// The layer's sumcheck starts from `out_claim + κ` with
/// `κ = ⟨V, m·rc⟩ = Σ_z rc[z]·m̃(p, (z, 0, 0))`, which reaches the terminal
/// with coefficient `A = Π` of the nine dense-round challenges
/// (`morps_core::round::sum_round`); a verifier starting from `out_claim`
/// lands `A·κ` short, so the claim it states is
/// `⟨bracket, m̃(p, r_zy‖·)⟩ + A·Σ_z rc[z]·m̃(p, (z,0,0)) = σ'`. No κ leaf,
/// no published value.
fn interior_claim<V: Arith>(scale: &V, row: &[V], fold: &StateFold<V>, bracket: &[V], value: impl FnOnce(&V) -> V, rc: u64) -> MatClaim<V> {
    let col = fold.at_lane(0);
    // The five real lanes of the bracket; the three ghost lanes are zero
    // and cost the closing check nothing this way.
    let bracket = SparseTable { lo_bit: 6, log_len: 3, entries: bracket.iter().take(5).cloned().enumerate().collect() };
    // κ's term: scale `A` (the nine dense-round challenges, the
    // out-point's z and y coordinates), the round constant's set bits
    // over the z block at (x, y) = (0, 0) — at the origin, rather than
    // twelve zeros the closing check would multiply through once a layer.
    let a = fold.z.iter().chain(&fold.y).fold(V::one(), |acc, r| acc.mul(r)).mul(scale);
    let rc_bits = SparseTable { lo_bit: 0, log_len: 6, entries: (0..64).filter(|z| (rc >> z) & 1 == 1).map(|z| (z, V::one())).collect() };
    let value = value(&a);
    MatClaim::tensor(MatPoint::new(row, &col), value).with_table(bracket).with_term(ColTerm {
        scale: a,
        point: TermPoint::Origin,
        weight: ColWeight::Table(rc_bits),
    })
}

/// The accumulation's terminal as a leaf: `m̃` at the landing point, the
/// map declared by its CART content hash (`docs/transcript.md`
/// rule 3). Nothing sends or absorbs it. A native verifier evaluates it
/// ([`Leaf::eval`](morps_core::sym::Leaf::eval)), a decider reads
/// `keccak.m` from its file, and in a recursion the parent commits the
/// value as the child's claim.
pub fn map_leaf() -> morps_sumcheck::accumulate::MatrixMleLeaf<'static> {
    morps_sumcheck::accumulate::MatrixMleLeaf { matrix: &KeccakMap, digest: crate::keccak::cart::KECCAK_M_HASH }
}

/// What a chain prover hands back: the proof, the terminal claim on
/// `x_wit` the PCS must discharge, and the claim about `m`.
#[must_use = "the chain's proof and owed claims: the PCS must discharge them"]
pub struct ChainOutput {
    /// Point of the final claim on x_wit: `nu + 12` coordinates LSB-first
    /// ([`crate::keccak::layout::point`]), the witness layer's landing, which a level
    /// opens as its gather's claim row.
    pub wit_point: Vec<F128>,
    /// Value of that claim: the witness layer's leaf.
    pub wit_claim: F128,
    /// The accumulation's landing point and terminal: the one claim
    /// about `m` that leaves the chain.
    pub m_claim: FoldOutput,
}

// ------------------------------------------------- the one chain driver

/// Where a layer's table comes from, for [`prove_chain_with`].
/// [`layer`](Self::layer) is called with `j` descending from `D−1` to `0`,
/// then [`witness`](Self::witness) once; an implementation may rely on
/// that order.
pub trait LayerTables {
    /// `w_j = m(A_j)`, packed, in the χ order ([`layout::chi_position`]):
    /// whole, or only its own groups ([`ChiBits`]).
    fn layer(&mut self, j: usize) -> ChiBits<'_>;
    /// `x_wit = A_0`, packed raw (no `m`), in instance order.
    fn witness(&mut self) -> &[u64];
}

/// Tables computed up front and held in memory.
#[cfg(any(test, feature = "testing"))]
pub struct Stored<'a>(pub &'a KeccakTables);

#[cfg(any(test, feature = "testing"))]
impl LayerTables for Stored<'_> {
    fn layer(&mut self, j: usize) -> ChiBits<'_> {
        ChiBits::Whole(&self.0.w[j])
    }
    fn witness(&mut self) -> &[u64] {
        &self.0.xwit
    }
}

/// Tables stepped backward in place: from the permutation's images `A_D`
/// one inverse round to `A_{D−1}`, then one inverse round per layer, so
/// only the live states are held. The inverse round passes through the
/// next layer's table `m(A_j)` on its way to `A_j`
/// ([`crate::keccak::inverse::inv_round_m`]), which is packed as it comes.
///
/// **The stepping rides the trit phase.** Layer `j`'s table carries the
/// step to `A_{j−1}` ([`InverseStep`]): each own group's trit task
/// ([`crate::keccak::prover::trit`]) steps its group's states and packs
/// `m(A_{j−1})` into a second buffer while layer `j` still reads the first,
/// and layer `j − 1`'s table is that buffer. So the steps cost no parallel
/// region between the layers, for one more table buffer. A table nobody
/// proves over (a test reading the tables) is stepped when the next one is
/// asked for. The templates, a handful of states, step serially when their
/// layer is asked for.
///
/// It is built from a [`Permuted`] ([`Stepped::new`]): the images are read
/// from it rather than permuted again, and its packed inputs are the
/// witness table, so a level's chain permutes and packs nothing the region
/// side's tables already did ([`crate::keccak::region::tables::HashTables::into_permuted`]).
///
/// Each distinct constant group's state is stepped once, with its round
/// constants' scale: a trit group
/// (`2^ell` consecutive instances) whose inputs are one state stays one
/// state through every round, and a group of distinct inputs never becomes
/// one (the rounds are a permutation). The walk holds the own groups'
/// states and one state per template and hands each layer its own groups'
/// packed rows with the templates beside them ([`ChiBits::Grouped`]). The
/// witness table is `X` itself. A debug build checks that the backward
/// walk lands on the inputs.
pub struct Stepped {
    /// The own groups' states, one group's `2^ell` rows after another in
    /// suffix order (row `hp` of the group of instances `g·2^ell ..` is
    /// instance `g·2^ell + rev_ell(hp)`), then each template's state.
    cur: Vec<State>,
    /// How many of `cur` are the own groups' rows.
    own_states: usize,
    /// The classification; its templates are repacked every layer.
    groups: Groups,
    /// Each live state's round constants' mask, in `cur`'s order: all
    /// ones, or zero for an instance whose constants are scaled by zero
    /// ([`crate::keccak::live::Live`]).
    masks: Vec<u64>,
    /// The current layer's own rows.
    wbuf: Vec<u64>,
    /// The next layer's own rows, which the current layer's trit phase
    /// fills ([`InverseStep`]).
    next: Vec<u64>,
    /// Whether `next` and the own states are a step ahead of `wbuf`.
    stepped: bool,
    it: crate::keccak::inverse::InvTheta,
    /// `X`, the witness table, packed in instance order (the
    /// [`Permuted`]'s inputs; its images are dropped once stepped from).
    x: Vec<u64>,
}

impl Stepped {
    /// [`Stepped::new`] over `a0` permuted here ([`Permuted::new`]): for a
    /// caller with no region side's tables.
    #[cfg(any(test, feature = "testing"))]
    pub fn forward(a0: &[State], ell: usize) -> Self {
        Self::new(Permuted::new(a0), ell)
    }

    /// Classify the inputs' trit groups at depth `ell`, take the states it
    /// keeps from their images `A_D` one inverse round back to `A_{D−1}`,
    /// and pack `m(A_{D−1})`. `perm`'s images are read here and dropped;
    /// its inputs are kept as the witness table.
    pub fn new(perm: Permuted, ell: usize) -> Self {
        use rayon::prelude::*;
        // Phase marks (`morps_core::probe`): the walk, then each
        // packing and each inverse round under its own name, so a
        // measurement can tell the three apart.
        morps_core::probe::mark("stmt.step.walk");
        let nu = perm.nu();
        assert!(ell <= nu);
        let (hpre, bsuf) = (1usize << ell, 1usize << (nu - ell));
        // Suffix `b`'s group: its first instance.
        let first = |b: usize| layout::chi_position(b, nu - ell) << ell;
        let input = |h: usize| -> [u64; PACKED_BLOCK_WORDS] { perm.input(h).try_into().expect("one packed block") };
        // A group is one state when its inputs are one state and its round
        // constants are scaled alike (`Live`).
        let live = perm.live().clone();
        let constant: Vec<bool> = (0..bsuf)
            .map(|b| ell > 0 && (first(b)..first(b) + hpre).all(|h| perm.input(h) == perm.input(first(b)) && live.on(h) == live.on(first(b))))
            .collect();
        let own_states = constant.iter().filter(|&&c| !c).count() << ell;
        let mut classify = Classify::<([u64; PACKED_BLOCK_WORDS], bool)>::new(nu, ell, bsuf);
        // The instance each live state starts from: the own rows, then
        // each template's first group's first instance (a template is
        // keyed by its input, so any of its instances has its image).
        let mut from: Vec<usize> = Vec::with_capacity(own_states + 1);
        let templates = std::cell::RefCell::new(Vec::new());
        for (b, c) in constant.into_iter().enumerate() {
            let g0 = first(b);
            if c {
                // Packed when the layer is: `pack_layer` writes every
                // template. A new key is a new template.
                classify.constant(b, (input(g0), live.on(g0)), |_| {
                    templates.borrow_mut().push(g0);
                    [0u64; PACKED_BLOCK_WORDS]
                });
            } else {
                classify.own(b, from.len());
                from.extend((0..hpre).map(|hp| g0 + layout::chi_position(hp, ell)));
            }
        }
        let (groups, keys) = classify.finish(1);
        let templates = templates.into_inner();
        debug_assert_eq!(templates.len(), keys.len(), "one instance per template");
        from.extend(templates);
        let masks: Vec<u64> = from.iter().map(|&h| if live.on(h) { u64::MAX } else { 0 }).collect();
        let it = crate::keccak::inverse::InvTheta::new();
        const _: () = assert!(D == RC.len(), "A_D is the permutation's image");
        let rc = |h: usize| if live.on(h) { RC[D - 1] } else { 0 };
        let cur: Vec<State> = from.par_iter().map(|&h| crate::keccak::inverse::inv_round(&perm.image(h), rc(h), &it)).collect();
        let mut me = Self {
            wbuf: vec![0u64; own_states * PACKED_BLOCK_WORDS],
            next: vec![0u64; own_states * PACKED_BLOCK_WORDS],
            stepped: false,
            cur,
            own_states,
            groups,
            masks,
            it,
            x: perm.into_inputs(),
        };
        me.pack_layer();
        me
    }

    /// Pack the live states as a χ layer table: the own groups' rows, and
    /// each template. Only the first table, `m(A_{D−1})`, is packed here;
    /// the later ones come out of the inverse round ([`Self::layer`]).
    fn pack_layer(&mut self) {
        use crate::keccak::witness::m_state;
        use rayon::prelude::*;
        morps_core::probe::mark("stmt.step.pack");
        let (own, templates) = self.cur.split_at(self.own_states);
        self.wbuf.par_chunks_mut(PACKED_BLOCK_WORDS).zip_eq(own.par_iter()).for_each(|(dst, st)| {
            dst.copy_from_slice(m_state(st).lanes());
        });
        for (t, st) in self.groups.templates.iter_mut().zip_eq(templates) {
            *t = *m_state(st).lanes();
        }
    }

    /// Instance `h`'s live state.
    fn state(&self, h: usize) -> &State {
        let (nu, ell) = (self.groups.nu, self.groups.ell);
        let b = layout::chi_position(h >> ell, nu - ell);
        match self.groups.slots[b] {
            Slot::Const(t) => &self.cur[self.own_states + t as usize],
            Slot::Own(i) => {
                let o = self.groups.own[i as usize];
                &self.cur[self.groups.row(o, layout::chi_position(h & ((1 << ell) - 1), ell))]
            }
        }
    }
}

impl LayerTables for Stepped {
    fn layer(&mut self, j: usize) -> ChiBits<'_> {
        use crate::keccak::inverse::inv_round_m;
        use rayon::prelude::*;
        if j + 1 < D {
            // A_{j+1} → A_j inverts round j and passes through m(A_j). The
            // own rows were stepped by layer j + 1's trit phase into `next`;
            // when nobody proved over that layer, they step here.
            morps_core::probe::mark("stmt.step.inverse");
            let it = &self.it;
            let (own, templates) = self.cur.split_at_mut(self.own_states);
            if !self.stepped {
                let hpre = 1usize << self.groups.ell;
                own.par_chunks_mut(hpre)
                    .zip_eq(self.masks[..self.own_states].par_chunks(hpre))
                    .zip_eq(self.next.par_chunks_mut(hpre * PACKED_BLOCK_WORDS))
                    .for_each(|((st, masks), dst)| InverseStep::group(RC[j], it, st, masks, dst));
            }
            std::mem::swap(&mut self.wbuf, &mut self.next);
            self.stepped = false;
            for ((t, st), mask) in self.groups.templates.iter_mut().zip_eq(templates).zip_eq(&self.masks[self.own_states..]) {
                let (a, m) = inv_round_m(st, RC[j] & mask, it);
                *st = a;
                *t = *m.lanes();
            }
        }
        // Layer j's trit phase steps the own rows on to A_{j−1}; layer 0's
        // table is the last.
        let step = (j > 0).then(|| InverseStep {
            states: &mut self.cur[..self.own_states],
            masks: &self.masks[..self.own_states],
            next: &mut self.next,
            rc: RC[j - 1],
            it: &self.it,
            done: &mut self.stepped,
        });
        ChiBits::Grouped(Grouped { bits: &self.wbuf, groups: &self.groups, step })
    }

    /// `X` itself: the backward walk lands on the inputs (checked in a
    /// debug build), so the walk's states are not packed again. The layer
    /// buffer is freed here, the walk being over.
    fn witness(&mut self) -> &[u64] {
        // False of a dishonest prover's tables: an instance whose constants
        // are scaled by zero and whose input is not zero.
        if cfg!(debug_assertions) {
            morps_core::honest_assert!(
                (0..1usize << self.groups.nu).all(|h| self.state(h).lanes()[..] == self.x[h * PACKED_BLOCK_WORDS..(h + 1) * PACKED_BLOCK_WORDS]),
                "backward walk must land on the inputs"
            );
        }
        morps_core::probe::mark("stmt.step.pack");
        self.wbuf = Vec::new();
        self.next = Vec::new();
        &self.x
    }
}

/// The column table that carries a deferred tail claim's scale:
/// `[scale·(1 + r₀), scale·r₀]` over column bit 0, `r₀` the landing's
/// lowest state coordinate, so the claim's column weight is
/// `scale · eq(r_s, ·)` with that coordinate zeroed in the claim's point.
pub(crate) fn tail_scale_table<V: Arith>(scale: &V, r0: &V) -> [V; 2] {
    [scale.mul(&V::one().add(r0)), scale.mul(r0)]
}

/// The claim the witness tail makes about `m`
/// (`docs/keccak-gkr.tex` §6.4), both sides: row point the
/// layer's incoming state point, column point the state half of its
/// landing with its lowest coordinate zeroed, the column table
/// [`tail_scale_table`], and the value `scale · m̃(p, r_s)`. The terminal's
/// weight `P̃₀(r_s) = Σ_a eq(p, a)·m(a, r_s)` is `m̃(p, r_s)`
/// ([`crate::keccak::weight::pullback`] is `mᵀ`).
fn tail_claim<V: Arith>(row: &[V], landing: &[V], tc: &TailClaim<V>) -> MatClaim<V> {
    let mut col = landing[..STATE_VARS].to_vec();
    let r0 = std::mem::replace(&mut col[0], V::zero());
    let [t0, t1] = tail_scale_table(&tc.scale, &r0);
    MatClaim::tensor(MatPoint::new(row, &col), tc.value.clone()).with_table(SparseTable { lo_bit: 0, log_len: 1, entries: vec![(0, t0), (1, t1)] })
}

/// What rides the chain from a level that hosts it, the prover's half
/// (`docs/selector-level.md` §5, "Riders"): the children's claims on the
/// hosted matrix ride the chain's witness layer, and their claims on the
/// round map enter the chain's accumulation. [`Riding::none`] for a caller
/// that is not a level.
pub struct Riding<'a> {
    /// The streams riding the witness layer, in the host's binding order
    /// ([`crate::keccak::prover::witness_round_order`]).
    pub riders: &'a mut [morps_sumcheck::fold::Rider],
    /// The parent's claims on the round map at the map's own cubes, folded
    /// with the chain's twenty-four.
    pub folded: &'a [MatClaim],
}

impl Riding<'_> {
    /// Nothing riding: no streams, no incoming claims on the map.
    pub fn none() -> Self {
        Self { riders: &mut [], folded: &[] }
    }
}

/// [`Riding`]'s verifier half: a rider is its zeroizers and its running
/// value.
#[derive(Clone, Copy)]
pub struct RidingIn<'a, V = F128> {
    /// The streams riding the witness layer, in the host's order.
    pub riders: &'a [morps_sumcheck::fold::RiderIn<V>],
    /// The parent's claims on the round map, at the map's own cubes.
    pub folded: &'a [MatClaim<V>],
    /// The scale of each instance's round constants.
    pub live: &'a Live<V>,
}

impl<'a, V> RidingIn<'a, V> {
    /// Nothing riding, the round constants scaled by `live`.
    pub fn none(live: &'a Live<V>) -> Self {
        Self { riders: &[], folded: &[], live }
    }
}

/// **The claim a chain reduces**: `gamma = Σ_h eq(tau_h, h)·⟨v, yout_h⟩`,
/// `tau_h` the `nu` instance coordinates (LSB-first) and `v` the output
/// layer's state weight (a selector-landed weight, or an eq tensor,
/// `crate::keccak::weight::v_tensor_masked`), which must vanish at invalid cells.
/// Only the output layer sees `v`.
#[derive(Clone, Copy, Debug)]
pub struct ChainClaim<'a> {
    /// The instance coordinates, LSB-first.
    pub tau_h: &'a [F128],
    /// The output layer's state weight, one entry a cell.
    pub v: &'a [F128],
    /// The claimed sum.
    pub gamma: F128,
    /// The scale of each instance's round constants.
    pub live: &'a Live<F128>,
}

/// The chain prover on `claim` ([`ChainClaim`]): the output layer under the
/// claim's state weight, the interior loop reducing `w_j` to `w_{j−1}`, and
/// the witness tail, with the tables ([`LayerTables`]) and what rides the
/// witness layer as parameters. Verified by [`run_chain_weighted_restated`].
///
/// The witness layer binds all `nu + 12` coordinates and lands on one
/// leaf, its terminal deferred into a claim about `m`
/// ([`prove_witness_layer_restated`]). `claims` on `x_wit` are restated
/// into it (`docs/matrix-folding.md` §13.10), so the chain's terminal
/// claim covers them; committed `riders`, built in its binding order
/// ([`crate::keccak::prover::witness_round_order`]), ride its rounds and leave
/// bound at its landing point. A bare chain passes both empty
/// ([`WitnessClaims::none`], [`Riding::none`]). `riding`'s folded claims — a
/// level's claims on the Keccak map — ride the accumulation as committed
/// streams (`docs/matrix-folding.md` §13.12).
///
/// `tau_h` is the `nu` instance coordinates (LSB-first). The χ tables hold
/// their instances bit-reversed ([`layout::chi_position`]), so the χ
/// layers bind the instance index low bit first: a point's instance block
/// in coordinate order is the output layer's binding order, and the last
/// χ out-point's instance block, reversed twice, is the witness layer's
/// (top bit first). Only the χ → χ hand-off converts
/// ([`coords_from_bound`] in, [`layout::split`] on each out-point).
pub fn prove_chain_with<T: LayerTables + ?Sized, S: Sinks>(
    tables: &mut T,
    claims: &WitnessClaims,
    riding: &mut Riding<'_>,
    nu: usize,
    ell: usize,
    claim: ChainClaim<'_>,
    ch: &mut Prover<S>,
) -> ChainOutput {
    let ChainClaim { tau_h, v, gamma, live } = claim;
    assert_eq!(tau_h.len(), nu);
    assert_eq!(v.len(), BLOCK_CELLS);
    debug_assert!(crate::keccak::weight::vanishes_at_invalid(v), "weighted entry: v supported on invalid cells");
    let mut m_claims: Vec<MatClaim> = Vec::with_capacity(D);

    // Phase marks (`morps_core::probe`): names only. The χ layers'
    // own marks (`stmt.chi.*`) are inside `layer_body`. Each layer's
    // table is fetched before its mark, so a stepped table's own marks
    // (`stmt.step.*`) close before the layer's opens.
    let top = tables.layer(D - 1);
    morps_core::probe::mark("stmt.chi.output");
    // Output layer: the supplied weight, offset <V, rc_23>.
    let kap = rc_offset(v, RC[D - 1]) * live.at(tau_h);
    // The point's instance coordinates are the χ table's binding order
    // (low bit first, `layout::chi_position`).
    let h = tau_h;
    // One materialized table for every χ layer (`prove_layer_in`).
    let mut buf = crate::keccak::prover::ChiTable::default();
    let mut prev = prove_layer_in(&mut buf, top, nu, ell, LayerClaim { tau_h: h, p: v, sigma0: gamma + kap }, ch);

    // Interior layers: reduce the claim on w_j to one on w_{j-1}.
    for j in (1..D).rev() {
        let table = tables.layer(j - 1);
        morps_core::probe::mark("stmt.chi.interior");
        let c = layout::split(&prev.layer.out_point, nu);
        let h = coords_from_bound(c.instance);
        let v = v_tensor(c.state);
        let p = pullback(&v);
        let row = c.state.to_vec();
        let scale = live.at(&h);
        let kap = rc_offset(&p, RC[j - 1]);
        let sigma0 = prev.layer.out_claim + kap * scale;
        prev = prove_layer_in(&mut buf, table, nu, ell, LayerClaim { tau_h: &h, p: &p, sigma0 }, ch);
        let (out_claim, bracket) = (prev.value, &prev.bracket);
        debug_assert!(bracket[5..].iter().all(|x| x.is_zero()), "the χ bracket's ghost lanes are zero");
        let fold = StateFold::of(layout::split(&prev.layer.out_point, nu));
        m_claims.push(interior_claim(&scale, &row, &fold, bracket, |a| out_claim + *a * kap, RC[j - 1]));
    }

    // The χ table's stores are dead: free them before the witness layer
    // allocates its own.
    drop(buf);

    // Witness layer: claim on w_0 = m x_wit, no constant.
    let xwit = tables.witness();
    morps_core::probe::mark("stmt.wit");
    let c = layout::split(&prev.layer.out_point, nu);
    // The out-point's instance block is in χ-table coordinates: reversed,
    // it is the instance coordinates, and reversed again the witness
    // layer's binding order (top bit first over `x_wit`).
    let h = c.instance;
    let p0 = pullback(&v_tensor(c.state));
    let wit = LayerClaim { tau_h: h, p: &p0, sigma0: prev.layer.out_claim };
    let MappedLanding { landing, tail } = prove_witness_layer_restated(xwit, nu, wit, claims, riding.riders, ch);
    m_claims.push(tail_claim(c.state, &landing.point, &tail));

    // The accumulation, after the tail so every claim exists and before
    // anything downstream (the PCS) draws on the transcript. `incoming`
    // rides it as committed streams: a parent level's claims on the map,
    // which is why the terminal is a claim it accumulates rather than one
    // anybody recomputes (`docs/matrix-folding.md` §13.12).
    morps_core::probe::mark("stmt.accum");
    let mats: [&dyn morps_sumcheck::matrix::FoldMatrixProver; 1] = [&KeccakMap];
    let n_committed = riding.folded.len();
    let all: Vec<MatClaim> = riding.folded.iter().cloned().chain(m_claims).collect();
    let m_claim = fold::prove(&m_statement(n_committed, all.len()), &mats, &all, ch);

    ChainOutput { wit_point: landing.point, wit_claim: landing.leaf, m_claim }
}

/// What a weighted chain run returns: the witness claim and the
/// accumulation's output.
#[derive(Debug)]
#[must_use = "the chain's owed claims: the claim on x_wit and the claim on the map must be discharged"]
pub struct WeightedRun<V> {
    /// The claim on `x_wit`: the witness layer's landing.
    pub landing: Landing<V>,
    /// The accumulation's output, the map's leaf ([`map_leaf`]) its
    /// terminal.
    pub m_fold: FoldOutput<V>,
}

/// The verifier of [`prove_chain_with`], in the handle's domain: the
/// output layer under the landed weight `landed` ([`run_layer`]), the 23
/// interior layers and the witness layer, each
/// deferring its terminal into a claim about `m`, and the accumulation
/// that checks those claims with `incoming`. No 4,096-cell table is built
/// or folded (`docs/keccak-gkr.tex` §7).
///
/// The witness layer carries `claims`, and the returned witness claim —
/// its landing point, `nu + 12` coordinates LSB-first, and its leaf —
/// covers them; `riding`'s riders ride its rounds, their zeroizers in its
/// binding order, and come back as their values at its landing point, and
/// its folded claims join the accumulation. The accumulation's output has
/// the map's leaf ([`map_leaf`]) as its terminal.
pub fn run_chain_weighted_restated<D: Domain>(
    v: &mut Verifier<D>,
    nu: usize,
    tau_h: &[D::Val],
    landed: &Landed<D::Val>,
    gamma: D::Val,
    claims: &WitnessClaims<D::Val>,
    riding: RidingIn<'_, D::Val>,
) -> Result<RestatedRun<D::Val>, VerifyError> {
    let live = riding.live;
    // The output layer's offset is the weight's at the last round's
    // constant (`run_layer`); the instance coordinates are the χ table's
    // binding order (`prove_chain_with`).
    let cur = run_layer(v, nu, tau_h, landed, gamma, (RC[D - 1], &live.at(tau_h))).map_err(at("output layer"))?;
    let LayersOut { layer: cur, mut m_claims } = run_interior(v, nu, cur, live)?;
    // The verifier's phase marks (`morps_core::probe`), names only.
    morps_core::probe::mark("v.chain.witness");
    let TailOut { landing: out, m_claim: tail, riders: values } = witness_tail(v, nu, cur, claims, riding.riders)?;
    morps_core::probe::mark("v.chain.accum");
    // 24 to accumulate — the interior layers' and the tail's — beside
    // whatever a parent handed in as committed streams
    // (`docs/matrix-folding.md` §13.12).
    m_claims.push(tail);
    let m = check_m_claims(v, riding.folded, &m_claims)?;
    Ok(RestatedRun { out: WeightedRun { landing: out, m_fold: m }, riders: values })
}

/// What a restated run returns: its output — a chain's
/// [`WeightedRun`], or the witness layer's [`MappedLanding`] — and the
/// riders' values at the witness layer's landing point.
#[must_use = "a restated run's owed claims and the riders' values: their owners must take them"]
pub struct RestatedRun<V, O = WeightedRun<V>> {
    /// The run's own output.
    pub out: O,
    /// The riders' values at the witness layer's landing point, in the
    /// riders' order.
    pub riders: Vec<V>,
}

/// The witness layer's landing: its point and its leaf.
#[derive(Debug)]
#[must_use = "a claim on x_wit: the PCS must discharge it"]
pub struct Landing<V> {
    /// The landing point, `nu + 12` coordinates LSB-first.
    pub point: Vec<V>,
    /// The leaf: the value claimed for `x_wit` at `point`.
    pub leaf: V,
}

/// A landing with the tail's deferred claim about `m` there — what the
/// witness tail's verifier hands back.
#[must_use = "a claim on x_wit and a deferred claim on m: both must be discharged"]
pub struct MappedLanding<V> {
    /// The witness layer's landing.
    pub landing: Landing<V>,
    /// The tail's deferred claim about `m` at the landing.
    pub tail: TailClaim<V>,
}

/// What a layer walk hands back: where the chain stands, and the claims
/// about `m` its deferred layers made and did not check.
#[must_use = "the layer below's claim and the unchecked claims on m: the chain must take both"]
pub struct LayersOut<V> {
    /// The claim the last layer walked leaves for the layer below.
    pub layer: crate::keccak::prover::verify::VerifiedLayer<V>,
    /// The walked layers' claims about `m`, one a layer, top first.
    pub m_claims: Vec<MatClaim<V>>,
}

/// The 23 interior layers with their leaf wiring.
fn run_interior<D: Domain>(
    v: &mut Verifier<D>,
    nu: usize,
    mut cur: crate::keccak::prover::verify::VerifiedLayer<D::Val>,
    live: &Live<D::Val>,
) -> Result<LayersOut<D::Val>, VerifyError> {
    let mut claims: Vec<MatClaim<D::Val>> = Vec::with_capacity(D);
    for j in (1..D).rev() {
        let c = layout::split(&cur.out_point, nu);
        let h = coords_from_bound(c.instance);
        let row: Vec<D::Val> = c.state.to_vec();
        let scale = live.at(&h);
        // No κ here: the layer runs from `out_claim` alone and the offset
        // is deferred into the claim below (`interior_claim`); the
        // outgoing claim is built from this layer's slices alone.
        let sigma0 = cur.out_claim.clone();
        let run = run_deferred_layer(v, nu, &h, sigma0).map_err(at("interior layer"))?;
        cur = run.layer;
        // The layer's claim about `m`, in the domain: row point its
        // incoming state point, column point its outgoing one with the
        // `x` block zeroed and the χ bracket as that block's table.
        let fold = StateFold::of(layout::split(&cur.out_point, nu));
        let value = run.value;
        claims.push(interior_claim(&scale, &row, &fold, &run.bracket, |_| value, RC[j - 1]));
    }
    Ok(LayersOut { layer: cur, m_claims: claims })
}

/// Run the accumulation over the chain's claims about `m`, in the
/// domain: the verifier's half of [`fold::prove`] in the prover.
fn check_m_claims<D: Domain>(v: &mut Verifier<D>, incoming: &[MatClaim<D::Val>], claims: &[MatClaim<D::Val>]) -> Result<FoldOutput<D::Val>, VerifyError> {
    let all: Vec<MatClaim<D::Val>> = incoming.iter().cloned().chain(claims.iter().cloned()).collect();
    let map = map_leaf();
    fold::check("accumulation", &m_statement(incoming.len(), all.len()), &all, &[&map], v)
}

/// The witness layer's terminal form, from the last χ out-point, with
/// whatever `restated` rides it (`docs/matrix-folding.md` §13.10): the
/// batch's point is drawn here ([`crate::keccak::prover::restated_weights`]), where the
/// prover draws it (nothing when nothing is restated).
///
/// Returns the landing and the tail's claim about `m`: the weight
/// `P̃₀(r_s) = m̃(p, r_s)` is neither computed nor sent; the identity
/// `value = scale · m̃(p, r_s)` goes to the chain's accumulation, row the
/// last χ out-point's state half `p`, column the landing's, the scale in
/// [`tail_scale_table`] (`docs/keccak-gkr.tex` §6.4).
fn witness_tail<D: Domain>(
    v: &mut Verifier<D>,
    nu: usize,
    cur: crate::keccak::prover::verify::VerifiedLayer<D::Val>,
    claims: &WitnessClaims<D::Val>,
    riders: &[morps_sumcheck::fold::RiderIn<D::Val>],
) -> Result<TailOut<D::Val>, VerifyError> {
    let c = layout::split(&cur.out_point, nu);
    // χ-table coordinates, reversed twice: the witness layer's binding
    // order (`prove_chain_with`).
    let h = c.instance;
    let row: Vec<D::Val> = c.state.to_vec();
    let k = claims.points.len();
    let lambdas = crate::keccak::prover::restated_weights(&v.challenges(morps_core::mle::log2_ceil(k + 1)), k);
    let RestatedRun { out: MappedLanding { landing, tail }, riders: values } = run_witness_restated(v, nu, h, cur.out_claim, claims, &lambdas, riders)?;
    let m_claim = tail_claim(&row, &landing.point, &tail);
    Ok(TailOut { landing, m_claim, riders: values })
}

/// What the witness tail leaves the chain: its landing, its claim about
/// `m` for the accumulation and the riders' values at the landing.
#[must_use = "the witness tail's owed claims: the chain must take them"]
struct TailOut<V> {
    /// The witness layer's landing.
    landing: Landing<V>,
    /// The tail's claim about `m`, for the accumulation.
    m_claim: MatClaim<V>,
    /// The riders' values at the landing.
    riders: Vec<V>,
}

/// The witness layer's verification arithmetic in the handle's domain,
/// with claims on `x_wit` restated into it (`docs/matrix-folding.md`
/// §13.10) and `riders` aboard,
/// all possibly empty: `ν + 12` dense rounds from the batched claim
/// `σ₀ + Σ λ_c·v_c`, each a phase with the riders' scalars after it, then
/// the leaf and the terminal
/// `σ = [eq(τ_H, r_H)·m̃(p, r_s) + Σ λ_c·eq(p_c, r)]·leaf`, deferred as the
/// claim `σ − Σ λ_c·eq(p_c, r)·leaf = eq(τ_H, r_H)·leaf · m̃(p, r_s)`.
/// Round `i` advances each rider by its zeroizer `betas[ν + 11 − i]`
/// ([`crate::keccak::prover::witness_round_order`]). `lambdas` are the batch's
/// weights ([`crate::keccak::prover::restated_weights`]). Returns the landing
/// (point and leaf), the tail's claim about `m` and the riders' values
/// there.
pub fn run_witness_restated<D: Domain>(
    v: &mut Verifier<D>,
    nu: usize,
    tau_h: &[D::Val],
    sigma0: D::Val,
    claims: &WitnessClaims<D::Val>,
    lambdas: &[D::Val],
    riders: &[morps_sumcheck::fold::RiderIn<D::Val>],
) -> Result<RestatedRun<D::Val, MappedLanding<D::Val>>, VerifyError> {
    use crate::keccak::msg::{WitDenseTail, WitnessLeaf};
    let n = nu + 12;
    if claims.points.len() != claims.values.len()
        || lambdas.len() != claims.points.len()
        || claims.points.iter().any(|pt| pt.len() != n)
        || riders.iter().any(|rd| rd.betas.len() != n)
    {
        return Err("restated witness layer: shape".into());
    }
    let sigma = claims.values.iter().zip_eq(lambdas).fold(sigma0, |a, (v, l)| a.add(&l.mul(v)));
    let mut values: Vec<D::Val> = riders.iter().map(|rd| rd.sigma.clone()).collect();
    let (rs, sigma) = v.phased_sum_rounds::<WitDenseTail>("restated witness layer", (crate::keccak::msg::WITNESS_ROUND, 1), n, sigma, |v, i| {
        morps_sumcheck::fold::ride_check(v, riders, &mut values, i)
    })?;
    let rs = rs.as_bound();
    let out = v.run_phase(crate::keccak::msg::WITNESS_LEAF, 0, |src| {
        let leaf = src.scalar::<WitnessLeaf>()?;
        let out_point = layout::witness_point(rs, nu);
        let eq = morps_core::mle::eq_points::<D::Val>;
        // The restated claims' weight at the landing, all the verifier's.
        let mut restated = D::Val::zero();
        for (pt, l) in claims.points.iter().zip_eq(lambdas) {
            restated = restated.add(&l.mul(&eq(pt, &out_point)));
        }
        let known = restated.mul(&leaf);
        // What is left of the terminal is the map term alone,
        // `eq(τ_H, r_H)·leaf · m̃(p, r_s)`: deferred, not checked here
        // (characteristic two: `σ − known` is `σ + known`).
        let scale = eq(&tau_h[..nu], &rs[..nu]).mul(&leaf);
        let tc = TailClaim { value: sigma.add(&known), scale };
        Ok(MappedLanding { landing: Landing { point: out_point, leaf }, tail: tc })
    })?;
    Ok(RestatedRun { out, riders: values })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::weight::v_tensor_masked;
    use morps_core::sym::Plain;
    use morps_core::testing::SplitMix;

    /// Stepped and stored give the same tables, and so the same chain:
    /// through [`Stepped::forward`], every layer table `w_j` in the order the
    /// chain asks for them, the witness table, and the chain's proof, terminal
    /// claims and transcript, bit for bit against [`build_tables`]. On random
    /// inputs and on inputs with runs of two constant states among real ones.
    #[test]
    fn stepped_tables_equal_stored() {
        let (nu, ell) = (6usize, 3usize);
        let mut rng = SplitMix(0x57E9);
        let mut random = || State::from_lanes(std::array::from_fn(|_| rng.word()));
        let all_real: Vec<State> = (0..1usize << nu).map(|_| random()).collect();
        // Groups of 8: a real one, a mixed one, two of the pad, a mixed
        // one, one of the pad, one of a second state, one of the pad.
        let padded: Vec<State> = (0..1usize << nu)
            .map(|h| match h {
                h if h < 11 || h == 35 => random(),
                48..56 => State::from_lanes([0xb0b0; 25]),
                _ => State::from_lanes([0x9ad; 25]),
            })
            .collect();
        for (name, inputs) in [("random", all_real), ("padded", padded)] {
            stepped_equals_stored(name, nu, ell, &inputs, &mut rng);
        }
    }

    /// The chain stepped from the region side's tables
    /// ([`crate::keccak::region::tables::HashTables::into_permuted`], the level's
    /// path) against the one that permutes and packs its own inputs
    /// ([`Stepped::forward`]) and against [`build_tables`]: every layer
    /// table, and a witness table that is the tables' own `X`, on the
    /// duplex workload (pads, constant groups and real hashes).
    #[test]
    fn stepped_from_the_tables_equals_stepped_from_the_inputs() {
        let w = crate::keccak::region::fixtures::duplex_workload();
        let (nu, ell) = (w.nu, w.ell);
        let x = w.tables.permuted().inputs().to_vec();
        let rounds: Vec<Vec<State>> = w.inputs.iter().map(|&a| crate::keccak::witness::round_states(a)).collect();
        let stored = build_tables(&rounds);
        let (mut from_tables, mut from_inputs) = (Stepped::new(w.tables.into_permuted(), ell), Stepped::forward(&w.inputs, ell));
        for j in (0..D).rev() {
            let a = from_tables.layer(j).to_whole(nu, ell);
            assert_eq!(a, from_inputs.layer(j).to_whole(nu, ell), "layer table w_{j}");
            assert_eq!(a, stored.w[j], "w_{j} is m(A_{j})");
        }
        assert_eq!(from_tables.witness(), &x[..], "the witness table is the tables' X");
        assert_eq!(from_inputs.witness(), &stored.xwit[..], "x_wit is A_0");
        assert_eq!(x, stored.xwit, "X is A_0 packed");
    }

    fn stepped_equals_stored(name: &str, nu: usize, ell: usize, inputs: &[State], rng: &mut SplitMix) {
        let rounds: Vec<Vec<State>> = inputs.iter().map(|&a| crate::keccak::witness::round_states(a)).collect();
        let stored = build_tables(&rounds);

        // The tables, one by one, in the chain's order — each asked for
        // once, since a stepped table steps when it is asked.
        let (mut s, mut t) = (Stored(&stored), Stepped::forward(inputs, ell));
        for j in (0..D).rev() {
            let stepped = t.layer(j).to_whole(nu, ell);
            assert_eq!(s.layer(j).to_whole(nu, ell), stepped, "{name}: layer table w_{j}");
            assert_eq!(&stepped[..], &stored.w[j][..], "{name}: w_{j} is m(A_{j})");
        }
        let stepped = t.witness().to_vec();
        assert_eq!(s.witness(), &stepped[..], "{name}: the witness table");
        assert_eq!(&stepped[..], &stored.xwit[..], "{name}: x_wit is A_0");

        // The chain on each: the same outputs and the same transcript.
        let tau = rng.point(nu + STATE_VARS);
        let gamma = morps_core::mle::eval_bits(&stored.yout, nu + STATE_VARS, &tau);
        let c = layout::split(&tau, nu);
        let (tau_h, v) = (c.instance, v_tensor_masked(c.state));
        let none = WitnessClaims::none();
        let run = |tables: &mut dyn LayerTables| {
            let mut p = Prover::new(b"stepped-vs-stored", Plain);
            let out = prove_chain_with(tables, &none, &mut Riding::none(), nu, ell, ChainClaim { tau_h, v: &v, gamma, live: &Live::ones(1, nu) }, &mut p);
            (out, p.log().to_vec(), p.into_parts().0.into_state())
        };
        let (a, la, sa) = run(&mut Stored(&stored));
        let (b, lb, sb) = run(&mut Stepped::forward(inputs, ell));
        assert_eq!(la, lb, "{name}: the chain's proof");
        assert_eq!((a.wit_point, a.wit_claim), (b.wit_point, b.wit_claim), "{name}: the claim on x_wit");
        assert_eq!(
            (a.m_claim.rho_rows, a.m_claim.rho_cols, a.m_claim.terminals),
            (b.m_claim.rho_rows, b.m_claim.rho_cols, b.m_claim.terminals),
            "{name}: the claim on the map"
        );
        assert_eq!(sa, sb, "{name}: the transcript each leaves");
    }
}
