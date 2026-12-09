//! The selector sumcheck (`docs/hash-layout.md` §7.1): a whole
//! [`ClaimSet`] on one of the two virtual tables reduced to one claim about
//! that table. Input: claims `i = 0..k`, each a region `R_i`, a point `ρ_i`
//! over its local coordinates and a value
//!
//! ```text
//! v_i = Σ_flat w_i(flat) · T(flat),   w_i = Σ_{p ∈ pieces(R_i)} table_p(ρ_i)
//! ```
//!
//! with `T` the side's table (`Y` for [`Side::Hashes`], `Preimages` for
//! [`Side::Preimages`]). Output: a [`TableClaim`] — `gamma`, a point `r`
//! over the instance axis, and a state weight `W` carried as its terms.
//! Every piece factors at the block boundary, so the run is `ν` rounds of
//! [`RoundPair`](morps_core::channel::RoundPair), top instance bit first
//! ([`Bound::into_point_top_first`](morps_core::mle::Bound::into_point_top_first)).
//! It stops at the instance axis because a weight handed to the chain must
//! vanish at the invalid cells (`docs/global-circuit.md` §3 row S2), which
//! a region's `π` does and an `eq` over the state cube would not.
//!
//! The caller binds the claims' values ([`super::bind`]); `y` is squeezed
//! here, after. The weights are [`tensor_weights`]:
//! `α_i = eq(y, bits(i))`, `y` of `ℓ = ⌈log₂ k⌉` independent challenges,
//! error `ℓ/|F|` (`docs/hash-function.md` §5.1). [`Carried`] claims (already in landed
//! form) take weights after the region claims and must be on the set's
//! side.
//!
//! The instance factors at the landing point are expanded evaluations of the
//! terms' instance halves ([`morps_core::expanded::Expanded`],
//! `docs/pcs-verifier-artifact.md` §10.9), formulas the tape records as its
//! nodes, and so is every value a consumer reads off the landed weight
//! ([`Landed::weight_call`]). A [`Side::Hashes`] landing
//! enters the chain as a [`Landed`] weight
//! ([`run_layer`](crate::keccak::prover::verify::run_layer), [`Landed::output_call`]);
//! a [`Side::Preimages`] landing is split by [`super::split`], whose `Y` half
//! comes back here as a [`Carried`] claim.
//! The prover's time is `region/contract.rs`' contraction; [`contract`] is
//! the landed value, and this module's oracle.

use morps_core::F128;
use morps_core::channel::{Count, Prover, RoundPair as SelectRound, Shape, Sink, Verifier};
use morps_core::error::{VerifyError, at};
use morps_core::expanded::{Expanded, ExpandedCall, Output, Reading};
use morps_core::mle::{log2_ceil, tensor_weights};
use morps_core::sym::{Arith, Domain, Sinks, Source};
use morps_field::{ZipEq, eq_table};
use morps_sumcheck::sumcheck::{DensePair, product_rounds};

pub use super::contract::{contract, p_table};

use super::Accessor;
use super::layout::{HashLayout, Side};
use super::shift::successor_table;
use super::tables::{ClaimSet, HashTables};
use crate::keccak::layout::{BLOCK_CELLS, STATE_VARS, StateFold};
use morps_cart::affine::Affine;

use rayon::prelude::*;

/// One term of the landed state weight: `scale · π(cell)`, `π` the
/// in-block accessor's weight at its own point — the description, not a
/// table (everything a consumer does with the weight is linear in it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTerm<V = F128> {
    /// `α_i · f_{i,p}(r)` — the claim's batching weight times its instance
    /// factor at the landing point.
    pub scale: V,
    /// The in-block half of the piece's accessor, `bits = 12`.
    pub low: Accessor,
    /// The claim's point on that half: `ρ[..low.local_bits()]`.
    pub rho_low: Vec<V>,
}

/// **One term of a landed weight**: the in-block halves that share one
/// point and one scale, `scale · Σ_l π_l(ρ)` — the unit a weight's block
/// and its scale are (`docs/pcs-verifier-artifact.md` §10.9): a claim's
/// pieces under one instance half, or a carried claim's term.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightTerm<V = F128> {
    /// `α_i · f_{i,p}(r)` times the carried term's own scale.
    pub scale: V,
    /// The in-block halves, `bits = 12`, all of `rho_low`'s width.
    pub lows: Vec<Accessor>,
    /// Their point.
    pub rho_low: Vec<V>,
}

impl<V: Clone> WeightTerm<V> {
    /// Its pieces, one [`StateTerm`] a half: what the prover's tables read.
    pub fn pieces(&self) -> impl Iterator<Item = StateTerm<V>> + '_ {
        self.lows.iter().map(|low| StateTerm { scale: self.scale.clone(), low: low.clone(), rho_low: self.rho_low.clone() })
    }
}

/// The masked eq tensor of a state point
/// ([`crate::keccak::weight::v_tensor_masked`]) as a landed weight of one
/// term: the live cells' accessor at `state`, for a test's or an example's
/// point claim.
#[cfg(any(test, feature = "testing"))]
pub fn masked_tensor<V: Arith>(state: &[V]) -> Landed<V> {
    use morps_cart::affine::Field;
    let live = Accessor::new(STATE_VARS, 0, vec![Field::new(6, 64, 1), Field::new(3, 5, 64), Field::new(3, 5, 512)]);
    let terms = vec![WeightTerm { scale: V::one(), lows: vec![live.expect("the live cells")], rho_low: state.to_vec() }];
    Landed { terms }
}

/// Every term's pieces ([`WeightTerm::pieces`]), in order.
pub fn pieces<V: Clone>(terms: &[WeightTerm<V>]) -> Vec<StateTerm<V>> {
    terms.iter().flat_map(WeightTerm::pieces).collect()
}

/// **The claim a [`ClaimSet`] reduces to**:
///
/// ```text
/// gamma = Σ_inst eq(r, inst) · ⟨W, T_inst⟩,   W = Σ_t scale_t · π_t
/// ```
///
/// over the set's own side. One point on the instance axis, one state
/// weight, one value — the form the chain consumes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a table claim: discharge it or hand it on"]
pub struct TableClaim<V = F128> {
    /// Which table the claim is about.
    pub side: Side,
    /// The instance point, `ν` coordinates LSB-first: the rounds bind the
    /// top instance bit first, so round `j`'s challenge is slot `ν−1−j`.
    pub r: Vec<V>,
    /// The state weight, as the terms that define it.
    pub terms: Vec<WeightTerm<V>>,
    /// The running claim after the rounds.
    pub gamma: V,
}

/// Which multilinear in `inst` a term's instance factor is: a region
/// piece's accessor weight, a lifted piece's pair, or a carried claim's
/// closed form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstanceFactor<V = F128> {
    /// `high.eval(rho, ·)` — the instance half of a region piece's
    /// accessor, at the claim's own point.
    Accessor {
        /// The piece's instance half, `bits = ν`.
        high: Accessor,
        /// The claim's point on that half.
        rho: Vec<V>,
    },
    /// `local.eval_pair(high, rho, ·)`: the instance half of a lifted region
    /// piece ([`HashLayout::lift`]), the claim's point on the local index
    /// `local` lifts the box into. `Path.Children` is the one lifted tile.
    Lifted {
        /// The instance half of [`super::layout::local_side`].
        local: Accessor,
        /// The piece's instance half, `bits = ν`.
        high: Accessor,
        /// The claim's point on `local`.
        rho: Vec<V>,
    },
    /// `S̃ᵀ(r, ·)` — `super::shift::successor_eval` at the landed
    /// `Preimages` claim's instance point, the factor its `Y` half
    /// carries ([`super::split`]).
    Successor {
        /// The `Preimages` claim's instance point, `ν` coordinates.
        r: Vec<V>,
    },
}

/// A claim already in landed form, batched into a later run: an instance
/// factor that is not an `eq` at a point, a state weight that is a sum of
/// [`StateTerm`]s, and a value. Producers: the shifted `Y` half of a
/// `Preimages` claim ([`super::split::prove_split`],
/// `σ_Y = Σ_h S̃ᵀ(r, h)·⟨W, Y_h⟩`) and [`super::fixed`]'s claims.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a carried claim: a later run must batch it"]
pub struct Carried<V = F128> {
    /// Which table the claim is about, the side of the run that may batch it:
    /// a split's `Y` half and the grind's are [`Side::Hashes`],
    /// [`super::fixed`]'s others [`Side::Preimages`].
    pub side: Side,
    /// The multilinear in `inst` the claim's weight carries.
    pub factor: InstanceFactor<V>,
    /// The state weight, as the terms that define it.
    pub terms: Vec<WeightTerm<V>>,
    /// The claimed value.
    pub value: V,
}

/// The protocol: `ν` rounds of [`SelectRound`], `[c0, c2]` of the degree-2
/// round polynomial (`c1` by the sum rule).
pub const SELECT: Shape = Shape::new(&[(SelectRound::KIND, Count::Var)]);

// ----------------------------------------------------------- the terms

/// One term of the batched summand: the multilinear in `inst` it carries,
/// and the in-block weight contracted against each instance's cells.
///
/// A term is an instance factor, not a piece: the pieces of a region that
/// share one instance half ride one term as one body entry each at scale
/// one. A ragged item count (its partial last block a second range on the
/// block axis) gives a second term under the same claim's `α`. A
/// [`Carried`] claim is one term with a many-entry body. The instance
/// factor is built, folded and evaluated once per term on both sides.
pub(super) struct Term<V> {
    /// Which claim of the batch the term belongs to, whose `α` it takes:
    /// region claims first, carried claims after.
    pub(super) claim: usize,
    /// The instance factor, before `α`.
    pub(super) factor: InstanceFactor<V>,
    /// The state weight `Σ_t scale_t · π_t` this term contributes.
    pub(super) body: Vec<WeightTerm<V>>,
    /// A lifted region piece's pair node, made with the layout.
    pub(super) pair: Option<morps_core::expanded::Node>,
}

/// The batch's terms: per region claim, its pieces split at
/// [`STATE_VARS`] and grouped by instance half, one term per group in
/// first-appearance order; then one per carried claim. Derived identically
/// on both sides from the layout and the carried claims' shapes.
///
/// # Errors
///
/// A claim on the wrong side, a point of the wrong width, a piece that
/// does not factor at the block boundary, or pieces of one region whose
/// in-block halves disagree about how many coordinates they take.
pub(super) fn terms_of<V: Arith>(layout: &HashLayout, set: &ClaimSet<V>, carried: &[Carried<V>]) -> Result<Vec<Term<V>>, String> {
    if set.claims.is_empty() && carried.is_empty() {
        return Err("select: no claims".to_string());
    }
    let nu = layout.lay.nu;
    let mut out = Vec::new();
    for (i, c) in set.claims.iter().enumerate() {
        if layout.spec(c.region).side != set.side {
            return Err(format!("claim {i}: {} is not on the set's side", layout.spec(c.region).name));
        }
        let pieces = layout.halves(c.region).map_err(|e| format!("claim {i} on {}: {e}", layout.spec(c.region).name))?;
        // The claim's instance halves, in first-appearance order, each
        // with the body of the pieces that share it. A lifted piece's
        // half is the pair `(local, high)`; an unlifted one's `local` is
        // `None`.
        type Group = (Option<(Accessor, morps_core::expanded::Node)>, Accessor, usize, Vec<Accessor>);
        let mut groups: Vec<Group> = Vec::new();
        for super::layout::Halves { low, high, local } in pieces.iter().cloned() {
            let k = low.local_bits();
            if c.point.len() != k + high.local_bits() {
                return Err(format!("claim {i} on {}: a point of {} coordinates, not {}", layout.spec(c.region).name, k + high.local_bits(), c.point.len()));
            }
            if groups.first().is_some_and(|(_, _, k0, _)| *k0 != k) {
                return Err(format!("claim {i} on {}: its pieces split its point in two different places", layout.spec(c.region).name));
            }
            match groups.iter_mut().find(|(l, a, _, _)| l.as_ref().map(|l| &l.0) == local.as_ref().map(|l| &l.0) && *a == high) {
                Some((_, _, _, lows)) => lows.push(low),
                None => groups.push((local, high, k, vec![low])),
            }
        }
        if groups.is_empty() {
            return Err(format!("claim {i} on {}: no pieces", layout.spec(c.region).name));
        }
        for (local, high, k, lows) in groups {
            // A piece IS its own weight: the group's term is unscaled, and
            // the `α · f̃(r)` a carried claim's terms are multiplied by is
            // all it gets too.
            let body = vec![WeightTerm { scale: V::one(), lows, rho_low: c.point[..k].to_vec() }];
            let rho = c.point[k..].to_vec();
            let (factor, pair) = match local {
                None => (InstanceFactor::Accessor { rho, high }, None),
                Some((local, pair)) => (InstanceFactor::Lifted { local, high, rho }, Some(pair)),
            };
            out.push(Term { claim: i, factor, body, pair });
        }
    }
    let base = set.claims.len();
    for (j, c) in carried.iter().enumerate() {
        if c.side != set.side {
            return Err(format!("carried claim {j}: a {:?} claim is not on the set's side", c.side));
        }
        match &c.factor {
            InstanceFactor::Accessor { high, rho } => {
                if high.bits != nu {
                    return Err(format!("carried claim {j}: an instance accessor of {} bits, not {nu}", high.bits));
                }
                if rho.len() != high.local_bits() {
                    return Err(format!("carried claim {j}: a point of {} coordinates, not {}", rho.len(), high.local_bits()));
                }
            }
            InstanceFactor::Lifted { local, high, rho } => {
                if high.bits != nu {
                    return Err(format!("carried claim {j}: an instance accessor of {} bits, not {nu}", high.bits));
                }
                if rho.len() != local.bits {
                    return Err(format!("carried claim {j}: a point of {} coordinates, not {}", rho.len(), local.bits));
                }
            }
            InstanceFactor::Successor { r } => {
                if r.len() != nu {
                    return Err(format!("carried claim {j}: a successor point of {} coordinates, not {nu}", r.len()));
                }
            }
        }
        if c.terms.is_empty() {
            return Err(format!("carried claim {j}: an empty state weight"));
        }
        for (t, term) in c.terms.iter().enumerate() {
            if term.lows.is_empty() {
                return Err(format!("carried claim {j} term {t}: no in-block accessor"));
            }
            for low in &term.lows {
                if low.bits != STATE_VARS {
                    return Err(format!("carried claim {j} term {t}: an in-block accessor of {} bits, not {STATE_VARS}", low.bits));
                }
                if term.rho_low.len() != low.local_bits() {
                    return Err(format!("carried claim {j} term {t}: a point of {} coordinates, not {}", term.rho_low.len(), low.local_bits()));
                }
            }
        }
        out.push(Term { claim: base + j, factor: c.factor.clone(), body: c.terms.clone(), pair: None });
    }
    Ok(out)
}

/// A piece split at the block boundary: its in-block half, its instance
/// half, and on a lifted tile (`lift ≠ 0`) the instance half of its
/// [`super::layout::local_side`] ([`InstanceFactor::Lifted`]'s `local`).
/// [`terms_of`] reads pieces through this. The
/// in-block half of the lift must be the identity.
///
/// # Errors
///
/// A piece that does not factor at the block boundary, a lift that
/// carries the box out of the local index, or one that moves the in-block
/// coordinates.
pub(super) fn halves(p: &Accessor, lift: usize) -> Result<(Accessor, Accessor, Option<Accessor>), String> {
    let (low, high) = p.split(STATE_VARS)?;
    if lift == 0 {
        return Ok((low, high, None));
    }
    let (l_low, l_high) = super::layout::local_side(p, lift).and_then(|l| l.split(low.local_bits()))?;
    if l_low.offset != 0 {
        return Err("a lift that moves the in-block coordinates".to_string());
    }
    Ok((low, high, Some(l_high)))
}

// ---------------------------------------------------------- the output

/// The dense weight a list of terms defines, `Σ_t scale_t · π_t` over a
/// block's 4,096 cells: the prover's side of [`Landed::weight_call`] and
/// [`Landed::output_call`], and their oracle.
pub fn terms_table(terms: &[StateTerm<F128>]) -> Vec<F128> {
    // Each term's scaled eq added straight in at its cells, by runs
    // ([`Accessor::rows`]): no dense table a term, and a multiply a cell
    // rather than one an entry of the block.
    let mut w = vec![F128::ZERO; BLOCK_CELLS];
    for t in terms {
        let e = eq_table(&t.rho_low);
        let mut add = |local: usize, flat: usize| {
            if let Some(o) = w.get_mut(flat) {
                *o += t.scale * e[local];
            }
        };
        match t.low.fields.first().and_then(|_| t.low.rows()) {
            Some((run, tuples)) => {
                for (base_local, base_flat) in tuples {
                    for l in run.clone() {
                        add(base_local | l, base_flat + l);
                    }
                }
            }
            None => t.low.cells().for_each(|(local, flat)| add(local, flat)),
        }
    }
    w
}

morps_core::map_val!(StateTerm { val scale, clone low, vec rho_low });

morps_core::map_val!(WeightTerm { val scale, clone lows, vec rho_low });

impl<V> morps_core::claim::MapVal for InstanceFactor<V> {
    type V = V;
    type Out<W> = InstanceFactor<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<InstanceFactor<W>, E> {
        let mut all = |vs: &[V]| vs.iter().map(&mut *f).collect::<Result<Vec<W>, E>>();
        Ok(match self {
            InstanceFactor::Accessor { high, rho } => InstanceFactor::Accessor { high: high.clone(), rho: all(rho)? },
            InstanceFactor::Lifted { local, high, rho } => InstanceFactor::Lifted { local: local.clone(), high: high.clone(), rho: all(rho)? },
            InstanceFactor::Successor { r } => InstanceFactor::Successor { r: all(r)? },
        })
    }
}

morps_core::map_val!(TableClaim { copy side, vec r, nested terms, val gamma });

morps_core::map_val!(Carried { copy side, nested factor, nested terms, val value });

#[cfg(any(test, feature = "testing"))]
impl Carried<F128> {
    /// The honest check: the value against the tables, `Σ_h f(h) · ⟨W, T_h⟩`
    /// ([`contract`] over the claim's [`Carried::side`]). A test helper.
    pub fn check(&self, tables: &HashTables) -> Result<(), VerifyError> {
        let side = self.side;
        let nu = tables.layout.lay.nu;
        let f = match &self.factor {
            InstanceFactor::Accessor { high, rho } => {
                if high.bits != nu {
                    return Err(format!("carried: an accessor of {} bits, not {nu}", high.bits).into());
                }
                high.table(rho)
            }
            InstanceFactor::Lifted { local, high, rho } => {
                if high.bits != nu {
                    return Err(format!("carried: an accessor of {} bits, not {nu}", high.bits).into());
                }
                lifted_table(local, high, rho)
            }
            InstanceFactor::Successor { r } => {
                if r.len() != nu {
                    return Err(format!("carried: a point of {} coordinates, not {nu}", r.len()).into());
                }
                successor_table(&tables.layout, r)
            }
        };
        let got = contract(tables, side, &f, &pieces(&self.terms));
        if got != self.value {
            return Err(VerifyError::Reject { at: "carried", index: 0 });
        }
        Ok(())
    }
}

impl TableClaim<F128> {
    /// The dense weight `W = Σ_t scale_t · π_t`, 4,096 cells. Debug-asserts
    /// that it vanishes at the invalid cells.
    pub fn weight_table(&self) -> Vec<F128> {
        let w = terms_table(&pieces(&self.terms));
        debug_assert!(crate::keccak::weight::vanishes_at_invalid(&w), "select: the landed weight is supported on invalid cells");
        w
    }

    /// The honest check: fold the side's table over the instance axis at `r`
    /// and test `gamma == ⟨W, T̃(r, ·)⟩`. It folds the whole side
    /// ([`HashTables::side_dense`]) by [`fold_bits`](morps_core::mle::fold_bits) against
    /// [`Self::weight_table`], touching no part of [`p_table`], so a bug in
    /// the contraction cannot reach it ([`contract`] is the other route).
    #[cfg(any(test, feature = "testing"))]
    pub fn check(&self, tables: &HashTables) -> Result<(), VerifyError> {
        let nu = tables.layout.lay.nu;
        if self.r.len() != nu {
            return Err(format!("select: a point of {nu} coordinates, not {}", self.r.len()).into());
        }
        // `fold_bits` binds the TOP variables, challenges in binding
        // order: the instance's coordinate `k` is flat variable `12 + k`,
        // so the top one is `r[nu − 1]` and the order is `r` reversed.
        let rs: Vec<F128> = self.r.iter().rev().copied().collect();
        let folded = morps_core::mle::fold_bits(&tables.side_dense(self.side), tables.layout.bits, &rs);
        debug_assert_eq!(folded.len(), BLOCK_CELLS);
        let w = self.weight_table();
        let got = w.iter().zip_eq(&folded).fold(F128::ZERO, |a, (&x, &y)| a + x * y);
        if got != self.gamma {
            return Err(VerifyError::Reject { at: "select", index: 0 });
        }
        Ok(())
    }
}

// ------------------------------------------- the expanded evaluations

/// **A landed weight**: its terms, read by expanded evaluations of their
/// in-block halves.
pub struct Landed<V = F128> {
    /// The terms.
    pub terms: Vec<WeightTerm<V>>,
}

/// Cells of one lane — `cell(0, 0, z)` for `z < 64` is `[0, 64)`, where
/// the round constant sits.
const LANE_CELLS: u64 = 64;

impl<V: Arith> Landed<V> {
    /// The weight `terms` define.
    pub fn new(terms: Vec<WeightTerm<V>>) -> Self {
        Self { terms }
    }

    /// **The evaluation that reads it**: one block a term (its in-block
    /// halves summed), its scale the term's, at `outputs`' row points
    /// (`points`, in output order, `f_j` each) and cells. Returns the formula
    /// and its inputs, the points then the terms' points and scales.
    ///
    /// # Panics
    ///
    /// If a point is not twelve coordinates, or the points are not the
    /// outputs' count.
    pub fn weight_call(&self, points: &[Vec<V>], outputs: Vec<Output>) -> (Expanded, Vec<V>) {
        assert!(points.iter().all(|p| p.len() == STATE_VARS), "a weight's point is the twelve state coordinates");
        assert_eq!(points.len(), outputs.iter().map(|o| o.free).sum::<usize>(), "one point a free point of the outputs");
        let call = ExpandedCall { rows: STATE_VARS, cols: self.terms.iter().map(|t| t.rho_low.len()).collect(), reading: Reading::Weight(outputs) };
        let blocks = self.terms.iter().map(|t| t.lows.iter().map(Accessor::node).collect()).collect();
        let mut ins: Vec<V> = points.iter().flatten().cloned().collect();
        ins.extend(self.terms.iter().flat_map(|t| t.rho_low.iter().cloned()));
        ins.extend(self.terms.iter().map(|t| t.scale.clone()));
        (Expanded::new(call, blocks), ins)
    }

    /// **What the chain's output layer reads off it**, one call
    /// ([`Self::weight_call`]): the weight at the five lanes' state points
    /// ([`StateFold::at_lane`], the `x` slots constants), the fold
    ///
    /// ```text
    /// pf[x] = Σ_{y, z} W(cell(x, y, z)) · eq(ρ_z, z) · eq(ρ_y, y)
    /// ```
    ///
    /// and its round-constant offset `κ = ⟨W, rc⟩` with the constant
    /// on lane `(0, 0)`, the cells `z` whose bit of `rc` is set — six outputs.
    pub fn output_call(&self, fold: &StateFold<V>, rc: u64) -> (Expanded, Vec<V>) {
        let points: Vec<Vec<V>> = (0..5).map(|x| fold.at_lane(x).to_vec()).collect();
        let mut outputs = vec![Output { free: 1, cells: Vec::new() }; 5];
        outputs.push(Output { free: 0, cells: (0..LANE_CELLS).filter(|z| (rc >> z) & 1 == 1).collect() });
        self.weight_call(&points, outputs)
    }
}

/// The instance factors' calls at a landing point: one call on the stack
/// of every accessor factor's instance half ([`InstanceFactor::Accessor`],
/// a block each, `M[high(x)][x]` at `x = r`), and one a lifted factor
/// (`Pair(local, high)` at `(ρ, r)`) and a successor (`Σ_class Pair(src,
/// dst)` at `(r, r_m)`). [`Self::values`] takes their outputs to the terms'
/// factors.
struct FactorCalls<V> {
    /// Each call, its leaf and its inputs.
    calls: Vec<(Expanded, Vec<V>)>,
    /// Per term: the call and the output its factor is, or `None` for a
    /// successor of no class with a shift (the factor zero).
    at: Vec<Option<(usize, usize)>>,
}

impl<V: Arith> FactorCalls<V> {
    fn of(layout: &HashLayout, terms: &[Term<V>], rs: &[V]) -> Self {
        let nu = layout.lay.nu;
        let mut calls = Vec::new();
        let mut at = vec![None; terms.len()];
        // The accessor factors: one block each, one call.
        let acc: Vec<(usize, &Accessor, &Vec<V>)> = terms
            .iter()
            .enumerate()
            .filter_map(|(i, t)| match &t.factor {
                InstanceFactor::Accessor { high, rho } => Some((i, high, rho)),
                _ => None,
            })
            .collect();
        if !acc.is_empty() {
            let call = ExpandedCall { rows: nu, cols: acc.iter().map(|(_, _, rho)| rho.len()).collect(), reading: Reading::Blocks };
            let f = Expanded::new(call, acc.iter().map(|(_, high, _)| vec![high.node()]).collect());
            let mut ins = rs.to_vec();
            ins.extend(acc.iter().flat_map(|(_, _, rho)| rho.iter().cloned()));
            for (k, (i, _, _)) in acc.iter().enumerate() {
                at[*i] = Some((calls.len(), k));
            }
            calls.push((f, ins));
        }
        for (i, t) in terms.iter().enumerate() {
            let (rows, cols, nodes, ins) = match &t.factor {
                InstanceFactor::Accessor { .. } => continue,
                InstanceFactor::Lifted { local, high, rho } => {
                    let pair = t.pair.clone().unwrap_or_else(|| morps_core::expanded::Node::new(Affine::Pair((**local).clone(), (**high).clone())));
                    (local.bits, high.bits, vec![pair], rho.iter().chain(rs).cloned().collect::<Vec<V>>())
                }
                InstanceFactor::Successor { r } => {
                    let pairs = layout.successor_nodes().to_vec();
                    if pairs.is_empty() {
                        continue;
                    }
                    (nu, nu, pairs, rs.iter().chain(r).cloned().collect())
                }
            };
            let call = ExpandedCall { rows, cols: vec![cols], reading: Reading::Blocks };
            at[i] = Some((calls.len(), 0));
            calls.push((Expanded::new(call, vec![nodes]), ins));
        }
        Self { calls, at }
    }

    /// The terms' factors from the calls' outputs, in call order.
    fn values(&self, outs: &[Vec<V>]) -> Vec<V> {
        self.at.iter().map(|a| a.map_or_else(V::zero, |(c, k)| outs[c][k].clone())).collect()
    }
}

// ------------------------------------------------------------ prover

/// The prover body: build the tables, batch, walk the `ν` rounds through
/// the sink, and read the scales off the instance factors at the landing
/// point.
///
/// **One pair a body, not a term.** A term's weight table depends on its
/// body alone, and a round's message is linear in the instance factor, so
/// the terms of one body share one pair: their factors, each with its
/// claim's `α`, summed against that body's table. The messages are the
/// per-term pairs' sum, entry for entry; a term's own factor at the
/// landing point is its stack's call there, as the verifier makes it.
fn select_body<K: Sink>(ch: &mut K, tables: &HashTables, set: &ClaimSet, carried: &[Carried], terms: &[Term<F128>], nu: usize) -> TableClaim {
    let k = set.claims.len() + carried.len();
    let alpha = tensor_weights(&ch.challenges(log2_ceil(k)), k);

    // Each term's body's index among the distinct bodies, in first-term
    // order.
    let mut bodies: Vec<&[WeightTerm]> = Vec::new();
    let body_of: Vec<usize> = terms
        .iter()
        .map(|t| {
            bodies.iter().position(|b| *b == &t.body[..]).unwrap_or_else(|| {
                bodies.push(&t.body);
                bodies.len() - 1
            })
        })
        .collect();
    // The round loop's pairs, one a body: its terms' instance factors,
    // each with its claim's `α` folded in, summed; then the body's
    // in-block weight already contracted against each instance's cells.
    // The contraction runs over the piece's OWN cells — at most the cut
    // axis's extent, never a dense 4,096-cell dot. The factors are summed
    // a task a body; the weights are made in turn (the tables' cell-major
    // copy is made once, on first use).
    let factors: Vec<Vec<F128>> = (0..bodies.len())
        .into_par_iter()
        .map(|b| {
            let mut f = vec![F128::ZERO; 1usize << nu];
            for (t, _) in terms.iter().zip_eq(&body_of).filter(|(_, x)| **x == b) {
                let a = alpha[t.claim];
                for (s, v) in f.iter_mut().zip_eq(factor_table(tables, t)) {
                    *s += a * v;
                }
            }
            f
        })
        .collect();
    let mut pairs: Vec<DensePair> = factors.into_iter().zip_eq(&bodies).map(|(f, body)| DensePair::new(f, p_table(tables, set.side, &pieces(body)))).collect();

    let sigma = set.claims.iter().map(|c| c.value).chain(carried.iter().map(|c| c.value)).zip_eq_lazy(&alpha).fold(F128::ZERO, |a, (v, &al)| a + al * v);

    let (rs, sigma) = product_rounds(ch, "select", nu, sigma, &mut pairs);
    let rs = rs.into_point_top_first();
    // Each term's instance factor at the landing point, its `α` in: the
    // scale its body's entries take, from the stacks' calls the verifier
    // makes ([`FactorCalls`]).
    let calls = FactorCalls::of(&tables.layout, terms, &rs);
    let outs: Vec<Vec<F128>> = calls.calls.iter().map(|(f, ins)| morps_core::sym::Formula::eval(f, &morps_cart::affine::Native, ins)).collect();
    let scales: Vec<F128> = terms.iter().zip_eq(calls.values(&outs)).map(|(t, f_r)| alpha[t.claim] * f_r).collect();

    // Each body's folded factor is its terms' scales summed; the terminal
    // identity is what pins them.
    #[cfg(debug_assertions)]
    {
        use morps_sumcheck::sumcheck::PairSource;
        for (b, d) in pairs.iter().enumerate() {
            let sum = scales.iter().zip_eq(&body_of).filter(|(_, x)| **x == b).fold(F128::ZERO, |a, (s, _)| a + *s);
            debug_assert_eq!(d.terminal().0, sum, "select: a body's folded factor is not its terms' stacks' calls");
        }
        let check = pairs.iter().fold(F128::ZERO, |a, d| a + d.terminal().0 * d.terminal().1);
        morps_core::honest_assert_eq!(check, sigma, "select terminal identity");
    }

    // The output weight is every term's body, each entry's scale
    // multiplied by that term's `α · f̃(r)`.
    let out = terms
        .iter()
        .zip_eq(&scales)
        .flat_map(|(t, &f)| t.body.iter().map(move |b| WeightTerm { scale: f * b.scale, lows: b.lows.clone(), rho_low: b.rho_low.clone() }))
        .collect();
    TableClaim { side: set.side, r: rs, terms: out, gamma: sigma }
}

/// A term's instance factor's dense table over the instance axis, before
/// its claim's `α`.
fn factor_table(tables: &HashTables, t: &Term<F128>) -> Vec<F128> {
    match &t.factor {
        InstanceFactor::Accessor { high, rho } => high.table(rho),
        InstanceFactor::Lifted { local, high, rho } => lifted_table(local, high, rho),
        InstanceFactor::Successor { r } => successor_table(&tables.layout, r),
    }
}

/// A lifted factor's dense table over the instance axis: cell `high(x)`
/// carries `eq(ρ, local(x))`.
fn lifted_table(local: &Accessor, high: &Accessor, rho: &[F128]) -> Vec<F128> {
    let eqt = eq_table(rho);
    let mut out = vec![F128::ZERO; 1usize << high.bits];
    for ((_, l), (_, h)) in local.cells().zip_eq_lazy(high.cells()) {
        out[h] += eqt[l];
    }
    out
}

/// Prove the selector sumcheck over one side's table, returning the wire
/// and the claim it reduces to. `carried` (possibly empty) is batched
/// after the region claims under the same `α` weights. The caller must
/// have bound every claim's value first.
///
/// # Panics
///
/// If the batch is empty, holds a region with no accessor decomposition or
/// one on the other side, or a point of the wrong width.
pub fn prove_select<S: Sinks>(ch: &mut Prover<S>, tables: &HashTables, set: &ClaimSet, carried: &[Carried]) -> TableClaim {
    let nu = tables.layout.lay.nu;
    let terms = terms_of(&tables.layout, set, carried).unwrap_or_else(|e| panic!("prove_select: {e}"));
    ch.run_phase(SELECT, nu, |k| select_body(k, tables, set, carried, &terms, nu))
}

// ---------------------------------------------------------- verifier

/// The verifier arithmetic in the source's domain: squeeze `λ`, batch the
/// values by its eq-tensor weights, advance through the rounds, and
/// evaluate each term's instance factor at the landing point. Nothing is
/// emitted; the output claim is the chain's to decide.
fn select_relation<Src: Source>(
    src: &mut Src,
    layout: &HashLayout,
    set: &ClaimSet<Src::Val>,
    carried: &[Carried<Src::Val>],
) -> Result<TableClaim<Src::Val>, VerifyError> {
    let nu = layout.lay.nu;
    let terms = terms_of(layout, set, carried)?;

    // The batching weights stay in the domain: one multiplication a table
    // entry.
    let k = set.claims.len() + carried.len();
    let alpha = tensor_weights(&src.challenges(log2_ceil(k)), k);

    let mut sigma = Src::Val::zero();
    for (v, a) in set.claims.iter().map(|c| &c.value).chain(carried.iter().map(|c| &c.value)).zip_eq_lazy(&alpha) {
        sigma = sigma.add(&a.mul(v));
    }

    let (rs, sigma) = src.sum_rounds::<SelectRound>("select", nu, sigma)?;
    // Binding order (top bit first) → the point, as the prover built it.
    let rs = rs.into_point_top_first();

    // The instance factors: the stacks' calls at the landing point.
    let calls = FactorCalls::of(layout, &terms, &rs);
    let outs = calls.calls.iter().map(|(f, ins)| src.formula(f, ins)).collect::<Result<Vec<_>, _>>()?;
    let out = terms
        .into_iter()
        .zip_eq(calls.values(&outs))
        .flat_map(|(t, f)| {
            let scale = alpha[t.claim].mul(&f);
            t.body.into_iter().map(move |b| WeightTerm { scale: scale.mul(&b.scale), lows: b.lows, rho_low: b.rho_low })
        })
        .collect();
    Ok(TableClaim { side: set.side, r: rs, terms: out, gamma: sigma })
}

/// Run the selector sumcheck in the handle's domain. Errors on a malformed
/// proof or an unusable batch; `gamma` is the consumer's incoming claim.
/// `carried` is [`prove_select`]'s, in order.
pub fn run_select<D: Domain>(
    v: &mut Verifier<D>,
    layout: &HashLayout,
    set: &ClaimSet<D::Val>,
    carried: &[Carried<D::Val>],
) -> Result<TableClaim<D::Val>, VerifyError> {
    let mut src = v.phase(SELECT, layout.lay.nu);
    let out = select_relation(&mut src, layout, set, carried)?;
    src.close().map_err(at("select"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::region::bind;
    use crate::keccak::region::fixtures::{expressible, honest_set, measured, small};
    use morps_core::channel::Message;
    use morps_core::claim::MapVal;
    use morps_core::mle::eval_mle;
    use morps_core::sym::Native;
    use morps_core::sym::{Counting, Plain};
    use morps_core::testing::SplitMix;
    use morps_core::wire::ProofReader;

    /// The verifier's side of [`bind::bind_set`]: the claim set it will
    /// batch, read off the wire.
    fn bind_verifier<D: Domain>(v: &mut Verifier<D>, set: &ClaimSet) -> ClaimSet<D::Val> {
        let read = bind::read_values(v, set.claims.len()).expect("the claims replay");
        bind::read_set(v, set, &read)
    }

    /// One honest run of one side, end to end: bind, prove, verify,
    /// and check the landed claim against the tables.
    fn round_trip(t: &HashTables, side: Side, seed: u64) -> TableClaim {
        let set = honest_set(t, side, seed);
        set.verify_against(t).expect("the set is honest");

        let mut p = Prover::new(b"select-e2e", Plain);
        bind::bind_set(&mut p, &set);
        let (red, rec) = morps_core::testing::tamper::record(|| prove_select(&mut p, t, &set, &[]));
        let nu = t.layout.lay.nu;
        assert!(rec.sent.len() == nu && rec.locator().count(SelectRound::TAG) == nu, "one message a round");

        let mut v = Verifier::new(b"select-e2e", Native, ProofReader::new(p.log()));
        let vset = bind_verifier(&mut v, &set);
        let redv = run_select(&mut v, &t.layout, &vset, &[]).map(|c| c.map(|x| **x)).expect("select verifies");

        assert_eq!(red, redv, "the two sides land on the same claim");
        red.check(t).expect("the landed claim is true of the tables");
        red
    }

    /// **Test 2.** Honest end to end on the small workload, both sides:
    /// the prover's and the verifier's landed claims agree, and the claim
    /// is true of the tables.
    #[test]
    fn honest_round_trip_on_the_small_workload() {
        let t = small().tables;
        for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
            let red = round_trip(&t, side, 0x50FA ^ (i as u64));
            assert_eq!(red.side, side);
            assert_eq!(red.r.len(), t.layout.lay.nu);
        }
        // Every bound value and round element moved, the stream cut and
        // extended, and a prover lying at every message
        // (`morps_core::testing::tamper`); the verdict is the walk and the
        // landed claim, checked against the tables.
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
            let set = honest_set(&t, side, 0x5EE5 ^ (i as u64));
            let run = || {
                let mut p = Prover::new(b"select-e2e", Plain);
                bind::bind_set(&mut p, &set);
                let _ = prove_select(&mut p, &t, &set, &[]);
                p.log().to_vec()
            };
            let verify = |b: &[u8]| {
                let mut v = Verifier::new(b"select-e2e", Native, ProofReader::new(b));
                let read = bind::read_values(&mut v, set.claims.len())?;
                let vset = bind::read_set(&v, &set, &read);
                let red = run_select(&mut v, &t.layout, &vset, &[])?;
                v.finish()?;
                red.map(|x| **x).check(&t)
            };
            let (log, rec) = record(run);
            sweep(&format!("select wire, {side:?}"), &log, &Cells::sent(&rec, 0), Plan::Full, verify).assert_sound();
            lie_sweep(&format!("select lies, {side:?}"), Plan::Full, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
        }
    }

    /// Test 3. The same at the measured shape: `ν = 11` over a 2^23-bit table.
    #[test]
    fn honest_round_trip_at_the_measured_shape() {
        let t = measured();
        assert_eq!(t.layout.bits, 23, "the measured shape's flat index");
        for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
            let _ = round_trip(&t, side, 0x11EA5 ^ (i as u64));
        }
    }

    /// **Test 5.** One claim on a single-piece region: `α_0 = 1`, so the
    /// term's scale is the instance factor itself — and the prover's
    /// folded table is what the verifier's closed form lands on.
    #[test]
    fn a_lone_claim_lands_on_its_instance_factor() {
        let t = small().tables;
        let region = t.layout.groups[0].reads.duplex_challenges;
        let pieces = t.layout.pieces(region).unwrap();
        assert_eq!(pieces.len(), 1, "{} is one piece", t.layout.spec(region).name);
        let mut rng = SplitMix(0x10E1);
        let rho = rng.point(t.layout.local_bits(region).unwrap());
        let mut set = ClaimSet::new(Side::Hashes);
        set.push(&t.layout, t.claim(region, &rho).unwrap()).unwrap();

        let mut p = Prover::new(b"select-lone", Plain);
        bind::bind_set(&mut p, &set);
        let red = prove_select(&mut p, &t, &set, &[]);
        let mut v = Verifier::new(b"select-lone", Native, ProofReader::new(p.log()));
        let vset = bind_verifier(&mut v, &set);
        let redv = run_select(&mut v, &t.layout, &vset, &[]).map(|c| c.map(|x| **x)).unwrap();
        assert_eq!(red, redv);
        red.check(&t).unwrap();

        let (low, high) = pieces[0].split(STATE_VARS).unwrap();
        let rho_high = &rho[low.local_bits()..];
        assert_eq!(red.terms.len(), 1);
        assert_eq!(red.terms[0].scale, high.eval(rho_high, &red.r));
        assert_eq!(red.terms[0].scale, eval_mle(&high.table(rho_high), &red.r));
    }

    /// The weight's call at the field.
    fn weight_at(landed: &Landed, points: &[Vec<F128>], outputs: Vec<Output>) -> Vec<F128> {
        use morps_core::sym::Formula;
        let (f, ins) = landed.weight_call(points, outputs);
        f.eval(&morps_cart::affine::Native, &ins)
    }

    /// The output layer's call at the field: the five lanes, then `κ`.
    fn output_at(landed: &Landed, fold: &StateFold<F128>, rc: u64) -> Vec<F128> {
        use morps_core::sym::Formula;
        let (f, ins) = landed.output_call(fold, rc);
        f.eval(&morps_cart::affine::Native, &ins)
    }

    /// **Test 7.** The weight's call is its table's MLE, at a free point and
    /// at every cell.
    #[test]
    fn the_weights_call_is_the_weight_tables_mle() {
        let t = small().tables;
        for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
            let red = round_trip(&t, side, 0x9E19 ^ (i as u64));
            let mut rng = SplitMix(0xA11CE ^ (i as u64));
            let r_state = rng.point(STATE_VARS);
            let (table, landed) = (red.weight_table(), Landed::new(red.terms.clone()));
            assert_eq!(weight_at(&landed, std::slice::from_ref(&r_state), vec![Output { free: 1, cells: vec![] }]), vec![eval_mle(&table, &r_state)]);
            let cells: Vec<u64> = (0..BLOCK_CELLS as u64).collect();
            let at = weight_at(&landed, &[], cells.iter().map(|&c| Output { free: 0, cells: vec![c] }).collect());
            assert_eq!(at, table, "{side:?}: the weight at its cells");
        }
    }

    /// `eq(a, bit)` for one coordinate, char 2.
    fn eq(a: F128, bit: bool) -> F128 {
        if bit { a } else { F128::ONE + a }
    }

    /// **The output layer's fold, by brute force** over a dense
    /// 4,096-cell weight:
    /// `pf[x] = Σ_{y,z} W(cell(x, y, z))·eq(ρ_z, z)·eq(ρ_y, y)`, with the
    /// binding-order mapping written out — `z` slot `k` is
    /// `rho_zy[5 − k]`, `y` slot `b` is `rho_zy[6 + (2 − b)]`. Shares no
    /// arithmetic with [`Landed::output_call`], which never sees a cell.
    fn brute_fold(w: &[F128], rho_zy: &[F128]) -> Vec<F128> {
        (0..5usize)
            .map(|x| {
                let mut acc = F128::ZERO;
                for y in 0..8usize {
                    let ey = (0..3).fold(F128::ONE, |a, b| a * eq(rho_zy[6 + (2 - b)], (y >> b) & 1 == 1));
                    for z in 0..64usize {
                        let ez = (0..6).fold(F128::ONE, |a, k| a * eq(rho_zy[5 - k], (z >> k) & 1 == 1));
                        acc += w[crate::keccak::layout::cell(x, y, z)] * (ey * ez);
                    }
                }
                acc
            })
            .collect()
    }

    /// **Test 8.** The two numbers the chain's output layer takes off a
    /// landed claim are its weight table's.
    ///
    /// First on a masked eq tensor ([`masked_tensor`]), whose table is
    /// [`crate::keccak::weight::v_tensor_masked`], then on the landed
    /// weights themselves: the fold against the brute-force sum over the
    /// 4,096 cells, and the offset against
    /// [`crate::keccak::weight::rc_offset`] over the same table, at every
    /// one of the 24 round constants.
    #[test]
    fn a_landed_weight_folds_and_offsets_like_its_table() {
        use crate::keccak::weight::{rc_offset, v_tensor_masked};
        use morps_hash::batch::RC;

        let mut rng = SplitMix(0xF01DE);
        for _ in 0..4 {
            let state = rng.point(STATE_VARS);
            let (rho, v) = (rng.point(9), v_tensor_masked(&state));
            let out = output_at(&masked_tensor(&state), &StateFold::chi(&rho), RC[23]);
            assert_eq!(out[..5], brute_fold(&v, &rho)[..], "the masked tensor's fold");
            assert_eq!(out[5], rc_offset(&v, RC[23]), "the masked tensor's offset");
        }

        let t = small().tables;
        for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
            let red = round_trip(&t, side, 0xF01D ^ (i as u64));
            let (table, landed) = (red.weight_table(), Landed::new(red.terms.clone()));
            let mut nonzero = 0usize;
            for (j, &rc) in RC.iter().enumerate() {
                let rho = rng.point(9);
                let out = output_at(&landed, &StateFold::chi(&rho), rc);
                assert_eq!(out[..5], brute_fold(&table, &rho)[..], "{side:?}: the fold");
                assert_eq!(out[5], rc_offset(&table, rc), "{side:?}: the offset at RC[{j}]");
                nonzero += usize::from(out[5] != F128::ZERO);
            }
            // A cell no node reaches is skipped, which is not the answer:
            // some region of each side does reach lane (0, 0), so the
            // offsets are not all the zero a broken skip would also produce.
            assert!(nonzero > 0, "{side:?}: every round constant offset vanished");
        }
    }

    /// Test 12. One term per claim: for every region a claim set can hold
    /// ([`fixtures::expressible`]) the pieces share one instance half and
    /// point, ride one term as body entries, and land at one shared scale; the
    /// batch is exactly `claims + carried` terms wide.
    #[test]
    fn one_term_per_claim_carries_its_pieces_as_the_body() {
        let t = measured();
        for (i, side) in [Side::Hashes, Side::Preimages].into_iter().enumerate() {
            let set = honest_set(&t, side, 0x7E27 ^ (i as u64));
            let terms = terms_of(&t.layout, &set, &[]).unwrap();
            assert_eq!(terms.len(), set.claims.len(), "{side:?}: one term per claim");
            for (term, c) in terms.iter().zip(&set.claims) {
                let pieces = t.layout.pieces(c.region).unwrap();
                assert_eq!(super::pieces(&term.body).len(), pieces.len(), "{}: a body entry per piece", t.layout.spec(c.region).name);
                for p in pieces {
                    let (low, high) = p.split(STATE_VARS).unwrap();
                    match &term.factor {
                        InstanceFactor::Accessor { high: h, rho } | InstanceFactor::Lifted { high: h, rho, .. } => {
                            assert_eq!(
                                t.layout.lift(c.region).unwrap() != 0,
                                matches!(term.factor, InstanceFactor::Lifted { .. }),
                                "{}: a lifted factor exactly for a lifted tile",
                                t.layout.spec(c.region).name
                            );
                            assert_eq!(*h, high, "{}: one instance half", t.layout.spec(c.region).name);
                            assert_eq!(rho.len(), c.point.len() - low.local_bits(), "{}: one point on it", t.layout.spec(c.region).name);
                        }
                        f => panic!("{}: a region claim's factor is {f:?}", t.layout.spec(c.region).name),
                    }
                }
            }

            // The landed claim is still one output entry per piece, and
            // a region's entries share the scale the one instance
            // evaluation produced.
            let red = round_trip(&t, side, 0x7E27 ^ (i as u64));
            let mut at = 0usize;
            for (term, c) in terms.iter().zip(&set.claims) {
                let scale = red.terms[at].scale;
                for b in &red.terms[at..at + term.body.len()] {
                    assert_eq!(b.scale, scale, "{}: its pieces share a scale", t.layout.spec(c.region).name);
                }
                at += term.body.len();
            }
            assert_eq!(at, red.terms.len(), "{side:?}: an output entry per piece");
        }

        // Preimages is where a body is more than one entry — the claim
        // the count rests on, asserted rather than assumed.
        let many = terms_of(&t.layout, &honest_set(&t, Side::Preimages, 0x7E26), &[]).unwrap();
        assert_eq!(many.iter().map(|term| pieces(&term.body).len()).collect::<Vec<_>>(), vec![1, 2, 4, 4, 4], "the measured shape's Preimages bodies");

        // A carried claim is one term whatever its body: the batch is
        // `claims + carried` terms wide.
        let carried_from = round_trip(&t, Side::Preimages, 0xCA881);
        let carried = vec![Carried {
            side: Side::Hashes,
            factor: InstanceFactor::Successor { r: carried_from.r.clone() },
            terms: carried_from.terms.clone(),
            value: F128::ZERO,
        }];
        let set = honest_set(&t, Side::Hashes, 0xCA881);
        let terms = terms_of(&t.layout, &set, &carried).unwrap();
        assert_eq!(terms.len(), set.claims.len() + carried.len());
        assert_eq!(terms.last().unwrap().body.len(), carried_from.terms.len());
    }

    /// **Test 13.** A carried claim is batched into a run on the table
    /// it is *about*: the same claim offered to a `Preimages` set — the
    /// side it was split out of — is refused, by index.
    #[test]
    fn a_carried_claim_on_the_other_side_is_refused() {
        let t = small().tables;
        let from = round_trip(&t, Side::Preimages, 0x51DE);
        let carried =
            vec![Carried { side: Side::Hashes, factor: InstanceFactor::Successor { r: from.r.clone() }, terms: from.terms.clone(), value: F128::ZERO }];
        terms_of(&t.layout, &honest_set(&t, Side::Hashes, 0x51DE), &carried).expect("a Hashes claim in a Hashes batch");
        // `Term` is not `Debug`, so the error comes off the `Result`
        // rather than out of `unwrap_err`.
        let err = terms_of(&t.layout, &honest_set(&t, Side::Preimages, 0x51DE), &carried).err().expect("a Hashes claim must not batch into a Preimages set");
        assert!(err.starts_with("carried claim 0:"), "{err}");
        assert!(err.contains("not on the set's side"), "{err}");
    }

    /// **The prover's instance tables are the verifier's formulas**: over
    /// every region of both sides and a carried successor claim, each term's
    /// dense instance table — what the prover folds (`high.table`,
    /// [`lifted_table`], [`successor_table`]) — has at a landing point the
    /// value its expanded evaluation gives there ([`FactorCalls`]).
    #[test]
    fn the_instance_tables_are_their_formulas() {
        use morps_core::sym::Formula;
        for t in [small().tables, measured()] {
            let from = round_trip(&t, Side::Preimages, 0x7AB1);
            let carried =
                [Carried { side: Side::Hashes, factor: InstanceFactor::Successor { r: from.r.clone() }, terms: from.terms.clone(), value: F128::ZERO }];
            for (side, carried) in [(Side::Hashes, &carried[..]), (Side::Preimages, &[][..])] {
                let terms = terms_of(&t.layout, &honest_set(&t, side, 0x7AB2), carried).unwrap();
                let rs = SplitMix(0x7AB3).point(t.layout.lay.nu);
                let calls = FactorCalls::of(&t.layout, &terms, &rs);
                let outs: Vec<Vec<F128>> = calls.calls.iter().map(|(f, ins)| f.eval(&morps_cart::affine::Native, ins)).collect();
                for (term, got) in terms.iter().zip_eq(calls.values(&outs)) {
                    let table = match &term.factor {
                        InstanceFactor::Accessor { high, rho } => high.table(rho),
                        InstanceFactor::Lifted { local, high, rho } => lifted_table(local, high, rho),
                        InstanceFactor::Successor { r } => successor_table(&t.layout, r),
                    };
                    assert_eq!(got, eval_mle(&table, &rs), "{side:?}: a term's formula is not its table");
                }
            }
        }
    }

    // ------------------------------------------------------- the census

    /// Test 6. What the selector's verifier costs at the measured shape, for
    /// all eight expressible regions: [`run_select`] over the honest wire in
    /// [`Counting`], checked to be the real run. Run with
    /// `cargo test -p morps-iop region -- --nocapture`.
    #[test]
    fn verifier_multiplication_census() {
        let t = measured();
        let (mut all_counted, mut regions) = (0usize, 0usize);
        let nu = t.layout.lay.nu;
        for side in [Side::Hashes, Side::Preimages] {
            let set = honest_set(&t, side, 0xCE115);
            let mut p = Prover::new(b"select-census", Plain);
            bind::bind_set(&mut p, &set);
            let red = prove_select(&mut p, &t, &set, &[]);

            let mut c = Verifier::new(b"select-census", Counting, ProofReader::new(p.log()));
            let cset = bind_verifier(&mut c, &set);
            Counting::reset();
            let redc = run_select(&mut c, &t.layout, &cset, &[]).expect("the census run");
            let counted = Counting::total();
            assert_eq!(redc.gamma.0, red.gamma, "the counted run is the real one");

            let n = set.claims.len();
            println!("select census, {side:?}: {n} regions, nu = {nu}: {counted} multiplications");
            all_counted += counted;
            regions += n;
        }
        println!("select census, all {regions} regions: {all_counted} multiplications");
        assert_eq!(regions, expressible(&small().tables.layout.groups[0].reads).len());
    }
}
