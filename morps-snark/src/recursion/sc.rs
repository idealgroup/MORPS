//! **The SC consumer's sumcheck**: a child verifier's constraints as one
//! Hadamard sumcheck over its rows, its vector MLEs riding it, then the
//! short sumcheck that pays what it owes (`docs/recursion.md` §3,
//! `docs/zk-pads.md` §12).
//!
//! The parent proves its child's compiled tape as `V` and `R`
//! ([`crate::wiring::padded::views`]), placed on its transcript
//! ([`Placement`](crate::wiring::padded::Placement)): the constrained rows and ties as one zerocheck
//! (§3.4), each vector MLE as a stripped rider on its rounds
//! ([`VectorShape`], [`morps_sumcheck::hadamard::Stripped`]), the rest
//! shares and the `ũ` term through `R` on the short sumcheck (§3.5,
//! [`short_value`], [`u_weight`], [`row_weight`]). Every value of the child
//! it reads is one committed block ([`ScShape::block_len`], §3.2). The run
//! is §3.3, what it leaves §3.7 ([`ScClaims`], [`ScShape::owed`]); over `K`
//! children of one shape it runs once, the child bound last
//! ([`ScShape::arity`], §10.3). Entry points: [`prove`] and [`check`].

use morps_core::channel::{ClaimedSum, Count, KEY_ELEMS, Message, Prover, RoundPair, STATE_ELEMS, Shape, Sink, Verifier};
use morps_core::claim::MatClaim;
use morps_core::mle::{eq_dot, eval_bits, fold_rows};
use morps_core::probe::mark;
use morps_core::sym::{Arith, Claim, Constants, Domain, Leaf, Sinks, Source};
use morps_core::{F128, StreamError, VerifyError};
use morps_field::{LOG_PACKING, PACKING, ZipEq, eq_table};
use morps_sumcheck::fold::{FOLD_SHAPE, FoldScalar, Rider, RiderIn, RiderPair, StrippedStream, rider_step};
use morps_sumcheck::hadamard::{GateRound, prefix_eq, prefix_eq_table};
use morps_sumcheck::matrix::FoldMatrixProver;
use morps_sumcheck::sumcheck::{DensePair, PairSource, pair_sums};
use rayon::prelude::*;

use crate::recursion::consumer::{ScChecking, ScProving};
use crate::wiring::padded::{AppRead, AppRows, AppTerm, Atom, Block, Conjugates, Coord, Plan, RestShape, View, Views, ViewsBits, Widths};
use morps_artifact::leaf::Piece;
use morps_core::claim::DeferredCall;
use morps_core::leaf::Role;

/// **What each of the `P` block's parent scalars is** ([`crate::wiring::padded::PBlock::scalar`]),
/// in call order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    /// `pcs.row_mle`'s output: `U = ũ(ξ)`, which the `ũ` stream and term
    /// prove.
    RowMle,
    /// A vector MLE's output (`level.coeff_mle`'s `p̃`, `level.sent_mle`'s
    /// `x̃`, `docs/zk-pads.md` §11.1): the value at the call's point of the
    /// vector its rows block holds, which a stripped rider proves
    /// ([`ScShape::vectors`]); the index is its [`VectorShape`]'s.
    Vector(u32),
}

/// **A vector MLE's rows block and point** ([`ScShape::vectors`]; the
/// child's [`crate::wiring::padded::Plan::vblocks`]): rows `base .. base +
/// 2^{log_len}` of a child's row index, entry `e` at row `base + e`, read at
/// the point the call reads, one coordinate a block bit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorShape {
    /// The block's first row (aligned to its size).
    pub base: u32,
    /// The block's bits: the point's coordinates.
    pub log_len: u32,
    /// The point, LSB-first, over the point cells or constants.
    pub point: Vec<Coord>,
}

impl VectorShape {
    /// **Its stripped rider's zeroizers** over a stacked row index of `nu`
    /// row bits above `lg_k` child bits, for child `c`: the factor at each
    /// coordinate is `(1 + β, β)` ([`morps_sumcheck::hadamard::Stripped`]) — the
    /// child bits' `β` the bits of `c`, the block bits' the point's
    /// coordinates `point`, the row bits above the block the bits of `base`.
    /// LSB-first.
    pub fn betas<V: Arith>(&self, nu: usize, lg_k: usize, c: usize, point: &[V]) -> Vec<V> {
        let bit = |b: bool| if b { V::one() } else { V::zero() };
        (0..lg_k)
            .map(|t| bit((c >> t) & 1 == 1))
            .chain((0..nu).map(|u| if u < self.log_len as usize { point[u].clone() } else { bit((self.base >> u) & 1 == 1) }))
            .collect()
    }
}

/// The child's row on its column cube and on its transcript:
/// `ũ(ξ) = Σ_c eq(ξ, c)·ū[phys(c)]` over the live columns, `phys` given by
/// pieces, and row element `i` is `SC.Messages`' element `at + i` (the row
/// is a run of whole transcript blocks, eight elements a block, so `at` is
/// eight times its first block; `docs/recursion.md` §3.5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowMap {
    /// `ν_c`: the column cube's variables, `ξ_c`'s coordinates.
    pub nu_c: usize,
    /// **The row's first element on `SC.Messages`' element axis**: `R`'s
    /// `Msg` element, the child's `Msg` cell ([`RestShape`]).
    pub at: u64,
    /// The column map, one piece a run of consecutive columns and
    /// elements.
    pub pieces: Vec<Piece>,
}

/// **One claim the child owes**, as its shape: the object its call reads
/// and its point over the point cells (`docs/recursion.md`
/// §4.2). The value is its `Z` cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Owed {
    /// The object.
    pub call: DeferredCall,
    /// The point, in the call's input order.
    pub point: Vec<Coord>,
}

/// The owed claims that ride this run's own rounds
/// (`docs/recursion.md` §4.3), by index into
/// [`ScShape::owed`]: those on the parent's own `R` ride its rows and its
/// short sumcheck beside the incoming claims on it and land on its one
/// outgoing claim; those on the parent's own `V` ride its rows and continue
/// in the parent's lincheck. The verifier builds their riders from the
/// committed block's cells; the prover hands them in with the incoming
/// claims.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Joins {
    /// Those on `V`'s bit form at the parent's lincheck dims: rows then
    /// columns, the rows past this run's `ν + 2` the constant zero the
    /// lincheck pads a claim row with.
    pub views: Vec<usize>,
    /// Those on `R_bits`, each at its own cubes, rows then columns.
    pub rest: Vec<usize>,
}

/// The owed claims that ride this run, as both sides state them
/// ([`Joins`]): each a tensor claim, `V`'s at its call's rows (at least
/// this run's, the rest zero) and `R`'s at `R`'s cubes, in `joins` order,
/// each riding after the incoming claims on its matrix.
#[derive(Clone, Debug)]
pub struct Joined<V> {
    /// The claims on `V`.
    pub views: Vec<MatClaim<V>>,
    /// The claims on `R`.
    pub rest: Vec<MatClaim<V>>,
}

/// [`Joined`]: `owed` the claims every child's committed block makes, in
/// child order ([`owed_claims`]), which both sides hold — the verifier
/// from the block's cells, the prover from the block it committed.
pub fn joined<V: Clone>(stack: &Stack<'_>, owed: &[Claim<V>], joins: &Joins) -> Joined<V> {
    let rows = |k: usize| stack.owed(k).and_then(|(_, o)| o.call.matrix_dims()).map_or(0, |(r, _)| r);
    Joined {
        views: joins.views.iter().map(|&k| MatClaim::of_claim(&owed[k], rows(k))).collect(),
        rest: joins.rest.iter().map(|&k| MatClaim::of_claim(&owed[k], 2 + stack.nu)).collect(),
    }
}

/// **The shape both sides hold** (`docs/recursion.md` §3.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScShape {
    /// `ν_view`: the row index.
    pub nu: usize,
    /// The constrained rows' cube ([`crate::wiring::padded::RowCounts::constrained_cube`]): the first
    /// rows of the index, each zero (the constrained rows and empty ones to a
    /// power of two).
    pub n_c: u64,
    /// `R`'s columns.
    pub rest: RestShape,
    /// The child's plan: its `Z` and `P` blocks (the `P` block's inputs its
    /// [`morps_core::channel::public_elems`] public elements, its key's, its parameters' and its
    /// state's, which the parent supplies and commits, [`ScPoint::key`],
    /// [`ScPoint::params`], [`ScPoint::state`], `docs/recursion.md` §7.2),
    /// its cell point `α‖ξ` ([`Plan::cell`], whose
    /// `ξ_c` the `ũ` stream reads) and its point cells' sources.
    pub plan: std::sync::Arc<Plan>,
    /// The parent scalars' kinds, in the `P` block's order.
    pub p: Vec<Scalar>,
    /// The claims the child owes, one a `Z` cell.
    pub owed: Vec<Owed>,
    /// The child's row on its column cube.
    pub row: RowMap,
    /// The vector MLEs the child's opening reads (`level.coeff_mle`'s `p̃`,
    /// `level.sent_mle`'s `x̃`, `docs/zk-pads.md` §12.2), in the order
    /// of their [`Scalar::Vector`]s: its contraction is gates of its system
    /// (the padded system's seam), and each vector is a parent scalar
    /// proved by a stripped rider over its rows block on this run's rounds.
    pub vectors: Vec<VectorShape>,
    /// The proof's application's rows (`docs/business-logic.md` §3): more
    /// rows of this run, read off `R` in bit form. `AppRows::default()` without
    /// one.
    pub app: std::sync::Arc<AppRows>,
    /// The application block's first row, past the child verifier's.
    pub app_base: u32,
    /// The children this run verifies, `K` (`docs/recursion.md`
    /// §10.3), all of this shape (one system, one `R`, one row map,
    /// so everything above is a child's). `K` adds the child coordinate: the
    /// committed block is `K` children's blocks stacked ([`Self::stacked_len`]),
    /// and the transcript's tiles carry the child as their top coordinates.
    pub arity: usize,
}

impl ScShape {
    /// **The shape of a padded child**, its [`Plan`], with `R`'s
    /// columns and its row map. Its parent scalars are `pcs.row_mle`'s `U`
    /// and one a vector MLE, in call order.
    ///
    /// # Errors
    ///
    /// If `arity` is not a power of two, the constrained rows' cube fills
    /// the row index, a block does not fit `rest`, the tape does not take
    /// its key and state as its inputs, its parent scalars are not one
    /// `pcs.row_mle` and its vector MLEs, or the row map is not over the
    /// row leaf's cube.
    pub fn of(plan: &std::sync::Arc<Plan>, rest: RestShape, row: RowMap, arity: usize, app: std::sync::Arc<AppRows>) -> Result<Self, String> {
        if !arity.is_power_of_two() {
            return Err(format!("sc: {arity} children, not a power of two"));
        }
        if app.shape.is_none() != rest.app.is_none() {
            return Err("sc: the application's rows and R's blocks do not agree".into());
        }
        let (bases, end) = plan.vblock_bases();
        let (nu, app_base) = (plan.nu_view_with(&app), app.base(end));
        // A row past the constrained cube is what the ties' batch cannot
        // reach: with none, a constant nonzero row value could cancel
        // against it.
        let n_c = plan.rows.constrained_cube() as u64;
        if n_c >= 1u64 << nu {
            return Err(format!("sc: the constrained rows' cube fills the row index of 2^{nu}"));
        }
        rest.check()?;
        if plan.rows.ties as usize > 1usize << rest.lg_tie {
            return Err(format!("sc: {} ties do not fit R's tie block of 2^{}", plan.rows.ties, rest.lg_tie));
        }
        let wd = &plan.widths;
        if wd.msg as usize > 1usize << rest.lg_msg || wd.ch as usize > 1usize << rest.lg_ch {
            return Err(format!("sc: the transcript's blocks ({}, {}) do not fit R's {rest:?}", wd.msg, wd.ch));
        }
        // The inputs a proof's walk reads are its key, its parameters and
        // its state: the parent supplies its own key and parameters and
        // commits the child's state. A child that reads no key has none its
        // rows tie to what it absorbed, and nothing else checks it ran under
        // the parent's (`docs/recursion.md` §7.2). Its count of parameters
        // is the parent's ([`ScPoint::of_block`]).
        let layout = wd.p;
        if !layout.stated() {
            return Err(format!("sc: the child's tape takes {} inputs, not its key and state", layout.inputs));
        }
        // The parent scalars, in call order: `U`, and each vector MLE.
        let (mut p, mut vectors) = (Vec::new(), Vec::new());
        let mut bases = bases.into_iter().zip_eq(plan.vblocks.iter());
        for call in &plan.calls {
            match call.role {
                Role::Parent if call.id == morps_artifact::leaf::ROW_MLE => {
                    if call.outs.len() != 1 || call.point.len() != row.nu_c || p.contains(&Scalar::RowMle) {
                        return Err("sc: pcs.row_mle is not one scalar over the row map's columns, once".into());
                    }
                    p.push(Scalar::RowMle);
                }
                Role::VectorMle => {
                    if call.outs.len() != 1 {
                        return Err(format!("sc: {} is not one scalar", call.id));
                    }
                    let (base, &log_len) = bases.next().ok_or("sc: one rows block a vector MLE")?;
                    p.push(Scalar::Vector(vectors.len() as u32));
                    vectors.push(VectorShape { base, log_len, point: call.point.to_vec() });
                }
                Role::Parent => return Err(format!("sc: the parent scalar {} is none this consumer supplies", call.id)),
                Role::Deferred | Role::LinearMap => {}
            }
        }
        if !p.contains(&Scalar::RowMle) {
            return Err("sc: the child's parent scalars are not ũ(ξ) and its vector MLEs".into());
        }
        // Each deferred call's one output is its `Z` cell, in call order (`padded::plan`).
        let deferred = plan.calls.iter().filter(|c| c.role == Role::Deferred);
        let mut owed: Vec<Owed> = plan.owed.iter().zip_eq_lazy(deferred).map(|(call, c)| Owed { call: call.clone(), point: c.point.to_vec() }).collect();
        if plan.cell.len() < row.nu_c
            || row.nu_c > nu
            || row.pieces.iter().any(|q| q.col + q.len > 1u64 << row.nu_c || row.at + q.elem + q.len > u64::from(wd.msg))
        {
            return Err("sc: the row map is past its column cube, the shared rounds or the child's messages".into());
        }
        // Held for a setup's life, at their lengths.
        p.shrink_to_fit();
        vectors.shrink_to_fit();
        owed.shrink_to_fit();
        let shape = Self { nu, n_c, rest, plan: plan.clone(), p, owed, row, vectors, app, app_base, arity };
        if shape.block_len() > 1usize << rest.lg_f || wd.n_public() as usize > 1usize << rest.lg_g {
            return Err(format!("sc: {} committed and {} public cells do not fit R's 2^{} and 2^{}", shape.block_len(), wd.n_public(), rest.lg_f, rest.lg_g));
        }
        Ok(shape)
    }

    /// **The application's entries in `R`** (`views`): `R`'s placement of
    /// an application's rows inverted at this shape's columns
    /// (`docs/verifier-artifact-format.md` §10.5), each bit-form entry
    /// ([`Views::raw`]) one atom's and each field-form entry of the
    /// application's rows one whole element's
    /// ([`Views::with_raw_folded`]), as `R` holds them. What a setup checks
    /// `R`'s rows by and a prover evaluates a step on
    /// ([`crate::recursion::app::transition_holds`]).
    ///
    /// # Errors
    ///
    /// Bit-form entries with no application; then, an entry by entry, one
    /// of the fourth view, past the application's block, at a column no
    /// atom names, or a field-form entry of the application's rows at a
    /// Frobenius power or not on a tile.
    pub fn app_terms<'v>(&'v self, views: &'v Views) -> Result<impl Iterator<Item = Result<AppTerm, String>> + 'v, String> {
        let live = !self.app.shape.is_none();
        if !live && !views.raw().is_empty() {
            return Err("padded wiring: application rows in R with no application".into());
        }
        let (nu_view, base, len) = (self.nu, self.app_base, 1u32 << self.app.lg_block());
        let mask = (1u64 << nu_view) - 1;
        let raw = views.raw().iter().map(|&(r, c, v)| (u64::from(r), c, v, false));
        let whole = views.entries().filter(move |e| live && ((e.0 as u64) & mask) >= u64::from(base)).map(|(r, c, v)| (r as u64, c as u32, v, true));
        Ok(raw.chain(whole).map(move |(r, c, coef, element)| {
            let view = [View::A, View::B, View::C].get((r >> nu_view) as usize).copied();
            let row = ((r & mask) as u32).checked_sub(base).filter(|&j| j < len);
            let (Some(view), Some(row)) = (view, row) else {
                return Err(format!("padded wiring: R's row {r} is no application row of view A, B or C"));
            };
            let atom = self.rest.atom_of(c)?;
            let read = match (element, atom) {
                (false, _) => AppRead::Atom(atom),
                (true, Atom::Preimage(_) | Atom::Digest(_) | Atom::ChildState(_)) if (c as usize).is_multiple_of(PACKING) => AppRead::Element(atom),
                (true, _) => {
                    return Err(format!(
                        "padded wiring: R's field-form entry at row {r}, column {c}, of the application's rows reads no tile element at power zero"
                    ));
                }
            };
            Ok(AppTerm { view, row, read, coef })
        }))
    }

    /// Whether the landing sends the transition weight `ẽ(r_t)`: an
    /// application of more than one transition.
    fn sends_weight(&self) -> bool {
        self.app.shape.lg_t > 0
    }

    /// The landing's elements.
    fn landing_len(&self) -> usize {
        LANDING + usize::from(self.sends_weight())
    }

    /// The vector MLEs the child's opening reads ([`Self::vectors`]).
    pub fn vectors(&self) -> &[VectorShape] {
        &self.vectors
    }

    /// The committed block's cells (`docs/recursion.md` §3.2):
    /// the child's `Z`, its state, its parent scalars in call order, its
    /// validity flag, and its point cells
    /// (the owed claims' points, then the cell point, [`Plan::points`]), in
    /// `R`'s committed columns' order ([`Widths::field_cell`]): first in the
    /// parent's `z` region.
    pub fn block_len(&self) -> usize {
        self.at(self.plan.widths.p.width())
    }

    /// **The rows a table of the run is stored to** (`docs/recursion.md`
    /// §3.4): every row without an application. With one, the longer of the
    /// rows' two halves' nonzero rows: the child verifier's, below
    /// [`Self::app_base`], and from it the application's slots'
    /// (`docs/business-logic.md` §3.1).
    pub fn live_rows(&self) -> usize {
        let (lg_rows, lg_t) = (self.app.shape.lg_rows, self.app.shape.lg_t);
        if self.app.shape.is_none() { 1 << self.nu } else { (self.plan.vblock_bases().1 as usize).max(1 << (lg_rows + lg_t)) }
    }

    /// `lg K`: the child coordinates ([`Self::arity`]).
    pub fn lg_arity(&self) -> usize {
        self.arity.trailing_zeros() as usize
    }

    /// The children's committed blocks stacked
    /// (`docs/recursion.md` §10.2): child `c`'s
    /// [`Self::block_len`] cells from `c·2^lg_f`, each block padded to its power
    /// of two but the last, so the child is the top coordinate of one block of
    /// `2^(lg_f + lg K)` cells and a claim on it is one tensor at `s ‖ r_c`.
    pub fn stacked_len(&self) -> usize {
        ((self.arity - 1) << self.rest.lg_f) + self.block_len()
    }

    /// **Child `c`'s block** of the stacked cells ([`Self::stacked_len`]).
    pub fn child_block<'v, V>(&self, stacked: &'v [V], c: usize) -> &'v [V] {
        let at = c << self.rest.lg_f;
        &stacked[at..at + self.block_len()]
    }

    /// **The children's blocks stacked** ([`Self::stacked_len`]), each
    /// one [`Self::block_len`] cells, zero between them.
    ///
    /// # Errors
    ///
    /// If there are not [`Self::arity`] blocks of the shape's length.
    pub fn stack<V: Arith>(&self, blocks: &[Vec<V>]) -> Result<Vec<V>, String> {
        if blocks.len() != self.arity || blocks.iter().any(|b| b.len() != self.block_len()) {
            return Err(format!("sc: {} blocks for {} children of {} cells", blocks.len(), self.arity, self.block_len()));
        }
        let mut out = vec![V::zero(); self.stacked_len()];
        for (c, b) in blocks.iter().enumerate() {
            let at = c << self.rest.lg_f;
            out[at..at + b.len()].clone_from_slice(b);
        }
        Ok(out)
    }

    /// Where `P` cell `i`, a committed one, sits in the committed block,
    /// after `Z` ([`Widths::field_cell`]).
    pub(crate) fn at(&self, i: u32) -> usize {
        self.plan.widths.z as usize + (i - self.plan.widths.p.public()) as usize
    }

    /// Where the point cells start in the committed block.
    fn points_at(&self) -> usize {
        self.at(self.plan.widths.p.point(0))
    }

    /// `α‖ξ` off the committed block's cells ([`crate::wiring::padded::Plan::cell`]): the child's cell
    /// point, LSB-first, its first `ν` the row challenges `α` and the rest
    /// the `ũ` stream's `ξ`.
    pub fn cell_of_block<V: Clone>(&self, block: &[V]) -> Vec<V> {
        self.plan.cell.iter().map(|&j| block[self.points_at() + j as usize].clone()).collect()
    }

    /// **The child's challenges `chals`, by index, off its committed block**
    /// `block`: each the point cell that copies it ([`Plan::points`]).
    ///
    /// # Errors
    ///
    /// If a challenge is no point cell's.
    pub fn challenges_of<V: Clone>(&self, block: &[V], chals: &[usize]) -> Result<Vec<V>, String> {
        chals
            .iter()
            .map(|&c| {
                let j = self
                    .plan
                    .points
                    .iter()
                    .position(|s| *s == crate::wiring::padded::Source::Ch(c as u32))
                    .ok_or_else(|| format!("sc: the child's challenge {c} is no point cell of its block"))?;
                Ok(block[self.points_at() + j].clone())
            })
            .collect()
    }

    /// `ν`: the child's row rounds, the part of its cell point before the
    /// column coordinates.
    pub fn nu_rows(&self) -> usize {
        self.plan.cell.len() - self.row.nu_c
    }
}

/// **The groups one run verifies** (`docs/stacked-groups.md` §1): each
/// group's [`ScShape`], its children the stacked children `c + g·K` of one
/// index, the group the top child coordinates. The row index is the widest
/// group's, a narrower group's rows zero above its own; `R`'s columns are
/// the widest group's elements and the group above them, group `g`'s at
/// element `g·2^{n_e}`; each group's committed window is at `g·2^w` of the
/// stacked block ([`Self::lg_window`]). At one group every quantity is its
/// shape's.
#[derive(Clone, Debug)]
pub struct Stack<'s> {
    /// The groups' shapes, in group order.
    pub groups: Vec<&'s ScShape>,
    /// `ν`: the widest group's row bits.
    pub nu: usize,
    /// `lg K`: every group's child coordinates.
    pub lg_k: usize,
    /// `γ`: the group coordinates.
    pub gamma: usize,
    /// `n_e`: the widest group's element coordinates of `R`.
    pub n_e: usize,
}

impl<'s> Stack<'s> {
    /// The run over `groups`.
    ///
    /// # Errors
    ///
    /// No group, groups of unequal arity, several children a group in
    /// blocks of unequal width, an application on a group but the first,
    /// or one whose rows are not the high half of every group's
    /// (`docs/business-logic.md` §5.4, G8).
    pub fn of(groups: impl IntoIterator<Item = &'s ScShape>) -> Result<Self, String> {
        let groups: Vec<&'s ScShape> = groups.into_iter().collect();
        let first = *groups.first().ok_or("sc: no group")?;
        if groups.iter().any(|s| s.arity != first.arity) {
            return Err("sc: groups of unequal arity".into());
        }
        if first.arity > 1 && groups.iter().any(|s| s.rest.lg_f != first.rest.lg_f) {
            return Err("sc: groups of several children in blocks of unequal width".into());
        }
        if groups[1..].iter().any(|s| !s.app.shape.is_none()) {
            return Err("sc: an application on a group other than the first".into());
        }
        if !first.app.shape.is_none() && groups[1..].iter().any(|s| 1usize << s.nu > first.app_base as usize) {
            return Err("sc: a group's rows past the first group's application base".into());
        }
        let max = |f: fn(&ScShape) -> usize| groups.iter().map(|s| f(s)).max().expect("a group");
        let (nu, n_e, gamma) = (max(|s| s.nu), max(|s| s.rest.nu_elems()), morps_core::mle::log2_ceil(groups.len()));
        Ok(Self { nu, lg_k: first.lg_arity(), gamma, n_e, groups })
    }

    /// The children, `K·G`.
    pub fn n_children(&self) -> usize {
        self.groups.len() * self.groups[0].arity
    }

    /// `R`'s columns: the seven bits, the widest group's elements, the group.
    pub fn nu_cols(&self) -> usize {
        LOG_PACKING + self.n_e + self.gamma
    }

    /// `w`: `log₂` of a group's window of the stacked block, the widest
    /// group's stacked block's (`docs/stacked-groups.md` §5).
    pub fn lg_window(&self) -> usize {
        self.groups.iter().map(|s| s.rest.lg_f).max().expect("a group") + self.lg_k
    }

    /// The stacked block's cells: group `g`'s window at `g·2^w`, the last
    /// group's cut at its block.
    pub fn stacked_len(&self) -> usize {
        ((self.groups.len() - 1) << self.lg_window()) + self.groups.last().expect("a group").stacked_len()
    }

    /// Group `g`'s cells of the stacked block `block`.
    pub fn window<'v, V>(&self, block: &'v [V], g: usize) -> &'v [V] {
        let at = g << self.lg_window();
        &block[at..at + self.groups[g].stacked_len()]
    }

    /// The first element of group `g`'s columns of `R`.
    pub fn elem_at(&self, g: usize) -> usize {
        g << self.n_e
    }

    /// Stacked child `k`'s group and its child there.
    pub fn child(&self, k: usize) -> (usize, usize) {
        (k / self.groups[0].arity, k % self.groups[0].arity)
    }

    /// **Owed claim `k`** of the run's list (group by group, child by
    /// child, call by call): its stacked child and its call's shape.
    pub fn owed(&self, k: usize) -> Option<(usize, &'s Owed)> {
        let groups: &[&'s ScShape] = &self.groups;
        let mut k = k;
        for (g, s) in groups.iter().enumerate() {
            let n = s.arity * s.owed.len();
            if k < n {
                return Some((g * s.arity + k / s.owed.len(), &s.owed[k % s.owed.len()]));
            }
            k -= n;
        }
        None
    }
}

/// **A group's four tile values** at the short sumcheck's landing, in
/// wire order.
#[derive(Clone, Debug)]
pub struct GroupTiles<V> {
    /// `SC.Messages`' value at the group's `s`.
    pub t_msg: V,
    /// `SC.Challenges`' value at the group's `s`.
    pub t_ch: V,
    /// The group's committed block's extension at its `s`.
    pub phi: V,
    /// The accumulator pair's value at its point (`link_point`).
    pub t_link: V,
}

impl<V: Clone> GroupTiles<V> {
    /// In wire order.
    fn values(&self) -> [V; 4] {
        [self.t_msg.clone(), self.t_ch.clone(), self.phi.clone(), self.t_link.clone()]
    }
}

/// **`ẑ(s, s_g)` of the stacked columns** (`docs/stacked-groups.md` §4):
/// `Σ_g eq(s_g, g)·eq(r_g, g)·ẑ_g(s)`, each group's [`short_value`] at its
/// own elements of `s`, zero above them, its tie block at `eq(τ_g, g)`;
/// `[e_tau_g, e_r_g]` the two eq tables over the group coordinates. At one
/// group it is the group's own `ẑ`.
pub fn stacked_value<V: Arith>(stack: &Stack<'_>, land: &ShortLanding<V>, publics: &[Vec<V>], tau_ties: &[Vec<V>], [e_tau_g, e_r_g]: [&[V]; 2]) -> V {
    let (su, se) = land.s.split_at(LOG_PACKING);
    let e_sg = morps_core::mle::eq_table_in(&se[stack.n_e..]);
    let parts = stack.groups.iter().enumerate().map(|(g, shape)| {
        let n = shape.rest.nu_elems();
        let s: Vec<V> = su.iter().chain(&se[..n]).cloned().collect();
        let tie = (e_tau_g.len() > 1).then(|| &e_tau_g[g]);
        let z = short_value(&shape.rest, &s, &land.tiles[g], &land.app_t, &publics[g], &tau_ties[g], tie);
        let z = if n == stack.n_e { z } else { z.mul(&at_zero(&se[n..stack.n_e])) };
        by_group(&by_group(&z, &e_sg, g), e_r_g, g)
    });
    sum(parts)
}

/// **The `ũ` terms' weight at the short sumcheck's landing** `s`, before
/// `η`: `Σ_g eq(s_g, g)·w_{u,g}(s)`, each group's [`u_weight`] over the
/// widest group's elements of `s` at its stream's landing `a[g]`
/// (`docs/stacked-groups.md` §4). At one group it is the group's.
pub fn u_weights<V: Arith>(k: Constants<V>, stack: &Stack<'_>, s: &[V], a: &[&[V]]) -> V {
    let (low, s_g) = s.split_at(LOG_PACKING + stack.n_e);
    let e_sg = morps_core::mle::eq_table_in(s_g);
    sum(stack.groups.iter().zip_eq(a).enumerate().map(|(g, (shape, a))| by_group(&u_weight(k, &shape.row, shape.rest.lg_msg, low, a), &e_sg, g)))
}

/// **What the run reads of the child**: the committed block's values
/// ([`ScShape::block_len`]), the cell point it reads off the query
/// consumer and the parent's public input. In a parent the block is the
/// child's challenges, its parent scalars and its deferred outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScPoint<V> {
    /// `U = ũ(ξ)`, the sum the `ũ` stream starts from.
    pub u: V,
    /// The child's vector MLEs' values ([`Scalar::Vector`]), each the sum
    /// its stripped rider starts from.
    pub vectors: Vec<V>,
    /// The child's deferred outputs, its `Z` block.
    pub z: Vec<V>,
    /// The owed claims' point cells ([`Plan::points`]): the child's
    /// challenges its deferred calls read.
    pub points: Vec<V>,
    /// `α‖ξ`: the child's round points, the committed grid's cell point,
    /// LSB-first: point cells of the committed block ([`crate::wiring::padded::Plan::cell`]).
    pub cell: Vec<V>,
    /// The parent's verifier key ([`morps_core::channel::Verifier::key`]),
    /// what the child's transcript must have absorbed. Public.
    pub key: [V; KEY_ELEMS],
    /// The parent's network parameters
    /// ([`morps_core::channel::Verifier::params`]), what the child's
    /// transcript must have absorbed after the key. Public.
    pub params: Vec<V>,
    /// The child's public state, committed in its block and tied to what its
    /// transcript absorbed (`docs/business-logic.md` §2.2).
    pub state: [V; STATE_ELEMS],
    /// The child's validity flag: zero for a dummy, whose decided rows are
    /// off and whose state is zero (`docs/recursion.md` §8). Committed.
    pub live: V,
    /// The parent's own state ([`morps_core::channel::Verifier::state`]).
    /// Public.
    pub own: [V; STATE_ELEMS],
}

impl<V: Arith> ScPoint<V> {
    /// **The committed block, in its order** ([`ScShape::block_len`]).
    pub fn block(&self, shape: &ScShape) -> Vec<V> {
        self.z
            .iter()
            .chain(&self.state)
            .cloned()
            .chain(shape.p.iter().map(|s| match s {
                Scalar::RowMle => self.u.clone(),
                Scalar::Vector(i) => self.vectors[*i as usize].clone(),
            }))
            .chain(std::iter::once(self.live.clone()))
            .chain(self.points.iter().cloned())
            .collect()
    }

    /// **The point from the committed block's cells** `block` and the
    /// parent's public input `public`, its walk's reads: its key, its
    /// parameters and its own state ([`public_values`]).
    ///
    /// # Errors
    ///
    /// If `public` is not as many elements as the child's tape reads inputs
    /// (`docs/network-parameters.md` §3.1), or the shape has no `U` or a
    /// vector MLE no scalar.
    pub fn of_block(shape: &ScShape, block: &[V], public: &[V]) -> Result<Self, String> {
        let wp = &shape.plan.widths.p;
        if public.len() != wp.inputs as usize {
            return Err(format!("sc: the parent's public input is {} elements, the child's tape reads {}", public.len(), wp.inputs));
        }
        let (key, rest) = public.split_at(KEY_ELEMS);
        let (params, own) = rest.split_at(rest.len() - STATE_ELEMS);
        let pair = |v: &[V]| -> [V; 2] { [v[0].clone(), v[1].clone()] };
        let scalar = |k: Scalar| shape.p.iter().position(|s| *s == k).map(|i| block[shape.at(shape.plan.widths.p.scalar(i as u32))].clone());
        let points = &block[shape.points_at()..];
        let n_vec = shape.vectors().len() as u32;
        Ok(Self {
            u: scalar(Scalar::RowMle).ok_or("sc: a child with no U")?,
            vectors: (0..n_vec).map(|i| scalar(Scalar::Vector(i)).ok_or("sc: a vector MLE with no scalar")).collect::<Result<_, _>>()?,
            z: block[..shape.plan.widths.z as usize].to_vec(),
            points: points.to_vec(),
            cell: shape.cell_of_block(block),
            key: pair(key),
            params: params.to_vec(),
            state: std::array::from_fn(|i| block[shape.at(wp.public() + i as u32)].clone()),
            live: block[shape.at(wp.flag())].clone(),
            own: pair(own),
        })
    }
}

/// What the prover reads besides the child's system: the transcript's
/// tiles as `HashTables::bits` leaves them, bit `u` of element `e` at
/// `128·e + u`.
#[derive(Clone, Copy)]
pub struct ScTables<'a> {
    /// `SC.Messages`, `2^(7 + lg_msg)` bits.
    pub msg: &'a [u64],
    /// `SC.Challenges`, `2^(7 + lg_ch)` bits.
    pub ch: &'a [u64],
    /// `SC.Accs` and `SC.Digests`, `2^(8 + lg_msg − 3)` bits each: lanes
    /// 0–3 of each block that opens a call, and of the block before it
    /// (`docs/hash-layout.md` §7).
    pub link: [&'a [u64]; 2],
    /// `App.Preimages`, `App.Digests` and `App.ChildState`, the last each
    /// group's tile in slot order; empty without an application.
    pub app: [&'a [u64]; 3],
}

impl ScTables<'_> {
    /// Local bit `i` of a tile.
    fn bit(words: &[u64], i: usize) -> bool {
        (words[i >> 6] >> (i & 63)) & 1 == 1
    }

    /// The value of `R`'s bit-form column `col` in an application's top
    /// half, or `None` below it.
    fn app_bit(&self, rest: &RestShape, col: usize) -> Option<F128> {
        let a = rest.app?;
        let at = col.checked_sub((rest.app_at() as usize) << LOG_PACKING)?;
        let (p, d) = (PACKING << a.lg_pre, PACKING << a.lg_dig);
        let bit = if at < p {
            Self::bit(self.app[0], at)
        } else if at < p + d {
            Self::bit(self.app[1], at - p)
        } else {
            Self::bit(self.app[2], at - p - d)
        };
        Some(if bit { F128::ONE } else { F128::ZERO })
    }

    /// `R`'s elements `elems` ([`Widths::elements`]) with the application's
    /// tiles' in its top half, each its bits packed (`β_u = x^u`): what a
    /// field-form entry there reads ([`Views::with_raw_folded`]). Unchanged without
    /// an application.
    fn with_app(&self, rest: &RestShape, mut elems: Vec<F128>) -> Vec<F128> {
        if let Some(a) = rest.app {
            let at = rest.app_at() as usize;
            let n = (1usize << a.lg_pre) + (1usize << a.lg_dig) + (1usize << a.lg_child);
            for (e, x) in elems[at..at + n].iter_mut().enumerate() {
                *x = F128::from_u128(self.app_word(rest, at + e).expect("an element of the application's top half"));
            }
        }
        elems
    }

    /// Element `e`'s bits of the application's top half, as `bits` reads a
    /// tile's element.
    fn app_word(&self, rest: &RestShape, e: usize) -> Option<u128> {
        let a = rest.app?;
        let at = e.checked_sub(rest.app_at() as usize)?;
        let (p, d) = (1usize << a.lg_pre, 1usize << a.lg_dig);
        let (t, i) = if at < p {
            (self.app[0], at)
        } else if at < p + d {
            (self.app[1], at - p)
        } else {
            (self.app[2], at - p - d)
        };
        Some(t.get(2 * i).map_or(0, |&l| u128::from(l) | (u128::from(t[2 * i + 1]) << 64)))
    }
}

/// **The children as the prover reads them**: the layout of their `z`
/// ([`Plan::widths`]), their witnesses `z` ([`ScShape::arity`] of them),
/// their views `views` (`V`) and their rest matrix `rest` (`R`) over the
/// shape's columns, as their SC file holds them. The views' values are read
/// off these.
#[derive(Clone, Copy)]
pub struct ScChildren<'a> {
    /// The layout of the children's `z`.
    pub widths: &'a Widths,
    /// Each child's witness.
    pub z: &'a [&'a [F128]],
    /// `V`: the views' `Aux` block, the group's.
    pub views: &'a Views,
}

/// **The riders of the run that go in pairs** (`docs/recursion.md` §3.7),
/// over the views' riders then `R`'s row halves: a joined claim on `R`
/// with the first unpaired joined claim on `V` of the same child at the
/// same row point, coordinate for coordinate as the shape names them
/// ([`Owed::point`]). A child's two claims are at its own landing, so at
/// `S` every joined claim on `R` pairs.
pub fn row_pairs(stack: &Stack<'_>, joins: &Joins, views_in: usize, rest_in: usize) -> Vec<RiderPair> {
    let n_host = stack.nu + VIEW_ROUNDS;
    let rows = |k: usize| stack.owed(k).map(|(c, o)| (c, o.point.get(..n_host)));
    let n_views = views_in + joins.views.len();
    let mut taken = vec![false; joins.views.len()];
    let mut pairs = Vec::new();
    for (ri, &kr) in joins.rest.iter().enumerate() {
        let at = rows(kr);
        let free = (0..joins.views.len()).find(|&vi| !taken[vi] && at.is_some_and(|a| a.1.is_some()) && rows(joins.views[vi]) == at);
        if let Some(vi) = free {
            taken[vi] = true;
            pairs.push(RiderPair { first: views_in + vi, second: n_views + rest_in + ri });
        }
    }
    pairs
}

/// The weight every pair of [`row_pairs`] runs at: `τ`'s first row
/// coordinate, squeezed after every paired claim was committed.
fn pair_weight<V: Clone>(tau_j: &[V]) -> V {
    tau_j[0].clone()
}

/// **What the run leaves** (`docs/recursion.md` §3.7).
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "the SC run's claims: discharge them or hand them on"]
pub struct ScClaims<V> {
    /// The landing point `r`, LSB-first over the views' row cube.
    pub at: Vec<V>,
    /// One row of `V`, the stacked views' `Aux` block: the row point `r ‖ v*`,
    /// LSB-first over `V`'s rows (then `r_c` over several children, a row of
    /// the children's `V` on a block diagonal, `morps_sumcheck::matrix::Stacked`), and the
    /// value `Σ_v eq(v*, v)·(view_v(r) − rest_v(r))`, the children's folded at
    /// `r_c`. A level's lincheck takes it through `V·(I⊗Φ)`.
    pub views: Claim<V>,
    /// The riders' values at `r ‖ v*`, in order (the incoming claims on `V`,
    /// then the owed ones that joined them, [`Joins`]); each column half
    /// continues in the lincheck.
    pub riders: Vec<V>,
    /// One point of `R_bits`: `(r ‖ v*) ‖ s`, valued by the leaf; the incoming
    /// claims on `R` rode to this point and were checked against it, so it is
    /// the one claim on `R` the run leaves.
    pub rest: Claim<V>,
    /// Each group's `SC.Messages` at `s_u ‖ s_e[..lg_msg]`, over its bits.
    pub msg: Vec<Claim<V>>,
    /// Each group's `SC.Challenges` at `s_u ‖ s_e[..lg_ch]`, over its bits.
    pub ch: Vec<Claim<V>>,
    /// Each group's `SC.Accs` and `SC.Digests` at `s_u ‖ s_e[0] ‖
    /// s_e[3..lg_msg]`, over their bits: one point and one value, a claim on
    /// each (`docs/recursion.md` §3.5).
    pub link: Vec<Claim<V>>,
    /// `App.Preimages`, `App.Digests` and each group's `App.ChildState` at
    /// the short sumcheck's landing, over their bits; empty without an
    /// application.
    pub app: Vec<Claim<V>>,
    /// Each group's committed block at the short sumcheck's landing: its
    /// extension at the landing's `lg_f` low element coordinates over the
    /// block's cells (padded to `2^lg_f`) and the child's, the value sent;
    /// the parent's opening proves each as one tensor on its window
    /// (`docs/recursion.md` §3.6), a sent element each.
    pub block: Vec<Claim<V>>,
    /// The claims the children owe, one a `Z` cell ([`ScShape::owed`]), child
    /// by child: the point over the child's point cells, the value its `Z`
    /// cell. A committed-point claim each, accumulated by the parent
    /// (`docs/recursion.md` §4.2).
    pub owed: Vec<Claim<V>>,
    /// What the run read of each child: its committed block, its cell
    /// point and the public input.
    pub points: Vec<ScPoint<V>>,
}

impl<V> morps_core::claim::MapVal for ScPoint<V> {
    type V = V;
    type Out<W> = ScPoint<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<ScPoint<W>, E> {
        let mut all = |vs: &[V]| vs.iter().map(&mut *f).collect::<Result<Vec<W>, E>>();
        let (z, points, cell, vectors) = (all(&self.z)?, all(&self.points)?, all(&self.cell)?, all(&self.vectors)?);
        let (key, params, state, own) = (all(&self.key)?, all(&self.params)?, all(&self.state)?, all(&self.own)?);
        let fixed = |v: Vec<W>| -> [W; 2] { v.try_into().unwrap_or_else(|_| unreachable!("two elements")) };
        Ok(ScPoint { u: f(&self.u)?, vectors, z, points, cell, key: fixed(key), params, state: fixed(state), live: f(&self.live)?, own: fixed(own) })
    }
}

impl<V> morps_core::claim::MapVal for ScClaims<V> {
    type V = V;
    type Out<W> = ScClaims<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<ScClaims<W>, E> {
        Ok(ScClaims {
            at: self.at.iter().map(&mut *f).collect::<Result<_, E>>()?,
            views: self.views.try_map(f)?,
            riders: self.riders.iter().map(&mut *f).collect::<Result<_, E>>()?,
            rest: self.rest.try_map(f)?,
            msg: self.msg.try_map(f)?,
            ch: self.ch.try_map(f)?,
            link: self.link.try_map(f)?,
            app: self.app.try_map(f)?,
            block: self.block.try_map(f)?,
            owed: self.owed.try_map(f)?,
            points: self.points.try_map(f)?,
        })
    }
}

const PAIR: Shape = Shape::new(&[(RoundPair::KIND, Count::Fixed(1))]);
/// A Hadamard round's stripped riders, a direct child's vector MLEs': one
/// `(c₁, c₂)` each.
const VEC_PAIRS: Shape = Shape::new(&[(RoundPair::KIND, Count::Var)]);
const ROUND: Shape = Shape::new(&[(GateRound::KIND, Count::Fixed(1))]);
/// The landing's elements ([`ScLanding`]).
const LANDING: usize = 8;

/// **What the landing sends**, in wire order: the views `A, B, C` at
/// `(r, r_c)`, `P = A·B`, then the other blocks' shares of `A`, `B`, `C`
/// and the ties' view — `C`'s among them, since a vector's rows read the
/// other blocks in `C`. [`Self::send`] and [`Self::read`] are the only code
/// that knows the order.
struct ScLanding<V> {
    views: [V; 3],
    p: V,
    shares: [V; 4],
    /// The transition weight `ẽ(r_t)`, when the application has more than
    /// one transition.
    weight: Option<V>,
}

impl ScLanding<F128> {
    fn send<S: Sinks>(&self, p: &mut Prover<S>) {
        p.run_phase(LAND, LANDING + usize::from(self.weight.is_some()), |s| {
            for &x in self.views.iter().chain([&self.p]).chain(&self.shares).chain(&self.weight) {
                s.message(ClaimedSum::new([x]));
            }
        });
    }
}

impl<V: Arith> ScLanding<V> {
    fn read<S: Source<Val = V>>(src: &mut S, weight: bool) -> Result<Self, StreamError> {
        let mut x = || src.scalar::<ClaimedSum>();
        let (views, p, shares) = ([x()?, x()?, x()?], x()?, [x()?, x()?, x()?, x()?]);
        Ok(Self { views, p, shares, weight: if weight { Some(x()?) } else { None } })
    }
}

/// The landing's phase: [`LANDING`] claimed sums, its count the phase's
/// variable.
const LAND: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Var)]);
/// The two tiles' values, the committed block's and the accumulator's at
/// the short sumcheck's landing.
const TILE_VALUES: usize = 4;
const TILES: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Fixed(TILE_VALUES))]);
/// The same with an application's three tiles, group 0's.
const APP_TILES: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Fixed(TILE_VALUES + 3))]);
/// A later group's, with its `App.ChildState` (`docs/business-logic.md` §5.4).
const STATE_TILES: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Fixed(TILE_VALUES + 1))]);

/// A group's tiles' phase, `app` of the application's values in it.
fn tiles_phase(app: usize) -> Shape {
    match app {
        0 => TILES,
        1 => STATE_TILES,
        _ => APP_TILES,
    }
}

/// **Group `g`'s application values** in the landing's (`App.Preimages`,
/// `App.Digests`, then each group's `App.ChildState`), sent in its tiles'
/// phase: group 0's first three, a later group's own state; none without
/// an application.
fn app_values(app: bool, g: usize) -> std::ops::Range<usize> {
    match (app, g) {
        (false, _) => 0..0,
        (true, 0) => 0..3,
        _ => 2 + g..3 + g,
    }
}
/// The two view rounds: `V`'s rows past the gate index.
const VIEW_ROUNDS: usize = 2;

/// The order the view-hosting rounds bind `V`'s and `R`'s rows in: the
/// shared rounds the gate index top bit first, then the two view rounds the
/// view bits (a host order, [`morps_core::claim::coords_in_host_order`]).
pub fn host_order(nu: usize) -> Vec<usize> {
    (0..nu).rev().chain([nu, nu + 1]).collect()
}

/// **The order the short sumcheck binds `R`'s columns in**: the seven bit
/// coordinates top first, then the element coordinates top first.
pub fn short_order(nu_cols: usize) -> Vec<usize> {
    (0..LOG_PACKING).rev().chain((LOG_PACKING..nu_cols).rev()).collect()
}

/// `eq(v*, v)` over the two view bits, LSB-first, `v` in
/// [`View`] order.
pub fn view_weights<V: Arith>(v: &[V]) -> [V; 4] {
    morps_core::mle::eq_table_in(&v[..2]).try_into().unwrap_or_else(|_| unreachable!("two view bits"))
}

/// The ties' points, one a group: its `lg_tie` prefix of `τ_tie`, the
/// widest group's coordinates, which `squeeze(n)` draws. The ties batch as
/// `Σ_t eq(τ_tie, t)·e_t` (`docs/recursion.md` §2.5), multilinear in
/// `τ_tie` and zero only when every tie is: error `lg_tie/|F|`.
pub fn tie_points<V: Clone>(groups: &[&ScShape], squeeze: impl FnOnce(usize) -> Vec<V>) -> Vec<Vec<V>> {
    let tau = squeeze(groups.iter().map(|s| s.rest.lg_tie).max().unwrap_or(0));
    groups.iter().map(|s| tau[..s.rest.lg_tie].to_vec()).collect()
}

/// Rows `start .. start + len`'s part of a stacked matrix's sparse shares,
/// `(row, share)` by increasing row.
fn rows_part(shares: &[(u32, F128)], start: usize, len: usize) -> &[(u32, F128)] {
    let at = |row: usize| shares.partition_point(|e| (e.0 as usize) < row);
    &shares[at(start)..at(start + len)]
}

/// Elements a task in the short sumcheck's element weight table.
const ROUND_CHUNK: usize = 1 << 12;

/// `Π_i (1 + x_i)`: `eq(x, 0)`.
fn at_zero<V: Arith>(x: &[V]) -> V {
    x.iter().fold(V::one(), |a, x| a.mul(&V::one().add(x)))
}

/// The public block's values in `R`'s public order: the one, the parent's
/// key and parameters ([`Widths::field_cell`]), then the proof's own state.
pub fn public_values<V: Arith>(point: &ScPoint<V>) -> Vec<V> {
    std::iter::once(V::one()).chain(point.key.iter().cloned()).chain(point.params.iter().cloned()).chain(point.own.iter().cloned()).collect()
}

/// **The owed claims** of a committed block ([`ScClaims::owed`]): each point read off
/// the point cells, each value its `Z` cell.
#[must_use = "the owed claims: hand them on"]
pub fn owed_claims<V: Arith>(k: Constants<V>, shape: &ScShape, point: &ScPoint<V>) -> Vec<Claim<V>> {
    shape
        .owed
        .iter()
        .zip_eq(&point.z)
        .map(|(o, z)| Claim {
            point: o
                .point
                .iter()
                .map(|c| match *c {
                    Coord::Const(x) => k.constant(x),
                    Coord::Cell(j) => point.points[j as usize].clone(),
                })
                .collect(),
            eval: z.clone(),
        })
        .collect()
}

/// **The short sumcheck's landing** (`docs/recursion.md` §3.5), as both
/// sides hold it once the tiles are sent.
#[derive(Clone, Debug)]
pub struct ShortLanding<V> {
    /// The landing `s = s_u ‖ s_e`.
    pub s: Vec<V>,
    /// `R̃_bits(row, s)`.
    pub r_val: V,
    /// Each group's tiles' values ([`GroupTiles`]).
    pub tiles: Vec<GroupTiles<V>>,
    /// The application's tiles' values, `App.Preimages`, `App.Digests` and
    /// each group's `App.ChildState`, or none.
    pub app_t: Vec<V>,
}

/// `ẑ(s)` (`docs/recursion.md` §3.5): the short
/// sumcheck's vector at its landing `s = s_u ‖ s_e` ([`ShortLanding`]), from
/// the two tiles' values there, the committed block's extension there `phi`,
/// and the public block's values. Each block is an aligned sub-cube of `R`'s
/// elements ([`RestShape`]), so its share is its indicator's extension
/// times its own value (a field block's value sits at bit zero, its
/// indicator carrying `eq(s_u, 0)`). The committed block is not contracted
/// here: `phi` is the claim on its cells that the parent's opening proves
/// ([`ScClaims::block`]). The tie block's extension is `eq(τ_tie, s)`.
///
/// # Panics
///
/// If `public` is longer than the public block (`2^lg_g` values) or
/// `tau_tie` is not `lg_tie` coordinates. Both are fixed by the shape, not
/// read from a proof: `public` is [`ScShape`]'s `1 + inputs + 1` values,
/// which [`ScShape::of`] refuses past `2^lg_g` with an `Err`, and `τ_tie` is
/// [`tie_points`]' prefix.
pub fn short_value<V: Arith>(rest: &RestShape, s: &[V], t: &GroupTiles<V>, app_t: &[V], public: &[V], tau_tie: &[V], tie: Option<&V>) -> V {
    let GroupTiles { t_msg, t_ch, phi, .. } = t;
    let (su, se) = s.split_at(LOG_PACKING);
    let (a, b, f, g) = (rest.lg_msg, rest.lg_ch, rest.lg_f, rest.lg_g);
    let msg = V::one().add(&se[a]);
    let ch = se[a].mul(&at_zero(&se[b..a]));
    let rest_hi = se[a].mul(&se[b]).mul(&at_zero(su));
    let clear = |from: usize, set: &[usize]| -> V {
        at_zero(&se[from..a].iter().enumerate().filter(|(i, _)| !set.contains(&(from + i))).map(|(_, x)| x.clone()).collect::<Vec<_>>())
    };
    let fsel = rest_hi.mul(&clear(f, &[b]));
    let gsel = rest_hi.mul(&se[f]).mul(&clear(g, &[b, f]));
    let eg = morps_core::mle::eq_table_in(&se[..g]);
    // The public block's values past `public.len()` are zero.
    debug_assert!(public.len() <= eg.len(), "sc: {} public values past the public block's 2^{g}", public.len());
    let gval = public.iter().zip_eq(&eg[..public.len()]).fold(V::zero(), |acc, (x, e)| acc.add(&e.mul(x)));
    // The tie block: the bits above its size are its offset's, and its
    // value is `eq(τ_tie, ·)`, in closed form.
    let (t, at) = (rest.lg_tie, u64::from(rest.tie_at()));
    let tsel = (t..=a).fold(at_zero(su), |acc, i| acc.mul(&if (at >> i) & 1 == 1 { se[i].clone() } else { V::one().add(&se[i]) }));
    let tval = tau_tie.iter().zip_eq(&se[..t]).fold(V::one(), |acc, (x, y)| acc.mul(&V::one().add(x).add(y)));
    let tval = tie.map_or_else(|| tval.clone(), |e| tval.mul(e));
    let low = msg.mul(t_msg).add(&ch.mul(t_ch)).add(&fsel.mul(phi)).add(&gsel.mul(&gval)).add(&tsel.mul(&tval));
    let Some(ab) = rest.app else { return low };
    // The application's half: three tiles' indicators under its top bit.
    let top = rest.nu_elems() - 1;
    let (p, d, c) = (ab.lg_pre, ab.lg_dig, ab.lg_child);
    let above = at_zero(&se[p + 1..top]);
    let pre = V::one().add(&se[p]).mul(&above);
    let dig = se[p].mul(&at_zero(&se[d..p])).mul(&above);
    let child = se[p].mul(&se[d]).mul(&at_zero(&se[c..d])).mul(&at_zero(&se[d + 1..p])).mul(&above);
    // The child-state block: each group's tile, in slot order, under the
    // block's top coordinates (`docs/business-logic.md` §5.4), its
    // pairs folded `a + s·(a + b)`.
    let states = app_t[2..].to_vec();
    let lg_tile = c - morps_core::mle::log2_ceil(states.len());
    let states = se[lg_tile..c]
        .iter()
        .fold(states, |t, x| t.chunks(2).map(|q| q.get(1).map_or_else(|| q[0].add(&q[0].mul(x)), |b| q[0].add(&x.mul(&q[0].add(b))))).collect());
    let app = pre.mul(&app_t[0]).add(&dig.mul(&app_t[1])).add(&child.mul(&states[0]));
    V::one().add(&se[top]).mul(&low).add(&se[top].mul(&app))
}

/// `Φ̃₀(s_u)`: row 0 of the Frobenius-encode matrix at the bit coordinates,
/// `Σ_u eq(s_u, u)·x^u`, the weight reading an element off its bits
/// ([`morps_sumcheck::matrix::frobenius_encode`]), as `R_bits` reads a cell's power 0.
/// A tensor, `Π_{t<7}(1 + s_t·(1 + x^{2^t}))`: six products.
pub fn element_weight<V: Arith>(k: Constants<V>, su: &[V]) -> V {
    su.iter().enumerate().fold(V::one(), |acc, (t, s)| {
        let c = k.constant(F128::ONE + morps_cart::builtin::packing_basis(1 << t));
        acc.mul(&V::one().add(&s.mul(&c)))
    })
}

/// `eq(x_{≥from}, v)` over the coordinates of `x` from `from` up, memoized
/// by `(from, v)` and built from the top down (blocks that agree above a
/// bit share every product above it); zero when `v` does not fit.
struct Suffix<'a, V> {
    x: &'a [V],
    memo: std::collections::HashMap<(usize, u64), V>,
}

impl<'a, V: Arith> Suffix<'a, V> {
    fn new(x: &'a [V]) -> Self {
        Self { x, memo: std::collections::HashMap::new() }
    }

    fn at(&mut self, from: usize, v: u64) -> V {
        if from == self.x.len() {
            return if v == 0 { V::one() } else { V::zero() };
        }
        if let Some(y) = self.memo.get(&(from, v)) {
            return y.clone();
        }
        let above = self.at(from + 1, v >> 1);
        let x = &self.x[from];
        let y = if v & 1 == 1 { above.mul(x) } else { above.mul(&V::one().add(x)) };
        self.memo.insert((from, v), y.clone());
        y
    }
}

/// **`w̃_a(e)`**: the `ũ` term's weight on `SC.Messages`' elements at `e`,
/// `Σ_{live c} eq(a, c)·eq(e, at + phys(c))` — the child's row at the
/// `ũ` stream's landing `a`, read where the transcript holds it
/// ([`RowMap`], `docs/recursion.md` §3.5).
///
/// Each piece splits into dyadic blocks aligned in its **columns**: a
/// block of `2^k` columns from `C` is `eq(a_{≥k}, C/2^k)` times the
/// shifted tensor `Σ_{i<2^k} eq(a_{<k}, i)·eq(e, E + i)`, `E` the block's
/// first element, which need not be aligned — the row starts wherever its
/// transcript block does. The shifted tensor is a carry chain over bits
/// `t < k`: `A_c`, the weight of the low bits with carry `c` into bit
/// `t`, steps by
///
/// ```text
/// E_t = 0:  A₀ ← A₀·eq(a_t, e_t) + A₁·(1+a_t)·e_t,   A₁ ← A₁·a_t·(1+e_t)
/// E_t = 1:  A₀ ← A₀·(1+a_t)·e_t,   A₁ ← A₀·a_t·(1+e_t) + A₁·eq(a_t, e_t)
/// ```
///
/// — one product `a_t·e_t` and three more a bit, one while no carry is
/// possible — and ends in `A₀·eq(e_{≥k}, E/2^k) + A₁·eq(e_{≥k}, E/2^k + 1)`.
/// Both sides' high parts are suffix products, memoized and shared across the
/// blocks; on an aligned row the chain is the plain tensor
/// `eq(a_{<k}, e_{<k})`. Every coordinate is public: products of two of
/// them are the parent's gates, never a committed cell's.
pub fn row_weight<V: Arith>(map: &RowMap, a: &[V], e: &[V]) -> V {
    let (mut hi_a, mut hi_e) = (Suffix::new(a), Suffix::new(e));
    let mut out = V::zero();
    for q in &map.pieces {
        let mut i = 0u64;
        while i < q.len {
            let c = q.col + i;
            let mut k = 0usize;
            while (c >> k) & 1 == 0 && i + (2u64 << k) <= q.len && k < a.len().min(e.len()) {
                k += 1;
            }
            let first = map.at + q.elem + i;
            // The carry chain over the block's bits; `a1` is `None` while
            // no carry can reach the bit.
            let mut a0 = V::one();
            let mut a1: Option<V> = None;
            for t in 0..k {
                let (x, y) = (&a[t], &e[t]);
                let same = V::one().add(x).add(y);
                let odd = (first >> t) & 1 == 1;
                if !odd && a1.is_none() {
                    a0 = a0.mul(&same);
                    continue;
                }
                let xy = x.mul(y);
                let (up, down) = (y.add(&xy), x.add(&xy));
                (a0, a1) = match (odd, a1) {
                    (false, Some(b)) => (a0.mul(&same).add(&b.mul(&up)), Some(b.mul(&down))),
                    (true, None) => (a0.mul(&up), Some(a0.mul(&down))),
                    (true, Some(b)) => (a0.mul(&up), Some(a0.mul(&down).add(&b.mul(&same)))),
                    (false, None) => unreachable!("handled above"),
                };
            }
            let hi = first >> k;
            let mut block = a0.mul(&hi_e.at(k, hi));
            if let Some(b) = a1 {
                block = block.add(&b.mul(&hi_e.at(k, hi + 1)));
            }
            out = out.add(&hi_a.at(k, c >> k).mul(&block));
            i += 1u64 << k;
        }
    }
    out
}

/// **The `ũ` term's weight at the short sumcheck's landing** `s = s_u ‖
/// s_e`, before `η`: `Φ̃₀(s_u)·(1 + s_e[lg_msg])·w̃_a(s_e[..lg_msg])` — the
/// packing weight, `Msg`'s indicator on `R`'s elements ([`RestShape`]),
/// and the row's weight ([`element_weight`], [`row_weight`]).
pub fn u_weight<V: Arith>(k: Constants<V>, row: &RowMap, lg_msg: usize, s: &[V], a: &[V]) -> V {
    let (su, se) = s.split_at(LOG_PACKING);
    let outside = se[lg_msg..].iter().fold(element_weight(k, su), |acc, x| acc.mul(&V::one().add(x)));
    outside.mul(&row_weight(row, a, &se[..lg_msg]))
}

/// `x` times group `g`'s factor of `f`, one a group: `x` itself at one
/// group, where there is no group coordinate (`docs/stacked-groups.md` §2).
fn by_group<V: Arith>(x: &V, f: &[V], g: usize) -> V {
    if f.len() == 1 { x.clone() } else { x.mul(&f[g]) }
}

/// The terms added, the first itself: one group's term is the run's.
fn sum<V: Arith>(terms: impl Iterator<Item = V>) -> V {
    terms.reduce(|a, b| a.add(&b)).expect("a group")
}

/// `eq(τ_g, g)·eq(r_g, g)` a group, over the group coordinates `tau_g` and
/// `r_g` (`docs/stacked-groups.md` §2): what weighs a group's constrained
/// rows at the landing. `[1]` at one group.
fn group_weights<V: Arith>(tau_g: &[V], r_g: &[V], n: usize) -> Vec<V> {
    if tau_g.is_empty() {
        return vec![V::one()];
    }
    let (t, r) = (morps_core::mle::eq_table_in(tau_g), morps_core::mle::eq_table_in(r_g));
    t.iter().zip_eq(&r).take(n).map(|(a, b)| a.mul(b)).collect()
}

/// The prover's run (`docs/recursion.md` §3.3) over the groups of `stack`:
/// each group's children ([`ScChildren`]) and tiles, the groups' `R`
/// `rest` ([`Stack`]), and of `sc` what the run reads of each child
/// ([`ScPoint`], group by group), the riders on `V`'s rows in the host's
/// order ([`host_order`]), and the incoming claims on `R`'s bit form at its
/// own cubes, which ride its rows and then the short sumcheck. The child
/// and group rounds come after every stream has landed
/// (`docs/recursion.md` §10.3, `docs/stacked-groups.md` §2). `sc.joins`
/// are the owed claims among the riders and `sc.rest`, as [`check`] takes
/// them.
pub fn prove<S: Sinks>(
    p: &mut Prover<S>,
    stack: &Stack<'_>,
    children: &[ScChildren<'_>],
    rest: &Views,
    tables: &[ScTables<'_>],
    sc: &mut ScProving<'_>,
) -> Result<ScClaims<F128>, String> {
    let (points, rest_in, joins, riders) = (sc.points, sc.rest, sc.joins, &mut *sc.riders);
    let (k_n, lg_k, lg_cg) = (stack.n_children(), stack.lg_k, stack.lg_k + stack.gamma);
    let groups = &stack.groups;
    if children.len() != groups.len() || tables.len() != groups.len() || points.len() != k_n {
        return Err(format!("sc: {} children's sets, {} tables and {} points for {k_n} children", children.len(), tables.len(), points.len()));
    }
    let n = 1usize << stack.nu;
    if rest.nu_view != stack.nu || children.iter().zip_eq(groups).any(|(c, s)| c.z.len() != s.arity || c.views.nu_view != s.nu) {
        return Err("sc: the views are not over the shapes' rows".into());
    }
    let shape0 = &groups[0];
    mark("sc.rest_rows");
    // `R`'s claims' row halves: `R_bits` at each claim's column point, over
    // its rows in the host's order, every claim from one pass over `R`
    // (`ViewsBits::rows_in_host_order`), already sorted for the riders.
    let rb = ViewsBits::new(rest);
    let order = host_order(stack.nu);
    let rest_cols: Vec<&[F128]> = rest_in.iter().map(|cl| cl.at.cols()).collect();
    let mut rest_rows: Vec<Rider> = rest_in
        .iter()
        .zip_eq(rb.rows_in_host_order(&rest_cols, &order))
        .map(|(cl, rows)| Rider::sparse_presorted(rows, cl.at.rows_in(&order), cl.value))
        .collect();

    // 1. τ — the row bits, the child's and the group's — and the ties' λ:
    // nothing is sent first, the committed block holds what the run reads
    // of each child.
    let tau = p.challenges(stack.nu + lg_cg);
    let (tau_cg, tau_j) = tau.split_at(lg_cg);
    let (tau_c, tau_g) = tau_cg.split_at(lg_k);
    // The riders that go in pairs, over the views' then `R`'s row halves.
    let (views_in, rest_own) = (riders.len().checked_sub(joins.views.len()), rest_in.len().checked_sub(joins.rest.len()));
    let (Some(views_in), Some(rest_own)) = (views_in, rest_own) else {
        return Err("sc: fewer riders than the owed claims that join".into());
    };
    let row_pairs = row_pairs(stack, joins, views_in, rest_own);
    let pair_w = pair_weight(tau_j);
    // One host round's rider scalars: each rider's own, sent under the
    // pairs.
    let send_riders = |riders: &mut [Rider], rest_rows: &mut [Rider], p: &mut Prover<S>| {
        let fs: Vec<F128> = riders.iter_mut().map(Rider::scalar).collect();
        let gs: Vec<F128> = rest_rows.iter_mut().map(Rider::scalar).collect();
        morps_sumcheck::fold::send_paired(&[fs.as_slice(), gs.as_slice()].concat(), &row_pairs, pair_w, p);
        (fs, gs)
    };
    let tau_ties = tie_points(groups, |n| p.challenges(n));
    // Each group's ties at `eq(τ_tie)`, weighted by `eq(τ_g, g)` past one
    // group: its batch's share of the weight (`docs/stacked-groups.md` §2).
    let e_tau_g = morps_core::mle::eq_table_in(tau_g);
    let ties: Vec<Vec<F128>> = tau_ties
        .iter()
        .enumerate()
        .map(|(g, t)| {
            let e = eq_table(t);
            if e_tau_g.len() == 1 { e } else { e.iter().map(|x| *x * e_tau_g[g]).collect() }
        })
        .collect();

    mark("sc.views");
    // The views over each child's rows — `V_g` on its `Aux` cells plus `R`
    // on its group's elements, the ties' view `R`'s alone, at its group's
    // ties — a table set a child, stored to its group's live rows
    // ([`ScShape::live_rows`]). An application's rows, the rows' high half,
    // read nothing of a child: one table set, from its base.
    let (base, app) = (shape0.app_base as usize, !shape0.app.shape.is_none());
    assert!(!app || 2 * base == n, "sc: an application's rows are not the rows' high half");
    // An application's atoms: the same for every child, so the bit-form
    // entries' shares are taken once, `(stacked row, share)`
    // (`Views::raw_shares`).
    let app_el = tables[0].with_app(&shape0.rest, children[0].widths.elements(&shape0.rest, children[0].z[0], &ties[0], &points[0].own));
    let app_value =
        |col: usize| tables[0].app_bit(&shape0.rest, col).unwrap_or_else(|| if col.is_multiple_of(PACKING) { app_el[col / PACKING] } else { F128::ZERO });
    let app_shares = rest.raw_shares(app_value);
    drop(app_el);
    let mut had = Vec::with_capacity(groups.len());
    let mut app_views = None;
    // Each child's elements' conjugates on `R`, kept for the landing.
    let mut elems_of = Vec::with_capacity(k_n);
    for (g, ((shape, ch), t)) in groups.iter().zip_eq(children).zip_eq(tables).enumerate() {
        let (wd, live, n_g) = (ch.widths, shape.live_rows(), 1usize << shape.nu);
        let aux_at = wd.offset(Block::Aux) as usize;
        let mut views_g: Vec<[Vec<F128>; 3]> = Vec::with_capacity(shape.arity);
        let mut vm = Vec::new();
        for (c, zc) in ch.z.iter().enumerate() {
            let k = g * shape.arity + c;
            let aux = ch.views.conjugates(&zc[aux_at..aux_at + wd.aux as usize]);
            let elems = t.with_app(&shape.rest, wd.elements(&shape.rest, zc, &ties[g], &points[k].own));
            let elems = rest.conjugates(&stacked_elements(stack, g, elems));
            // View `vi`'s rows from `at`: `V_g`'s at `vi·2^{ν_g}`, `R`'s
            // at `vi·2^ν`.
            let table = |vi: usize, at: usize| {
                let mut tb = vec![F128::ZERO; live];
                ch.views.add_on_conjugates(&aux, vi * n_g + at, &mut tb);
                rest.add_on_conjugates(&elems, vi * n + at, &mut tb);
                for &(r, x) in rows_part(&app_shares, vi * n + at, live) {
                    tb[r as usize - vi * n - at] += x;
                }
                tb
            };
            views_g.push([0, 1, 2].map(|vi| table(vi, 0)));
            if c == 0 {
                // The ties' view reads the tie block alone: every child's.
                vm = table(3, 0);
                if app && g == 0 {
                    app_views = Some([0, 1, 2].map(|vi| table(vi, base)));
                }
            }
            elems_of.push(elems);
        }
        // `μ`'s row factor: the constrained rows' eq prefix, at the group's
        // `eq(τ_g, g)` past one group, and its ties.
        let mut mu1 = prefix_eq_table(tau_j, shape.n_c as usize, live);
        if e_tau_g.len() > 1 {
            mu1.iter_mut().for_each(|m| *m *= e_tau_g[g]);
        }
        mu1.iter_mut().zip_eq(&vm).for_each(|(m, t)| *m += *t);
        had.push((views_g, morps_sumcheck::hadamard::Mu { rows: mu1, children: eq_table(tau_c) }));
    }
    let transition = transition_weight(shape0, &tables[0]);
    // `μ` alone: the constrained rows and the ties vanish. The
    // application's rows, the chosen transition's alone
    // (`docs/business-logic.md` §4), are group 0's high half, at its
    // `eq(τ_g, 0)` past one group (`docs/business-logic.md` §5.4).
    let high = app_views.map(|hi| {
        let mut low = eq_table(&tau_j[..shape0.app.shape.lg_rows as usize]);
        if e_tau_g.len() > 1 {
            low.iter_mut().for_each(|x| *x *= e_tau_g[0]);
        }
        let mut mu_hi = vec![F128::ZERO; shape0.live_rows()];
        for (t, _) in transition.iter().enumerate().filter(|(_, e)| **e) {
            let at = t << shape0.app.shape.lg_rows;
            mu_hi[at..at + low.len()].iter_mut().zip_eq(&low).for_each(|(m, x)| *m += *x);
        }
        (hi, mu_hi)
    });
    let hp = morps_sumcheck::hadamard::Prover::stacked(n, had, high);
    morps_core::honest_assert_eq!(hp.weighted_sum(), F128::ZERO, "sc: a child's constrained rows and ties vanish");
    // The vector MLEs: one stripped rider a vector a child, its weight on
    // its block of the child's rows, its zeroizers over the stacked rows
    // ([`VectorShape::betas`]), its claim the scalar its block holds.
    let n_vars = stack.nu + lg_cg;
    let vec_riders: Vec<(morps_sumcheck::hadamard::Stripped, Vec<F128>)> = points
        .iter()
        .enumerate()
        .flat_map(|(k, point)| groups[stack.child(k).0].vectors().iter().map(move |v| (k, point, v)))
        .map(|(k, point, v)| {
            let at: Vec<F128> = v
                .point
                .iter()
                .map(|x| match *x {
                    Coord::Const(k) => k,
                    Coord::Cell(j) => point.points[j as usize],
                })
                .collect();
            let betas = v.betas(stack.nu, lg_cg, k, &at);
            let wt = morps_sumcheck::hadamard::Stripped::block(k, v.base as usize, stack.nu, &at[..v.log_len as usize]);
            (wt, betas)
        })
        .collect();
    let vec_sigma: Vec<F128> = points.iter().flat_map(|q| q.vectors.iter().copied()).collect();
    if cfg!(debug_assertions) && morps_core::honesty::honest() {
        for (i, ((wt, _), sig)) in vec_riders.iter().zip_eq(&vec_sigma).enumerate() {
            assert_eq!(hp.stripped_sum(wt), *sig, "sc: vector rider {i}'s claim is its block's rows at its point");
        }
    }
    // Round `k`'s riders' `(c₁, c₂)`, binding coordinate `n − 1 − k`; and
    // their claims' advance at its challenge.
    let vec_round = |hp: &morps_sumcheck::hadamard::Prover| -> Vec<[F128; 3]> { hp.stripped_many(&vec_riders.iter().map(|(wt, _)| wt).collect::<Vec<_>>()) };
    let send_vec = |p: &mut Prover<S>, gs: &[[F128; 3]]| {
        if !gs.is_empty() {
            p.run_phase(VEC_PAIRS, gs.len(), |s| {
                for g in gs {
                    s.message(RoundPair::new([g[1], g[2]]));
                }
            });
        }
    };

    // 3. The shared rounds over the row bits, the riders after each, and
    // on each group's first `ν_c` the `ũ` streams' scalars, child by child;
    // then the child and group rounds, the Hadamard sumcheck's and the
    // vector riders' alone. The claim is zero on an honest run.
    let nu_c = |k: usize| groups[stack.child(k).0].row.nu_c;
    let u_cols: Vec<StrippedStream> = points
        .iter()
        .enumerate()
        .map(|(k, point)| {
            let (g, c) = stack.child(k);
            let (shape, msg) = (&groups[g], tables[g].msg);
            let len = msg.len() >> lg_k;
            u_stream(&shape.row, &point.cell[shape.nu_rows()..], &msg[c * len..(c + 1) * len])
        })
        .collect();
    let mut st = (hp, u_cols, vec_sigma);
    let (at, sigma) = p.phased_sum_rounds(
        "sc",
        (ROUND, 0),
        n_vars,
        F128::ZERO,
        &mut st,
        |(hp, ..), k, _, _| {
            mark(if k < stack.nu { "sc.shared.round" } else { "sc.child.round" });
            (GateRound::new(hp.round()), None)
        },
        |p, (hp, u_cols, vec_sigma), k| {
            let vg = vec_round(hp);
            let shared = k < stack.nu;
            let (fs, gs) = if shared {
                mark("sc.shared.riders");
                send_riders(riders, &mut rest_rows, p)
            } else {
                (Vec::new(), Vec::new())
            };
            let fu: Vec<F128> = u_cols.iter_mut().enumerate().filter(|(c, _)| k < nu_c(*c)).map(|(_, u)| u.scalar()).collect();
            if !fu.is_empty() {
                p.run_phase(FOLD_SHAPE, fu.len(), |s| {
                    for &f in &fu {
                        s.message(FoldScalar::new([f]));
                    }
                });
            }
            send_vec(p, &vg);
            mark("sc.shared.bind");
            let r = p.challenge();
            for ((sig, g), (_, b)) in vec_sigma.iter_mut().zip_eq(&vg).zip_eq(&vec_riders) {
                morps_core::honest_assert_eq!(g[0], *sig + b[n_vars - 1 - k] * (g[1] + g[2]), "sc: a vector rider's sum rule");
                *sig = morps_sumcheck::hadamard::stripped_step(sig, &b[n_vars - 1 - k], &[g[1], g[2]], &r);
            }
            u_cols.iter_mut().enumerate().filter(|(c, _)| k < nu_c(*c)).for_each(|(_, u)| u.bind(r));
            hp.bind(r);
            if shared {
                for (rd, &f) in riders.iter_mut().zip_eq(&fs).chain(rest_rows.iter_mut().zip_eq(&gs)) {
                    rd.bind(r, f);
                }
            }
            r
        },
    );
    let (hp, u_cols, vec_sigma) = st;
    drop(u_cols);
    let [r_lsb, r_cg] = morps_sumcheck::hadamard::landing(at.as_bound(), stack.nu);
    let (r_c, r_g) = r_cg.split_at(lg_k);
    let er_cg = eq_table(&r_cg);

    // 4. The landing.
    mark("sc.landing");
    let [a, b, cc, wl] = hp.landed();
    drop(hp);
    morps_core::honest_assert_eq!(sigma, wl * (a * b + cc), "sc: the rounds land on the weighted views");
    // The vector riders land on the rows' `A·B + C`.
    morps_core::honest_assert!(vec_sigma.iter().all(|x| *x == a * b + cc), "sc: the vector MLEs land on A·B + C");
    // The rest shares of `A`, `B` and the ties' view at `(r, r_cg)`, off `R`
    // again rather than keeping the shares from the views: a share is linear
    // in the conjugates, so the children's are folded at `r_cg` first
    // (`Conjugates::weighted`) and each view's quarter is one pass over its
    // rows against `eq(r)` (`Views::eq_dot_on_conjugates`). The
    // application's bit-form shares are group 0's children's, at their
    // weights' sum, `eq(r_g, 0)` (one at one group).
    let shares = {
        let folded: Vec<(F128, &Conjugates<'_>)> = er_cg[..k_n].iter().copied().zip_eq(&elems_of).collect();
        let x = Conjugates::weighted(&folded);
        let eq = morps_field::split_eq::SplitEq::new(&r_lsb);
        let own = er_cg[..shape0.arity].iter().fold(F128::ZERO, |s, x| s + *x);
        [0, 1, 2, 3].map(|vi| {
            rest.eq_dot_on_conjugates(&x, vi * n, &r_lsb)
                + own * eq.dot_sorted(rows_part(&app_shares, vi * n, n).iter().map(|&(r, x)| (r as usize - vi * n, x)))
        })
    };
    drop(app_shares);
    drop(elems_of);
    // The transition weight at the landing's transition coordinates.
    let lg_rows = shape0.app.shape.lg_rows as usize;
    let lg_t = shape0.app.shape.lg_t as usize;
    let r_t = if !app { &[][..] } else { &r_lsb[lg_rows..lg_rows + lg_t] };
    // The selector's bits below the header's slot (the one transition's
    // weight of one, with no header).
    let chosen = &transition[..transition.len() - usize::from(shape0.sends_weight())];
    let e_tbl = eq_table(r_t);
    let weight_at_r = chosen.iter().zip_eq(&e_tbl[..chosen.len()]).fold(F128::ZERO, |a, (b, x)| if *b { a + *x } else { a });
    debug_assert_eq!(
        wl,
        eq_table(tau_c).iter().zip_eq(&eq_table(r_c)).fold(F128::ZERO, |s, (x, y)| s + *x * *y) * {
            let w = group_weights(tau_g, r_g, groups.len());
            landing_prefix(stack, &w, tau_j, &r_lsb) + shares[3] + app_weight(shape0, &w, tau_j, &r_lsb, &weight_at_r)
        },
        "sc: the landing weight is its closed form"
    );
    let land = ScLanding { views: [a, b, cc], p: a * b, shares, weight: shape0.sends_weight().then_some(weight_at_r) };
    land.send(p);

    // 5. The view rounds: the riders alone, then v*.
    mark("sc.view_rounds");
    let mut vs = Vec::with_capacity(VIEW_ROUNDS);
    for _ in 0..VIEW_ROUNDS {
        let (fs, gs) = send_riders(riders, &mut rest_rows, p);
        let r = p.challenge();
        for (rd, &f) in riders.iter_mut().zip_eq(&fs).chain(rest_rows.iter_mut().zip_eq(&gs)) {
            rd.bind(r, f);
        }
        vs.push(r);
    }
    let row_pt: Vec<F128> = r_lsb.iter().chain(&vs).copied().collect();
    // `R`'s row halves have landed: only their values go on.
    let rest_landed: Vec<F128> = rest_rows.iter().map(Rider::value).collect();
    drop(rest_rows);
    // A pair's chain ends on `v + w·ρ`: `ρ` is sent to part them.
    if !row_pairs.is_empty() {
        let n_views = riders.len();
        p.run_phase(FOLD_SHAPE, row_pairs.len(), |k| {
            for pair in &row_pairs {
                k.message(FoldScalar::new([rest_landed[pair.second - n_views]]));
            }
        });
    }

    // 6. `η`, then the short sumcheck over `S + η·U` on `ẑ` folded at
    // `r_cg`, `R`'s claims' column halves riding it from where their rows
    // landed.
    let eta = p.challenge();
    mark("sc.short.setup");
    let so = short_order(stack.nu_cols());
    // `R`'s rows contracted at the row point, once: the riders and the
    // short sumcheck's own weight read the one list.
    let w_row = rb.rider_row_fixed(&row_pt).expect("a views bit form has its power form");
    let mut rest_cols: Vec<Rider> = rest_in
        .iter()
        .zip_eq(&rest_landed)
        .map(|(cl, &landed)| {
            // The short sumcheck binds the seven bit coordinates first.
            let t = w_row.clone();
            Rider::power(t, morps_sumcheck::matrix::PowerFrame::BitsHigh, morps_core::claim::coords_in_host_order(cl.at.cols(), &so), landed)
        })
        .collect();
    let er_g = morps_core::mle::eq_table_in(r_g);
    let fields: Vec<Fields<'_>> = groups
        .iter()
        .enumerate()
        .map(|(g, shape)| {
            let first = g * shape.arity;
            Fields {
                blocks: points[first..first + shape.arity].iter().map(|q| q.block(shape)).collect(),
                public: public_values(&points[first]),
                ties: &ties[g],
                scale: (er_g.len() > 1).then(|| er_g[g]),
            }
        })
        .collect();
    let u_terms: Vec<UTerm<'_>> = groups.iter().map(|shape| UTerm { eta, a: &r_lsb[stack.nu - shape.row.nu_c..], shape, r_t }).collect();
    let short = short_prove(p, stack, &u_terms, w_row, (tables, &fields), (r_c, &tau_ties, [&e_tau_g, &er_g]), &mut rest_cols);
    morps_core::honest_assert!(rest_cols.iter().all(|c| c.value() == short.r_val), "sc: R's claims land on R at the short landing");

    let claims = claims(Constants::ring(), stack, (&r_lsb, &vs, &r_cg), &land, riders.iter().map(Rider::value).collect(), short, points.to_vec());
    mark("sc.end");
    Ok(claims)
}

/// Child `k`'s element vector of group `g` placed on `R`'s stacked
/// columns ([`Stack`]): the group's at `g·2^{n_e}`, zero elsewhere; the
/// vector itself at one group.
fn stacked_elements(stack: &Stack<'_>, g: usize, elems: Vec<F128>) -> Vec<F128> {
    if stack.groups.len() == 1 {
        return elems;
    }
    let mut out = vec![F128::ZERO; 1usize << (stack.n_e + stack.gamma)];
    let at = stack.elem_at(g);
    out[at..at + elems.len()].copy_from_slice(&elems);
    out
}

/// **The constrained rows' part of the landing weight**:
/// `Σ_g w_g·prefix_g` over the groups, `w` their [`group_weights`], each
/// group's [`prefix_eq`] at its constrained rows' cube; the one group's
/// prefix itself at one group (`docs/stacked-groups.md` §2).
fn landing_prefix<V: Arith>(stack: &Stack<'_>, w: &[V], tau_j: &[V], r: &[V]) -> V {
    sum(stack.groups.iter().enumerate().map(|(g, s)| by_group(&prefix_eq(tau_j, r, s.n_c), w, g)))
}

/// **What the short sumcheck's `ẑ` is made of**, a group's: its
/// children's committed blocks, the public block — every child's — and its
/// tie block `eq(τ_tie, ·)` at its `eq(τ_g, g)`; and the group's weight
/// `eq(r_g, g)`, none at one group, by which its part of `ẑ` is folded into
/// the stacked one (`docs/stacked-groups.md` §4).
struct Fields<'a> {
    blocks: Vec<Vec<F128>>,
    public: Vec<F128>,
    ties: &'a [F128],
    scale: Option<F128>,
}

/// The `ũ` stream, prover side (`docs/recursion.md` §3.5, step 1): the row on the
/// column cube, read off `SC.Messages` ([`RowMap::at`]), eq-stripped at the
/// committed zeroizers `ξ_c`, top variable first, one scalar a shared
/// round ([`StrippedStream`]). Not a [`Rider`]: its sync check would trip
/// on a prover lying about `U`.
fn u_stream(map: &RowMap, xi_c: &[F128], msg: &[u64]) -> StrippedStream {
    let mut cols = vec![F128::ZERO; 1usize << map.nu_c];
    for q in &map.pieces {
        for i in 0..q.len {
            let e = (map.at + q.elem + i) as usize;
            cols[(q.col + i) as usize] = F128::from_u128(u128::from(msg[2 * e]) | (u128::from(msg[2 * e + 1]) << 64));
        }
    }
    StrippedStream::new(cols, xi_c)
}

/// **The `ũ` term of the short sumcheck** (`docs/recursion.md` §3.5, step 2): `η`,
/// the public point `a` the stream landed the row at, and the shape
/// whose row map places the row on `SC.Messages`.
struct UTerm<'a> {
    eta: F128,
    a: &'a [F128],
    shape: &'a ScShape,
    /// The landing's transition coordinates: the weight `ẽ(r_t)` rides the
    /// short sumcheck at `η²`, over its bits of `App.Preimages`.
    r_t: &'a [F128],
}

impl UTerm<'_> {
    /// **The term's weight on the elements, in power form**: `η·eq(a, c)`
    /// at `128·(at + phys(c))`, power 0 of the row's element — what `R`'s
    /// power form holds for a cell it reads — sorted, each once.
    fn entries(&self, at: u64) -> Vec<(u64, F128)> {
        let (map, eq) = (&self.shape.row, &eq_table(self.a));
        let mut out: Vec<(u64, F128)> = map
            .pieces
            .iter()
            .flat_map(|q| (0..q.len).map(move |i| (at + ((map.at + q.elem + i) << LOG_PACKING), self.eta * eq[(q.col + i) as usize])))
            .collect();
        out.sort_unstable_by_key(|x| x.0);
        out
    }

    /// **The transition weight's term, in bit form**: `η²·eq(r_t, t)` at the
    /// column of bit `t` of the one-hot weight, below the header's slot.
    fn weight_entries(&self) -> Vec<(u64, F128)> {
        let shape = self.shape;
        if !shape.sends_weight() {
            return Vec::new();
        }
        let scale = self.eta.square();
        let at = weight_col(shape);
        let e = eq_table(self.r_t);
        e[..e.len() - 1].iter().enumerate().map(|(t, x)| (at + t as u64, scale * *x)).collect()
    }
}

/// The bit-form column of the first bit of the one-hot weight.
fn weight_col(shape: &ScShape) -> u64 {
    (u64::from(shape.rest.app_at()) << LOG_PACKING) | u64::from(shape.app.weight_at())
}

/// **The transition weight's term at the short sumcheck's landing**:
/// `Σ_t eq(r_t, t)·eq(s, col(t))` over the slots below the header's, the
/// last: every slot's sum, a product of the two points' `eq` over the
/// coordinates below `lg_t`, less the last slot's term, the product of the
/// coordinates themselves; then the fixed column's bits above them.
fn weight_at_s<V: Arith>(shape: &ScShape, s: &[V], r_t: &[V]) -> V {
    let col = weight_col(shape);
    let (low, high) = s.split_at(r_t.len());
    let every = low.iter().zip_eq(r_t).fold(V::one(), |acc, (x, r)| acc.mul(&V::one().add(x).add(r)));
    let last = low.iter().chain(r_t).fold(V::one(), |acc, x| acc.mul(x));
    high.iter().enumerate().fold(every.add(&last), |acc, (i, x)| acc.mul(&if (col >> (r_t.len() + i)) & 1 == 1 { x.clone() } else { V::one().add(x) }))
}

/// **The slots' weights**: the chosen transition's one-hot weight, its bits
/// read off `App.Preimages`, and one on the header's slot; one entry with
/// no application or one transition.
fn transition_weight(shape: &ScShape, tables: &ScTables<'_>) -> Vec<bool> {
    if shape.app.shape.is_none() || shape.app.shape.lg_t == 0 {
        return vec![true];
    }
    // The header's slot, the last, under a weight of one.
    let header = (1usize << shape.app.shape.lg_t) - 1;
    (0..=header).map(|t| t == header || ScTables::bit(tables.app[0], shape.app.weight_at() as usize + t)).collect()
}

/// The application's part of the landing weight (`docs/business-logic.md`
/// §3.1): `eq(τ_{<lg_rows}, r_{<lg_rows})` times the base's bits above the
/// block, times the transition weight `e` at `r_t`, past one group times
/// group 0's of the [`group_weights`] `w`, whose rows they are
/// (`docs/business-logic.md` §5.4). Zero without an application.
fn app_weight<V: Arith>(shape: &ScShape, w: &[V], tau_j: &[V], r: &[V], e: &V) -> V {
    if shape.app.shape.is_none() {
        return V::zero();
    }
    let (lg_rows, lg_t, lg_block) = (shape.app.shape.lg_rows as usize, shape.app.shape.lg_t as usize, shape.app.lg_block() as usize);
    // The header's slot, the last, at a weight of one: `eq(r_t, T − 1)`.
    let e = if lg_t == 0 { e.clone() } else { r[lg_rows..lg_rows + lg_t].iter().fold(V::one(), |a, x| a.mul(x)).add(e) };
    let e = &e;
    let low = tau_j[..lg_rows].iter().zip_eq(&r[..lg_rows]).fold(V::one(), |a, (t, x)| a.mul(&V::one().add(t).add(x)));
    let high =
        r[lg_block..].iter().enumerate().fold(low, |a, (i, x)| a.mul(&if (shape.app_base >> (lg_block + i)) & 1 == 1 { x.clone() } else { V::one().add(x) }));
    by_group(&high.mul(e), w, 0)
}

/// A sorted power form's runs, one an element: `(e, its entries)`.
fn element_runs(entries: &[(u64, F128)]) -> Vec<(usize, &[(u64, F128)])> {
    entries.chunk_by(|x, y| x.0 >> LOG_PACKING == y.0 >> LOG_PACKING).map(|run| ((run[0].0 >> LOG_PACKING) as usize, run)).collect()
}

/// Two sorted power forms summed, each index once.
fn merged(a: &[(u64, F128)], b: &[(u64, F128)]) -> Vec<(u64, F128)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) if x.0 == y.0 => {
                out.push((x.0, x.1 + y.1));
                (i, j) = (i + 1, j + 1);
            }
            (Some(x), Some(y)) if x.0 < y.0 => {
                out.push(*x);
                i += 1;
            }
            (Some(x), None) => {
                out.push(*x);
                i += 1;
            }
            (_, Some(y)) => {
                out.push(*y);
                j += 1;
            }
            (None, None) => unreachable!("the loop's condition"),
        }
    }
    out
}

/// **The weight against `ẑ`'s bits** (the short sumcheck's bit rounds):
/// `B[128·k + b] = Σ_e Σ_{(k, v) ∈ run e} v·ẑ_e[b]`, where `ẑ_e[b]` is
/// bit `b` of element `e`'s tiles, the children's folded, or a field
/// element's value at `b = 0` and zero past it. Each child's bits are
/// summed in with no product, then weighted by its fold coefficient. An
/// element `shared` holds the same bits in every child (an application's
/// tiles): it is summed once, under `scale`, the fold's coefficients' sum
/// (`Σ_c eq(r_c, c)·eq(r_g, g) = eq(r_g, g)`, one at one group).
fn bit_weights(
    runs: &[(usize, &[(u64, F128)])],
    bits: &(impl Fn(usize, usize) -> u128 + Sync),
    field_at: &impl Fn(usize) -> Option<F128>,
    (shared, scale): (&impl Fn(usize) -> bool, F128),
    fold: &[F128],
) -> Vec<F128> {
    let mut out = vec![F128::ZERO; PACKING * PACKING];
    let (mut bit_runs, mut shared_runs) = (Vec::with_capacity(runs.len()), Vec::new());
    for &(e, list) in runs {
        match field_at(e) {
            Some(f) => {
                for &(c, v) in list {
                    out[(c as usize % PACKING) << LOG_PACKING] += v * f;
                }
            }
            None if shared(e) => shared_runs.push((e, list)),
            None => bit_runs.push((e, list)),
        }
    }
    let one = [scale];
    // `(weight, child, runs)`: each child's own runs, then the shared ones.
    let passes: Vec<_> =
        fold.iter().enumerate().map(|(c, &k)| (k, c, &bit_runs[..])).chain(one.iter().map(|&k| (k, 0, &shared_runs[..]))).filter(|p| !p.2.is_empty()).collect();
    // A task a block of powers, at most eight blocks and one a thread:
    // each reads every run and keeps the entries of its own powers, so
    // the tasks write disjoint rows — and one thread is one block, the
    // serial loop.
    let rows = PACKING / rayon::current_num_threads().clamp(1, 8).next_power_of_two().min(8);
    out.par_chunks_mut(rows * PACKING).enumerate().for_each(|(blk, out)| {
        let mut acc = vec![F128::ZERO; rows * PACKING];
        for &(k, c, runs) in &passes {
            acc.fill(F128::ZERO);
            for &(e, list) in runs {
                let x = bits(c, e);
                for &(col, v) in list {
                    let k = col as usize % PACKING;
                    if k / rows != blk {
                        continue;
                    }
                    let row = &mut acc[(k % rows) << LOG_PACKING..][..PACKING];
                    let mut y = x;
                    while y != 0 {
                        row[y.trailing_zeros() as usize] += v;
                        y &= y - 1;
                    }
                }
            }
            out.iter_mut().zip_eq(&acc).for_each(|(o, a)| *o += k * *a);
        }
    });
    out
}

/// Group `g`'s runs of a weight list, at its own elements: every run at
/// one group.
type Run<'r> = (usize, &'r [(u64, F128)]);
fn runs_of<'a, 'r>(stack: &Stack<'_>, runs: &'a [Run<'r>], g: usize) -> std::borrow::Cow<'a, [Run<'r>]> {
    if stack.groups.len() == 1 {
        return std::borrow::Cow::Borrowed(runs);
    }
    std::borrow::Cow::Owned(runs.iter().filter(|r| r.0 >> stack.n_e == g).map(|&(e, l)| (e - stack.elem_at(g), l)).collect())
}

/// The short sumcheck, prover side (`docs/recursion.md` §3.5,
/// `docs/stacked-groups.md` §4): `S + η·U` reduced over `R`'s stacked
/// columns, the seven bit coordinates first, then the element coordinates,
/// each top first, the group's the first of them. The weight is `R`'s rows
/// contracted at the landed row point `w_row` ([`ViewsBits`]' power form,
/// `(128·e + k, value)`, sorted) plus each group's `ũ` term's
/// ([`UTerm::entries`]), one list. `fields` is each group's committed and
/// public blocks' values, `r_c` the child's landing and `tau_ties` each
/// group's tie point. Returns the landing ([`ShortLanding`]). A prover
/// whose tables do not make the claimed sum runs anyway; the check refuses
/// its wire.
fn short_prove<S: Sinks>(
    p: &mut Prover<S>,
    stack: &Stack<'_>,
    u_terms: &[UTerm<'_>],
    w_row: morps_sumcheck::matrix::PowerTable,
    (tables, fields): (&[ScTables<'_>], &[Fields<'_>]),
    (r_c, tau_ties, [e_tau_g, er_g]): (&[F128], &[Vec<F128>], [&[F128]; 2]),
    riders: &mut [Rider],
) -> ShortLanding<F128> {
    let (groups, lg_k, n_e) = (&stack.groups, stack.lg_k, stack.n_e);
    let n_elems = 1usize << (n_e + stack.gamma);
    let fold = eq_table(r_c);
    // Element `e`'s bits in child `c`'s tiles of group `g`, or zero for a
    // field element: each tile holds its children's blocks one after
    // another (`R`'s blocks are a child's).
    let bits = |g: usize| {
        let (rest, t) = (&groups[g].rest, &tables[g]);
        let (a, b) = (rest.lg_msg, rest.lg_ch);
        let (ml, cl) = (t.msg.len() >> lg_k, t.ch.len() >> lg_k);
        move |c: usize, e: usize| -> u128 {
            let word = |t: &[u64], i: usize| u128::from(t[2 * i]) | (u128::from(t[2 * i + 1]) << 64);
            if let Some(w) = t.app_word(rest, e) {
                w
            } else if e < 1 << a {
                word(&t.msg[c * ml..], e)
            } else if e < (1 << a) + (1 << b) {
                word(&t.ch[c * cl..], e - (1 << a))
            } else {
                0
            }
        }
    };
    // A field element's value at bit zero, the children's folded at
    // `r_c`, at the group's weight: the committed blocks' cells, then the
    // public block's — every child's — zero past each; and the tie block's.
    let field_at = |g: usize| {
        let (rest, f) = (&groups[g].rest, &fields[g]);
        let (a, b, tie_at) = (rest.lg_msg, rest.lg_ch, rest.tie_at() as usize);
        let fold = &fold;
        move |e: usize| -> Option<F128> {
            if rest.app.is_some() && e >= rest.app_at() as usize {
                return None;
            }
            let x = if let Some(t) = e.checked_sub(tie_at) {
                f.ties.get(t).copied().unwrap_or(F128::ZERO)
            } else {
                let c = e.checked_sub((1 << a) + (1 << b))?;
                if c < 1 << rest.lg_f {
                    f.blocks.iter().zip_eq(fold).fold(F128::ZERO, |acc, (xs, &k)| acc + k * xs.get(c).copied().unwrap_or(F128::ZERO))
                } else {
                    f.public.get(c - (1 << rest.lg_f)).copied().unwrap_or(F128::ZERO)
                }
            };
            Some(f.scale.map_or(x, |s| s * x))
        }
    };
    // The fold's coefficients of group `g`'s children: `eq(r_c, c)` at
    // the group's weight.
    let fold_of = |g: usize| -> std::borrow::Cow<'_, [F128]> {
        fields[g].scale.map_or(std::borrow::Cow::Borrowed(&fold[..]), |s| std::borrow::Cow::Owned(fold.iter().map(|x| s * *x).collect()))
    };
    let phi = morps_sumcheck::matrix::frobenius_encode();
    mark("sc.short.bits");
    // The weight element by element: each element's `(power, weight)`
    // run, in the list the riders share.
    let u_entries = match u_terms {
        [u] => u.entries(0),
        _ => u_terms.iter().enumerate().fold(Vec::new(), |acc, (g, u)| merged(&acc, &u.entries((stack.elem_at(g) as u64) << LOG_PACKING))),
    };
    let weight = merged(&w_row.entries, &u_entries);
    drop(u_entries);
    // Entries in bit form: the application's rows and the transition weight.
    let raw_weight = merged(&w_row.raw, &u_terms[0].weight_entries());
    drop(w_row);
    let (runs, raw_runs) = (element_runs(&weight), element_runs(&raw_weight));
    // A bit round's `(c₀, c₂)` is bilinear in `Φ`'s rows and `ẑ`'s bits,
    // and the weight is fixed across the seven rounds: so the weight is
    // contracted against `ẑ`'s bits once, `B[128·k + b]` the power-`k`
    // entries against each element's bit `b` (a field element is bit 0
    // alone), and every round reads `Φ_j` against `B_j` — both `k·m + u`,
    // both bound alike — never an element's `m`-wide row. The sums are
    // the element-by-element ones regrouped: characteristic 2, exact. The
    // groups' are on disjoint elements, so their contractions add.
    let contract = |runs: &[(usize, &[(u64, F128)])]| {
        let mut out: Vec<F128> = Vec::new();
        for g in 0..groups.len() {
            let shared = |e: usize| tables[g].app_word(&groups[g].rest, e).is_some();
            let shared = (&shared, fields[g].scale.unwrap_or(F128::ONE));
            let bw = bit_weights(&runs_of(stack, runs, g), &bits(g), &field_at(g), shared, &fold_of(g));
            if out.is_empty() { out = bw } else { out.iter_mut().zip_eq(&bw).for_each(|(o, x)| *o += *x) }
        }
        out
    };
    let mut bw = contract(&runs);
    // The bit-form entries the same way, against the identity in `Φ`'s place.
    let mut raw_bw = if raw_weight.is_empty() { Vec::new() } else { contract(&raw_runs) };
    let mut id_j: Vec<F128> = (0..PACKING * PACKING).map(|i| if i / PACKING == i % PACKING { F128::ONE } else { F128::ZERO }).collect();
    // `k·m + u`, `m = 2^(7−j)`: `Φ` itself until the first bit binds.
    let mut phi_j: std::borrow::Cow<'static, [F128]> = std::borrow::Cow::Borrowed(&phi.entries);
    let mut cs: Vec<F128> = Vec::with_capacity(LOG_PACKING);
    for j in 0..LOG_PACKING {
        let m = 1usize << (LOG_PACKING - j);
        let half = m / 2;
        let sums = |p: &[F128], b: &[F128], init: [F128; 2]| {
            p.chunks_exact(m).zip_eq(b.chunks_exact(m)).fold(init, |[a0, a2], (pk, bk)| {
                let [c0, c2] = pair_sums(&pk[..half], &pk[half..], &bk[..half], &bk[half..]);
                [a0 + c0, a2 + c2]
            })
        };
        let [c0, c2] = sums(&phi_j, &bw, [F128::ZERO; 2]);
        let [c0, c2] = if raw_bw.is_empty() { [c0, c2] } else { sums(&id_j, &raw_bw, [c0, c2]) };
        p.run_phase(PAIR, 0, |s| s.message(RoundPair::new([c0, c2])));
        mark("sc.short.riders");
        let c = morps_sumcheck::fold::ride(riders, p);
        mark("sc.short.bits");
        phi_j = std::borrow::Cow::Owned(fold_rows(&phi_j, m, c));
        bw = fold_rows(&bw, m, c);
        if !raw_bw.is_empty() {
            raw_bw = fold_rows(&raw_bw, m, c);
            id_j = fold_rows(&id_j, m, c);
        }
        cs.push(c);
    }
    drop(bw);
    let s_u: Vec<F128> = cs.iter().rev().copied().collect();
    mark("sc.short.elems");
    // The elements' tables at `s_u`: `R`'s weight and `ẑ`, a bit
    // element's subset sum of `eq(s_u, ·)` by its sixteen bytes.
    let e_u = eq_table(&s_u);
    // A task a block of elements, its runs found by their element
    // (`runs` is in element order).
    let mut wt = vec![F128::ZERO; n_elems];
    let weigh = |(blk, wt): (usize, &mut [F128])| {
        let lo = blk * ROUND_CHUNK;
        let (a, b) = (runs.partition_point(|r| r.0 < lo), runs.partition_point(|r| r.0 < lo + wt.len()));
        for &(e, list) in &runs[a..b] {
            wt[e - lo] = list.iter().fold(F128::ZERO, |acc, &(c, v)| acc + v * phi_j[c as usize % PACKING]);
        }
    };
    if n_elems < 2 * ROUND_CHUNK || rayon::current_num_threads() == 1 {
        weigh((0, &mut wt));
    } else {
        wt.par_chunks_mut(ROUND_CHUNK).enumerate().for_each(weigh);
    }
    // After the bit rounds `id_j` is `eq(s_u, ·)`, one value a bit.
    for &(col, v) in &raw_weight {
        wt[(col >> LOG_PACKING) as usize] += v * if raw_bw.is_empty() { F128::ZERO } else { id_j[col as usize % PACKING] };
    }
    drop(runs);
    drop(raw_runs);
    drop(weight);
    drop(raw_weight);
    let sums = morps_field::F2Map::new(&e_u);
    let zt: Vec<F128> = {
        let per: Vec<_> = (0..groups.len()).map(|g| (bits(g), field_at(g), fold_of(g), 1usize << groups[g].rest.nu_elems())).collect();
        (0..n_elems)
            .into_par_iter()
            .map(|e| {
                let (g, e) = (e >> n_e, e & ((1 << n_e) - 1));
                let Some((bits, field_at, fold, len)) = per.get(g) else { return F128::ZERO };
                if e >= *len {
                    return F128::ZERO;
                }
                match field_at(e) {
                    Some(f) => f * e_u[0],
                    None => fold.iter().enumerate().fold(F128::ZERO, |acc, (c, &k)| acc + k * sums.apply(bits(c, e))),
                }
            })
            .collect()
    };
    let mut es = Vec::with_capacity(n_e + stack.gamma);
    let mut wz = DensePair::new(wt, zt);
    for _ in 0..n_e + stack.gamma {
        let c = wz.message();
        p.run_phase(PAIR, 0, |s| s.message(RoundPair::new(c)));
        mark("sc.short.riders");
        let r = morps_sumcheck::fold::ride(riders, p);
        mark("sc.short.elems");
        wz.fold(r);
        es.push(r);
    }
    let (wt, zt) = wz.terminal();
    let s_e: Vec<F128> = es.iter().rev().copied().collect();
    let s: Vec<F128> = s_u.iter().chain(&s_e).copied().collect();
    // Each group's tiles at the landing and the child's coordinates: each
    // tile's child axis is its top one.
    mark("sc.short.tiles");
    let tiles: Vec<GroupTiles<F128>> = groups
        .iter()
        .zip_eq(tables)
        .zip_eq(fields)
        .map(|((shape, t), f)| {
            let (a, b, lg_f) = (shape.rest.lg_msg, shape.rest.lg_ch, shape.rest.lg_f);
            let pt = |lg: usize| -> Vec<F128> { s_u.iter().chain(&s_e[..lg]).chain(r_c).copied().collect() };
            // The group's block at `s_e[..lg_f] ‖ r_c`: its children's folded.
            let at_lg_f = |xs: &[F128]| {
                let mut v = xs.to_vec();
                v.resize(1usize << lg_f, F128::ZERO);
                eq_dot(&s_e[..lg_f], &v)
            };
            let phi = f.blocks.iter().zip_eq(&fold).fold(F128::ZERO, |acc, (xs, &k)| acc + k * at_lg_f(xs));
            // The accumulators at the landing: the two tiles agree there
            // exactly when every accumulator is the previous digest.
            let link_pt = link_point(&s, a, r_c);
            let t_link = eval_bits(t.link[0], link_pt.len(), &link_pt);
            morps_core::honest_assert_eq!(t_link, eval_bits(t.link[1], link_pt.len(), &link_pt), "sc: each accumulator is the previous digest");
            GroupTiles { t_msg: eval_bits(t.msg, LOG_PACKING + a + lg_k, &pt(a)), t_ch: eval_bits(t.ch, LOG_PACKING + b + lg_k, &pt(b)), phi, t_link }
        })
        .collect();
    // The application's tiles at the landing: none is per child, and the
    // child-state block holds each group's tile in slot order.
    let app_t: Vec<F128> = match groups[0].rest.app {
        Some(ab) => {
            let at = |t: &[u64], lg: usize| eval_bits(t, LOG_PACKING + lg, &s_u.iter().chain(&s_e[..lg]).copied().collect::<Vec<_>>());
            let lg_tile = ab.lg_child - stack.gamma;
            let states = tables[0].app[2].chunks(2 << lg_tile).map(|t| at(t, lg_tile));
            [at(tables[0].app[0], ab.lg_pre), at(tables[0].app[1], ab.lg_dig)].into_iter().chain(states).collect()
        }
        None => Vec::new(),
    };
    // The weight at the landing is `R̃_bits` plus the `ũ` terms', whose
    // closed form the verifier evaluates: `R̃_bits` is the difference.
    let mut r_val = wt + u_terms[0].eta * u_weights(Constants::ring(), stack, &s, &u_terms.iter().map(|u| u.a).collect::<Vec<_>>());
    if u_terms[0].shape.sends_weight() {
        r_val += u_terms[0].eta.square() * weight_at_s(u_terms[0].shape, &s, u_terms[0].r_t);
    }
    let land = ShortLanding { s, r_val, tiles, app_t };
    debug_assert_eq!(
        zt,
        stacked_value(stack, &land, &fields.iter().map(|f| f.public.clone()).collect::<Vec<_>>(), tau_ties, [e_tau_g, er_g]),
        "sc: ẑ at the landing"
    );
    for (g, t) in land.tiles.iter().enumerate() {
        let app = &land.app_t[app_values(!land.app_t.is_empty(), g)];
        p.run_phase(tiles_phase(app.len()), 0, |s| {
            for &x in t.values().iter().chain(app) {
                s.message(ClaimedSum::new([x]));
            }
        });
    }
    land
}

/// **The accumulator pair's point** at the short sumcheck's landing `s`:
/// the seven bit coordinates, the low slot coordinate as the digest's
/// half, `SC.Messages`' block coordinates `s_e[3..lg_msg]`, then the
/// child's `r_c` (`docs/recursion.md` §3.5).
fn link_point<V: Clone>(s: &[V], lg_msg: usize, r_c: &[V]) -> Vec<V> {
    let (su, se) = s.split_at(LOG_PACKING);
    let slot_bits = morps_hash::SLOTS.trailing_zeros() as usize;
    su.iter().chain(&se[..1]).chain(&se[slot_bits..lg_msg]).chain(r_c).cloned().collect()
}

/// The claims from the run's values ([`ScClaims`]): the landing `r`
/// over the row bits, the view rounds' `v*` and `r_cg` over the child's
/// and the group's, the landing ([`ScLanding`]), the short sumcheck's
/// ([`ShortLanding`]), and each child's point.
fn claims<V: Arith>(
    k: Constants<V>,
    stack: &Stack<'_>,
    (r_lsb, vs, r_cg): (&[V], &[V], &[V]),
    land: &ScLanding<V>,
    riders: Vec<V>,
    ShortLanding { s, r_val, tiles, app_t }: ShortLanding<V>,
    points: Vec<ScPoint<V>>,
) -> ScClaims<V> {
    let ev = view_weights(vs);
    // The Aux share of each view: the full value less the other blocks'.
    // `C` reads the cells alone, and the ties' view none. Over several
    // children each is the children's folded at `r_cg`, so the claim row
    // is on the stacked views, at the child's and group's coordinates too.
    let [a, b, c] = &land.views;
    let [sa, sb, sc, _] = &land.shares;
    let aux = [a.add(sa), b.add(sb), c.add(sc), V::zero()];
    let value = ev.iter().zip_eq(&aux).fold(V::zero(), |s, (e, x)| s.add(&e.mul(x)));
    let row: Vec<V> = r_lsb.iter().chain(vs).cloned().collect();
    let r_c = &r_cg[..stack.lg_k];
    let (su, se) = s.split_at(LOG_PACKING);
    let tile = |lg: usize| -> Vec<V> { su.iter().chain(&se[..lg]).chain(r_c).cloned().collect() };
    let owed = stack
        .groups
        .iter()
        .enumerate()
        .flat_map(|(g, shape)| points[g * shape.arity..(g + 1) * shape.arity].iter().flat_map(move |point| owed_claims(k, shape, point)));
    ScClaims {
        owed: owed.collect(),
        at: r_lsb.to_vec(),
        views: Claim { point: row.iter().chain(r_cg).cloned().collect(), eval: value },
        riders,
        rest: Claim { point: row.iter().chain(&s).cloned().collect(), eval: r_val },
        msg: stack.groups.iter().zip_eq(&tiles).map(|(g, t)| Claim { point: tile(g.rest.lg_msg), eval: t.t_msg.clone() }).collect(),
        ch: stack.groups.iter().zip_eq(&tiles).map(|(g, t)| Claim { point: tile(g.rest.lg_ch), eval: t.t_ch.clone() }).collect(),
        link: stack.groups.iter().zip_eq(&tiles).map(|(g, t)| Claim { point: link_point(&s, g.rest.lg_msg, r_c), eval: t.t_link.clone() }).collect(),
        app: match stack.groups[0].rest.app {
            Some(a) => [a.lg_pre, a.lg_dig]
                .into_iter()
                .chain(std::iter::repeat_n(a.lg_child - stack.gamma, stack.groups.len()))
                .zip_eq_lazy(app_t)
                .map(|(lg, eval)| Claim { point: su.iter().chain(&se[..lg]).cloned().collect(), eval })
                .collect(),
            None => Vec::new(),
        },
        block: stack
            .groups
            .iter()
            .zip_eq(&tiles)
            .map(|(g, t)| Claim { point: se[..g.rest.lg_f].iter().chain(r_c).cloned().collect(), eval: t.phi.clone() })
            .collect(),
        points,
    }
}

/// The verifier's run over the groups of `stack`, in any domain: the same
/// phases at the same transcript positions, the relations emitted, and
/// the claims.
///
/// Of `sc` ([`ScChecking`]): `block` is the stacked committed block's
/// cells as the domain reads them ([`Stack::stacked_len`]: committed
/// unknowns in a recording domain, the children's values in a deciding
/// one); `public` is the parent's public input (key elements, parameters,
/// then state, [`Verifier::key`], [`Verifier::params`], [`Verifier::state`]:
/// its first tape inputs); `riders`
/// are the incoming claims on `V` riding its rows, zeroizers in the host's
/// order; `rest` the incoming claims on `R`'s bit form at its own cubes,
/// joint points `col ‖ row`; `joins` the owed claims riding after them
/// ([`Joins`]). The argument `rest` is `R_bits`' leaf. The messages are
/// read off the handle's stream in the shape's count, so a stream of
/// another shape is refused.
pub fn check<D: Domain>(v: &mut Verifier<D>, stack: &Stack<'_>, sc: &ScChecking<'_, D::Val>, rest: &dyn Leaf) -> Result<ScClaims<D::Val>, VerifyError> {
    let ScChecking { block, riders, rest: rest_in, joins, .. } = *sc;
    let (groups, k_n, lg_k, lg_cg) = (&stack.groups, stack.n_children(), stack.lg_k, stack.lg_k + stack.gamma);
    let shape0 = &groups[0];
    let n_host = stack.nu + VIEW_ROUNDS;
    let (n_rc, n_rr) = (stack.nu_cols(), 2 + stack.nu);
    if block.len() != stack.stacked_len() {
        return Err(format!("sc: {} committed cells, the stacked block is {}", block.len(), stack.stacked_len()).into());
    }
    // A claim on `V` joins only with its rows at least this run's and
    // every row past them the constant zero: then it is a claim on `V`'s
    // rows here, at the landing's own coordinates.
    let on_views = |o: &Owed| {
        let rows = o.call.matrix_dims().map_or(0, |(r, _)| r);
        rows >= n_host && rows <= o.point.len() && o.point[n_host..rows].iter().all(|c| *c == Coord::Const(F128::ZERO))
    };
    if riders.iter().any(|r| r.betas.len() != n_host)
        || rest_in.iter().any(|c| c.at.dims() != (n_rr, n_rc))
        || joins.rest.iter().any(|&k| stack.owed(k).is_none_or(|(_, o)| o.point.len() != n_rr + n_rc))
        || joins.views.iter().any(|&k| stack.owed(k).is_none_or(|(_, o)| !on_views(o)))
    {
        return Err("sc: the round challenges or the riders are not the shape's".into());
    }
    let order = host_order(stack.nu);
    // The verifier's phase marks (`morps_core::probe`), names only.
    mark("v.sc.rounds");
    // Each child's committed block, and the public input, key, parameters
    // then state: every child's.
    let points: Vec<ScPoint<D::Val>> = (0..k_n)
        .map(|k| {
            let (g, c) = stack.child(k);
            let shape = &groups[g];
            ScPoint::of_block(shape, shape.child_block(stack.window(block, g), c), sc.public)
        })
        .collect::<Result<_, _>>()?;
    let tau = v.challenges(stack.nu + lg_cg);
    let (tau_cg, tau_j) = tau.split_at(lg_cg);
    let (tau_c, tau_g) = tau_cg.split_at(lg_k);
    let tau_ties = tie_points(groups, |n| v.challenges(n));
    // `R`'s claims: the incoming, then the owed ones the committed blocks
    // make (`docs/recursion.md` §4.3), each `col ‖ row`; as riders on its
    // rows, zeroizers in the host's order.
    let owed: Vec<Claim<D::Val>> = (0..k_n).flat_map(|k| owed_claims(v.constants(), groups[stack.child(k).0], &points[k])).collect();
    let joined = joined(stack, &owed, joins);
    let rest_all: Vec<MatClaim<D::Val>> = rest_in.iter().cloned().chain(joined.rest).collect();
    let rest_rows: Vec<RiderIn<D::Val>> = rest_all.iter().map(|c| RiderIn { betas: c.at.rows_in(&order), sigma: c.value.clone() }).collect();

    // The vector MLEs: one stripped rider a vector a child, each from its
    // scalar, its zeroizers [`VectorShape::betas`].
    let n_rounds = stack.nu + lg_cg;
    let k_c = v.constants();
    let vec_betas: Vec<Vec<D::Val>> = points
        .iter()
        .enumerate()
        .flat_map(|(k, point)| groups[stack.child(k).0].vectors().iter().map(move |vs| (k, point, vs)))
        .map(|(k, point, vs)| {
            let at: Vec<D::Val> = vs
                .point
                .iter()
                .map(|x| match *x {
                    Coord::Const(k) => k_c.constant(k),
                    Coord::Cell(j) => point.points[j as usize].clone(),
                })
                .collect();
            vs.betas(stack.nu, lg_cg, k, &at)
        })
        .collect();
    let mut vec_sigma: Vec<D::Val> = points.iter().flat_map(|q| q.vectors.iter().cloned()).collect();
    let n_vr = vec_betas.len();
    let read_vec = |v: &mut Verifier<D>| -> Result<Vec<Vec<D::Val>>, VerifyError> {
        if n_vr == 0 {
            return Ok(Vec::new());
        }
        v.run_phase(VEC_PAIRS, n_vr, |src| (0..n_vr).map(|_| Ok(src.message::<RoundPair>()?[..RoundPair::ARITY].to_vec())).collect())
    };
    let step_vec = |vec_sigma: &mut [D::Val], pairs: &[Vec<D::Val>], k: usize, r: &D::Val| {
        for ((sig, pair), b) in vec_sigma.iter_mut().zip_eq(pairs).zip_eq(&vec_betas) {
            *sig = morps_sumcheck::hadamard::stripped_step(sig, &b[n_rounds - 1 - k], pair, r);
        }
    };

    // `V`'s claims: the incoming, then the owed ones the blocks make, each
    // its rows in the host's order.
    let view_rows: Vec<RiderIn<D::Val>> = joined.views.iter().map(|c| RiderIn { betas: c.at.rows_in(&order), sigma: c.value.clone() }).collect();
    let view_riders: Vec<RiderIn<D::Val>> = riders.iter().chain(&view_rows).cloned().collect();
    // Every rider of the run, the views' then `R`'s row halves, and their
    // chains under the pairs.
    let row_pairs = row_pairs(stack, joins, riders.len(), rest_in.len());
    let pair_w = pair_weight(tau_j);
    let all: Vec<&RiderIn<D::Val>> = view_riders.iter().chain(&rest_rows).collect();
    let mut chains = morps_sumcheck::fold::paired_heads(&all, &row_pairs, &pair_w);
    // The `ũ` streams, one a child: its `U` eq-stripped over the column
    // cube at its committed zeroizers `ξ_c`, top first, on its group's
    // first `ν_c` rounds.
    let nc: Vec<usize> = (0..k_n).map(|k| groups[stack.child(k).0].row.nu_c).collect();
    let xi: Vec<&[D::Val]> = points.iter().enumerate().map(|(k, q)| &q.cell[groups[stack.child(k).0].nu_rows()..]).collect();
    let mut sigma_u: Vec<D::Val> = points.iter().map(|q| q.u.clone()).collect();
    // Host round `k`, `fold::ride_check` over the prover's three phases:
    // the views' riders' scalars, `R`'s, and on each group's first `ν_c`
    // rounds `ũ`'s; on the shared rounds the vector riders' pairs; the
    // challenge; then `ũ`'s advance and the riders' at their zeroizer for
    // round `k`.
    let mut ride = |v: &mut Verifier<D>, k: usize| {
        let coord = n_host - 1 - k;
        let fs = morps_sumcheck::fold::read_rider_scalars(v, RiderPair::round_scalars(&row_pairs, all.len()))?;
        let fu = morps_sumcheck::fold::read_rider_scalars(v, nc.iter().filter(|&&n| k < n).count())?;
        let pairs = if k < stack.nu { read_vec(v)? } else { Vec::new() };
        let r = v.challenge();
        let live = sigma_u.iter_mut().zip_eq(&xi).zip_eq(&nc).filter(|(_, n)| k < **n);
        for (((su, x), n), f) in live.zip_eq_lazy(&fu) {
            *su = rider_step(su, &r, &x[n - 1 - k], f);
        }
        morps_sumcheck::fold::step_paired(&all, &row_pairs, &mut chains, coord, (&r, fs));
        Ok::<_, VerifyError>((r, pairs))
    };
    // The shared rounds, host rounds `0..ν`, then the child and group
    // rounds, the Hadamard sumcheck's alone but for the vector riders:
    // after every stream has landed. The claim: the constrained rows and
    // the ties zero.
    let (at, sigma_h) = v.phased_sum_rounds::<GateRound>("sc", (ROUND, 0), n_rounds, D::Val::zero(), |v, k| {
        let (r, pairs) = if k < stack.nu {
            ride(v, k)?
        } else {
            let pairs = read_vec(v)?;
            (v.challenge(), pairs)
        };
        step_vec(&mut vec_sigma, &pairs, k, &r);
        Ok(r)
    })?;
    let [r_lsb, r_cg] = morps_sumcheck::hadamard::landing(at.as_bound(), stack.nu);
    let (r_c, r_g) = r_cg.split_at(lg_k);

    // The constrained rows' part of the landing weight, in closed form.
    let w = group_weights(tau_g, r_g, groups.len());
    let prefix = landing_prefix(stack, &w, tau_j, &r_lsb);
    // The application's part of the weight: its transition weight is sent
    // with the landing, or one with a single transition.
    let app = !shape0.app.shape.is_none();
    let r_t_end = (shape0.app.shape.lg_rows + shape0.app.shape.lg_t) as usize;
    let r_t: Vec<D::Val> = if !app { Vec::new() } else { r_lsb[shape0.app.shape.lg_rows as usize..r_t_end].to_vec() };
    let weight_one = v.constants().constant(F128::ONE);
    let sends = shape0.sends_weight();
    let land = v
        .run_phase(LAND, shape0.landing_len(), |src| {
            let land = ScLanding::read(src, sends)?;
            let e = land.weight.clone().unwrap_or_else(|| weight_one.clone());
            let prefix = prefix.add(&app_weight(shape0, &w, tau_j, &r_lsb, &e));
            // `P` is the views' product, and the run's terminal is `μ`'s weight
            // on `P + C`; each vector rider lands on the rows' `P + C`.
            let ([a, b, c], [.., ties]) = (&land.views, &land.shares);
            for rel in morps_sumcheck::hadamard::landing_relations_direct(&sigma_h, (tau_c, r_c), &prefix, ties, [a, b, c, &land.p]) {
                src.emit(rel);
            }
            let v_at = land.p.add(c);
            for sig in &vec_sigma {
                src.emit(sig.add(&v_at));
            }
            Ok(land)
        })
        .map_err(morps_core::error::at("sc: landing"))?;

    // The view rounds, host rounds `ν..ν + 2`: the riders alone.
    let vs: Vec<D::Val> = (stack.nu..n_host).map(|k| ride(v, k).map(|(r, _)| r)).collect::<Result<_, _>>()?;
    // Each rider's value at the landing: its chain's end, or for a pair
    // `ρ`, `R`'s half, as read, and `V`'s half the chain's end less `w·ρ`.
    let landed = morps_sumcheck::fold::read_rider_scalars(v, row_pairs.len())?;
    let mut ends: Vec<Option<D::Val>> = vec![None; all.len()];
    for (end, (a, _)) in chains.iter().zip_eq(morps_sumcheck::fold::units(all.len(), &row_pairs)) {
        ends[a] = Some(end.clone());
    }
    for (pair, rho) in row_pairs.iter().zip_eq(landed) {
        ends[pair.first] = ends[pair.first].as_ref().map(|g| g.add(&pair_w.mul(&rho)));
        ends[pair.second] = Some(rho);
    }
    let mut ends = ends.into_iter().map(|e| e.expect("every rider is a chain's or a pair's second"));
    let values: Vec<D::Val> = ends.by_ref().take(view_riders.len()).collect();
    let rest_values: Vec<D::Val> = ends.collect();
    let row_pt: Vec<D::Val> = r_lsb.iter().chain(&vs).cloned().collect();
    let ev = view_weights(&vs);
    let sigma = ev.iter().zip_eq(&land.shares).fold(D::Val::zero(), |s, (e, x)| s.add(&e.mul(x)));
    // `η`: the short sumcheck proves `S + η·Σ eq(r_cg, ·)·ū(a)`, each
    // stream's landing `a` the top `ν_c` coordinates of `r`, so each
    // group's one claim on its `SC.Messages` covers every child's row too.
    let eta = v.challenge();
    let (u0, us) = sigma_u.split_first().expect("a child");
    let e_term = land.weight.clone();
    let e_c = morps_core::mle::eq_table_in(&r_cg);
    let u = us.iter().zip_eq(&e_c[1..=us.len()]).fold(u0.mul(&e_c[0]), |acc, (x, e)| acc.add(&x.mul(e)));

    // The short sumcheck, `R`'s claims' column halves riding it from
    // where their rows landed.
    let so = short_order(n_rc);
    let rest_cols: Vec<RiderIn<D::Val>> = rest_all
        .iter()
        .zip_eq(&rest_values)
        .map(|(c, sigma)| RiderIn { betas: morps_core::claim::coords_in_host_order(c.at.cols(), &so), sigma: sigma.clone() })
        .collect();
    let mut rest_vals: Vec<D::Val> = rest_cols.iter().map(|r| r.sigma.clone()).collect();
    mark("v.sc.short");
    let (s_rev, sigma_s) = v.phased_sum_rounds::<RoundPair>(
        "sc: short",
        (PAIR, 0),
        n_rc,
        match &e_term {
            // The transition weight reads group 0's elements of `ẑ`, at
            // `eq(r_g, 0)` past one group.
            Some(e) => sigma.add(&eta.mul(&u)).add(&eta.square().mul(&r_g.iter().fold(e.clone(), |a, x| a.add(&a.mul(x))))),
            None => sigma.add(&eta.mul(&u)),
        },
        |v, k| morps_sumcheck::fold::ride_check(v, &rest_cols, &mut rest_vals, k),
    )?;
    let s_rev = s_rev.as_bound();
    // The bit coordinates were bound first, then the elements', each top
    // first: `s = rev(bits) ‖ rev(elements)`.
    let s: Vec<D::Val> = s_rev[..LOG_PACKING].iter().rev().chain(s_rev[LOG_PACKING..].iter().rev()).cloned().collect();
    let r_val = v.leaf(rest, &row_pt.iter().chain(&s).cloned().collect::<Vec<_>>())?[0].clone();
    // The weight at the landing: `R̃_bits` and the `ũ` terms', each row
    // weight at its public `a` ([`u_weight`]).
    let a: Vec<&[D::Val]> = groups.iter().map(|g| &r_lsb[stack.nu - g.row.nu_c..]).collect();
    let weight = r_val.add(&eta.mul(&u_weights(v.constants(), stack, &s, &a)));
    let weight = if sends { weight.add(&eta.square().mul(&weight_at_s(shape0, &s, &r_t))) } else { weight };
    let publics: Vec<Vec<D::Val>> = (0..groups.len()).map(|g| public_values(&points[g * shape0.arity])).collect();
    let (e_tau_g, e_r_g) = (morps_core::mle::eq_table_in(tau_g), morps_core::mle::eq_table_in(r_g));
    // Each group's tiles, a phase each; the last phase carries the
    // landing's relations.
    let mut tiles: Vec<GroupTiles<D::Val>> = Vec::with_capacity(groups.len());
    let mut app_t = Vec::new();
    let mut short = None;
    for g in 0..groups.len() {
        let n_app = app_values(app, g).len();
        v.run_phase(tiles_phase(n_app), 0, |src| {
            let mut x = || src.scalar::<ClaimedSum>();
            tiles.push(GroupTiles { t_msg: x()?, t_ch: x()?, phi: x()?, t_link: x()? });
            for _ in 0..n_app {
                app_t.push(x()?);
            }
            if g + 1 < groups.len() {
                return Ok(());
            }
            let land = ShortLanding { s: s.clone(), r_val: r_val.clone(), tiles: std::mem::take(&mut tiles), app_t: std::mem::take(&mut app_t) };
            src.emit(sigma_s.add(&weight.mul(&stacked_value(stack, &land, &publics, &tau_ties, [&e_tau_g, &e_r_g]))));
            // Every claim on `R` landed on `R` at the same point.
            for val in &rest_vals {
                src.emit(val.add(&land.r_val));
            }
            short = Some(land);
            Ok(())
        })
        .map_err(morps_core::error::at("sc: tiles"))?;
    }
    let short = short.expect("a group's tiles");
    Ok(claims(v.constants(), stack, (&r_lsb, &vs, &r_cg), &land, values, short, points))
}

/// **The short sumcheck's cut loop is the serial one**: [`bit_weights`]
/// on a one-thread pool (one block of powers, the serial loop) against an
/// eight-thread one (eight blocks, each reading every run), over two
/// children with field elements among the bit elements.
#[cfg(test)]
mod par_tests {
    use super::*;
    use morps_core::testing::SplitMix;

    #[test]
    fn the_cut_short_rounds_are_the_serial_loops() {
        let mut s = SplitMix(0x5C_0B17);
        // Runs over 300 elements, a power each entry, the first 40 field
        // elements; two children's bits.
        let mut entries: Vec<(u64, F128)> = (0..300u64).flat_map(|e| (0..5).map(move |k| ((e << 7) | ((e * 7 + k * 31) & 127), F128::ZERO))).collect();
        entries.sort_unstable_by_key(|x| x.0);
        entries.dedup_by_key(|x| x.0);
        for x in entries.iter_mut() {
            x.1 = s.f128();
        }
        let runs = element_runs(&entries);
        let words: Vec<u128> = (0..600).map(|_| u128::from(s.word()) | (u128::from(s.word()) << 64)).collect();
        // The last 50 elements hold the same bits in both children, as an
        // application's tiles do.
        let bits = |c: usize, e: usize| words[if e >= 250 { e } else { c * 300 + e }];
        let fields: Vec<F128> = (0..40).map(|_| s.f128()).collect();
        let field_at = |e: usize| fields.get(e).copied();
        // An eq table's: its coefficients sum to one.
        let r = s.f128();
        let fold = [F128::ONE + r, r];
        let on = |threads: usize, shared: &(dyn Fn(usize) -> bool + Sync)| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| bit_weights(&runs, &bits, &field_at, (&shared, F128::ONE), &fold))
        };
        let one = on(1, &|_| false);
        assert!(one.iter().any(|x| !x.is_zero()), "the weights are not all zero");
        assert_eq!(on(8, &|_| false), one, "bit_weights: eight blocks are one");
        assert_eq!(on(1, &|e| e >= 250), one, "bit_weights: a shared element summed once is every child's");
        assert_eq!(on(8, &|e| e >= 250), one, "bit_weights: shared, eight blocks are one");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The `ũ` term's row weight is its sum** (`sc::row_weight`): the
    /// carry chain and the shared suffixes against `Σ_c eq(ξ, c)·eq(e, at +
    /// phys(c))` summed out, over a witness block and a ragged run of single
    /// cells past a skipped block, at row starts aligned and not — every
    /// multiple of eight below 256, the transcript's block granularity — and
    /// with the multiplications it records within the chain's bound.
    #[test]
    fn the_row_weight_is_its_sum() {
        use morps_core::sym::Arith;
        use morps_core::trace::{Trace, Traced};
        let mut s = morps_core::testing::SplitMix(0x0B0E);
        let (nu_c, lg) = (6usize, 9usize);
        let pieces = vec![Piece { col: 0, elem: 0, len: 32 }, Piece { col: 32, elem: 40, len: 3 }, Piece { col: 36, elem: 44, len: 5 }];
        let (xi, e) = (s.point(nu_c), s.point(lg));
        for at in (0..256u64).step_by(8) {
            let map = RowMap { nu_c, at, pieces: pieces.clone() };
            let want = pieces.iter().flat_map(|q| (0..q.len).map(move |i| (q.col + i, at + q.elem + i))).fold(F128::ZERO, |acc, (c, x)| {
                let eq = morps_core::mle::eq_at::<F128>;
                acc + eq(&xi, c) * eq(&e, x)
            });
            assert_eq!(row_weight(&map, &xi, &e), want, "at = {at}");
        }
        // Traced at an unaligned start: the chain's products and the
        // suffixes', each once — four a chain bit, one a suffix node.
        let mut t = Trace::new();
        let (xt, et): (Vec<Traced>, Vec<Traced>) = (xi.iter().map(|&x| t.input(x)).collect(), e.iter().map(|&x| t.input(x)).collect());
        let map = RowMap { nu_c, at: 8 * 13, pieces: pieces.clone() };
        let got = row_weight(&map, &xt, &et);
        assert_eq!(got.public(), Some(row_weight(&map, &xi, &e)));
        t.output(&got);
        let muls = morps_core::audit::audit(&t.take_tape()).muls;
        println!("row weight: {muls} multiplications");
        assert!(muls <= 50, "{muls} multiplications for a 32-column block and 8 cells");
        // The whole term at a landing: the packing weight's six products and
        // two more on top of the row's.
        let mut t = Trace::new();
        let s_pt: Vec<Traced> = s.point(LOG_PACKING + lg + 1).iter().map(|&x| t.input(x)).collect();
        let xt: Vec<Traced> = xi.iter().map(|&x| t.input(x)).collect();
        let shape_row = RowMap { nu_c, at: 8 * 13, pieces };
        let w = u_weight(Constants::ring(), &shape_row, lg, &s_pt, &xt);
        t.output(&w);
        let all = morps_core::audit::audit(&t.take_tape()).muls;
        assert_eq!(all, muls + 6 + 2, "the packing weight and the indicator on top of the row weight");
    }
}
