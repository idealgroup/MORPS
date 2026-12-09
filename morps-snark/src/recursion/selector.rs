//! The selector pipeline as a level statement (`docs/selector-level.md`
//! §5, which has the host table): [`RegionStatement`] is the verifier's half
//! and `RegionStatementProver` the prover's, over
//! [`morps_iop::keccak::region::pipeline`]'s eight phases; the deployed proof's
//! statement (`crate::recursion::proof`).
//!
//! The run is every consumer in list order ([`RegionStatement::consumers`]),
//! each binding its own values; the pipeline over the gathered claims; then
//! the statement's folds on one round schedule
//! (`docs/recursion.md` §5). The SC
//! consumer's child's owed claims ([`super::owed`]) join the host of the
//! level's own claim on the same object where there is one (§4.3; a late
//! rider is a [`LateRider`]) and otherwise fold one fold per cube. The SC
//! consumer's committed block is the first cells of the level's `z`
//! ([`StatementHost::cells`], §3.2); nothing about it is sent.
//!
//! [`StatementHost::cells`]: crate::StatementHost::cells
//!
//! It absorbs nothing of its shape (`docs/transcript.md` rule 2) and no
//! claim's region or point, and reads its public item (key, parameters and
//! state) first
//! (`docs/recursion.md` §7.1). It decides nothing on the host, so its check
//! in the recording domain ([`Statement::check`]) is the real check. A
//! caller that is not a level can pass chosen claim sets to
//! `region::pipeline` directly ([`Sets`](morps_iop::keccak::region::pipeline::Sets)).

use crate::recursion::sc::{self as sc_check, Joins, Owed};
use crate::wiring::padded::Coord;
use crate::wiring::padded::ViewsBits;
use crate::{Folded, Hosted, LateRider, PerHost, Statement, StatementHost, StatementIn, StatementOut, StatementProver, StatementProving};
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::{DeferredCall, OwedClaim, ProofConfig};
use morps_core::claim::{MatClaim, MatrixId};
use morps_core::error::VerifyError;
use morps_core::sym::{Arith, Claim, Domain, Leaf, Sinks, one_output};
use morps_field::ZipEq;
use morps_iop::keccak::live::Live;
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::fold::{CheckJob, FoldJob, FoldStatement, PublicStream, Rider, RiderIn, RiderPair, StreamGroup};
use morps_sumcheck::linrows::RowClaim;
use morps_sumcheck::matrix::FoldMatrixProver;

use morps_iop::keccak::layout::STATE_VARS;

use super::consumer::{self, Consumer, ScConsumer, ScMade, ScProving, ScStep, ScWitness};
use super::lower::{Matrices, Role};
use super::owed::{Absorb, OwedObject, OwedPlan, Route};
use morps_iop::keccak::chain::{Riding, RidingIn};
use morps_iop::keccak::region::fixed::FixedVector;
use morps_iop::keccak::region::layout::HashLayout;
use morps_iop::keccak::region::pipeline::{self, Params, Reached};
use morps_iop::keccak::region::tables::HashTables;
#[cfg(any(test, feature = "testing"))]
use morps_sumcheck::fold::Schedule;

// --------------------------------------------------------- the shape

/// The selector pipeline as a level statement, the verifier's half: shape
/// only (the layout, the consumers and their tiles, the level's numbering
/// of the objects the outgoing claims name). `Copy`, so a driver can build
/// the prover's half from it.
#[derive(Clone, Copy)]
pub struct RegionStatement<'a> {
    /// The region layout the tiles' boxes are cut from.
    pub layout: &'a std::sync::Arc<HashLayout>,
    /// The consumers, run in this order before the pipeline
    /// ([`super::consumer`]; [`consumer::claimed`]'s rules).
    pub consumers: &'a [Consumer],
    /// Which of the level's objects each outgoing claim names ([`Params`]).
    /// The split's `X` claim is discharged inside the run (phase 4b).
    pub params: Params,
    /// The dense layout of the committed witness `D`
    /// (`docs/hash-layout.md` §8.1, §8.2): `X = G·D + c`, so the claim row on
    /// the unpack matrix carries `X̃ − c̃` (`RegionStatement::row`).
    pub dense: &'a morps_iop::keccak::dense::DenseLayout,
    /// The deferred vectors the fixed-bytes claims read,
    /// [`morps_iop::keccak::region::fixed::vectors`]`(layout)`, from which a native verifier
    /// answers their contraction leaves (`docs/transcript.md` §3).
    pub file: &'a [FixedVector],
    /// The objects the SC consumer's child owes claims on, one per distinct
    /// object its deferred calls read, in first-call order
    /// ([`super::owed::calls`], `docs/recursion.md` §4). An
    /// object one of the level's own hosts takes is held and not read
    /// (`docs/recursion.md` §4.3).
    /// Empty without an SC consumer.
    pub owed: &'a [OwedObject<'a>],
    /// The level's configuration: its dims and digests name the level's own
    /// call on each hosted matrix (the lincheck's claim-row leaf), which an
    /// owed claim must match to join that host (§4.3).
    pub config: &'a ProofConfig,
    /// The children's `Aux` run, each group's block at its capacity
    /// ([`crate::recursion::proof::AuxRun`]); [`crate::recursion::proof::NO_AUX`]
    /// for a level with no SC consumer.
    pub aux: &'a crate::recursion::proof::AuxRun,
    /// The network parameters its walk reads ([`crate::recursion::lower::Lowered::n_params`]).
    pub n_params: usize,
}

/// The statement's folds as both sides state them
/// (`RegionStatement::fold_plan`).
pub struct FoldPlan<V> {
    /// Each fold's statement, in schedule order.
    pub stmts: Vec<FoldStatement>,
    /// Each fold's claims, in wire order.
    pub claims: Vec<Vec<MatClaim<V>>>,
    /// The streams sent as one (`RegionStatement::stream_groups`).
    pub groups: Vec<StreamGroup>,
}

/// A child, as its group and its place there, and a point of one of its
/// owed claims, as the shape names its coordinates
/// ([`RegionStatement::stream_groups`]).
type ChildPoint = ((usize, usize), Vec<Coord>);

/// **What the pipeline and the statement's folds leave**, both sides
/// ([`RegionStatement::fold_outputs`]).
struct FoldOutputs<V> {
    /// The claim rows: the witness layer's landing, then the SC
    /// consumer's row of the views.
    rows: Vec<RowClaim<V>>,
    /// The outgoing claims on the matrices the statement folds entirely.
    mapped: Vec<(MatrixId, MatClaim<V>)>,
    /// The owed claims no fold of the level took.
    owed: Vec<OwedClaim<V>>,
    /// The riders' values at the witness layer's landing point.
    riders: Vec<V>,
}

/// **One host's riders** (`docs/recursion.md` §4.3): the parent's claims
/// on the hosted matrix, incoming, then the owed claims joined after them.
/// The host's walk takes them as one slice ([`Self::all`]) and returns one
/// value a rider in the same order. A walk that joins owed riders of its
/// own after these ([`Self::joined_in_walk`]) returns theirs after these
/// values, counted with the owed.
struct HostRiders<T> {
    /// The incoming riders, then the owed ones.
    all: Vec<T>,
    /// How many of [`Self::all`] are incoming.
    n_incoming: usize,
    /// How many owed riders the walk joins after [`Self::all`].
    n_walk: usize,
}

impl<T> HostRiders<T> {
    /// The incoming riders, no owed one yet.
    fn new(incoming: Vec<T>) -> Self {
        Self { n_incoming: incoming.len(), all: incoming, n_walk: 0 }
    }

    /// The owed riders, after the incoming ones.
    fn join(&mut self, owed: impl IntoIterator<Item = T>) {
        self.all.extend(owed);
    }

    /// These riders, and `n` owed ones the host's walk joins after them.
    fn joined_in_walk(self, n: usize) -> Self {
        Self { n_walk: n, ..self }
    }

    /// Every rider, the walk's slice.
    fn all(&self) -> &[T] {
        &self.all
    }

    /// Every rider, the walk's slice, for a walk that binds them.
    fn all_mut(&mut self) -> &mut [T] {
        &mut self.all
    }

    /// The incoming riders.
    fn incoming(&self) -> &[T] {
        &self.all[..self.n_incoming]
    }

    /// The owed riders.
    fn owed(&self) -> &[T] {
        &self.all[self.n_incoming..]
    }

    /// The walk's `values`, one a rider in its order, in the same two
    /// groups.
    ///
    /// # Errors
    ///
    /// If `values` is not one a rider, the walk's joined ones among them.
    fn split<W>(&self, values: Vec<W>) -> Result<HostRiders<W>, String> {
        let n = self.all.len() + self.n_walk;
        if values.len() != n {
            return Err(format!("a host's riders: {} values for {n} riders", values.len()));
        }
        Ok(HostRiders { all: values, n_incoming: self.n_incoming, n_walk: 0 })
    }
}

/// Each statement fold's objects, in schedule order
/// ([`RegionStatement::fold_statements`]): with System steps that made
/// claims, each one's `level.system` (`middle`) and then the owed cubes'
/// (`owed`); none without one.
fn fold_objects<T, V>(made: &[ScMade<V>], middle: Vec<T>, owed: impl FnOnce() -> Vec<Vec<T>>) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    if !made.is_empty() {
        out.extend(middle.into_iter().map(|m| vec![m]));
        out.extend(owed());
    }
    out
}

/// **One owed claim of the level** (`docs/lowering.md` §5.6): its group,
/// its child there and its call's shape. The level's owed claims are
/// listed group by group, child by child, call by call
/// ([`RegionStatement::owed_list`]).
#[derive(Clone, Copy)]
struct OwedAt<'s> {
    /// The group whose System step's block makes it.
    group: usize,
    /// Its child in the group.
    child: usize,
    /// Its call and point, as the shape names them.
    owed: &'s Owed,
}

/// One group's window of the statement's committed block: its first cell
/// and its `log₂` width, `ScShape::stacked_len` rounded up
/// ([`RegionStatement::windows`], `docs/lowering.md` §5.3).
#[derive(Clone, Copy, Debug)]
struct Window {
    /// Its first cell, a multiple of its width.
    at: usize,
    /// `log₂` of its width.
    lg: usize,
}

impl RegionStatement<'_> {
    /// The instance axis's width.
    fn nu(&self) -> usize {
        self.layout.lay.nu
    }

    /// The claim row that leaves on the unpack matrix: the witness layer's
    /// landing claim `X̃(p) = v` restated over the committed witness, value
    /// `v − c̃(p)` (`docs/hash-layout.md` §8.2), `c̃` evaluated by
    /// `morps_iop::keccak::dense::constant_mle` in the claim's own ring,
    /// `framing` the framing leaf's output at `p` ([`Self::framing_leaf`]),
    /// each child's constants times its scale ([`Self::live`]).
    fn row<V: Arith>(&self, row: RowClaim<V>, framing: &[V], live: &Live<V>) -> RowClaim<V> {
        let c = morps_iop::keccak::dense::constant_mle(self.dense, &row.row, framing, live);
        RowClaim { value: row.value.add(&c), ..row }
    }

    /// **The scale of the hash constants** (`docs/recursion.md` §8):
    /// each child's validity flag, a cell of its System step's committed
    /// window of `block`, over the child's copy of its group's instance
    /// axis, an application's class left at one (`Live::stacked`); every
    /// constant itself without a System step.
    fn live<V: Arith>(&self, block: &[V]) -> Live<V> {
        let lay = &self.layout.lay;
        let systems = self.systems();
        if systems.is_empty() {
            return Live::ones_of(lay);
        }
        let parts = systems
            .iter()
            .zip_eq(self.windows())
            .zip_eq(&lay.groups)
            .map(|((c, w), a)| {
                let sh = &c.sc.shape;
                let own = &block[w.at..w.at + sh.stacked_len()];
                let flags = (0..sh.arity).map(|k| sh.child_block(own, k)[sh.at(sh.plan.widths.p.flag())].clone()).collect();
                Live::of(flags, a.lg_copy, lay.unshared().filter(|w| w.base >> a.lg == a.base >> a.lg))
            })
            .collect();
        Live::stacked(lay, parts)
    }

    /// The leaf `c̃` reads group `g`'s transcript's lane 16 through, a
    /// deferred call at the landing point
    /// (`morps_iop::keccak::region::fixed::framing_leaf`).
    fn framing_leaf(&self, g: usize) -> Result<morps_iop::keccak::region::fixed::FixedLeaf<'_>, String> {
        morps_iop::keccak::region::fixed::framing_leaf(self.layout, self.file, g)
    }

    /// The host's binding order over `X`'s index (the witness layer's,
    /// `docs/matrix-folding.md` §13.10); riders are built through
    /// [`morps_core::claim::coords_in_host_order`].
    fn order(&self) -> Vec<usize> {
        morps_iop::keccak::prover::witness_round_order(self.nu())
    }

    /// The System step's groups' consumers, in group order.
    fn systems(&self) -> Vec<&ScConsumer> {
        self.step().map_or_else(Vec::new, |s| s.groups.iter().collect())
    }

    /// The System step, over every group.
    fn step(&self) -> Option<&ScStep> {
        self.consumers.iter().find_map(Consumer::system)
    }

    /// **Each group's window of the committed block** (`docs/lowering.md`
    /// §5.3, `docs/stacked-groups.md` §5): group `g`'s stacked block at
    /// `g·2^w`, `w` the widest group's width
    /// ([`crate::recursion::sc::Stack::lg_window`]); one window at cell 0 at
    /// one group.
    fn windows(&self) -> Vec<Window> {
        let Some(step) = self.step() else { return Vec::new() };
        let lg = step.stack().lg_window();
        (0..step.groups.len()).map(|g| Window { at: g << lg, lg }).collect()
    }

    /// Group `g`'s cells of the committed block `block`.
    fn window_of<'v, V>(&self, block: &'v [V], g: usize) -> &'v [V] {
        let (w, c) = (self.windows()[g], self.systems()[g]);
        &block[w.at..w.at + c.sc.shape.stacked_len()]
    }

    /// **Each group's children's fold `α`**, off group `g`'s committed
    /// window, child `k`'s block `block(shape, g, k)`, at the point cells
    /// that copy the group's query step's challenges, by index
    /// ([`crate::recursion::sc::ScShape::challenges_of`]); none for a group
    /// without both a System step and a query step.
    fn fold_alphas<V: Clone>(&self, block: impl Fn(&crate::recursion::sc::ScShape, usize, usize) -> Vec<V>) -> Result<Vec<Vec<Vec<V>>>, String> {
        let steps: Vec<_> = self
            .consumers
            .iter()
            .filter_map(|c| match c {
                Consumer::Query(s) => Some(s),
                _ => None,
            })
            .collect();
        self.systems()
            .iter()
            .enumerate()
            .map(|(g, c)| match steps.get(g) {
                Some(s) => {
                    let shape = &c.sc.shape;
                    (0..shape.arity).map(|k| shape.challenges_of(&block(shape, g, k), &s.alphas)).collect()
                }
                None => Ok(Vec::new()),
            })
            .collect()
    }

    /// **The level's owed claims**: every group's children's, group by
    /// group, child by child, each child's calls in `Z` order
    /// (`docs/recursion.md` §10.6, `docs/lowering.md` §5.6).
    fn owed_list(&self) -> Vec<OwedAt<'_>> {
        self.systems()
            .into_iter()
            .enumerate()
            .flat_map(|(group, c)| (0..c.sc.shape.arity).flat_map(move |child| c.sc.shape.owed.iter().map(move |owed| OwedAt { group, child, owed })))
            .collect()
    }

    /// How the System step's owed claims fold ([`OwedPlan`]): a claim on an
    /// object the level takes itself joins its route ([`Self::routes`]),
    /// whichever group's child makes it, the rest fold by cube.
    ///
    /// # Errors
    ///
    /// If [`Self::owed`] is not the children's objects.
    pub fn owed_plan(&self) -> Result<OwedPlan, String> {
        let list = self.owed_list();
        if self.systems().is_empty() {
            return match self.owed.is_empty() {
                true => Ok(OwedPlan { calls: Vec::new(), joins: Vec::new(), folds: Vec::new() }),
                false => Err("the level holds objects of a child no SC consumer verifies".into()),
            };
        }
        let owed: Vec<Owed> = list.iter().map(|o| o.owed.clone()).collect();
        // A claim on a hosted matrix joins at the lincheck's dims, its rows
        // past the rows its rider binds the zero a claim row is padded with:
        // the unpack matrix's host's, and `V`'s the System step's rounds
        // alone (`sc::check`). A claim whose rows are not, a cube's or one
        // at a stacked `V`'s group coordinate, folds in a cube.
        let host = Statement::host(self);
        let routes = self.routes()?;
        let views = self.step().map(|s| (MatrixId(s.index()[0]), s.host_order().len()));
        let rows = |a: Absorb| match a {
            Absorb::Rows { host: d } if views.is_some_and(|(v, _)| v == d) => views.map(|(_, n)| n),
            Absorb::Rows { host: d } => host.hosted.iter().find(|h| h.matrix == d).map(|h| h.order.len()),
            _ => None,
        };
        if routes.iter().any(|r| matches!(r.absorb, Absorb::Rows { .. }) && rows(r.absorb).is_none()) {
            return Err("a rows route on a matrix the host does not host".into());
        }
        let plan = OwedPlan::of(&owed, self.owed, &routes, &rows)?;
        Ok(plan)
    }

    /// The level's numbering ([`Matrices`], M1), as this statement holds it.
    fn numbering(&self) -> Matrices {
        let systems = self.systems().iter().map(|c| c.index).collect();
        Matrices { params: self.params, systems }
    }

    /// Group `g`'s consumer.
    fn system(&self, g: usize) -> Option<&ScConsumer> {
        self.systems().get(g).copied()
    }

    /// The objects the level takes itself, one per [`Route`], in the route
    /// order of their numbering ([`Matrices::routed`], M2) — each as the call
    /// the level's own claim on it is (for a hosted matrix, the lincheck's
    /// claim-row leaf at [`Self::config`]'s dims), so an owed claim with the
    /// same call is on the same object (`docs/recursion.md` §4.3).
    ///
    /// # Errors
    ///
    /// Never, for these leaves.
    pub fn routes(&self) -> Result<Vec<Route>, String> {
        self.numbering().routed().into_iter().map(|(at, role)| self.route(at, role)).collect()
    }

    /// Matrix `at`'s route, its role `role`.
    fn route(&self, at: usize, role: Role) -> Result<Route, String> {
        let sc = |g| self.system(g).ok_or_else(|| format!("matrix {at}: no group {g}"));
        let step = || self.step().ok_or_else(|| format!("matrix {at}: no System step"));
        let (name, call) = match role {
            Role::Map => ("the map", DeferredCall::of(&morps_iop::keccak::chain::map_leaf())?),
            Role::System(g) => ("level.system", DeferredCall::of(&MatrixMleLeaf { matrix: sc(g)?.mats.middle.matrix(), digest: sc(g)?.mats.digests.middle })?),
            Role::Rest => ("R", DeferredCall::of(&MatrixMleLeaf { matrix: &ViewsBits::new(step()?.rest()), digest: step()?.digests()[1] })?),
            // The hosted matrices at the level's dims: the unpack matrix is
            // its file's, `V`'s bit form the System step's at them
            // (`crate::recursion::proof::ScBits::lifted`).
            Role::Unpack => ("unpack", DeferredCall::matrix_mle(self.config.matrix_dims(at), self.config.digests[at])),
            Role::Views => {
                let bits = crate::recursion::proof::ScBits::of(step()?);
                let lifted = bits.views_lifted(self.config);
                ("V", DeferredCall::of(&MatrixMleLeaf { matrix: &*lifted, digest: self.config.digests[at] })?)
            }
        };
        Ok(Route { name, call, absorb: role.absorb(at) })
    }

    /// **The owed claims the System step's own rounds take**
    /// (`docs/recursion.md` §4.3): those on `V`, whose columns go on to the
    /// lincheck, and those on `R`, of every group's children, by index into
    /// the level's owed list (`sc::Joins`).
    fn sc_joins(&self, plan: &OwedPlan) -> Joins {
        let views = self.step().map_or(&[][..], |s| plan.joined_claims(Absorb::Rows { host: MatrixId(s.index()[0]) }));
        Joins { views: views.to_vec(), rest: plan.joined_claims(Absorb::Short).to_vec() }
    }

    /// Owed claim `k`'s point as its shape names it: its group and child
    /// and its coordinates in the call's input order, rows then columns
    /// ([`Owed::point`]). Two coordinates are one cell exactly when the
    /// group, the child and the [`Coord`] are equal.
    fn owed_point(&self, k: usize) -> Option<ChildPoint> {
        let o = *self.owed_list().get(k)?;
        Some(((o.group, o.child), o.owed.point.clone()))
    }

    /// **The statement's folds' stream groups** ([`Schedule::grouped`],
    /// `docs/recursion.md` §5) when group `g`'s `level.system` fold takes
    /// `n_middle[g]` claims: the owed claims' streams whose points agree, as their shape
    /// names them, on every joint coordinate the shorter has. The longest
    /// first, a stream joins the first group it agrees with; a stream alone
    /// is no group. At `S` a child's accumulator claims are at its own
    /// schedule's challenges, one group, and its two contraction calls at
    /// prefixes of the fixed-bytes point, another.
    fn stream_groups(&self, plan: &OwedPlan, n_middle: &[usize]) -> Vec<StreamGroup> {
        // Each owed claim's stream: its fold, its place there, its child and
        // its joint point, columns then rows ([`MatPoint::betas`]).
        let joint = |k: usize, rows: usize| self.owed_point(k).map(|(c, p)| (c, p[rows..].iter().chain(&p[..rows]).copied().collect::<Vec<Coord>>()));
        let mut streams: Vec<((usize, usize), ChildPoint)> = Vec::new();
        let middle = self.fold_statements(plan, n_middle).len() - plan.folds.len();
        for (g, &n) in n_middle.iter().enumerate().take(middle) {
            let join = plan.joins.iter().find(|j| j.route.absorb == Absorb::Fold(g));
            let claims = join.map_or(&[][..], |j| &j.claims);
            let incoming = n - claims.len();
            streams.extend(claims.iter().enumerate().filter_map(|(i, &k)| Some(((g, incoming + i), joint(k, join?.rows)?))));
        }
        for (f, cube) in plan.folds.iter().enumerate() {
            streams.extend(cube.claims.iter().enumerate().filter_map(|(i, &(k, _))| Some(((middle + f, i), joint(k, cube.dims.0)?))));
        }
        streams.retain(|s| !s.1.1.is_empty());
        streams.sort_by_key(|s| std::cmp::Reverse(s.1.1.len()));
        let mut groups: Vec<(&ChildPoint, StreamGroup)> = Vec::new();
        for (at, point) in &streams {
            let agrees = |lead: &ChildPoint| lead.0 == point.0 && lead.1[..point.1.len()] == point.1[..];
            match groups.iter_mut().find(|g| agrees(g.0)) {
                Some(g) => g.1.push(*at),
                None => groups.push((point, vec![*at])),
            }
        }
        groups.into_iter().map(|g| g.1).filter(|g| g.len() > 1).collect()
    }

    /// **The late riders that go in pairs** ([`RiderPair`],
    /// `docs/matrix-folding.md` §13.14), by index into [`Self::late`]'s
    /// list: two of one child whose column points are one, coordinate for
    /// coordinate as their shape names them. At `S` a child's claims
    /// on the unpack matrix and on `V` are at its lincheck's point; at
    /// arity 2 the claim on the stacked `V` has its child coordinate zero,
    /// so the two do not pair.
    fn late_pairs(&self, plan: &OwedPlan) -> Vec<RiderPair> {
        let cols: Vec<((usize, usize), Vec<Coord>)> = plan
            .joins
            .iter()
            .filter(|j| matches!(j.route.absorb, Absorb::Rows { .. }))
            .flat_map(|j| &j.claims)
            .filter_map(|&k| self.owed_point(k).map(|(c, p)| (c, p[self.call_rows(k)..].to_vec())))
            .collect();
        let mut taken = vec![false; cols.len()];
        let mut pairs = Vec::new();
        for a in 0..cols.len() {
            if taken[a] {
                continue;
            }
            if let Some(b) = (a + 1..cols.len()).find(|&b| !taken[b] && cols[b] == cols[a]) {
                taken[b] = true;
                pairs.push(RiderPair { first: a, second: b });
            }
        }
        pairs
    }

    /// The late riders of `plan`'s claims on the hosted matrices
    /// ([`LateRider`]): each claim's columns and its row half's value where it
    /// landed (`landed` per hosted matrix, in route order).
    fn late<V: Clone>(&self, plan: &OwedPlan, owed: &[Claim<V>], landed: &PerHost<Vec<V>>) -> Result<Vec<LateRider<V>>, String> {
        let mut out = Vec::new();
        for j in &plan.joins {
            let Absorb::Rows { host } = j.route.absorb else { continue };
            let values = landed.of(host)?;
            out.extend(j.claims.iter().zip_eq(values).map(|(&k, value)| LateRider {
                matrix: host.0,
                col: owed[k].point[self.call_rows(k)..].to_vec(),
                value: value.clone(),
            }));
        }
        Ok(out)
    }

    /// The owed claims joining the unpack matrix's host, at their call's rows,
    /// riding the witness layer after the matrices' riders.
    fn unpack_joined<V: Clone>(&self, plan: &OwedPlan, owed_in: &[Claim<V>]) -> Vec<MatClaim<V>> {
        let on = Absorb::Rows { host: MatrixId(self.params.unpack) };
        plan.joined_claims(on).iter().map(|&k| MatClaim::of_claim(&owed_in[k], self.call_rows(k))).collect()
    }

    /// The row count of owed claim `k`'s call: where its point's columns
    /// start.
    fn call_rows(&self, k: usize) -> usize {
        self.owed_list().get(k).and_then(|o| o.owed.call.matrix_dims()).map_or(0, |(rows, _)| rows)
    }

    /// The objects whose claims the level's accumulator carries as owed claims,
    /// in order: the child's objects less those the level's own folds take
    /// ([`OwedPlan::outgoing`]).
    ///
    /// # Errors
    ///
    /// If [`Self::owed`] is not the consumer's child's objects.
    pub fn owed_out(&self) -> Result<Vec<DeferredCall>, String> {
        Ok(self.owed_plan()?.outgoing())
    }

    /// The matrices this statement hosts, in numbering order (M4): the
    /// unpack matrix, then the System step's views' bit form.
    fn hosted(&self) -> Vec<usize> {
        self.numbering().roles().into_iter().filter(|(_, r)| r.hosted()).map(|(at, _)| at).collect()
    }

    /// The hosted matrices' riders' values, in [`Self::hosted`]' order: the
    /// witness layer's, then the System step's.
    fn per_host<V>(&self, layer: Vec<V>, views: Vec<Vec<V>>) -> PerHost<Vec<V>> {
        let mut by_host = std::iter::once(layer).chain(views);
        PerHost(self.hosted().into_iter().map(|m| (MatrixId(m), by_host.next().unwrap_or_default())).collect())
    }

    /// The statement's folds' statements in schedule order
    /// (`docs/recursion.md` §5, M3): one a folded matrix in numbering order —
    /// System step `g`'s `level.system` over `n_middle[g]` committed claims —
    /// then the owed cubes' ([`OwedPlan::statements`]).
    fn fold_statements(&self, plan: &OwedPlan, n_middle: &[usize]) -> Vec<FoldStatement> {
        let mut out: Vec<FoldStatement> = self
            .numbering()
            .roles()
            .into_iter()
            .filter_map(|(_, role)| match role {
                Role::System(g) => self.system(g).map(|c| sc_fold_statement(c.middle_dims(), n_middle[g], n_middle[g])),
                Role::Unpack | Role::Map | Role::Views | Role::Rest => None,
            })
            .collect();
        out.extend(plan.statements());
        out
    }

    /// Matrix `role`'s own cubes, for one the statement takes entirely; none
    /// for a hosted one.
    fn own_dims(&self, role: Role) -> Option<(usize, usize)> {
        match role {
            // The map is `2^12 × 2^12` — the state's variables in both
            // halves — however wide the level is (`docs/matrix-folding.md`
            // §13.12).
            Role::Map => Some((STATE_VARS, STATE_VARS)),
            Role::System(g) => self.system(g).map(ScConsumer::middle_dims),
            Role::Rest => self.step().map(ScStep::rest_dims),
            Role::Unpack | Role::Views => None,
        }
    }

    /// The order the host of a hosted matrix of `role` binds its rows in;
    /// none for one the statement takes entirely.
    fn host_order(&self, role: Role) -> Option<Vec<usize>> {
        match role {
            Role::Unpack => Some(self.order()),
            Role::Views => self.step().map(ScStep::claim_order),
            Role::Map | Role::System(_) | Role::Rest => None,
        }
    }

    /// The statement's folds as both sides state them: the schedule's
    /// statements (`Self::fold_statements`) and each fold's claims in wire
    /// order — each group's `level.system`'s (children's and joined owed, all
    /// committed); each owed cube's ([`OwedPlan::cube_claims`]).
    ///
    /// # Errors
    ///
    /// If the parent's claims are not at their matrices' cubes, or the owed
    /// folds have no SC consumer's claims.
    pub(crate) fn fold_plan<V: Arith>(
        &self,
        folded: &[(MatrixId, MatClaim<V>)],
        plan: &OwedPlan,
        owed_in: &[Claim<V>],
        claims: &consumer::Claims<V>,
    ) -> Result<FoldPlan<V>, String> {
        if claims.sc.is_empty() && !plan.folds.is_empty() {
            return Err("owed folds on a level whose consumers verify no child".into());
        }
        let mut ins = Vec::new();
        let mut n_middle = Vec::new();
        if !claims.sc.is_empty() {
            for (g, c) in self.systems().into_iter().enumerate() {
                let md = c.middle_dims();
                let mut middle_in = strip_claims(folded, c.index.middle, md.0, md.1)?;
                middle_in.extend(plan.joined(Absorb::Fold(g), owed_in));
                n_middle.push(middle_in.len());
                ins.push(middle_in);
            }
            ins.extend(plan.cube_claims(owed_in));
        }
        let stmts = self.fold_statements(plan, &n_middle);
        if stmts.len() != ins.len() {
            return Err("the statement's folds: an SC consumer that made no claims".into());
        }
        let groups = self.stream_groups(plan, &n_middle);
        Ok(FoldPlan { stmts, claims: ins, groups })
    }

    /// What the statement's folds and the pipeline leave, both sides: the
    /// claim rows (witness layer's landing, then the System step's row of
    /// its views), the outgoing claims on the matrices it folds entirely
    /// (map, then each group's `level.system` and `R`), and the owed claims
    /// no fold took ([`OwedPlan::outgoing_claims`]).
    fn fold_outputs<V: Arith>(
        &self,
        out: pipeline::PipelineOut<V>,
        (framing, live): (&[V], &Live<V>),
        outs: &[morps_sumcheck::fold::FoldOutput<V>],
        plan: &OwedPlan,
        made: &[ScMade<V>],
    ) -> FoldOutputs<V> {
        let mut mapped = vec![out.map];
        let mut rows = vec![self.row(out.wit_row, framing, live)];
        if let (Some(step), [made]) = (self.step(), made) {
            for (g, c) in step.groups.iter().enumerate() {
                mapped.push(morps_iop::keccak::region::pipeline::map_claim(c.index.middle, &outs[g]));
            }
            mapped.push((MatrixId(step.index()[1]), MatClaim::of_claim(&made.rest, step.rest_dims().0)));
            rows.push(made.views.clone());
        }
        let owed = match made.is_empty() {
            false => plan.outgoing_claims(&outs[outs.len() - plan.folds.len()..]),
            true => Vec::new(),
        };
        FoldOutputs { rows, mapped, owed, riders: out.riders }
    }

    /// The statement's folds' round schedule (`docs/recursion.md`
    /// §5) when the parent hands the level `incoming` claims on
    /// `level.system`: `level.system`'s, then one per owed cube.
    /// [`Schedule::index`] finds a fold's scalar among the segment's.
    ///
    /// # Errors
    ///
    /// If [`Self::owed`] is not the SC consumer's child's objects.
    #[cfg(any(test, feature = "testing"))]
    pub fn fold_schedule(&self, incoming: usize) -> Result<Schedule, String> {
        let plan = self.owed_plan()?;
        // Each child's `level.system`'s fold takes the joined owed claims
        // alone: this level's System step leaves none on it.
        let n_middle: Vec<usize> = (0..self.systems().len()).map(|g| incoming + plan.n_joined(Absorb::Fold(g))).collect();
        let stmts = self.fold_statements(&plan, &n_middle);
        Ok(Schedule::grouped(&stmts.iter().collect::<Vec<_>>(), self.stream_groups(&plan, &n_middle)))
    }

    /// The check, in any domain: the consumers, the riders, the pipeline's
    /// eight phases and the level's own folds. Nothing is decided on the
    /// host.
    fn check_in<D: Domain>(&self, ins: StatementIn<'_, D::Val>, v: &mut Verifier<D>) -> Result<StatementOut<D::Val>, VerifyError> {
        // **The level's public input**, first and whatever its consumers:
        // its key's two elements, its `n_π` parameters' and its state's, the
        // first tape inputs of every such artifact's walk
        // (`docs/recursion.md` §7.2, `docs/network-parameters.md` §3.1). A
        // parent's SC consumer supplies its own key and parameters to its
        // child and commits the child's state, and the child's rows tie
        // what it absorbed to them — so every artifact a parent can verify
        // reads them, an SC consumer's or not.
        let key = v.key();
        let params = v.params(self.n_params)?;
        let public: Vec<D::Val> = key.into_iter().chain(params).chain(v.state()).collect();
        // The riders, by host: the views' ride the SC consumer's rounds,
        // the unpack matrix's the chain's witness layer.
        let StatementIn { mut riders, folded, cap } = ins;
        let mut on_layer = HostRiders::new(riders.take(MatrixId(self.params.unpack))?);
        let (systems, step) = (self.systems(), self.step());
        // The claims on `V` riding the System step's rows, and those on `R`,
        // which it takes on its own rounds.
        let (view_riders, rest_in) = match step {
            Some(s) => {
                let rd = s.rest_dims();
                (riders.take(MatrixId(s.index()[0]))?, strip_claims(folded, s.index()[1], rd.0, rd.1)?)
            }
            None => (Vec::new(), Vec::new()),
        };
        // The consumers first, each reading its own values off its own
        // wire (the module header): the claims the pipeline takes are
        // valued.
        // The verifier's phase marks (`morps_core::probe`), names only:
        // a measurement binary attributes a recorded tape to them.
        morps_core::probe::mark("v.stmt.consumers");
        // What the SC consumer's child owes, and where each claim folds:
        // into one of the level's own hosts of its object — the SC
        // consumer's rounds for `R`, whose claims its block makes —
        // or a cube of its own (`docs/recursion.md` §4.3).
        let plan = self.owed_plan()?;
        // The SC consumer's committed block: the first cells of the level's
        // `z` numbering (`docs/recursion.md` §3.2), read under the level's
        // cap as the domain reads a committed cell.
        let block = (0..self.n_cells() as u32).map(|k| v.z_cell(cap, k)).collect::<Result<Vec<_>, _>>()?;
        // Each child's fold `α`, point cells of its block: its group's query
        // consumer's column folds read them by challenge index.
        let alphas = self.fold_alphas(|shape, g, k| shape.child_block(self.window_of(&block, g), k).to_vec())?;
        let joins = self.sc_joins(&plan);
        // The views' riders: the incoming, then the owed ones the System
        // step's run joins off its committed block.
        let view_riders = HostRiders::new(view_riders).joined_in_walk(joins.views.len());
        // One context a group, the System step's in group 0's; a list
        // without a System step has one, empty.
        let mut sc_in = vec![consumer::ScChecking { block: &block, public: &public, alphas: &[], riders: view_riders.all(), rest: &rest_in, joins: &joins }];
        let none = Joins::default();
        if !systems.is_empty() {
            sc_in[0].alphas = &alphas[0];
            sc_in.extend(alphas[1..].iter().map(|a| consumer::ScChecking { block: &[], public: &[], alphas: a, riders: &[], rest: &[], joins: &none }));
        }
        let claims = consumer::check_consumers(v, self.layout, self.consumers, &sc_in)?;
        morps_core::probe::mark("v.stmt.pipeline");
        // Every group's owed claims, in the level's owed list's order.
        let owed_in: Vec<Claim<D::Val>> = claims.sc.iter().flat_map(|made| made.owed.iter().cloned()).collect();
        let owed_in = &owed_in[..];
        // The matrices' riders first, then the owed claims on the unpack
        // matrix: their rows ride as an incoming claim's do, and their
        // columns go on to the lincheck — the order the prover pushes them
        // in.
        let order = self.order();
        on_layer.join(self.unpack_joined(&plan, owed_in).into_iter().map(|cl| RiderIn::rows_of(&cl, &order)));
        // The parent's claims on the map, at the map's own cubes: the
        // chain's accumulation folds them with its own
        // (`docs/matrix-folding.md` §13.12), and the
        // child's owed claims on it after them, committed too.
        let mut inner = strip_claims(folded, self.params.map, STATE_VARS, STATE_VARS)?;
        inner.extend(plan.joined(Absorb::Chain, owed_in));
        let mut reached = Reached::default();
        let live = self.live(&block);
        let out = pipeline::run_pipeline(
            v,
            self.layout,
            self.file,
            &claims.sets(),
            &self.params,
            RidingIn { riders: on_layer.all(), folded: &inner, live: &live },
            &mut reached,
        )?;
        // The statement's folds, after the pipeline, on one round schedule
        // (`docs/recursion.md` §5): the SC consumer's fold of `level.system`, then
        // every claim the child owes that no fold of the level's took, one
        // fold a cube, on the object its call reads (`docs/recursion.md` §4.4).
        // Each keeps its
        // own streams and terminals; only the challenges are shared. None
        // takes another's output: every claim they fold was made before the
        // pipeline ran.
        morps_core::probe::mark("v.stmt.folds");
        let made = &claims.sc[..];
        let FoldPlan { stmts, claims: ins, groups } = self.fold_plan(folded, &plan, owed_in, &claims)?;
        // Each fold's leaves: each group's `level.system`'s with System
        // steps that made claims, then the owed cubes' objects'.
        let middle_leaves: Vec<MatrixMleLeaf<'_>> =
            systems.iter().map(|c| MatrixMleLeaf { matrix: c.mats.middle.matrix(), digest: c.mats.digests.middle }).collect();
        let leaves: Vec<Vec<&dyn Leaf>> = fold_objects(made, middle_leaves.iter().map(|l| l as &dyn Leaf).collect(), || plan.leaves(self.owed));
        if leaves.len() != ins.len() {
            return Err("the statement's folds: an SC consumer that made no claims".into());
        }
        let jobs: Vec<CheckJob<'_, D::Val>> = (0..stmts.len()).map(|j| CheckJob { stmt: &stmts[j], claims: &ins[j], leaves: &leaves[j] }).collect();
        let outs = morps_sumcheck::fold::check_grouped("the statement's folds", &jobs, groups, v)?;
        // One framing leaf a group, at the witness layer's landing.
        let mut framing = Vec::with_capacity(self.layout.groups.len());
        for g in 0..self.layout.groups.len() {
            let leaf = self.framing_leaf(g)?;
            framing.push(one_output(v.leaf(&leaf, &self.dense.framing_point(g, &out.wit_row.row))?, leaf.id())?);
        }
        let FoldOutputs { rows, mapped, owed, riders: rider_values } = self.fold_outputs(out, (&framing, &live), &outs, &plan, made);
        morps_core::probe::mark("v.stmt.end");
        let layer_values = on_layer.split(rider_values)?;
        // Each group's views' riders' values, its System step's.
        let view_values = made.iter().map(|m| view_riders.split(m.riders.clone())).collect::<Result<Vec<_>, _>>()?;
        let late = self.late(&plan, owed_in, &self.per_host(layer_values.owed().to_vec(), view_values.iter().map(|v| v.owed().to_vec()).collect()))?;
        // One claim row a hosted matrix — the witness layer's landing,
        // which is the point that makes the layer its host, and the SC
        // consumer's row of the views. The split's `X` claim is not a
        // second row: phase 4b discharged it. The owed claims on the two
        // hosted matrices land on those rows too, as late riders.
        // The claim on the committed block, which the level's opening
        // proves as one tensor.
        let blocks = self.block_claims(made);
        let riders = self.per_host(layer_values.incoming().to_vec(), view_values.iter().map(|v| v.incoming().to_vec()).collect());
        let late_pairs = self.late_pairs(&plan);
        Ok(StatementOut { rows, riders, mapped, owed, late, late_pairs, blocks })
    }

    /// The committed block's cells: every group's window, the last one's
    /// end ([`Self::windows`]); none without a System step.
    fn n_cells(&self) -> usize {
        self.step().map_or(0, |s| s.stack().stacked_len())
    }

    /// **The claims on the committed block**: each group's, its point
    /// extended by the bits of its window's place as constants, so each is
    /// a claim on the whole block (`docs/lowering.md` §5.3); one window at
    /// cell 0 has no coordinate above.
    fn block_claims<V: Arith>(&self, made: &[ScMade<V>]) -> Vec<crate::BlockClaim<V>> {
        let lg = morps_core::mle::log2_ceil(self.n_cells());
        made.iter()
            .flat_map(|m| m.block.iter().zip_eq(self.windows()))
            .map(|(b, w)| {
                let high = (b.point.len()..lg).map(|i| if (w.at >> i) & 1 == 1 { V::one() } else { V::zero() });
                crate::BlockClaim { point: b.point.iter().cloned().chain(high).collect(), value: b.eval.clone() }
            })
            .collect()
    }
}

/// The parent's claims on one matrix the statement accumulates: tensor
/// claims at the matrix's own `(rows, cols)` cubes (stripped of the
/// level's coordinates above them, where the lift's factor is one,
/// `docs/matrix-folding.md` §13.12), selected for `matrix` (config
/// numbering).
pub(crate) fn strip_claims<V: Arith>(claims: &[(MatrixId, MatClaim<V>)], matrix: usize, rows: usize, cols: usize) -> Result<Vec<MatClaim<V>>, String> {
    claims
        .iter()
        .filter(|(id, _)| *id == MatrixId(matrix))
        .map(|(_, c)| c)
        .map(|c| {
            if c.at.dims() != (rows, cols) {
                return Err(format!("a claim on matrix {matrix} is not at its own cubes"));
            }
            Ok(MatClaim::tensor(c.at.clone(), c.value.clone()))
        })
        .collect()
}

impl RegionStatement<'_> {
    /// The last group's last child's capacity as `D`'s start leaves it: the
    /// `Aux` run from the last group's block, at `(G − 1)·K·2^{nu_cells}` of
    /// the widest group's cells, less its `K − 1` full blocks
    /// (`docs/lowering.md` §5.3); what [`Self::aux`] must agree with.
    fn last_capacity(&self) -> usize {
        let systems = self.systems();
        systems.last().map_or(0, |c| {
            let stride = 1usize << systems.iter().map(|c| c.mats.views.nu_cells).max().expect("a group");
            let at = (systems.len() - 1) * c.sc.shape.arity * stride;
            self.dense.aux_cells() - at - (c.sc.shape.arity - 1) * stride
        })
    }
}

/// The selector pipeline as a level statement.
impl Statement for RegionStatement<'_> {
    /// The level's groups (`docs/verifier-artifact-format.md` §10): each
    /// walk's children, their mode as their query set's salt says it, and
    /// their block's capacity in the `Aux` run, zero for a group the run does
    /// not hold (a stand-in's, `docs/lowering.md` §5.3).
    fn groups(&self) -> Vec<crate::GroupShape> {
        debug_assert!(
            self.systems().iter().enumerate().all(|(g, c)| c.sc.shape.arity == self.layout.groups[g].arity),
            "the System step verifies each group's children"
        );
        debug_assert!(self.aux.groups.is_empty() || self.aux.groups.len() == self.layout.groups.len(), "the Aux run holds every group or none");
        debug_assert_eq!(self.aux.capacity(), self.last_capacity(), "the run's last capacity is the one `D`'s start leaves");
        let capacity = |g: usize| self.aux.groups.get(g).map_or(0, |b| u32::try_from(b.capacity).expect("a capacity that fits a u32"));
        self.layout
            .groups
            .iter()
            .enumerate()
            .map(|(g, w)| crate::GroupShape { arity: w.arity, mode: morps_artifact::mode::ModeTag::of_salted(w.query.salted), capacity: capacity(g) })
            .collect()
    }

    /// The application its System step's rows prove (`docs/business-logic.md`):
    /// group 0's, the one group with one (`docs/business-logic.md` §5.4).
    fn application(&self) -> morps_artifact::artifact::Application {
        self.systems()
            .iter()
            .map(|c| c.sc.shape.app.shape)
            .find(|a| *a != morps_artifact::artifact::Application::NONE)
            .unwrap_or(morps_artifact::artifact::Application::NONE)
    }

    /// The chain's witness layer, over `X`'s index (§5).
    fn host(&self) -> StatementHost {
        // In numbering order (M4): the hosted matrices with their hosts'
        // orders, and those taken entirely at their own cubes — the System
        // step's `level.system` by a fold, `R` on its own rounds
        // (`docs/recursion.md` §3.7).
        let roles = self.numbering().roles();
        StatementHost {
            hosted: roles.iter().filter_map(|&(at, role)| Some(Hosted { matrix: MatrixId(at), order: self.host_order(role)? })).collect(),
            folded: roles.iter().filter_map(|&(at, role)| Some(Folded { matrix: MatrixId(at), dims: self.own_dims(role)? })).collect(),
            // The SC consumer's committed block, and its one claim on it
            // (`docs/recursion.md` §3.2, §3.6).
            cells: self.n_cells(),
            cell_claims: self.systems().len(),
        }
    }

    /// The consumers, the pipeline and the folds, in the walk's domain. It
    /// never decides the map's terminal on the host (`docs/matrix-folding.md`
    /// §13.12), so it refuses nothing. The statement's message census
    /// (`docs/selector-level.md` §5):
    ///
    /// | phase | messages |
    /// | --- | --- |
    /// | the consumers | each its own ([`Consumer::check`]): the stand-in one a tile, the path steering `2·(1 + n_l + n_q) + 5`, the query check its phases' |
    /// | fixed | 0 — the leaves are leaf outputs |
    /// | `Preimages` selector | `2ν` |
    /// | split | `1 + 24` |
    /// | the `X` half unscaled | 1 |
    /// | `Hashes` selector | `2ν` |
    /// | chain, witness layer, riders, fold | as the chain's own shape |
    /// | the statement's folds, one schedule (`Self::fold_statements`) | `level.system`'s: one scalar a round a claim, all committed, joined owed claims among them; the owed folds', one a cube no host takes, one scalar a round a claim |
    fn check<D: Domain>(&self, ins: StatementIn<'_, D::Val>, v: &mut Verifier<D>) -> Result<StatementOut<D::Val>, VerifyError> {
        self.check_in(ins, v)
    }
}

// -------------------------------------------------------- the prover

testing_pub! {
    /// The prover's half of [`RegionStatement`]: the same shape, plus the
    /// hashes the tables are built from (the level commits the dense inputs
    /// and reads `X` back through the unpack matrix). The tables
    /// are built inside the run and dropped once the pipeline is done, so
    /// none is alive while the level commits, runs its lincheck or opens; the
    /// chain steps its own layer tables from their `X` and `Y`
    /// ([`morps_iop::keccak::chain::Stepped`]).
    struct RegionStatementProver<'a> {
        /// What the verifier will check; its [`RegionStatement::file`] is the
        /// prover's copy of the deferred constants.
        pub check: RegionStatement<'a>,
        /// Every hash of every class, as its run recorded it or by payload
        /// (`morps_iop::keccak::sponge::Absorbed`), which the layout places on
        /// its instance axis.
        pub inputs: &'a [Vec<morps_iop::keccak::sponge::Absorbed>],
        /// The trit-phase depth the chain's layer provers run at
        /// ([`pipeline::Witness::ell`]); it changes the prover's time and memory,
        /// never the wire.
        pub ell: usize,
        /// The children the SC consumer proves, in child order
        /// (`docs/recursion.md` §10.3); empty without one
        /// ([`ScProving`]).
        pub sc: &'a [ScWitness<'a>],
    }
}

impl RegionStatementProver<'_> {
    /// The scale of the hash constants over the children's flags
    /// ([`RegionStatement::live`]).
    pub(crate) fn live(&self) -> Result<Live<F128>, String> {
        Ok(self.check.live(&StatementProver::cells(self)?))
    }
}

impl StatementProver for RegionStatementProver<'_> {
    /// The prover's run, on any sinks.
    fn prove<S: Sinks>(&self, p: &mut Prover<S>, w: StatementProving<'_>) -> Result<StatementOut, String> {
        let c = &self.check;
        // The region side's tables, built here — every recorded input and
        // image copied, packed once — and cut down to `X` and `Y` once the
        // region half has run (the type's header); the chain steps from those.
        morps_core::probe::mark("stmt.tables");
        let live = self.live()?;
        let tables = HashTables::new(c.layout.clone(), morps_iop::keccak::witness::Permuted::from_records(&c.layout.lay, self.inputs, live.clone()));
        // The riders, by host: the views' ride the SC consumer's rounds,
        // the unpack matrix's the chain's witness layer.
        let StatementProving { mut riders, folded, matrices } = w;
        let mut layer_riders = HostRiders::new(riders.take(MatrixId(c.params.unpack))?);
        let (systems, step) = (c.systems(), c.step());
        let mut view_riders = HostRiders::new(match step {
            Some(s) => riders.take(MatrixId(s.index()[0]))?,
            None => Vec::new(),
        });
        // The consumers first, each binding its own values (the module
        // header): the claims the pipeline takes are valued.
        morps_core::probe::mark("stmt.consumers");
        // Where each owed claim folds (the check's note).
        let plan = c.owed_plan()?;
        // A hosted matrix's claim joins only the level's own call on it:
        // the matrix the prover rides is the one the route names.
        for j in &plan.joins {
            let Absorb::Rows { host: MatrixId(d) } = j.route.absorb else { continue };
            if !j.claims.is_empty() && DeferredCall::of(&MatrixMleLeaf { matrix: matrices[d], digest: c.config.digests[d] })? != j.route.call {
                return Err(format!("matrix {d} is not the level's own call its route names"));
            }
        }
        // Each child's point off the block it commits, once: the owed
        // claims, the query consumer's folds (by its cell point's row half)
        // and the SC consumer's run read it.
        let public = p.public();
        let points: Vec<Vec<_>> = systems
            .iter()
            .enumerate()
            .map(|(g, sc)| self.sc[c.layout.slots(g)].iter().map(|wit| sc.sc.point(wit.widths, wit.z, &public)).collect::<Result<Vec<_>, String>>())
            .collect::<Result<_, _>>()?;
        // The claims on R, which the SC consumer takes on its own rounds:
        // the children's, then the owed ones its committed block makes,
        // which the prover committed. The owed ones on `V` ride
        // the same rounds after the children's, their rows built as the
        // level builds theirs.
        let joins = c.sc_joins(&plan);
        let flat: Vec<sc_check::ScPoint<F128>> = points.iter().flatten().cloned().collect();
        let mut rest_in = Vec::new();
        if let Some(step) = step {
            let rd = step.rest_dims();
            rest_in = strip_claims(folded, step.index()[1], rd.0, rd.1)?;
            if !joins.rest.is_empty() || !joins.views.is_empty() {
                let owed: Vec<Claim<F128>> = systems.iter().zip_eq(&points).flat_map(|(sc, points)| sc.sc.owed(points)).collect();
                let joined = sc_check::joined(&step.stack(), &owed, &joins);
                let (m, order) = (matrices[step.index()[0]], step.host_order());
                view_riders.join(joined.views.iter().map(|cl| Rider::rows_of(m, cl, &order)));
                rest_in.extend(joined.rest);
            }
        }
        let alphas = c.fold_alphas(|shape, g, k| points[g][k].block(shape))?;
        // One context a group, the System step's in group 0's (its rank,
        // `consumer::groups_of`), the others' their query steps' `α`; a list
        // without a System step has one, empty.
        let mut sc: Vec<ScProving<'_>> = match systems.is_empty() {
            true => vec![ScProving { witness: self.sc, ..ScProving::none() }],
            false => {
                let mut ctx =
                    vec![ScProving { witness: self.sc, points: &flat, alphas: &alphas[0], riders: view_riders.all_mut(), rest: &rest_in, joins: &joins }];
                ctx.extend(alphas[1..].iter().map(|a| ScProving { alphas: a, ..ScProving::none() }));
                ctx
            }
        };
        let claims = consumer::prove_consumers(p, &tables, c.consumers, &mut sc)?;
        drop(sc);
        let owed_in: Vec<Claim<F128>> = claims.sc.iter().flat_map(|made| made.owed.iter().cloned()).collect();
        let owed_in = &owed_in[..];
        morps_core::probe::mark("stmt.incoming");
        // The owed claims on the unpack matrix after the matrices' riders,
        // rows as an incoming claim's.
        let order = c.order();
        let m = matrices[c.params.unpack];
        layer_riders.join(c.unpack_joined(&plan, owed_in).iter().map(|cl| Rider::rows_of(m, cl, &order)));
        // The parent's claims on the map, as the accumulation takes them,
        // then the owed ones on it.
        let mut inner = strip_claims(folded, c.params.map, STATE_VARS, STATE_VARS)?;
        inner.extend(plan.joined(Absorb::Chain, owed_in));
        let mut riding = Riding { riders: layer_riders.all_mut(), folded: &inner };
        // The pipeline in its two halves, the region side's tables cut
        // down to `X` and `Y` between them: nothing after the `Hashes`
        // selector reads the rest, and the chain's witness layer is the
        // level's peak, which it would sit under. The chain steps from `Y`
        // and takes `X` as its witness table, so neither is recomputed —
        // `pipeline::prove_pipeline`, message for message.
        let region = pipeline::prove_region_half(p, &tables, c.file, &claims.sets());
        // The chain steps from the tables' `X` and `Y`; `Preimages` and the
        // cell-major copies go here.
        let out = pipeline::prove_chain_half(p, region, tables.into_permuted(), self.ell, &c.params, &mut riding);
        // The statement's folds, after the pipeline, on one round schedule
        // (the check's note): `level.system`'s, every claim on it committed,
        // its own among them, then the owed cubes', the claims no fold of
        // the level's took.
        morps_core::probe::mark("stmt.folds");
        let made = &claims.sc[..];
        let FoldPlan { stmts, claims: ins, groups } = c.fold_plan(folded, &plan, owed_in, &claims)?;
        // Each fold's matrices: each group's `level.system`'s with System
        // steps that made claims, then the owed cubes' objects'.
        let mats: Vec<Vec<&dyn FoldMatrixProver>> =
            fold_objects(made, systems.iter().map(|sc| sc.mats.middle.matrix() as &dyn FoldMatrixProver).collect(), || plan.matrices(c.owed));
        let jobs: Vec<FoldJob<'_, '_>> = (0..stmts.len()).map(|j| FoldJob { stmt: &stmts[j], matrices: &mats[j], claims: &ins[j] }).collect();
        let outs = morps_sumcheck::fold::prove_grouped(&jobs, groups, p);
        let framing = (0..c.layout.groups.len())
            .map(|g| Ok(c.framing_leaf(g)?.eval(&c.dense.framing_point(g, &out.wit_row.row))[0]))
            .collect::<Result<Vec<_>, String>>()?;
        let FoldOutputs { rows, mapped, owed, .. } = c.fold_outputs(out, (&framing, &live), &outs, &plan, made);
        // The riders' values, by host: the incoming ones the level's, and
        // the owed claims on the hosted matrices, landed — the unpack
        // matrix's on the witness layer, `V`'s after the children's on the
        // SC consumer's rounds. The level takes their columns.
        let values = |r: &[Rider]| r.iter().map(Rider::value).collect::<Vec<F128>>();
        let views = |f: fn(&HostRiders<Rider>) -> &[Rider]| step.map(|_| values(f(&view_riders))).into_iter().collect();
        let late = c.late(&plan, owed_in, &c.per_host(values(layer_riders.owed()), views(HostRiders::owed)))?;
        let blocks = c.block_claims(made);
        Ok(StatementOut {
            rows,
            riders: c.per_host(values(layer_riders.incoming()), views(HostRiders::incoming)),
            mapped,
            owed,
            late,
            late_pairs: c.late_pairs(&plan),
            blocks,
        })
    }

    /// The System step's committed block off its children's witnesses
    /// (`docs/recursion.md` §3.2, §10.2): each group's children's blocks
    /// stacked, in its window, zero between windows
    /// (`docs/lowering.md` §5.3); none without a System step.
    fn cells(&self) -> Result<Vec<F128>, String> {
        let c = &self.check;
        let systems = c.systems();
        let arity: usize = systems.iter().map(|sc| sc.sc.shape.arity).sum();
        if self.sc.len() != arity {
            return Err(format!("the SC consumers: {} child witnesses for {arity} children", self.sc.len()));
        }
        let mut out = vec![F128::ZERO; c.n_cells()];
        for (g, (sc, w)) in systems.iter().zip_eq(c.windows()).enumerate() {
            debug_assert_eq!(w.at, g << w.lg, "group {g}'s window");
            let blocks: Vec<_> = self.sc[c.layout.slots(g)].iter().map(|wit| sc.sc.block(wit.widths, wit.z)).collect();
            let stacked = sc.sc.shape.stack(&blocks)?;
            out[w.at..w.at + stacked.len()].copy_from_slice(&stacked);
        }
        Ok(out)
    }
}

/// The SC consumer's fold statement over `n` claims on one matrix of own
/// cubes `dims`, the first `n_committed` committed.
fn sc_fold_statement(dims: (usize, usize), n_committed: usize, n: usize) -> FoldStatement {
    FoldStatement::one_matrix(dims, n_committed, n, PublicStream::Batched)
}
