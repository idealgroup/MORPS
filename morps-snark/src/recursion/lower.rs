//! **The lowering** (`docs/lowering.md`): from a child's artifact, walked,
//! to what its parent runs. [`lower`] is the one entry point; it returns
//! [`Lowered`], which the parent's prover and verifier both read.
//!
//! The child's tape records its opening as one query set
//! ([`morps_core::query::QuerySet`], §11 L10), which the layout is
//! walked from ([`HashLayout::of`], [`Walk::query`](morps_iop::keccak::region::layout::Walk::query)). A parent proves
//! it in two steps, each one engine call over the walk's tiles: the query
//! set ([`Consumer::Query`], [`set`]: the cap entry and the code at the
//! positions, the column fold and the two checks on them, which share
//! the set's query point) and the path ([`Consumer::Path`], [`path`]:
//! the steering). [`of`] emits a group's set step then its path's (§4.3,
//! S1–S3); [`lower`] lists every group's set step, then every group's path
//! step, then one System step over every group (§5.5), numbers the parent's
//! matrices ([`Matrices`], §4.5 M1) and
//! keeps the layout's deferred vectors; the configuration is read off
//! the numbering ([`Lowered::config`]). A fixture's layout, whose reading is
//! written by hand, is planned by [`of`] the same way; a stand-in's list is
//! not lowered ([`Lowered::stand_in`]).

use morps_core::claim::{Placed, ProofConfig};
use morps_core::mle::log2_ceil;
use morps_field::ZipEq;
use morps_iop::keccak::region::layout::HashLayout;
use morps_iop::keccak::region::pipeline::Params;
use morps_iop::lookup_encode::query::QueryDims;
use morps_iop::lookup_encode::steering::PathShape;

use morps_iop::keccak::region::fixed::FixedVector;

use crate::recursion::consumer::{Consumer, PathDims, ScConsumer, ScStep, ScTriple, SetStep, StandIn};
use crate::recursion::owed::Absorb;

/// A digest's elements: two.
const DIGEST_ELEMS: usize = 2;

/// **What a parent's statement runs over its children** (`docs/lowering.md`
/// §3): read off their artifacts by [`lower`], walked by the parent's
/// prover and verifier alike.
#[derive(Clone)]
pub struct Lowered {
    /// The Keccak table: classes on the instance axis and every tile.
    pub hashes: std::sync::Arc<HashLayout>,
    /// The table's deferred vectors, which its fixed-bytes claims read
    /// ([`morps_iop::keccak::region::fixed::vectors`]).
    pub fixed: std::sync::Arc<[FixedVector]>,
    /// The engine invocations in the parent's transcript order: the plan
    /// ([`of`]), then the System step (S3).
    pub steps: Vec<Consumer>,
    /// The parent's matrices, numbered (M1).
    pub matrices: Matrices,
    /// The network parameters the level's walk reads: its children's, the
    /// same at every group (`docs/network-parameters.md` §3.1), or a
    /// stand-in's own.
    pub n_params: usize,
}

/// **The lowering** (`docs/lowering.md` §1, §5): the steps over the groups
/// of `hashes`, group `g`'s children verified by `systems[g]` (the
/// consumer its caller built over walk `g`): every group's query-set step,
/// then every group's path step, then one System step over every group
/// (S3, [`ScStep`]), with the parent's matrices numbered and the layout's
/// deferred vectors.
///
/// # Errors
///
/// [`LowerError`]: not one consumer a group, the plan's refusal, a fold
/// `α` a group's block does not copy, or groups that do not stack.
pub fn lower(hashes: &HashLayout, systems: &[&ScConsumer]) -> Result<Lowered, LowerError> {
    if systems.len() != hashes.groups.len() {
        return Err(LowerError::Groups(systems.len()));
    }
    let n = systems.len();
    let groups = systems.iter().enumerate().map(|(g, sc)| ScConsumer { index: Matrices::system(g, n), ..(*sc).clone() }).collect();
    lower_with(hashes.clone(), ScStep::of(groups).map_err(LowerError::Stack)?, morps_iop::keccak::region::fixed::vectors(hashes))
}

/// [`lower`] over its System step `step`, each group at the level's
/// numbering ([`Matrices::system`]), and the layout's deferred vectors
/// `fixed` ([`morps_iop::keccak::region::fixed::vectors`]): a setup's, whose
/// step's stacked matrices are the SC file's ([`ScStep::with`]), and which
/// hands its layout over rather than a copy.
///
/// # Errors
///
/// As [`lower`].
pub(crate) fn lower_with(mut hashes: HashLayout, step: ScStep, fixed: Vec<FixedVector>) -> Result<Lowered, LowerError> {
    let systems = &step.groups;
    if systems.len() != hashes.groups.len() {
        return Err(LowerError::Groups(systems.len()));
    }
    let counts: Vec<u32> = systems.iter().map(|sc| sc.sc.shape.plan.widths.p.params()).collect();
    if counts.windows(2).any(|w| w[0] != w[1]) {
        return Err(LowerError::Stack(format!("the groups' children read {counts:?} network parameters, not one count")));
    }
    let n_params = counts.first().copied().unwrap_or(0) as usize;
    let matrices = Matrices::of(systems.len());
    debug_assert!(systems.iter().zip_eq(&matrices.systems).all(|(sc, at)| sc.index == *at), "each group at the level's numbering");
    let plans: Vec<Vec<Consumer>> = (0..systems.len()).map(|g| of(&hashes, g)).collect::<Result<_, _>>()?;
    for (plan, sc) in plans.iter().zip_eq(systems) {
        let block = vec![morps_core::F128::ZERO; sc.sc.shape.block_len()];
        for c in plan {
            if let Consumer::Query(s) = c {
                sc.sc.shape.challenges_of(&block, &s.alphas).map_err(LowerError::Alphas)?;
            }
        }
    }
    // Step-major: each group's step of a kind, in group order (S3), then
    // the one System step over every group, each at the level's numbering.
    let mut steps: Vec<Consumer> = (0..2).flat_map(|k| plans.iter().map(move |p| p[k].clone())).collect();
    steps.push(Consumer::Sc(Box::new(step)));
    // Held for a setup's life, at their lengths.
    steps.shrink_to_fit();
    hashes.shrink_to_fit();
    Ok(Lowered { hashes: hashes.into(), fixed: fixed.into(), steps, matrices, n_params })
}

impl Lowered {
    /// **A stand-in's list over `hashes`**, not lowered: one stand-in on
    /// every expressible tile, the `Preimages` side first, each side in
    /// figure order, its walk reading `n_params` network parameters. It
    /// checks no relation, so it fits any data, such as the deployed
    /// workload's own child.
    pub fn stand_in(hashes: std::sync::Arc<HashLayout>, n_params: usize) -> Self {
        use morps_iop::keccak::region::layout::Side;
        let h = &hashes;
        let side = |s: Side| h.ids().filter(move |&r| h.expressible(r) && h.spec(r).side == s);
        let tiles = side(Side::Preimages).chain(side(Side::Hashes)).collect();
        let fixed = morps_iop::keccak::region::fixed::vectors(&hashes);
        Self { steps: vec![Consumer::StandIn(StandIn { tiles })], fixed: fixed.into(), hashes, matrices: Matrices::of(0), n_params }
    }

    /// **The configuration in [`Self::matrices`]' numbering**: the unpack
    /// matrix `unpack`, its dims read off its file and its digest its hash,
    /// and the round map at the level's dims; the System step's `V` at the
    /// level's low corner, the `Aux` run's first group's block at cell 0
    /// (`aux[0]`, [`crate::recursion::proof::AuxRun`], `docs/lowering.md`
    /// §5.4), each group's `level.system` and `R` at their own cubes
    /// (`docs/recursion.md` §3.7). A level with a System step commits
    /// no child (its children's claims are the step's block); one without
    /// takes two.
    ///
    /// # Errors
    ///
    /// If the file holds no unpack matrix, a step's views do not fit the
    /// level's cubes at its block, or the steps are not the numbering's or
    /// the run's.
    pub fn config(&self, unpack: &crate::recursion::honest::UnpackMatrix, aux: &[usize]) -> Result<ProofConfig, String> {
        let (systems, m) = (self.systems(), &self.matrices);
        use morps_iop::keccak::cart::{KECCAK_M_HASH, X_GATHER};
        let a = unpack.artifact();
        let g = a.matrix_named(X_GATHER).map_err(|e| e.to_string())?;
        let dims = (log2_ceil(g.num_rows() as usize), log2_ceil(g.num_cols() as usize));
        let fits = |what: &str, (r, c): (usize, usize)| match r <= dims.0 && c <= dims.1 {
            true => Ok(()),
            false => Err(format!("{what}'s cubes ({r}, {c}) do not fit the level's {dims:?}")),
        };
        let mut digests = vec![unpack.hash, KECCAK_M_HASH];
        let mut placed = vec![Placed::Master; 2];
        if systems.len() != m.systems.len() || aux.len() != systems.len() {
            return Err(format!("{} System steps for a numbering of {} and an Aux run of {} groups", systems.len(), m.systems.len(), aux.len()));
        }
        if let Some(step) = self.step() {
            for (sc, at) in systems.iter().zip_eq(&m.systems) {
                if sc.index != *at {
                    return Err(format!("a System step at {:?}, its numbering's {at:?}", sc.index));
                }
            }
            // `V` over every group's rows and `Aux` blocks: the child's and
            // the group's coordinates above the widest group's.
            let stack = step.stack();
            let nu_cells = systems.iter().map(|c| c.mats.views.nu_cells).max().expect("a group");
            let (rows, cols) = (2 + stack.nu + stack.gamma, 7 + nu_cells + stack.lg_k + stack.gamma);
            fits("the views", (rows, 7 + nu_cells))?;
            if aux[0] != 0 || cols > dims.1 {
                return Err(format!("the views at column {} run past the level's {} columns, or not from its first", 128 * aux[0], dims.1));
            }
            let [dv, dr] = step.digests();
            digests.push(dv);
            placed.push(Placed::Master);
            for sc in &systems {
                let md = sc.middle_dims();
                digests.push(sc.mats.digests.middle);
                placed.push(Placed::Own(md.0, md.1));
            }
            let rd = step.rest_dims();
            digests.push(dr);
            placed.push(Placed::Own(rd.0, rd.1));
        }
        Ok(ProofConfig { digests, dims, placed, children: if systems.is_empty() { 2 } else { 0 } })
    }

    /// **The `Aux` run of the System step's groups**
    /// ([`crate::recursion::proof::AuxRun`]): every child's `Aux` of `lens`
    /// cells, slot order, the last group's last at `capacity` and an earlier
    /// group's at the gap to the next group's block
    /// ([`crate::recursion::proof::AuxRun::capacities`], `docs/family-setup.md` §4).
    ///
    /// # Errors
    ///
    /// As [`crate::recursion::proof::AuxRun::of`].
    pub fn aux_run(&self, lens: &[usize], capacity: usize) -> Result<crate::recursion::proof::AuxRun, String> {
        use crate::recursion::proof::AuxRun;
        let shapes: Vec<(usize, usize)> = self.systems().iter().map(|c| (c.mats.views.nu_cells, c.sc.shape.arity)).collect();
        AuxRun::of(&shapes, lens, &AuxRun::capacities(&shapes, capacity))
    }

    /// The System step's groups' consumers, in group order.
    pub fn systems(&self) -> Vec<&ScConsumer> {
        self.step().map_or_else(Vec::new, |s| s.groups.iter().collect())
    }

    /// The System step, over every group.
    pub fn step(&self) -> Option<&ScStep> {
        self.steps.iter().find_map(Consumer::system)
    }
}

/// **The parent's matrices, numbered** (`docs/lowering.md` §4.5, M1): the
/// statement's own, the unpack matrix and the round map; then the System
/// step's: the views' bit form, each group's `level.system` and `R`'s bit
/// form (`docs/stacked-groups.md` §5).
/// Each entry's [`Role`] says where the statement takes its claims
/// ([`Self::roles`], M2–M4).
#[derive(Clone, Debug)]
pub struct Matrices {
    /// The statement's own.
    pub params: Params,
    /// Each group's, in group order: `V` and `R` every group's.
    pub systems: Vec<ScTriple<usize>>,
}

impl Matrices {
    /// The numbering of a parent of `groups` groups.
    pub fn of(groups: usize) -> Self {
        Self { params: Params { unpack: 0, map: 1 }, systems: (0..groups).map(|g| Self::system(g, groups)).collect() }
    }

    /// Group `g`'s three of `groups`: `V` at 2, its `level.system` at
    /// `3 + g`, `R` at `3 + G`.
    pub fn system(g: usize, groups: usize) -> ScTriple<usize> {
        [2, 3 + g, 3 + groups].into()
    }

    /// **Every numbered matrix and what it is**, in numbering order.
    pub fn roles(&self) -> Vec<(usize, Role)> {
        let mut out = vec![(self.params.unpack, Role::Unpack), (self.params.map, Role::Map)];
        let (Some(first), Some(last)) = (self.systems.first(), self.systems.last()) else { return out };
        out.push((first.views, Role::Views));
        out.extend(self.systems.iter().enumerate().map(|(g, s)| (s.middle, Role::System(g))));
        out.push((last.rest, Role::Rest));
        out
    }

    /// **The routes' order** (M2): the matrices the statement takes
    /// entirely, in numbering order, then the hosted ones (M4).
    pub fn routed(&self) -> Vec<(usize, Role)> {
        let (hosted, taken): (Vec<_>, Vec<_>) = self.roles().into_iter().partition(|(_, r)| r.hosted());
        [taken, hosted].concat()
    }
}

/// **What a numbered matrix is to its parent's statement** (M1), and so
/// where the statement takes the claims on it ([`Self::absorb`], M2–M4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The unpack matrix: hosted on the chain's witness layer.
    Unpack,
    /// The round map: folded by the chain's accumulation.
    Map,
    /// The System step's views' bit form: hosted on its rounds.
    Views,
    /// Group `g`'s `level.system`: fold `g` of the statement's schedule.
    System(usize),
    /// The System step's `R` bit form: taken on its own rounds.
    Rest,
}

impl Role {
    /// Whether the statement hosts the matrix rather than taking it entirely.
    pub fn hosted(self) -> bool {
        matches!(self, Role::Unpack | Role::Views)
    }

    /// Where a claim on matrix `at`, of this role, joins.
    pub fn absorb(self, at: usize) -> Absorb {
        match self {
            Role::Unpack | Role::Views => Absorb::Rows { host: morps_core::claim::MatrixId(at) },
            Role::Map => Absorb::Chain,
            Role::System(g) => Absorb::Fold(g),
            Role::Rest => Absorb::Short,
        }
    }
}

/// **What a level's tape admits (L10) and its parent cannot lower**: the
/// engines' own limits, which the parent's setup refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowerError {
    /// Not one System step a group: this many for the layout's groups.
    Groups(usize),
    /// A query step's fold reads a challenge the System step's committed
    /// block holds no point cell of (S6,
    /// [`crate::recursion::sc::ScShape::challenges_of`]).
    Alphas(String),
    /// A cap at the leaves: no `merkle.path`, so no step for it.
    NoPath,
    /// A one-level path: `Path.Children` is empty.
    OneLevel,
    /// The query engine's own limits ([`QueryDims::check`]).
    Dims(String),
    /// The groups' System steps do not stack into one
    /// ([`crate::recursion::sc::Stack::of`]).
    Stack(String),
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LowerError::Groups(n) => write!(f, "the lowering: {n} System steps, not one a group of the layout"),
            LowerError::Alphas(e) => write!(f, "the lowering: {e}"),
            LowerError::NoPath => write!(f, "the plan: the cap is at the leaves, and no step proves a cap at the leaves"),
            LowerError::OneLevel => write!(f, "the plan: a path of one level has no Path.Children"),
            LowerError::Dims(e) => write!(f, "the plan: {e}"),
            LowerError::Stack(e) => write!(f, "the System step: {e}"),
        }
    }
}

impl From<LowerError> for String {
    fn from(e: LowerError) -> String {
        e.to_string()
    }
}

/// **The steps group `g`'s walk reads** (`docs/lowering.md` §4.3,
/// S1–S3): the query set's, then the path's.
///
/// # Errors
///
/// [`path`]'s refusals, then [`set`]'s.
pub fn of(layout: &HashLayout, g: usize) -> Result<Vec<Consumer>, LowerError> {
    let steer = Consumer::Path(path(layout, g)?);
    Ok(vec![Consumer::Query(set(layout, g)?), steer])
}

/// **Group `g`'s path step** (S2): the set's paths, over `2^lg_k` children
/// of the group's shape, its dimensions off the set.
///
/// # Errors
///
/// [`LowerError::NoPath`] for a cap at the leaves, [`LowerError::OneLevel`]
/// for a one-level path.
pub fn path(layout: &HashLayout, g: usize) -> Result<PathDims, LowerError> {
    let w = &layout.groups[g];
    let (q, lg_k) = (&w.query, w.lg_k());
    match q.path_levels() {
        0 => return Err(LowerError::NoPath),
        1 => return Err(LowerError::OneLevel),
        _ => {}
    }
    Ok(PathDims {
        path: PathShape { log_bits: log2_ceil(DIGEST_ELEMS), log_levels: log2_ceil(q.path_levels()), log_queries: log2_ceil(q.queries.len()) + lg_k },
        sel_bits: QueryDims::period_lg(q.log_domain as usize, lg_k),
    })
}

/// **Group `g`'s query-set step** (S1, S6): the lookups at the positions, the
/// fold and its checks, at the engine's dimensions read off the set; the
/// fold's point LSB-first.
///
/// # Errors
///
/// [`LowerError::Dims`]: dimensions the query engine refuses.
pub fn set(layout: &HashLayout, g: usize) -> Result<SetStep, LowerError> {
    let w = &layout.groups[g];
    let (q, live) = (&w.query, w.query.queries.len());
    let dims = QueryDims {
        nu: q.point.len(),
        log_row_len: log2_ceil(q.message().len()),
        log_encode_len: q.log_domain as usize,
        log_queries: log2_ceil(live),
        live_queries: live,
        log_elems: log2_ceil(DIGEST_ELEMS),
        path_levels: q.path_levels(),
        lg_k: w.lg_k(),
    };
    dims.check().map_err(LowerError::Dims)?;
    Ok(SetStep { dims, alphas: q.point.iter().map(|&c| c as usize).collect() })
}
