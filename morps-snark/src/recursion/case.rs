//! A proof's case: the workload over its children and the shape built
//! from it (`docs/recursion.md` §9, §10). Not protocol code: what the
//! finder and the setups build a proof's shape from.
//!
//! [`DeployedWorkload`] is `K` children's openings laid out and filled
//! ([`workload_in`]). [`CaseOf`] is what a case's shape is a function of
//! (`with_case_of`), [`CaseShape`] the shape at a given PCS record
//! ([`case_shape`]), [`DeployedCase`] the shape with the workload's values
//! ([`CaseShape::over`]) and [`Shape`] a proof's shape as its key records
//! it. The base of a recursion is [`BaseSize`], its shape with no level
//! proved [`stand_in_shape`], and a level's tape over a proof of its shape
//! [`crate::record`]. The canned inputs over these (pinned-seed workloads,
//! stand-in children, test keys) are `super::fixtures`, behind the
//! `fixtures` feature.

use crate::recursion::lower::Lowered;
#[cfg(any(test, feature = "fixtures"))]
use crate::recursion::lower::lower;
use morps_core::F128;
use morps_core::transcript::Keyed;
use morps_field::ZipEq;

use morps_core::cs::Pcs as _;
use morps_iop::keccak::State;
use morps_iop::keccak::classes::TRANSCRIPT;
use morps_iop::keccak::sponge::Absorbed;

use super::LevelMode;
use morps_artifact::mode::{Pads, Plain};
use morps_artifact::security::OpeningDims;
use morps_hash::domain;
use morps_iop::keccak::cart::MerkleDims;
use morps_iop::keccak::classes::NODE_ABSORBED;
use morps_iop::keccak::region::layout::HashLayout;
#[cfg(any(test, feature = "fixtures"))]
use morps_iop::keccak::region::opening::Duplex;
use morps_iop::keccak::region::opening::{OpeningCommitment, measured_layout_of};
use morps_iop::keccak::sponge::{HashClass, Salt};
use morps_pcs::geometry::PcsShape;

/// The deployed proof's workload: `K` real children's openings side by
/// side, laid out and filled (`docs/recursion.md` §10), each child of any
/// mode (`docs/mixed-modes.md` §3).
pub struct DeployedWorkload<const K: usize = 1> {
    /// The label the child's transcript opens with.
    pub label: Vec<u8>,
    /// The key the child ran under, which its parent must run under
    /// (`docs/recursion.md` §7.2).
    pub key: [u8; 32],
    /// The network parameters' bytes the child ran under, which its parent
    /// must run under (`docs/network-parameters.md` §3.1).
    pub params: Vec<u8>,
    /// Its parent's public state (`docs/business-logic.md` §2.1).
    pub state: [u8; 32],
    /// The children's layout, read off their one tape `K` times over
    /// ([`HashLayout::of`]).
    pub layout: std::sync::Arc<HashLayout>,
    /// Every hash of every class as the children computed them
    /// ([`super::honest::hashes`]): path nodes, salted leaves, and each transcript as
    /// its sponge's chain ([`Absorbed::from_chain`]), child by child.
    pub absorbed: Vec<Vec<Absorbed>>,
    /// The children themselves: their PCS, their schedule and their
    /// proofs.
    pub children: [super::honest::Child; K],
}

impl<const K: usize> DeployedWorkload<K> {
    /// Each group's children's files: its first child's, every child of a
    /// group having its artifact's (`docs/lowering.md` §5.1).
    pub fn group_files(&self) -> Vec<&super::honest::ChildFiles> {
        (0..self.layout.groups.len()).map(|g| &*self.children[self.layout.slots(g).start].files).collect()
    }

    /// Each group's first child's files, shared.
    pub fn group_files_arc(&self) -> Vec<std::sync::Arc<super::honest::ChildFiles>> {
        (0..self.layout.groups.len()).map(|g| self.children[self.layout.slots(g).start].files.clone()).collect()
    }

    /// The public item its parent's transcript absorbs: the key, the
    /// parameters, then the parent's state
    /// ([`morps_core::channel::public_item`]).
    pub fn public(&self) -> Vec<u8> {
        morps_core::channel::public_item(&self.key, &self.params, &self.state)
    }

    /// Child `c`'s transcript, rebuilt by a replaying verifier
    /// ([`super::honest::transcript`]); the workload does not keep it.
    ///
    /// # Panics
    ///
    /// If the child's run no longer places.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn transcript(&self, c: usize) -> Duplex {
        let child = &self.children[c];
        super::honest::transcript(child, Keyed::new(&self.label, &child.public)).unwrap_or_else(|e| panic!("child {c}'s transcript rebuilds: {e}"))
    }
}

/// How large the base of a recursion is: the level at the bottom of a
/// chain, which verifies no child (stand-in consumers over random
/// payloads; `docs/recursion.md` §9): the opening of a `2^m`-bit Ligero
/// shape at `log₂` rate `rate0` with a `perms`-permutation transcript
/// ([`measured_layout_of`]), committed with a `2^log_bits`-bit hiding shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseSize {
    /// The opened shape's `log₂` bits.
    pub m: usize,
    /// Its `log₂` inverse rate.
    pub rate0: usize,
    /// The transcript class's permutations.
    pub perms: usize,
    /// The base level's own commitment, `log₂` bits.
    pub log_bits: usize,
}

impl BaseSize {
    /// The finder's seed (`docs/recursion.md` §9.1): the opening of
    /// a `2^24`-bit Ligero shape at rate 1/16 with a 1,300-permutation
    /// transcript, committed with a `2^24`-bit hiding shape.
    pub const KEYGEN_SEED: Self = Self { m: 24, rate0: 4, perms: 1300, log_bits: 24 };

    /// The base level's PCS in the opening mode `H`: [`recipe_pcs`] of
    /// `ligero(log_bits, 5, 4, 16, 100)`.
    ///
    /// # Panics
    ///
    /// If the shape does not resolve.
    pub fn pcs<H: morps_pcs::mode::Mode>(&self) -> morps_pcs::zk::Pcs<H> {
        recipe_pcs(&morps_pcs::shape::Shape::<H>::ligero(self.log_bits, 5, 4, 16, 100.0).expect("the base's shape resolves"))
    }

    /// The base level's workload layout, without its values.
    pub(crate) fn layout(&self) -> HashLayout {
        let (c, d) = measured_opening(self.m, self.rate0);
        measured_layout_of(&c, &d, self.perms)
    }
}

/// The workload of a parent of `children` on a layout already placed
/// ([`HashLayout::of`] of the children), filled with what each computed
/// and, on a layout with an application, the step's `payloads`,
/// for a parent under `key` and `params` of state `state`
/// (`docs/recursion.md` §10.1); a
/// layout that is not theirs is refused.
///
/// # Errors
///
/// If an opening does not read back ([`super::honest::hashes`]): a path
/// that misses its cap is a rejection.
///
/// # Panics
///
/// If a group's children are not of one shape.
pub fn workload_in<const K: usize>(
    children: [super::honest::Child; K],
    layout: std::sync::Arc<HashLayout>,
    label: &[u8],
    (key, params): (&[u8; 32], &[u8]),
    state: [u8; 32],
    payloads: &[[u8; super::app::PAYLOAD_BYTES]],
) -> Result<DeployedWorkload<K>, morps_core::VerifyError> {
    // A group's children are of its first child's shape.
    for (c, child) in children.iter().enumerate() {
        let g = (0..layout.groups.len()).find(|&g| layout.slots(g).contains(&c)).expect("a slot of a group");
        let first = &children[layout.slots(g).start];
        debug_assert!(child.schedule == first.schedule, "child {c}'s schedule is not its group's first child's");
        // Each child's public item is its own, and the level's statement
        // ties it to the inputs the level supplies: a child that absorbed
        // another key or state is refused there, not here. Its length is
        // the layout's.
        debug_assert!(child.public.len() == first.public.len(), "child {c}'s public item is not of its group's first child's length");
    }
    morps_core::probe::mark("h.wl.honest");
    let mut absorbed = super::honest::hashes(&layout, &children)?;
    // The application's hashes are the proof's own step's
    // (`docs/business-logic.md` §5).
    if payloads.len() != layout.app_hashes() {
        return Err(format!("{} application payloads, the layout has {} hashes", payloads.len(), layout.app_hashes()).into());
    }
    // An application is group 0's (`docs/business-logic.md` §5.4).
    if let Some(app) = (layout.app_hashes() > 0).then(|| &mut absorbed[morps_iop::keccak::classes::APPLICATION]) {
        // Hashed once, recorded: the tables copy them.
        use morps_core::query::HashSink as _;
        let mut rec = morps_core::query::RecordStates::default();
        for p in payloads {
            rec.hash(morps_hash::domain::APPLICATION, None, p);
        }
        let record = std::sync::Arc::new(rec.record);
        let ranges = rec.classes.remove(&morps_hash::domain::APPLICATION).unwrap_or_default();
        *app = ranges.into_iter().map(|perms| Absorbed::Recorded { record: record.clone(), perms }).collect();
    }
    Ok(DeployedWorkload { label: label.to_vec(), key: *key, params: params.to_vec(), state, layout, absorbed, children })
}

/// `shape`'s PCS with its `P`-rows in their row box, so a commitment
/// record states it (`docs/verifier-artifact-format.md` §10.2), grinding
/// as the shape says.
///
/// # Panics
///
/// If the shape does not build.
pub fn recipe_pcs<H: morps_pcs::mode::Mode>(shape: &morps_pcs::shape::Shape<H>) -> morps_pcs::zk::Pcs<H> {
    let s = shape.pcs_shape();
    let grid = morps_core::cs::Grid { p_rows: s.grid.p_rows.next_power_of_two(), ..s.grid };
    morps_pcs::zk::Pcs::build(&PcsShape { grid, ..s }).expect("the shape builds by the recipe")
}

/// `stand_in_proof`'s shape with no level proved
/// (`docs/recursion.md` §9.1): its compiled tape recorded over
/// its source recording ([`super::setup::record_shape`]), emitted, read back
/// and planned under `key`, `n_params` zero parameters and the null state
/// ([`super::honest::plan`]), files its own.
///
/// # Errors
///
/// If the level does not lay out, record, emit or extract.
pub fn stand_in_shape<M: LevelMode>(
    pcs: morps_pcs::zk::Pcs<M::Pcs>,
    layout: &HashLayout,
    label: &[u8],
    (key, n_params): (&[u8; 32], usize),
) -> Result<super::honest::ChildShape, String> {
    let public = morps_core::channel::placeholder(key, n_params);
    let keyed = Keyed::new(label, &public);
    let own = StandIn::over(layout, n_params);
    type Out<M> = (morps_artifact::artifact::Artifact<M>, crate::wiring::padded::Plan, std::sync::Arc<crate::system::Stack>, [u8; 32]);
    let (art, plan, stack, digest) = own.with_declaration::<_, _, M>(&pcs, |decl, source| -> Result<Out<M>, String> {
        let ctx = decl.ctx;
        let (_, _, art) = super::setup::record_shape(&pcs, ctx, source, &[])?;
        let plan = super::honest::plan(&art, keyed)?;
        Ok((art, plan, ctx.shape.level.stack.clone(), ctx.shape.level.system_hash))
    })?;
    let files = own.files(morps_iop::lookup_encode::OpeningStatement::of(&pcs.opening_dims()), (stack.clone(), digest));
    Ok(super::honest::ChildShape {
        schedule: super::honest::schedule(&art.tape),
        artifact: art.content(),
        plan: plan.into(),
        middle: stack,
        files: files.into(),
        public: public.to_vec(),
    })
}

/// **`tape`, the level's compiled tape as [`crate::record`] continued it,
/// is the re-walk's** (`docs/zk-pads.md` §3.5): the compiled verifier
/// recorded again over a zero stream ([`crate::trace`]), the tape the
/// shape's whatever the stream, equal to `tape` as a tape once compacted,
/// numbering included, and in its encoding. A debug build checks every
/// record ([`super::setup::record_shape`]).
///
/// # Errors
///
/// The first field that differs, or a re-walk that refuses.
#[cfg(all(any(test, feature = "testing"), debug_assertions))]
pub(crate) fn rewalked<M: LevelMode>(
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    ctx: &crate::ProofContext<'_, impl crate::Statement>,
    tape: &morps_core::trace::Tape,
) -> Result<(), String> {
    let public = morps_core::channel::public_item(&[0; 32], &[], &morps_core::channel::NULL_STATE);
    let empty =
        morps_artifact::file::ProofFile { stream: Vec::new(), opened: morps_core::query::Opened::from_parts(Vec::new(), Vec::new()), deferred: Vec::new() };
    let mut v =
        morps_core::channel::Verifier::keyed(Keyed::new(b"morps-rewalk", &public), morps_core::trace::Trace::new(), morps_core::wire::ProofReader::zeros());
    let want = crate::trace::<M, _, _>(pcs, ctx, &empty, &mut v).map_err(|e| format!("the re-walk: {e}"))?;
    if tape.clone().compact() != want || morps_core::artifact::encode_tape(tape) != morps_core::artifact::encode_tape(&want) {
        return Err("the continued compiled tape is not the re-walk's".into());
    }
    Ok(())
}

/// A stand-in level's own objects over a layout ([`stand_in_proof`],
/// [`stand_in_shape`]): dense layout, region, configuration, unpack
/// matrix's file and closed form, and its list ([`Lowered::stand_in`]).
pub(crate) struct StandIn {
    pub(crate) unpack: super::honest::UnpackMatrix,
    pub(crate) cfg: morps_core::claim::ProofConfig,
    lowered: Lowered,
}

/// A stand-in level's declaration, borrowed ([`StandIn::with_declaration`]).
#[cfg_attr(not(any(test, feature = "fixtures")), allow(dead_code, reason = "read by `stand_in_proof`"))]
pub(crate) struct StandInDecl<'a> {
    pub(crate) check: &'a super::selector::RegionStatement<'a>,
    pub(crate) matrices: &'a [&'a dyn morps_sumcheck::matrix::FoldMatrixProver],
    pub(crate) ctx: &'a crate::ProofContext<'a, super::selector::RegionStatement<'a>>,
    pub(crate) fold: &'a morps_iop::keccak::dense::DenseFold<'a>,
}

impl StandIn {
    pub(crate) fn over(layout: &HashLayout, n_params: usize) -> Self {
        let dl = morps_iop::keccak::dense::DenseLayout::with_transcript(&layout.lay, TRANSCRIPT);
        let region = plain_region(&dl);
        let lowered = Lowered::stand_in(layout.clone().into(), n_params);
        let unpack = super::honest::UnpackMatrix::build(&layout.lay, &dl, &region).expect("the unpack matrix");
        let cfg = lowered.config(&unpack, &[]).expect("the child's configuration");
        Self { unpack, cfg, lowered }
    }

    /// Its declaration over `pcs`, handed to `body`: the unpack matrix's fold
    /// object, the round map lifted, the statement and the level's
    /// shape, [`crate::CompiledShape::derived`] once, with its source
    /// recording.
    pub(crate) fn with_declaration<T, E: From<String>, M: LevelMode>(
        &self,
        pcs: &morps_pcs::zk::Pcs<M::Pcs>,
        body: impl FnOnce(&StandInDecl<'_>, crate::Suspended) -> Result<T, E>,
    ) -> Result<T, E> {
        super::proof::with_base(&self.unpack, &self.cfg, |fold, matrices| {
            let check = crate::recursion::proof::deployed_statement(&self.lowered, &self.unpack.dense, &super::proof::NO_AUX, &[], &self.cfg);
            let crate::Derived { shape, source } =
                crate::CompiledShape::derived::<M, _, _>(pcs, &self.cfg, &check, &matrices, morps_core::cs::regions::Regions::for_grid(&pcs.grid()))
                    .map_err(|e| format!("the level lays out: {e}"))?;
            let ctx = crate::ProofContext { cfg: &self.cfg, deferred: &matrices, shape: &shape, statement: &check };
            body(&StandInDecl { check: &check, matrices: &matrices, ctx: &ctx, fold }, source)
        })
    }

    /// Its files ([`super::honest::ChildFiles`]): what its deferred calls read
    /// (`docs/recursion.md` §4.1), its opening's `code` and its level's
    /// `system`. It verifies nothing below.
    pub(crate) fn files(
        self,
        code: morps_iop::lookup_encode::OpeningStatement,
        system: (std::sync::Arc<crate::system::Stack>, [u8; 32]),
    ) -> super::honest::ChildFiles {
        let Self { unpack, cfg, lowered } = self;
        let file = lowered.fixed;
        super::honest::ChildFiles { unpack, cfg: cfg.into(), file, code, system: Some(system), below: super::honest::Below::Base, tables: Default::default() }
    }
}

/// **A plain region for `dl`**: a rectangle of 32 cells a row, 4096 bits,
/// as many rows as `D` fills, in the power-of-two box around them. It fixes
/// only where each bit of `D` sits in the witness cube, which is all the
/// unpack matrix reads.
pub fn plain_region(dl: &morps_iop::keccak::dense::DenseLayout) -> morps_core::cs::Grid {
    let committed = dl.n_bits().div_ceil(128 * 32);
    morps_core::cs::Grid { p_rows: committed.next_power_of_two(), committed, l_rows: 0, log_wit_cols: 5 }
}

/// A deployed proof's case: its shape ([`CaseShape`])
/// and what the workload fills (the PCS, the permutation
/// inputs, the children's `Aux`).
pub struct DeployedCase<M: LevelMode = Pads> {
    /// The case's shape.
    pub case: CaseShape,
    /// The PCS over the searched shape, its grid stated over the region's
    /// box ([`morps_pcs::ZkShape::pcs_shape`]).
    pub pcs: morps_pcs::zk::Pcs<M::Pcs>,
    /// Every hash of every class, [`DeployedWorkload::absorbed`]'s.
    pub inputs: Vec<Vec<Absorbed>>,
    /// The dense permutation inputs, class-major.
    pub dense: Vec<State>,
    /// The child verifier's `Aux` cells ([`super::honest::Child::aux`]),
    /// placed before `D` ([`CaseShape::unpack`]'s dense layout): its children's, each
    /// group's at its block ([`CaseShape::aux`]'s run).
    pub aux: Vec<F128>,
}

/// A case's shape objects, borrowed ([`DeployedCase::view`],
/// [`CaseShape::view`]): what a level's declaration is built from, with
/// nothing of the workload's values.
#[derive(Clone, Copy)]
pub struct CaseView<'a, M: LevelMode = Pads> {
    /// The shape.
    pub case: &'a CaseShape,
    /// The PCS over it.
    pub pcs: &'a morps_pcs::zk::Pcs<M::Pcs>,
}

impl<'a, M: LevelMode> CaseView<'a, M> {
    /// As [`DeployedCase::statement`].
    pub fn statement(&self, owed: &'a [super::owed::OwedObject<'a>]) -> super::selector::RegionStatement<'a> {
        let c = self.case;
        crate::recursion::proof::deployed_statement(&c.lowered, &c.unpack.dense, &c.aux, owed, &c.cfg)
    }

    /// As [`DeployedCase::owed_calls`].
    pub fn owed_calls(&self) -> Vec<morps_core::claim::DeferredCall> {
        let owed: Vec<super::sc::Owed> = self.case.lowered.systems().iter().flat_map(|c| c.sc.shape.owed.iter().cloned()).collect();
        super::owed::calls(&owed)
    }

    /// As [`DeployedCase::sc`].
    pub fn sc(&self) -> &'a super::consumer::ScConsumer {
        self.case.sc()
    }

    /// The statement over this case, its children's objects read from
    /// `files`, one a group (`super::honest::ChildFiles::with_all`), handed
    /// to `body`.
    ///
    /// # Panics
    ///
    /// If the files do not hold an object the calls read.
    pub fn with_statement<T>(&self, files: &[&super::honest::ChildFiles], body: impl FnOnce(&super::selector::RegionStatement<'_>) -> T) -> T {
        let calls = self.owed_calls();
        super::honest::ChildFiles::with_all(files, &calls, |owed| body(&self.statement(owed))).expect("the child's objects")
    }

    /// The files of a level of this case: its own objects, its level's
    /// `system`, with `below` the files its owed folds reach, one a group
    /// with the group's role ([`super::honest::Below::Groups`]).
    pub fn own_files(
        &self,
        below: Vec<(morps_artifact::family::RoleId, std::sync::Arc<super::honest::ChildFiles>)>,
        system: (std::sync::Arc<crate::system::Stack>, [u8; 32]),
    ) -> super::honest::ChildFiles {
        let c = self.case;
        let groups =
            c.lowered.systems().into_iter().zip_eq(below).map(|(sc, (role, files))| super::honest::BelowGroup { role, sc: sc.mats.clone(), files }).collect();
        super::honest::ChildFiles {
            unpack: c.unpack.clone(),
            cfg: c.cfg.clone(),
            file: c.lowered.fixed.clone(),
            code: morps_iop::lookup_encode::OpeningStatement::of(&self.pcs.opening_dims()),
            system: Some(system),
            below: super::honest::Below::Groups(groups, c.lowered.step().and_then(|s| s.stacked.clone())),
            tables: Default::default(),
        }
    }
}

impl<M: LevelMode> DeployedCase<M> {
    /// **Its shape objects, borrowed** ([`CaseView`]).
    pub fn view(&self) -> CaseView<'_, M> {
        self.case.view::<M>(&self.pcs)
    }

    /// The statement's verifier half over this case, the child's objects
    /// `owed` ([`Self::owed_calls`], `super::honest::ChildFiles::with`).
    pub fn statement<'a>(&'a self, owed: &'a [super::owed::OwedObject<'a>]) -> super::selector::RegionStatement<'a> {
        self.view().statement(owed)
    }

    /// The objects the SC consumer's child owes claims on, in the level's
    /// order ([`super::owed::calls`]).
    pub fn owed_calls(&self) -> Vec<morps_core::claim::DeferredCall> {
        self.view().owed_calls()
    }

    /// The objects whose claims the level carries out as owed claims
    /// (`super::selector::RegionStatement::owed_out`, `docs/recursion.md` §4.4), in
    /// accumulator order.
    ///
    /// # Panics
    ///
    /// If the child does not hold an object its calls read.
    #[cfg(any(test, feature = "testing"))]
    pub fn owed_out<const K: usize>(&self, w: &DeployedWorkload<K>) -> Vec<morps_core::claim::DeferredCall> {
        self.with_statement(w, |s| s.owed_out()).expect("the owed plan")
    }

    /// The statement over this case, handed to `body`, over the objects of
    /// `w`'s child (`super::honest::ChildFiles::with`).
    ///
    /// # Panics
    ///
    /// If the child does not hold an object its calls read.
    pub fn with_statement<T, const K: usize>(&self, w: &DeployedWorkload<K>, body: impl FnOnce(&super::selector::RegionStatement<'_>) -> T) -> T {
        self.view().with_statement(&w.group_files(), body)
    }

    /// The SC consumer the case's list runs.
    pub fn sc(&self) -> &super::consumer::ScConsumer {
        self.case.sc()
    }
}

/// The deployed proof's SC consumer over its children's shape
/// (`docs/recursion.md` §3), `art`, `keyed` and `plan` a child's artifact,
/// key and plan, its `V` and `R` written by its pass
/// ([`super::honest::views`]), and `level.system`
/// `system` with its hash, where nothing holds the children's files yet:
/// its row map off the children's `pcs.row_mle`, group `g`'s of `layout`,
/// its matrices at System step `g`'s numbering ([`crate::recursion::lower::Matrices`]), `V` and
/// `R` beside their SC file's digests (`sc_matrices`) at each call;
/// a caller that derives them more than once keeps the result
/// (`docs/setup-phase.md` §3.9). A setup reads them from the file `S`
/// names instead (`docs/setup-phase.md` §3.1).
///
/// # Errors
///
/// If the children's system does not fit the layout's tiles.
pub fn deployed_sc_over(
    layout: &HashLayout,
    g: usize,
    app: &std::sync::Arc<crate::wiring::padded::AppRows>,
    (art, plan): (&morps_artifact::artifact::Content, &std::sync::Arc<crate::wiring::padded::Plan>),
    system: &(std::sync::Arc<crate::system::Stack>, [u8; 32]),
) -> Result<super::consumer::ScConsumer, String> {
    sc_consumer(layout, g, app, plan, |sc| {
        morps_core::probe::mark("h.case.sc.views");
        let mats = super::honest::views(art, plan, &sc.shape.rest, &sc.shape.app)?;
        morps_core::probe::mark("h.case.sc.mats");
        let [views, rest] = mats;
        Ok(sc_matrices(views, rest, system.clone()))
    })
}

/// The SC consumer over a child of plan `plan` in group `g`: its shape on
/// `layout`'s walk `g`, its matrices `mats`'s over that shape, at System
/// step `g`'s numbering ([`crate::recursion::lower::Matrices::system`]).
///
/// # Errors
///
/// If the child does not fit the layout's tiles, or `mats` refuses.
pub(crate) fn sc_consumer<E: From<String>>(
    layout: &HashLayout,
    g: usize,
    app: &std::sync::Arc<crate::wiring::padded::AppRows>,
    plan: &std::sync::Arc<crate::wiring::padded::Plan>,
    mats: impl FnOnce(&super::consumer::Sc) -> Result<std::sync::Arc<super::consumer::ScMatrices>, E>,
) -> Result<super::consumer::ScConsumer, E> {
    use super::consumer::{Sc, ScConsumer};
    let sc = Sc::of(layout, g, app, plan, Sc::row_map(plan, layout, g)?)?;
    let mats = mats(&sc)?;
    Ok(ScConsumer { sc, index: crate::recursion::lower::Matrices::system(g, layout.groups.len()), mats })
}

/// `V`, `R` and the child's `level.system` `system` (with its hash), each
/// beside the digest of its bit form in the SC file they write
/// ([`crate::recursion::cart::sc_matrices_artifact`]), whose bit forms are
/// checked ([`crate::recursion::cart::bit_forms_in`]).
///
/// # Panics
///
/// If the file does not emit, or its bit forms are not its expansions.
pub(crate) fn sc_matrices(
    views: crate::wiring::padded::Views,
    rest: crate::wiring::padded::Views,
    (middle, system_hash): (std::sync::Arc<crate::system::Stack>, [u8; 32]),
) -> std::sync::Arc<super::consumer::ScMatrices> {
    let bytes = morps_cart::AlignedBytes::from_slice(&crate::recursion::cart::sc_matrices_artifact(&views, &rest).expect("the SC file"));
    let file = morps_cart::Artifact::parse(&bytes).expect("the SC file parses");
    let hashes = morps_cart::canon::content_hashes(&file).expect("the SC file hashes");
    crate::recursion::cart::bit_forms_in(&file, &hashes).expect("the file just written's bit forms are its expansions");
    let digest = |bits: &str| hashes[file.matrix_named(bits).expect("the SC file names its bit forms").id() as usize];
    let digests = super::consumer::ScTriple {
        views: digest(crate::recursion::cart::SC_VIEWS_BITS),
        middle: system_hash,
        rest: digest(crate::recursion::cart::SC_REST_BITS),
    };
    let (views, rest) = (std::sync::Arc::new(views.warmed()), super::consumer::GroupRest::own(rest));
    std::sync::Arc::new(super::consumer::ScMatrices { views, middle, rest, digests })
}

/// A deployed case's shape: a [`DeployedCase`] less what the workload's
/// values fill, shared by every workload over children of one key at one
/// capacity ([`CaseShape::over`]).
#[derive(Clone)]
pub struct CaseShape {
    /// The level's PCS, as its commitment record: the shape the case is
    /// built at.
    pub pcs: PcsShape,
    /// The lowering of the workload's children ([`lower`](crate::recursion::lower::lower)): the layout, as
    /// the workload's ([`workload_in`]), its deferred vectors, the steps and
    /// the numbering.
    pub lowered: std::sync::Arc<Lowered>,
    /// The level's configuration ([`crate::recursion::lower::Lowered::config`]),
    /// shared with its children's files at a fixed point.
    pub cfg: std::sync::Arc<morps_core::claim::ProofConfig>,
    /// The unpack matrix (the configuration's first digest) over the dense
    /// layout the proof commits and the PCS's region; shared with the
    /// level's files.
    pub unpack: super::honest::UnpackMatrix,
    /// The children's `Aux` run committed before `D`, each group's last
    /// child at its group's capacity (`super::fixtures::deployed_case_in`,
    /// [`case_shape`]).
    pub aux: super::proof::AuxRun,
}

impl CaseShape {
    /// The case of this shape over `w` (the children's `Aux` at this capacity,
    /// `w`'s inputs) at `pcs`, the PCS its record builds, cloned with its
    /// code shared.
    ///
    /// # Panics
    ///
    /// If a child's `Aux` does not fit the shape's capacity or block.
    pub fn over<const K: usize, M: LevelMode>(&self, w: &DeployedWorkload<K>, pcs: &morps_pcs::zk::Pcs<M::Pcs>) -> DeployedCase<M> {
        morps_core::probe::mark("h.case.aux");
        let auxes: Vec<&[F128]> = w.children.iter().map(super::honest::Child::aux).collect();
        let aux = self.aux.place(&auxes).unwrap_or_else(|e| panic!("the children's Aux in the shape's run: {e}"));
        morps_core::probe::mark("h.case.states");
        let (inputs, dense) = (w.absorbed.clone(), morps_iop::keccak::sponge::dense_inputs(&w.layout.lay, &w.absorbed));
        DeployedCase { case: self.clone(), pcs: pcs.clone(), inputs, dense, aux }
    }

    /// Its shape objects, borrowed ([`CaseView`]), over `pcs`, the PCS its
    /// record builds ([`morps_pcs::Pcs::build`]).
    pub fn view<'a, M: LevelMode>(&'a self, pcs: &'a morps_pcs::zk::Pcs<M::Pcs>) -> CaseView<'a, M> {
        CaseView { case: self, pcs }
    }

    /// The System step of a case of one group: a fixed point's, whose
    /// children are its own artifact's.
    ///
    /// # Panics
    ///
    /// If the case is not of one System step.
    pub fn sc(&self) -> &super::consumer::ScConsumer {
        let [sc] = self.lowered.systems()[..] else { panic!("a case of {} System steps has no one", self.lowered.systems().len()) };
        sc
    }
}

/// What `w`'s case is a function of ([`CaseOf`]), handed to `body`: each
/// group's System step over its first child (`docs/lowering.md` §5.1).
///
/// # Panics
///
/// If a group's children's `level.system`s differ, or a System step does
/// not build.
#[cfg(any(test, feature = "fixtures"))]
pub fn with_case_of<const K: usize, T>(w: &DeployedWorkload<K>, body: impl FnOnce(&CaseOf<'_>) -> T) -> T {
    // A group's children are of one shape — one schedule, which
    // [`workload_in`] checked, so one system — and one `level.system`: its
    // first child's (`docs/recursion.md` §10.3).
    let scs: Vec<super::consumer::ScConsumer> = (0..w.layout.groups.len())
        .map(|g| {
            let slots = w.layout.slots(g);
            let child = &w.children[slots.start];
            for c in slots.clone().skip(1) {
                assert!(w.children[c].middle == child.middle, "child {c}'s level.system is not its group's first child's");
            }
            let system = child.files.system.as_ref().expect("the child's level.system");
            deployed_sc_over(&w.layout, g, &Default::default(), (&child.artifact, &child.plan), system).expect("the SC consumer over the child")
        })
        .collect();
    let lowered = lower(&w.layout, &scs.iter().collect::<Vec<_>>()).expect("the children lower");
    let of = CaseOf { lowered: &lowered, files: w.group_files(), aux: w.children.iter().map(|c| c.aux().len()).collect() };
    body(&of)
}

/// What a case's shape is a function of ([`case_shape`]): no value of the
/// children's.
pub struct CaseOf<'a> {
    /// The children lowered ([`lower`](crate::recursion::lower::lower)): their layout ([`HashLayout::of`])
    /// and each group's System step, its matrices read from its file.
    pub lowered: &'a Lowered,
    /// Each group's children's files: what their owed calls read.
    pub files: Vec<&'a super::honest::ChildFiles>,
    /// Each child's `Aux` cells, in slot order.
    pub aux: Vec<usize>,
}

/// **A deployed case at the given shape**: at the commitment record `pcs`,
/// whose hiding PCS its caller has built, the last group's last child's `Aux`
/// at `capacity` and an earlier group's at its gap
/// ([`Lowered::aux_run`]), and every object the case derives from them (dense layout,
/// region, configuration, the unpack matrix the children's when it is of
/// the case's geometry, else emitted once, [`super::honest::UnpackMatrix::at`]).
/// Nothing is searched: the shape is the caller's — the analytic
/// finder's ([`crate::recursion::finder::find_case`]), or the one an
/// artifact records. Whether the level fits it is checked where the level
/// is laid out ([`crate::CompiledShape::derived`] refuses a layout
/// past the grid).
///
/// # Errors
///
/// [`CaseShapeError::Pcs`] if the case's objects do not build at it.
///
/// # Panics
///
/// If a child's `Aux` does not fit its block.
pub fn case_shape(of: &CaseOf<'_>, pcs: &PcsShape, capacity: usize) -> Result<CaseShape, CaseShapeError> {
    case_with(of, pcs, capacity, |dl, region, aux| {
        // A group's children's unpack matrix, shared when of the case's geometry.
        let unpack = of.files.first().expect("a group's files").unpack.at(&of.lowered.hashes.lay, dl, region).map_err(|e| format!("the unpack matrix: {e}"))?;
        let at: Vec<usize> = aux.groups.iter().map(|b| b.at).collect();
        Ok((of.lowered.config(&unpack, &at).map_err(|e| format!("the configuration: {e}"))?.into(), unpack))
    })
}

/// The case at `pcs`, a record that builds, with the configuration and
/// unpack matrix `objects` makes over the case's dense layout and region.
fn case_with(
    of: &CaseOf<'_>,
    pcs: &PcsShape,
    capacity: usize,
    objects: impl FnOnce(
        morps_iop::keccak::dense::DenseLayout,
        morps_core::cs::Grid,
        &super::proof::AuxRun,
    ) -> Result<(std::sync::Arc<morps_core::claim::ProofConfig>, super::honest::UnpackMatrix), String>,
) -> Result<CaseShape, CaseShapeError> {
    let lowered = of.lowered;
    let aux = lowered.aux_run(&of.aux, capacity).unwrap_or_else(|e| panic!("the children's Aux at a capacity of {capacity}: {e}"));
    let dl = morps_iop::keccak::dense::DenseLayout::with_transcript(&lowered.hashes.lay, TRANSCRIPT).after_aux(aux.len());
    let (cfg, unpack) = objects(dl, pcs.grid, &aux).map_err(CaseShapeError::Pcs)?;
    Ok(CaseShape { pcs: pcs.clone(), lowered: std::sync::Arc::new(lowered.clone()), cfg, unpack, aux })
}

/// **Why a case has no shape**: at a given shape ([`case_shape`]), its
/// PCS or an object does not build; in the finder's search
/// ([`crate::recursion::finder::find_case`]), the slot census never
/// settles, or the level refuses to lay out at a shape, which no slot count
/// cures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaseShapeError {
    /// The census still asks for more slots than the guess after the
    /// search's last step.
    Unsettled {
        /// The last guess.
        n_slots: usize,
    },
    /// The level does not lay out for a reason other than its grid
    /// ([`crate::LayoutError::Refused`]).
    Refused(String),
    /// The given shape's PCS, or an object of the case at it, does not
    /// build.
    Pcs(String),
}

impl std::fmt::Display for CaseShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CaseShapeError::Unsettled { n_slots } => write!(f, "the slot census did not settle (last guess {n_slots} slots)"),
            CaseShapeError::Refused(why) => write!(f, "the case does not lay out: {why}"),
            CaseShapeError::Pcs(why) => write!(f, "the case does not build at its shape: {why}"),
        }
    }
}

impl std::error::Error for CaseShapeError {}

impl From<CaseShapeError> for String {
    fn from(e: CaseShapeError) -> Self {
        e.to_string()
    }
}

/// The hashes `pcs`'s commitment performs, plain or hiding: the path-node
/// and leaf counts from the query count and the tree over the codeword
/// (its cap at the layout's depth), a leaf one 16-byte symbol a committed row,
/// salted under a hiding layout.
pub fn opening_commitment<M: morps_pcs::mode::Mode>(pcs: &morps_pcs::zk::Pcs<M>) -> OpeningCommitment {
    let (layout, queries) = (pcs.layout(), pcs.n_queries());
    let cap_depth = layout.cap_depth(queries);
    let dims = MerkleDims::new(cap_depth, layout.log_domain - cap_depth, queries);
    let salt = if layout.salt_bytes > 0 { Salt::Salted } else { Salt::Unsalted };
    let classes = [
        HashClass { hashes: queries * dims.path_levels as usize, payload_len: NODE_ABSORBED, tag: domain::MERKLE_NODE, salt: Salt::Unsalted },
        HashClass { hashes: queries, payload_len: layout.leaf_symbol_bytes(), tag: domain::MERKLE_LEAF, salt },
    ];
    OpeningCommitment { classes, dims }
}

/// The opening of the `2^m`-bit plain Ligero shape at `log₂` rate `rate0`
/// ([`BaseSize`]): its commitment and its numbers.
pub(crate) fn measured_opening(m: usize, rate0: usize) -> (OpeningCommitment, OpeningDims) {
    let shape = morps_pcs::Shape::<Plain>::ligero(m, 6, rate0, 16, 100.0).expect("the measured shape resolves");
    let pcs = morps_pcs::PlainPcs::build(&shape.pcs_shape()).expect("the measured shape builds");
    (opening_commitment(&pcs), pcs.opening_dims())
}

/// A proof's shape: its
/// hash workload, witness, `Aux`, PCS shape and verifier key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// The workload's permutations, class by class: `(real, blocks)`.
    pub workload: Vec<(usize, usize)>,
    /// The transcript class's blocks: the child's Fiat–Shamir run.
    pub transcript_blocks: usize,
    /// The committed witness: `D`'s bits.
    pub dense_bits: usize,
    /// The child verifier's `Aux` cells the level commits before `D`.
    pub aux: usize,
    /// The level's dims.
    pub dims: (usize, usize),
    /// The PCS shape: its geometry and opening numbers.
    pub pcs: morps_pcs::geometry::PcsShape,
    /// The verifier key: its artifact's hash.
    pub key: [u8; 32],
}

impl Shape {
    /// **The shape of a level of case `c` under the key `key`.**
    pub fn of<M: LevelMode>(c: CaseView<'_, M>, key: [u8; 32]) -> Self {
        Shape {
            workload: c.case.lowered.hashes.lay.classes.iter().map(|k| (k.real, k.blocks)).collect(),
            transcript_blocks: c.case.lowered.hashes.groups.iter().map(|w| w.transcript_blocks).sum(),
            dense_bits: c.case.unpack.dense.n_bits(),
            aux: c.case.aux.len(),
            dims: c.case.cfg.dims,
            pcs: c.case.pcs.clone(),
            key,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_core::testing::SplitMix;

    /// Dimensions come off the shape: the codeword length, the query
    /// count and the cap rule, and nothing else.
    #[test]
    fn the_dimensions_track_the_shape() {
        let (c, _) = measured_opening(24, 4);
        let d = c.dims;
        // 2^15 columns opened at 48 queries caps at depth 8, leaving 7
        // path steps; both axes pad to powers of two.
        assert_eq!((d.cap_depth, d.path_levels, d.queries), (8, 7, 48));
        assert_eq!((d.log_bits, d.log_levels, d.log_queries), (8, 3, 6));
    }

    /// The Keccak crate's measured fixture is the live plain PCS's opening.
    #[test]
    fn the_measured_fixture_is_the_live_opening() {
        let (c, d) = measured_opening(24, 4);
        let want = morps_iop::keccak::region::fixtures::measured_commitment();
        assert_eq!(format!("{:?}", c), format!("{want:?}"), "the commitment's classes and path");
        assert_eq!(d, morps_iop::keccak::region::fixtures::MEASURED_OPENING, "the opening's numbers");
    }

    /// `n_queries` is an argument because the layout does not carry it.
    #[test]
    fn the_layout_does_not_know_the_query_count() {
        let shape = morps_pcs::Shape::<Plain>::ligero(24, 6, 4, 16, 100.0).expect("shape");
        let pcs = morps_pcs::PlainPcs::build(&shape.pcs_shape()).expect("pcs");
        assert_eq!(pcs.layout().q, 0, "plain pads no queries");
        assert!(pcs.n_queries() > 0, "but the schedule has a count");
        let st = morps_iop::lookup_encode::OpeningStatement::of(&pcs.opening_dims());
        assert_eq!((st.log_row_len, pcs.opening_dims().n_queries), (shape.log_wit_cols(), shape.n_queries));
    }

    /// The encoding the lookup-encode reasons about is the one the PCS
    /// commits: one committed row's codeword against
    /// [`morps_ntt::AdditiveNttF128`] on the coset at the dimensions
    /// [`morps_iop::lookup_encode::OpeningStatement::of`] derives.
    #[test]
    fn encoding_matches_the_committed_codeword() {
        let shape = morps_pcs::Shape::<Plain>::ligero(22, 4, 2, 0, 100.0).unwrap();
        let rows = shape.rows;
        let pcs = morps_pcs::PlainPcs::build(&shape.pcs_shape()).unwrap();
        let st = morps_iop::lookup_encode::OpeningStatement::of(&pcs.opening_dims());
        assert_eq!(st.log_encode_len, shape.log_domain);

        let mut rng = SplitMix(0xC0DE_C0DE);
        let packed: Vec<F128> = (0..pcs.grid().packed_len()).map(|_| rng.f128()).collect();
        let (_commitment, pd) = pcs.commit(&packed, morps_hash::prg::ProverSeed::pinned(rng.word()));

        // Grid layout: cell (row, col) is `packed[row·wit_cols + col]`, and
        // a committed row's codeword is that row encoded on the coset.
        let wit_cols = 1usize << st.log_row_len;
        let ntt = morps_ntt::AdditiveNttF128::standard_coset(st.log_encode_len);
        let columns = pd.codeword_columns();
        for row in [0usize, 1, rows - 1] {
            let mut want = vec![F128::ZERO; 1usize << st.log_encode_len];
            want[..wit_cols].copy_from_slice(&packed[row * wit_cols..(row + 1) * wit_cols]);
            ntt.forward_transform(&mut want);
            let got: Vec<F128> = columns.iter().map(|col| col[row]).collect();
            assert_eq!(got, want, "row {row}: committed codeword != our encoding");
        }
    }
}
