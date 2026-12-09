//! **The setups** (`docs/setup-phase.md` §3.1–§3.4): what proving or
//! verifying a proof of the artifact `S` needs that is the same for every
//! proof, built from `S` and the CART files it names as given ([`Key`]),
//! once per key — then a proof, or a verdict, per call ([`ProverSetup`],
//! [`VerifierSetup`]).
//!
//! `S` is a role of a family (`docs/family-setup.md` §6), `S`'s family of
//! one at the fixed point: both halves come from the roles `S`'s groups
//! reach, decoded once each ([`ProverSetup::of_family`],
//! [`VerifierSetup::of_family`]): each group's children's side (their
//! verifier, `level.system` and files, [`crate::recursion::cache`]'s reload)
//! and the proof's own (its case shape at the PCS `S` records, the `Aux`
//! capacities its unpack matrix and level part state, its proof shape and
//! files). Nothing is searched and no proof is made. A key is refused
//! unless its compiled tape, recorded over a zero-valued stream
//! ([`crate::record`], from its source recording), is `S`, byte for byte
//! ([`ProverSetup::records`], the key directory's check).
//!
//! A first proof verifies **fillers** (`docs/setup-phase.md` §3.3): `S`'s
//! own prover run over an arbitrary witness of `S`'s shape, so no proof
//! under another artifact is made to start a chain. A filler proves a false
//! statement, so it never leaves this crate but as a test's.
//!
//! Beside the setups, a level's declaration ([`with_declaration`]) and the
//! proved proof as its parent's child ([`ChainProof`]).

use std::sync::Arc;

use super::LevelMode;
use crate::CompiledShape;
use morps_artifact::artifact::Artifact;
use morps_artifact::family::RoleId;
use morps_artifact::file::ProofFile;
use morps_artifact::mode::Pads;
use morps_artifact::security::DEFAULT_ETA;
use morps_core::F128;
use morps_core::artifact::Hashed;
use morps_core::transcript::Keyed;
use morps_hash::prg::ProverSeed;

use crate::wiring::padded::{AppRows, Plan};
use morps_core::channel::{NULL_STATE, Prover};
use morps_core::claim::Accumulator;
use morps_core::error::at;
use morps_core::sym::Plain;
use morps_core::trace::Tape;
use morps_iop::keccak::dense::DenseFold;
use morps_sumcheck::matrix::FoldMatrixProver;

use super::cache::{self, LoadError};
use super::case::{CaseShape, CaseView, Shape};
use super::consumer::ScWitness;
use super::honest::ChildRun;
use super::proof::{Deployed, ProofWitness, ScBits, with_base};
use super::prover_key;
use crate::recursion::case::{DeployedCase, DeployedWorkload, workload_in};
use crate::recursion::honest::{Child, ChildFiles, ChildShape};
use morps_core::VerifyError;

#[cfg(any(test, feature = "testing"))]
mod testing;
#[cfg(any(test, feature = "testing"))]
pub use testing::Slot;

/// **A prover's setup for `S`** at arity `K`, a role of a family
/// (`docs/family-setup.md` §6.3): everything a proof of `S` reads that does
/// not depend on the proof — its shape objects, and each group's
/// children's verifier, `level.system` and files.
#[derive(Clone)]
pub struct ProverSetup<const K: usize, M: LevelMode = Pads> {
    /// The label its transcripts open with.
    label: Vec<u8>,
    /// The key its transcripts are keyed with: its family's
    /// ([`family_key`] at a family of one), or another ([`Self::under`]).
    key: [u8; 32],
    /// The network parameters' bytes its transcripts are keyed with, sixteen
    /// an element: zero until [`Self::at_params`]
    /// (`docs/network-parameters.md` §3.1).
    params: Vec<u8>,
    /// The level's shape-only objects.
    kept: Arc<Kept<M>>,
    /// One a group, in group order ([`GroupSide`]).
    groups: Vec<GroupSide>,
}

/// **What a setup holds for one of its groups** (`docs/family-setup.md`
/// §6.3): the children's shape (`cache::child_shape`) — their schedule,
/// verifier, `level.system`, the middle matrix the level folds their claims
/// into (`docs/zk-pads.md` §12.4), and files — and what reloading one from
/// its file reads at its role's mode: its opening's code and its tape's
/// deferred calls.
#[derive(Clone)]
pub(crate) struct GroupSide {
    child: ChildShape,
    opening: Arc<morps_core::code::OpeningCode>,
    calls: Vec<u32>,
    /// Its dummy child's outputs of `calls`, from the first one made
    /// ([`ProverSetup::empty_slot`]): a function of the shape.
    dummy: Arc<std::sync::OnceLock<Vec<F128>>>,
}

impl<const K: usize, M: LevelMode> ProverSetup<K, M> {
    /// **The trusting setup** (`docs/setup-phase.md` §3.2) of `artifact`
    /// (`S`'s bytes) and `carts`, a key directory a validating setup
    /// accepted ([`Self::over`], [`cache::found`]): [`Self::of_family`] at
    /// `S`'s family of one, `hash(S)` the one its prover key of `label`
    /// names.
    ///
    /// # Errors
    ///
    /// As [`Self::of_family`].
    pub fn new(artifact: &[u8], carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        let (hash, _) = prover_key::read(carts, label)?;
        Self::trusting(&cache::View::one(hash, artifact), RoleId(0), carts, label)
    }

    /// **The trusting setup of `role` of `family`** (`docs/family-setup.md`
    /// §6.2) over `carts`, a key directory a validating setup accepted,
    /// taken as valid: each role its groups reach decoded as held
    /// ([`Artifact::decode_held`]) under the hash its manifest names, and
    /// built from that role's prover key of `label`; the CART files the keys
    /// vouch for are framed and nothing is hashed, checksummed, validated or
    /// checked against another object (`cache::held_store`).
    ///
    /// # Errors
    ///
    /// If `carts` holds no prover key of `label` of a role, or no file a role
    /// names; a stand-in group's (`LoadError::Setup`); and if a file does not
    /// decode or an object does not rebuild, which never happens over a
    /// directory the validating setup accepted.
    pub fn of_family<'a>(family: impl Into<cache::View<'a>>, role: RoleId, carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        Self::trusting(&family.into(), role, carts, label)
    }

    /// [`Self::of_family`] over a family borrowed: [`FamilySetup`] of the
    /// roles `role` reaches, its view of `role`.
    fn trusting(family: &cache::View<'_>, role: RoleId, carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        // The own role's key first: a directory without it is refused before
        // anything is decoded.
        prover_key::read_at(carts, &family.artifact(role)?.1, label)?;
        FamilySetup::trusting(family, decode_roles::<M>(family, role, Trust::Held)?, carts, label)?.into_prover(family, role)
    }

    /// **The validating setup of `artifact`** (`S`'s bytes, hashed) over
    /// `store` (owned or lent, validated and hashed, [`cache::store_of`];
    /// `docs/setup-phase.md` §3.8) and `carts`: [`Self::over_family`] at
    /// `S`'s family of one.
    ///
    /// # Errors
    ///
    /// As [`Self::over_family`].
    pub fn over(
        artifact: Hashed<'_>,
        store: impl std::borrow::Borrow<morps_cart::store::MatrixStore>,
        carts: &cache::Files,
        label: &[u8],
    ) -> Result<Self, LoadError> {
        Self::validating(&cache::View::one(artifact.hash(), artifact.bytes()), RoleId(0), store.borrow(), carts, label)
    }

    /// **The validating setup of `role` of `family`** over `store` and
    /// `carts`' prover keys under `label`, one of each role its groups
    /// reach, which it requires (`docs/setup-phase.md` §3.1): each role
    /// admitted ([`Artifact::decode_hashed`]) and its hash its manifest's,
    /// each key's checksum and its records of its CART files checked
    /// (`cache::vouched`), built as [`Self::of_family`] builds, then the
    /// case checked (`cache::admitted`) and its level shown to record `S`
    /// under `label` ([`Self::records`]): `FamilySetup::validating`'s
    /// view of `role`.
    ///
    /// # Errors
    ///
    /// If a role is not admitted or the setup's of another arity, a prover
    /// key or a file a role names is missing or refused, a recorded capacity
    /// is not its run's, an object does not rebuild, a check fails, or the
    /// level does not record `S`.
    pub fn over_family<'a>(
        family: impl Into<cache::View<'a>>,
        role: RoleId,
        store: impl std::borrow::Borrow<morps_cart::store::MatrixStore>,
        carts: &cache::Files,
        label: &[u8],
    ) -> Result<Self, LoadError> {
        Self::validating(&family.into(), role, store.borrow(), carts, label)
    }

    /// [`Self::over_family`] over a family borrowed.
    fn validating(
        family: &cache::View<'_>,
        role: RoleId,
        store: &morps_cart::store::MatrixStore,
        carts: &cache::Files,
        label: &[u8],
    ) -> Result<Self, LoadError> {
        prover_key::read_checked(carts, &family.artifact(role)?.1, label)?;
        FamilySetup::validating(family, decode_roles::<M>(family, role, Trust::Hashed)?, store, carts, label)?.into_prover(family, role)
    }

    /// [`Self::over`] the store of `carts` ([`cache::store_of`]), `artifact`
    /// hashed here: the validating setup over a directory's files.
    ///
    /// # Errors
    ///
    /// As [`cache::store_of`] and [`Self::over`].
    pub fn checked(artifact: &[u8], carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        Self::over(Hashed::of(artifact), cache::store_of(carts)?, carts, label)
    }

    /// **The setup of keygen's own objects** (`docs/setup-phase.md` §3.6),
    /// as the finder holds them: one group of its own role; errors as
    /// [`Self::new`].
    pub(crate) fn of_keygen(a: super::finder::Analytic<K, M>) -> Result<Self, LoadError> {
        let art = a.artifact;
        let public = morps_core::channel::placeholder(&family_key(art.hash), morps_core::channel::n_params(art.tape.inputs));
        let child = ChildShape { public, ..a.child };
        let own = Own { plan: child.plan.clone(), schedule: child.schedule.clone(), middle: child.middle.clone(), group: Some(0) };
        let side = GroupSide { child, opening: a.pcs.shared_code(), calls: super::honest::deferred_calls(&art.tape), dummy: Arc::default() };
        let setup = Self::built(&a.label, (family_key(art.hash), a.art.bytes), art, (own, vec![side]), a.case, a.pcs, a.level.level.clone());
        let _ = setup.kept.compiled.set(a.level);
        Ok(setup)
    }

    /// The setup of its built objects, keyed with `key` (its family's), its
    /// artifact's bytes `bytes`.
    fn built(
        label: &[u8],
        (key, bytes): ([u8; 32], Vec<u8>),
        art: Arc<Artifact<M>>,
        (own, groups): (Own, Vec<GroupSide>),
        case: CaseShape,
        pcs: Arc<morps_pcs::zk::Pcs<M::Pcs>>,
        mut shape: crate::LevelShape,
    ) -> Self {
        let hash = art.hash;
        let roles = morps_field::ZipEq::zip_eq(art.groups.iter().map(|g| g.role), groups.iter().map(|s| s.child.files.clone())).collect();
        let mut files = case.view::<M>(&pcs).own_files(roles, (own.middle.clone(), shape.system_hash));
        // A proof of a role with a group of its own role is a child of that
        // group: its files' objects are the group's children's, so their
        // contraction tables are too (`docs/family-setup.md` §6.3).
        if let Some(side) = own.group.map(|g| &groups[g]) {
            debug_assert!(files.file.iter().map(|v| v.digest).eq(side.child.files.file.iter().map(|v| v.digest)), "a level's own vectors are its children's");
            files.tables = side.child.files.tables.shared();
        }
        shape.deferred_calls = super::honest::deferred_calls(&art.tape);
        let kept = Kept {
            case,
            shape,
            compiled: Default::default(),
            artifact: art,
            pcs,
            art: Recorded { hash, bytes, mode: std::marker::PhantomData },
            plan: own.plan,
            files: Arc::new(files),
            schedule: own.schedule,
            own: own.group,
        };
        Self::of_parts(label.to_vec(), key, Arc::new(kept), groups)
    }

    /// The setup of its parts, at zero parameters.
    fn of_parts(label: Vec<u8>, key: [u8; 32], kept: Arc<Kept<M>>, groups: Vec<GroupSide>) -> Self {
        let params = vec![0; 16 * kept.case.lowered.n_params];
        Self { label, key, params, kept, groups }
    }

    /// **This setup proving under the network parameters `params`**
    /// (`docs/network-parameters.md` §3.1), sixteen bytes an element: its
    /// transcripts keyed with them, its children's files refused under
    /// others. The shape does not see them, so one setup serves every
    /// network.
    ///
    /// # Errors
    ///
    /// Another count of elements than its level reads.
    pub fn at_params(mut self, params: &[u8]) -> Result<Self, LoadError> {
        if params.len() != self.params.len() {
            return Err(format!("{} parameter bytes, the level reads {}", params.len(), self.params.len()).into());
        }
        self.params = params.to_vec();
        Ok(self)
    }

    /// The network parameters' bytes its proofs are keyed with.
    pub fn params(&self) -> &[u8] {
        &self.params
    }

    /// [`Self::new`] over `key`'s artifact and CART files.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn from_key(key: &Key<K, M>, label: &[u8]) -> Result<Self, LoadError> {
        Self::new(&key.art.bytes, &key.carts, label)
    }

    /// **Whether its level records `S`** (`docs/setup-phase.md` §3.1):
    /// its level's shape derived from its case alone is the one its
    /// setup built from `S` (`LevelShape::of`), and its compiled tape recorded from that shape over `S`'s
    /// key under its label ([`record_shape`]) and emitted is `S`, byte for
    /// byte. A key directory's check ([`cache::found`]); [`Self::new`]
    /// does not make it. Its unpack matrix's file is also the one its dense
    /// layout writes, which the tape does not say, and its SC file's `V` and
    /// `R` the rows the pass makes of `S`, which refuses wrong marks
    /// (`rows_are_s`).
    ///
    /// # Errors
    ///
    /// If the level does not record, or records another artifact: a stale
    /// key, or `S` under another label. If the unpack matrix's file is
    /// another layout's: a key made under another dense rule. If the shape
    /// built from `S` is not the derived one: [`LoadError::LevelShape`]. If
    /// the pass refuses `S` (its marks wrong): [`LoadError::Setup`]. If the
    /// SC file's `V` and `R` are not its rows: [`LoadError::ScRows`].
    pub fn records(&self) -> Result<(), LoadError> {
        let (case, unpack) = (&self.kept.case, &self.kept.case.unpack);
        if morps_iop::keccak::dense::dense_gather_artifact_in(&case.lowered.hashes.lay, &unpack.dense, morps_iop::keccak::dense::DenseBox::new(&unpack.grid))?
            != unpack.file.bytes()
        {
            return Err("the unpack matrix's file is not its dense layout's: a key made under another dense rule".into());
        }
        let pcs = &self.kept.pcs;
        let (_, bytes, _) = with_declaration(&self.group_files(), self.kept.case.view::<M>(pcs), |d, _| -> Result<_, LoadError> {
            let crate::Derived { shape, source } = d.derived::<M>(pcs).map_err(|e| format!("the level lays out: {e}"))?;
            // The shape built from `S` is the derived one, its
            // deferred calls placed as the setup places them.
            let derived = crate::LevelShape { deferred_calls: self.kept.shape.deferred_calls.clone(), ..shape.level.clone() };
            if derived != self.kept.shape {
                return Err(LoadError::LevelShape);
            }
            let roles: Vec<_> = self.kept.artifact.groups.iter().map(|g| g.role).filter(|r| *r != morps_artifact::family::RoleId::NONE).collect();
            Ok(record_shape::<M>(pcs, &d.context(&shape), source, &roles)?)
        })?;
        if bytes != self.kept.art.bytes {
            return Err("the proof over S's children does not record S: it is not a proof of S under this label".into());
        }
        self.rows_are_s()
    }

    /// **The SC file's `V` and `R` are its groups' rows**: for each
    /// group, the pass over its children's artifact ([`Self::views`], which
    /// refuses wrong marks) writes `V` and the child verifier's rows of `R`,
    /// the application's rows the file's own; the matrices they make are
    /// the ones this setup holds, and past one group they stack to the
    /// stacked file it read (`consumer::StackedMats::of`), whose digests the
    /// level declares. [`Self::records`]' check: nothing else compares the
    /// rows a trusted SC file holds with the artifacts they are of.
    ///
    /// # Errors
    ///
    /// If the pass refuses, or [`LoadError::ScRows`].
    fn rows_are_s(&self) -> Result<(), LoadError> {
        let (stacked, mut made) = (self.kept.case.lowered.step().and_then(|s| s.stacked.as_ref()), Vec::new());
        for (g, sc) in self.kept.case.lowered.systems().into_iter().enumerate() {
            let (shape, held) = (&sc.sc.shape, &sc.mats);
            let none = AppRows::of_shape(shape.app.shape);
            let [views, mut rest] = self.views(g, &shape.rest, &none)?;
            if !none.shape.is_none() {
                // The application's rows, the file's: past `app_base` in each view.
                let mask = (1usize << shape.nu) - 1;
                let mut all: Vec<(u64, u64, F128)> = rest
                    .entries()
                    .chain(held.rest.entries().filter(|e| e.0 & mask >= shape.app_base as usize))
                    .map(|(r, c, v)| (r as u64, c as u64, v))
                    .collect();
                all.sort_by_key(|e| e.0);
                rest = crate::wiring::padded::Views::from_entries(rest.nu_view, rest.nu_cells, all)?.with_raw(held.rest.raw().to_vec())?;
            }
            let m = super::case::sc_matrices(views, rest, (held.middle.clone(), held.digests.middle));
            // Past one group the held digests are the stacked file's
            // (`ScMatrices::in_stack`), checked below.
            if (&m.views, &m.rest) != (&held.views, &held.rest) || (stacked.is_none() && m.digests != held.digests) {
                return Err(LoadError::ScRows);
            }
            made.push(m);
        }
        match stacked {
            Some(held) if super::consumer::StackedMats::of(&made.iter().map(|m| &**m).collect::<Vec<_>>())? != **held => Err(LoadError::ScRows),
            _ => Ok(()),
        }
    }

    /// **The application its proofs prove** (`docs/business-logic.md`):
    /// its shape as `S` records it ([`Application::NONE`] without one). Its
    /// rows are `R`'s, which the setup holds as `S`'s SC file does
    /// ([`super::sc::ScShape::app_terms`]).
    ///
    /// [`Application::NONE`]: morps_artifact::artifact::Application::NONE
    pub fn app(&self) -> morps_artifact::artifact::Application {
        self.kept.artifact.application
    }

    /// **Whether its proofs prove `app`**: `app` is of `S`'s shape and `R`
    /// built with its rows by `S`'s pass
    /// ([`crate::wiring::padded::views`]) is the `R` of `S`'s SC
    /// file. What keygen's cache reloads an entry by.
    pub fn proves(&self, app: &AppRows) -> bool {
        let sc = self.first_sc();
        app.shape == self.app() && self.views(0, &sc.sc.shape.rest, app).is_ok_and(|[_, rest]| rest == *sc.mats.rest)
    }

    /// Group `g`'s children's verifier as their `V` and `R`
    /// ([`super::honest::views`]): the pass over their artifact, which
    /// refuses marks that leave a node read over `z` reading a product no
    /// cell holds.
    fn views(&self, g: usize, rest: &crate::wiring::padded::RestShape, app: &AppRows) -> Result<[crate::wiring::padded::Views; 2], String> {
        let child = &self.groups[g].child;
        super::honest::views(&child.artifact, &child.plan, rest, app)
    }

    /// The System step's first group's consumer: the one an application's
    /// rows are in (`docs/lowering.md` §5.2).
    fn first_sc(&self) -> &super::consumer::ScConsumer {
        self.kept.case.lowered.systems()[0]
    }

    /// Each group's children's files, in group order.
    fn group_files(&self) -> Vec<&ChildFiles> {
        self.groups.iter().map(|s| &*s.child.files).collect()
    }

    /// Each slot's group, in slot order.
    fn slot_groups(&self) -> Vec<usize> {
        self.kept.artifact.groups.iter().enumerate().flat_map(|(g, grp)| std::iter::repeat_n(g, grp.arity)).collect()
    }

    /// **`step`'s transition holds** at the children's states `children`
    /// under its network parameters ([`Self::params`]), on the rows of `S`'s SC file as `R` holds them
    /// ([`super::sc::ScShape::app_terms`], [`super::app::transition_holds`]): what
    /// [`Self::prove_step_files`] checks before it proves.
    ///
    /// # Errors
    ///
    /// As [`super::app::transition_holds`].
    pub fn step_holds(&self, step: &super::app::Step, children: &[[u8; 32]]) -> Result<(), VerifyError> {
        let sc = self.first_sc();
        // Without an application `R` holds no application rows (the key's
        // check, `cache::admitted`): a group's `R` past one group is not cut.
        if sc.sc.shape.app.shape.is_none() {
            return super::app::transition_holds(self.app(), std::iter::empty(), step, children, &[]);
        }
        let terms = sc.sc.shape.app_terms(&sc.mats.rest)?;
        super::app::transition_holds(self.app(), terms, step, children, &morps_core::channel::params_elements(&self.params))
    }

    /// **What `S`'s opening's challenges are worth** at the deployed slack
    /// ([`morps_pcs::zk::Pcs::security`]): a report for the caller to show; the
    /// setup already refused one short of the deployed target.
    ///
    /// # Errors
    ///
    /// As [`morps_pcs::zk::Pcs::security`].
    pub fn security(&self) -> Result<morps_artifact::security::Security, morps_artifact::security::Insecure> {
        self.kept.pcs.security(DEFAULT_ETA)
    }

    /// Its proofs' case shape, built at the shape `S` records: the layout,
    /// the dense layout, the configuration, the unpack matrix.
    pub fn case(&self) -> &CaseShape {
        &self.kept.case
    }

    /// The key its proofs are keyed with: `S`'s family of one's, unless a
    /// test's `under` another.
    pub fn key(&self) -> [u8; 32] {
        self.key
    }

    /// The label its transcripts open with.
    pub fn label(&self) -> &[u8] {
        &self.label
    }

    /// **A proof of `S` at `step`** over `children`: `step` its witness,
    /// the proof's state and the application's payloads (none without one,
    /// `docs/business-logic.md` §5), its prover's randomness drawn from
    /// `seed`; the proof's own child filled as a real one.
    ///
    /// # Panics
    ///
    /// If a child's opening does not read back, or the level does not prove,
    /// read or fill.
    pub fn prove(&self, children: [Child; K], step: &super::app::Step, seed: ProverSeed) -> ChainProof<K, M> {
        self.proved(children, step, seed).unwrap_or_else(|e| panic!("the children's openings read back: {e}"))
    }

    /// [`Self::prove`], refusing children whose openings do not read back
    /// ([`Self::case_of`]).
    fn proved(&self, children: [Child; K], step: &super::app::Step, seed: ProverSeed) -> Result<ChainProof<K, M>, VerifyError> {
        // A child is data and names no mode (`docs/mixed-modes.md` §3.3): it
        // is a proof of the artifact its group's role is.
        for (c, (child, g)) in morps_field::ZipEq::zip_eq(children.iter(), self.slot_groups()).enumerate() {
            morps_core::honest_assert!(child.artifact.hash == self.groups[g].child.artifact.hash, "child {c} is not a proof of its group's role's artifact");
        }
        let (w, case) = self.case_of(children, step)?;
        Ok(proof_of(w, case, self.kept.clone(), &self.label, F128::ONE, seed, self.calls()))
    }

    /// The workload and case of a proof at `step` over `children`
    /// ([`workload_in`]).
    ///
    /// # Errors
    ///
    /// If a child's opening does not read back.
    fn case_of(&self, children: [Child; K], step: &super::app::Step) -> Result<(DeployedWorkload<K>, DeployedCase<M>), VerifyError> {
        let w = workload_in(children, self.kept.case.lowered.hashes.clone(), &self.label, (&self.key, &self.params), step.state, &step.payloads)?;
        let case = self.kept.case.over(&w, &self.kept.pcs);
        Ok((w, case))
    }

    /// The calls a reload of a child's file does not evaluate.
    fn calls(&self) -> super::honest::Calls<'_> {
        super::honest::Calls { given: &self.kept.shape.deferred_calls }
    }

    /// **What fills an empty slot of group `g`** ([`Self::first`],
    /// [`Self::prove_step_files`]): the group's dummy child
    /// ([`super::honest::dummy`], `docs/recursion.md` §8,
    /// `docs/family-setup.md` §2.2), flag zero, of the group's children's
    /// shape, consumer and classes, made at each call and kept by no setup
    /// but for its deferred calls' outputs, which the group's first dummy
    /// evaluates and every later one reads (a build with debug assertions
    /// evaluates them each time and checks the kept ones). No prover runs
    /// and nothing is hashed.
    ///
    /// # Errors
    ///
    /// If a call of the child's tape has no answer.
    fn empty_slot(&self, g: usize) -> Result<Child, LoadError> {
        let public = morps_core::channel::public_item(&self.key, &self.params, &NULL_STATE);
        let keyed = Keyed::new(&self.label, &public);
        morps_core::probe::mark("h.slot.filler");
        let (sc, side) = (self.kept.case.lowered.systems()[g], &self.groups[g]);
        let kept = side.dummy.get().filter(|_| !cfg!(debug_assertions));
        let given = kept.map_or((super::honest::Calls { given: &[] }, &[][..]), |d| (super::honest::Calls { given: &side.calls }, &d[..]));
        let child = super::honest::dummy(&side.child, sc, (&self.kept.case.lowered.hashes.lay, g), keyed, given)
            .map_err(|err| LoadError::Proof { file: "the dummy child".into(), err })?;
        let outs = || side.calls.iter().flat_map(|&k| child.run.atoms.leaves[k as usize].iter().copied()).collect::<Vec<F128>>();
        debug_assert!(side.dummy.get().is_none_or(|d| *d == outs()), "the dummy's kept outputs are its calls'");
        side.dummy.get_or_init(outs);
        Ok(child)
    }

    /// One [`Self::empty_slot`] a group, copied into its slots.
    fn empty_slots(&self) -> [Child; K] {
        let dummies: Vec<Child> = (0..self.groups.len()).map(|g| self.empty_slot(g).unwrap_or_else(|e| panic!("the dummy child: {e}"))).collect();
        self.slot_groups().into_iter().map(|g| dummies[g].clone()).collect::<Vec<_>>().try_into().unwrap_or_else(|_| unreachable!("K slots"))
    }

    /// **A chain's first proof** (`docs/recursion.md` §8): this proof at
    /// `step` (`Step::default()` without an application, its transition
    /// reading none of its fillers) over `K` copies of the key's filler
    /// (`docs/setup-phase.md` §3.3, `empty_slot`); the prover's randomness
    /// drawn from `seed`.
    ///
    /// # Panics
    ///
    /// As [`Self::prove`].
    pub fn first(&self, step: &super::app::Step, seed: ProverSeed) -> ChainProof<K, M> {
        self.prove(self.empty_slots(), step, seed.child("first.prover", 0))
    }

    /// [`Self::prove`] over the children's proof files (`MORPSP01`), as
    /// a parent receives them, an empty slot a filler (`docs/setup-phase.md`
    /// §3.3, `empty_slot`): each file parsed under `S`'s file shape, its
    /// header checked against the key and the label, and reloaded
    /// (`cache::reload`) as a real child, taken as valid; then `step`'s
    /// transition checked at the children's states ([`Self::step_holds`]),
    /// for a caller that wants a false step refused, not proved. A child's
    /// opening and gates are not the prover's to decide: a
    /// build with debug assertions checks its gates at a validity flag of
    /// one, and over a child that fails them the proof is one no verifier
    /// accepts.
    ///
    /// # Errors
    ///
    /// If a file does not parse or names another artifact, its header names
    /// another label or key, its run refuses its bytes, `step` holds another
    /// number of payloads than the key's application has hashes, or its
    /// transition does not hold.
    pub fn prove_step_files(&self, proofs: [Option<&[u8]>; K], step: &super::app::Step, seed: ProverSeed) -> Result<ChainProof<K, M>, LoadError> {
        let children = self.judged(proofs, step)?;
        self.proved(children, step, seed).map_err(opened)
    }

    /// **The step over proof files, judged as [`Self::prove_step_files`]
    /// judges it**, nothing proved: each child's file parsed, its header
    /// checked and reloaded, then `step`'s transition checked at the
    /// children's states ([`Self::step_holds`]), with or without debug
    /// assertions.
    ///
    /// # Errors
    ///
    /// As [`Self::prove_step_files`]' judge: [`LoadError::Child`] naming
    /// the slot of a file refused, else the step's refusal.
    pub fn check_step_files(&self, proofs: [Option<&[u8]>; K], step: &super::app::Step) -> Result<(), LoadError> {
        self.judged(proofs, step).map(drop)
    }

    /// The children of `proofs` ([`Self::children_of`]), `step`'s transition
    /// holding at their states.
    fn judged(&self, proofs: [Option<&[u8]>; K], step: &super::app::Step) -> Result<[Child; K], LoadError> {
        let children = self.children_of(proofs)?;
        self.step_holds(step, &states(&children)?).map_err(|err| LoadError::Proof { file: "the step".into(), err })?;
        Ok(children)
    }

    /// **[`Self::prove_step_files`]'s proof file** (`MORPSP01`), as
    /// [`ChainProof::file`] writes it, for a production prover that takes
    /// only the file: the proof is not read back and filled as its own
    /// child, and `step`'s transition is checked only with debug assertions:
    /// without, a false step makes a proof no verifier accepts.
    ///
    /// # Errors
    ///
    /// As [`Self::prove_step_files`], a transition that does not hold only
    /// with debug assertions, and if the proof does not write.
    pub fn prove_step_file(&self, proofs: [Option<&[u8]>; K], step: &super::app::Step, seed: ProverSeed) -> Result<Vec<u8>, LoadError> {
        let children = if cfg!(debug_assertions) { self.judged(proofs, step)? } else { self.children_of(proofs)? };
        let (w, case) = self.case_of(children, step).map_err(opened)?;
        let public = w.public();
        let keyed = Keyed::new(&self.label, &public);
        let (proved, ()) = proved_in(&w, &case, &self.kept, keyed, seed, |_, _, _| ());
        let header = morps_artifact::file::Header { artifact: self.kept.art.hash, public: public.to_vec(), label: self.label.clone() };
        let shape = self.kept.artifact.file_shape().map_err(|err| LoadError::File { file: "the artifact's file shape".into(), err })?;
        proved.file.write(&header, &shape).map_err(|err| LoadError::File { file: "the proof".into(), err })
    }

    /// [`Self::prove_step_files`]' children: each file parsed, its header
    /// checked, and reloaded ([`Self::reloaded`]), an empty slot its group's
    /// dummy.
    fn children_of(&self, proofs: [Option<&[u8]>; K]) -> Result<[Child; K], LoadError> {
        let mut children: Vec<Child> = Vec::with_capacity(K);
        // Each group's first empty slot, whose dummy the group's later ones copy.
        let mut empty: Vec<Option<usize>> = vec![None; self.groups.len()];
        for (c, (bytes, g)) in morps_field::ZipEq::zip_eq(proofs.into_iter(), self.slot_groups()).enumerate() {
            let child = match (bytes, empty[g]) {
                (Some(bytes), _) => self.reloaded(c, g, bytes)?,
                (None, Some(first)) => children[first].clone(),
                (None, None) => self.empty_slot(g)?,
            };
            if bytes.is_none() {
                empty[g].get_or_insert(c);
            }
            children.push(child);
        }
        Ok(children.try_into().unwrap_or_else(|_| unreachable!("K children")))
    }

    /// **Slot `c`'s child from its proof file**, of group `g`: parsed at its group's
    /// role's file shape, which refuses a proof of another artifact
    /// (`docs/family-setup.md` §6.7), its header checked against the key
    /// and the label, and reloaded (`cache::reload`) as a real child, taken
    /// as valid.
    ///
    /// # Errors
    ///
    /// [`LoadError::Child`] naming `c`: the file does not parse, its header
    /// names another label or key, or its run refuses its bytes.
    fn reloaded(&self, c: usize, g: usize, bytes: &[u8]) -> Result<Child, LoadError> {
        let side = &self.groups[g];
        let refused = |err| LoadError::Child { slot: c, err: Box::new(err) };
        morps_core::probe::mark("h.parse");
        let parsed = side.child.artifact.file_shape().and_then(|shape| ProofFile::parse(bytes, &shape));
        let (header, file) = parsed.map_err(|err| refused(LoadError::File { file: "its proof file".into(), err }))?;
        // The level's statement ties the child's key and parameters to the
        // level's own (`docs/recursion.md` §7.3), which no gate of the
        // child's reload checks; the parse checked its artifact.
        let params = header.public.get(32..32 + self.params.len());
        if header.label != self.label || header.public.get(..32) != Some(&self.key[..]) || params != Some(&self.params[..]) {
            return Err(refused(LoadError::Header("its proof file".into())));
        }
        let keyed = Keyed::new(&self.label, &header.public);
        let calls = super::honest::Calls { given: &side.calls };
        cache::reload((&side.child, &side.opening), self.kept.case.lowered.systems()[g], file, keyed, (F128::ONE, calls))
            .map_err(|err| refused(LoadError::Proof { file: "its proof".into(), err }))
    }
}

/// Each child's state, its public item's last 32 bytes after the key and
/// the parameters: a filler's zero, a reloaded child's the one its gates
/// held at.
fn states(children: &[Child]) -> Result<Vec<[u8; 32]>, LoadError> {
    children
        .iter()
        .enumerate()
        .map(|(c, child)| {
            let state = child.public.get(32..).and_then(<[u8]>::last_chunk::<32>).copied();
            state.ok_or_else(|| LoadError::Child { slot: c, err: Box::new(LoadError::Header("its public item".into())) })
        })
        .collect()
}

/// A refusal of the children's openings or the step, found as the workload
/// is built ([`workload_in`]).
fn opened(err: VerifyError) -> LoadError {
    LoadError::Proof { file: "the children's openings and the step".into(), err }
}

/// **A verifier's setup for `S`** at arity `K`, a role of a family
/// (`docs/setup-phase.md` §3.4, `docs/family-setup.md` §6.4): `S`
/// admitted (`Artifact::decode`: the L rules and the compiled tape's
/// schedule against its system), and every role its groups reach, the
/// native verifier's declaration objects built from them — the case shape,
/// the level's PCS, each group's children's files — and the level shape
/// derived once. A proof is then verified from its bytes alone
/// ([`Self::verify`]): the interpreter on `S`'s compiled tape.
pub struct VerifierSetup<const K: usize, M: LevelMode = Pads> {
    /// The label its transcripts open with.
    label: Vec<u8>,
    /// `S`, admitted and decoded.
    art: Arc<Artifact<M>>,
    /// The level's case shape.
    case: crate::recursion::case::CaseShape,
    /// The level's PCS.
    pcs: Arc<morps_pcs::zk::Pcs<M::Pcs>>,
    /// Each group's children's files: what the level's owed folds read.
    files: Vec<Arc<ChildFiles>>,
    /// The level's shape: its compiled system and layout.
    shape: CompiledShape,
    /// The key its proofs are keyed with: its family's.
    key: [u8; 32],
    /// The network parameters' bytes its proofs are keyed with: zero until
    /// [`Self::at_params`].
    params: Vec<u8>,
}

impl<const K: usize, M: LevelMode> VerifierSetup<K, M> {
    /// **The verifier's setup of `artifact`** (`S`'s bytes) over the CART
    /// files of `carts`, under `label`, as [`ProverSetup::new`] takes them:
    /// [`Self::of_family`] at `S`'s family of one.
    ///
    /// # Errors
    ///
    /// As [`Self::of_family`].
    pub fn new(artifact: &[u8], carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        Self::of_family(&cache::Family::of(vec![artifact.to_vec()])?, RoleId(0), carts, label)
    }

    /// **The verifier's setup of `role` of `family`** (`docs/family-key.md`
    /// §9.1, `docs/family-setup.md` §6.2) over the CART files of `carts`,
    /// under `label`, its proofs keyed with the family's key: each role its
    /// groups reach decoded once at the mode a group naming it records
    /// (`role_child`), its objects derived from the files, each group's
    /// children's shape assembled from them, and the level's case from its
    /// own.
    ///
    /// # Errors
    ///
    /// If a role is not admitted, its hash is not its manifest's or its
    /// magic is not its group's mode (`LoadError::Artifact`, F6); the
    /// artifact is of another arity; a matrix a role names is not in `carts`;
    /// a group is a stand-in's (`LoadError::Setup`); a recorded capacity is
    /// not its run's; an object does not rebuild or is not admitted
    /// (`cache::admitted`); or the proof's `level.system` is not the one
    /// `S` records.
    pub fn of_family(family: &cache::Family, role: RoleId, carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        let (decoded, typed): (Vec<_>, Vec<_>) = decode_roles::<M>(&family.view(), role, Trust::Hashed)?.into_iter().unzip();
        let store = cache::store_of(carts)?;
        let reads = decoded.iter().map(|_| cache::Read::Files).collect();
        let objects = cache::objects(decoded, &store, reads, label)?;
        drop(store);
        let own = typed[0].downcast_ref::<TypedRole<M>>().expect("pass 1 decoded the own role at M");
        let children: Vec<_> = objects.iter().map(|_| std::sync::OnceLock::new()).collect();
        let a = assembled::<K, M>(own, &objects, &children, 0)?;
        drop((children, objects));
        let files: Vec<Arc<ChildFiles>> = a.groups.into_iter().map(|s| s.child.files).collect();
        let refs: Vec<&ChildFiles> = files.iter().map(|f| &**f).collect();
        cache::admitted::<M>(&a.art, &a.pcs, &a.case, &refs)?;
        let mut shape = with_declaration(&refs, a.case.view::<M>(&a.pcs), |d, _| d.derived::<M>(&a.pcs).map(|d| d.shape))
            .map_err(|e| format!("the level lays out: {e}"))?;
        if shape.level.system_hash != a.art.system_hash()? {
            return Err("the level's level.system is not the one S records".into());
        }
        // The level's own system, the one the store holds under its hash.
        shape.level.stack = a.own.middle;
        let params = vec![0; 16 * morps_core::channel::n_params(a.art.tape.inputs)];
        Ok(Self { label: label.to_vec(), art: a.art, case: a.case, pcs: a.pcs, files, shape, key: family.manifest.key(), params })
    }

    /// [`Self::new`] over `key`'s artifact and CART files.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn from_key(key: &Key<K, M>, label: &[u8]) -> Result<Self, LoadError> {
        Self::new(&key.art.bytes, &key.carts, label)
    }

    /// The key: its family's.
    pub fn key(&self) -> [u8; 32] {
        self.key
    }

    /// **This verifier under the network parameters `params`**, as
    /// [`ProverSetup::at_params`]: it refuses a proof made under others.
    ///
    /// # Errors
    ///
    /// Another count of elements than `S` reads.
    pub fn at_params(mut self, params: &[u8]) -> Result<Self, LoadError> {
        if params.len() != self.params.len() {
            return Err(format!("{} parameter bytes, S reads {}", params.len(), self.params.len()).into());
        }
        self.params = params.to_vec();
        Ok(self)
    }

    /// What `S`'s opening's challenges are worth, as
    /// [`ProverSetup::security`].
    ///
    /// # Errors
    ///
    /// As [`morps_pcs::zk::Pcs::security`].
    pub fn security(&self) -> Result<morps_artifact::security::Security, morps_artifact::security::Insecure> {
        self.pcs.security(DEFAULT_ETA)
    }

    /// **Verify a proof of `S`** from its file's bytes (`MORPSP01`), of
    /// state `state`: its header must name `S`, this setup's label and the
    /// public item of `S`'s key and `state`; then the native verifier — `S`'s
    /// compiled tape's walk ([`crate::verify`]) — decides
    /// it. Returns the accumulator it hands on.
    ///
    /// # Errors
    ///
    /// If the file does not parse or names another artifact
    /// ([`LoadError::File`]), its header does not name this label and this
    /// state ([`LoadError::Header`]), or the
    /// level refuses ([`LoadError::Proof`]).
    pub fn verify(&self, proof: &[u8], state: &[u8; 32]) -> Result<morps_core::claim::Accumulator, LoadError> {
        let shape = self.art.file_shape().map_err(|err| LoadError::File { file: "S's file shape".into(), err })?;
        let (header, file): (_, ProofFile) = ProofFile::parse(proof, &shape).map_err(|err| LoadError::File { file: "the proof file".into(), err })?;
        let key = self.key();
        let public = morps_core::channel::public_item(&key, &self.params, state);
        if header.label != self.label || header.public[..] != public[..] {
            return Err(LoadError::Header("the proof file".into()));
        }
        let files: Vec<&ChildFiles> = self.files.iter().map(|f| &**f).collect();
        with_declaration(&files, self.case.view::<M>(&self.pcs), |d, _| {
            let ctx = d.context(&self.shape);
            let keyed = Keyed::new(&self.label, &public);
            crate::verify::<M, _, _>(&*self.pcs, &ctx, (&self.art.tape, &key), keyed, &file).map(|v| v.acc)
        })
        .map_err(|err| LoadError::Proof { file: "the proof file".into(), err })
    }
}

/// **How a setup takes a role's bytes**: decoded as its holder vouches
/// ([`Artifact::decode_held`], a trusting setup's), or admitted and hashed
/// ([`Artifact::decode_hashed`]), a validating setup's, whose roles are
/// then checked (`cache::admitted`, [`ProverSetup::records`]).
#[derive(Clone, Copy)]
enum Trust {
    Held,
    Hashed,
}

/// **A role at its mode's type**: its artifact and its PCS, built once by
/// pass 1, behind the one type a mode-free setup holds ([`Typed`]).
struct TypedRole<M: LevelMode> {
    art: Arc<Artifact<M>>,
    pcs: Arc<morps_pcs::zk::Pcs<M::Pcs>>,
}

/// A [`TypedRole`] at whatever mode its role is: the setup's own role's is
/// taken back at its prover's mode ([`FamilySetup::prover`]), any other a
/// refusal.
type Typed = Arc<dyn std::any::Any + Send + Sync>;

/// What pass 1 decodes of a role: its objects as data ([`cache::Decoded`])
/// and at its mode's type.
type Role = (cache::Decoded, Typed);

/// **Pass 1** (`docs/family-setup.md` §6.2) of a setup of role `role` of
/// `family` at `M`: `role` decoded at `M`, then every role its groups reach
/// ([`reached`]), the own first.
///
/// # Errors
///
/// As [`typed_role`] and [`reached`].
fn decode_roles<M: LevelMode>(family: &cache::View<'_>, role: RoleId, trust: Trust) -> Result<Vec<Role>, LoadError> {
    reached(family, vec![typed_role::<M>(family, role, trust)?], trust)
}

/// **`roles` and every role their groups reach**, each once, a role not
/// among them decoded at the mode the first group naming it records
/// ([`role_child`]).
///
/// # Errors
///
/// As [`role_child`]; a stand-in group (`LoadError::Setup`), and a group
/// whose mode is not its role's (F6).
fn reached(family: &cache::View<'_>, mut roles: Vec<Role>, trust: Trust) -> Result<Vec<Role>, LoadError> {
    let mut next = 0;
    while let Some((parent, groups)) = roles.get(next).map(|(d, _)| (d.role, d.content.groups.clone())) {
        for g in groups {
            if g.role == RoleId::NONE {
                return Err("a stand-in group: its children are no artifact's, and no setup loads them".into());
            }
            match roles.iter().find(|(d, _)| d.role == g.role) {
                Some((d, _)) if d.mode != g.mode => {
                    return Err(format!("a group of role {} records role {}'s children at another mode", parent.0, g.role.0).into());
                }
                Some(_) => {}
                None => roles.push(role_child(family, g.role, g.mode, trust)?),
            }
        }
        next += 1;
    }
    Ok(roles)
}

/// **Every role of `family`**, in role order as each is first reached: a
/// role no earlier one reaches decoded at its magic's mode
/// ([`ModeTag::of_magic`](morps_artifact::mode::ModeTag::of_magic)), then
/// what it reaches ([`reached`]).
///
/// # Errors
///
/// A role whose bytes open with no mode's magic, and as [`reached`].
fn every_role(family: &cache::View<'_>, trust: Trust) -> Result<Vec<Role>, LoadError> {
    let mut roles = Vec::new();
    for r in (0..family.artifacts.len() as u32).map(RoleId) {
        if roles.iter().any(|(d, _): &Role| d.role == r) {
            continue;
        }
        let mode =
            morps_artifact::mode::ModeTag::of_magic(family.artifact(r)?.0).ok_or_else(|| format!("role {}'s artifact opens with no mode's magic", r.0))?;
        roles.push(role_child(family, r, mode, trust)?);
        roles = reached(family, roles, trust)?;
    }
    Ok(roles)
}

/// Role `role` of `family`, decoded at `Mc` as `trust` says, its hash the
/// one its manifest names.
///
/// # Errors
///
/// A role past the family, bytes not admitted (`LoadError::Artifact`, its
/// magic not `Mc`'s among them), or a hash not the manifest's.
fn decode<Mc: LevelMode>(family: &cache::View<'_>, role: RoleId, trust: Trust) -> Result<Artifact<Mc>, LoadError> {
    let (bytes, hash) = family.artifact(role)?;
    let art = match trust {
        Trust::Held => Artifact::<Mc>::decode_held(bytes, hash)?,
        Trust::Hashed => Artifact::<Mc>::decode_hashed(Hashed::of(bytes))?,
    };
    if art.hash != hash {
        return Err(format!("role {}'s artifact is not the one its manifest names", role.0).into());
    }
    Ok(art)
}

/// **Role `role` of `family` at `Mc`** ([`decode`]): its objects as data,
/// its opening's code made at `Mc`, and its artifact and PCS at `Mc`'s type.
///
/// # Errors
///
/// As [`decode`], and if the PCS does not build.
fn typed_role<Mc: LevelMode>(family: &cache::View<'_>, role: RoleId, trust: Trust) -> Result<Role, LoadError> {
    let art = decode::<Mc>(family, role, trust)?;
    morps_core::probe::mark("h.setup.pcs");
    let pcs = morps_pcs::zk::Pcs::of_artifact(&art)?;
    let code = morps_iop::lookup_encode::OpeningStatement::of(&pcs.opening_dims());
    let d = cache::Decoded { role, mode: morps_artifact::mode::ModeTag::of_salted(art.query.salted), content: art.content(), opening: pcs.shared_code(), code };
    Ok((d, Arc::new(TypedRole::<Mc> { art: Arc::new(art), pcs: Arc::new(pcs) })))
}

/// **Role `role` of `family`, decoded at `mode`** (`docs/family-key.md`
/// §9.1, `docs/family-setup.md` §6.7): the mode a group naming it records,
/// or its magic's — the one place a setup reads a mode as a value, as the
/// decider's `Admitted::admit`.
///
/// # Errors
///
/// An artifact of another magic than `mode`, and [`typed_role`]'s.
fn role_child(family: &cache::View<'_>, role: RoleId, mode: morps_artifact::mode::ModeTag, trust: Trust) -> Result<Role, LoadError> {
    match mode {
        morps_artifact::mode::ModeTag::Pads => typed_role::<Pads>(family, role, trust),
        morps_artifact::mode::ModeTag::Clear => typed_role::<morps_artifact::mode::Clear>(family, role, trust),
    }
}

/// **A family's setup** (`docs/setup-memory.md` §4): passes 1 and 2
/// (`docs/family-setup.md` §6.2) once for every role it holds — each
/// decoded, its objects built from the files — and each role's own side
/// (pass 3: its case, its level shape, its groups' sides) built on the
/// first [`Self::prover`] of the role and shared by later ones. Mode-free:
/// a role's mode and arity are its prover's types. Every prover of it is a
/// view of its objects, holding them by `Arc`, so a prover outlives it and
/// a process of one prover keeps that prover's objects alone. It holds no
/// file: a role's artifact's bytes are read from the family a prover is
/// asked over.
pub struct FamilySetup {
    /// The label its transcripts open with.
    label: Vec<u8>,
    /// Its family's key.
    key: [u8; 32],
    /// How its roles were taken: a validating setup's roles are checked
    /// when their side is built.
    trust: Trust,
    /// Each role's objects (pass 2), in the order pass 1 reached them.
    objects: Vec<cache::Objects>,
    /// Each role at its mode's type, as `objects`.
    typed: Vec<Typed>,
    /// Each role's child shape (`cache::child_shape`), made on first use.
    children: Vec<std::sync::OnceLock<ChildShape>>,
    /// Each role's own side ([`RoleSide`] at its mode's type), once built.
    sides: Vec<std::sync::Mutex<Option<Typed>>>,
}

/// What a prover of a role holds of its own: its level's objects and one
/// side a group.
struct RoleSide<M: LevelMode> {
    kept: Arc<Kept<M>>,
    groups: Vec<GroupSide>,
}

impl FamilySetup {
    /// **The trusting setup of every role of `family`** (`docs/setup-phase.md`
    /// §3.2) over `carts`, a key directory a validating setup accepted,
    /// under `label`: as [`ProverSetup::of_family`] builds a role's, for
    /// every role at once.
    ///
    /// # Errors
    ///
    /// As [`ProverSetup::of_family`], for any role.
    pub fn new(family: &cache::View<'_>, carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        Self::trusting(family, every_role(family, Trust::Held)?, carts, label)
    }

    /// **The validating setup of every role of `family`** over `store`
    /// (validated and hashed, [`cache::store_of`]) and `carts`: as
    /// [`ProverSetup::over_family`] builds a role's, each role checked when
    /// its prover is first built ([`Self::prover`]).
    ///
    /// # Errors
    ///
    /// As [`ProverSetup::over_family`]'s load, for any role.
    pub fn checked(family: &cache::View<'_>, store: &morps_cart::store::MatrixStore, carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        Self::validating(family, every_role(family, Trust::Hashed)?, store, carts, label)
    }

    /// The trusting setup of `roles` (pass 1's): each built from its prover
    /// key of `label`, the CART files the keys vouch for framed and nothing
    /// hashed, checksummed, validated or checked against another object
    /// (`cache::held_store`).
    fn trusting(family: &cache::View<'_>, roles: Vec<Role>, carts: &cache::Files, label: &[u8]) -> Result<Self, LoadError> {
        morps_core::probe::mark("h.setup.store");
        let mut keys = roles.iter().map(|(d, _)| prover_key::read_at(carts, &d.content.hash, label)).collect::<Result<Vec<_>, _>>()?;
        let held = keys.iter_mut().map(prover_key::Payload::next).collect::<Result<Vec<Vec<prover_key::HeldCart>>, _>>()?;
        // Only the files a role's tape names a matrix of: a key vouches for
        // every file its keygen wrote (`docs/family-setup.md` §6.8).
        let named: std::collections::BTreeSet<&[u8; 32]> =
            roles.iter().flat_map(|(d, _)| d.content.tape.matrices.iter().chain(&d.content.tape.deferred)).collect();
        let store = cache::held_store(carts, held.into_iter().flatten().filter(|f| f.hashes.iter().any(|h| named.contains(h))))?;
        morps_core::probe::mark("h.setup.key");
        Self::keyed(family, roles, &store, keys, (label, Trust::Held))
    }

    /// The validating setup of `roles` (pass 1's, hashed) over `store`: each
    /// role's prover key's checksum and its records of its CART files
    /// checked (`cache::vouched`).
    fn validating(
        family: &cache::View<'_>,
        roles: Vec<Role>,
        store: &morps_cart::store::MatrixStore,
        carts: &cache::Files,
        label: &[u8],
    ) -> Result<Self, LoadError> {
        let mut keys = roles.iter().map(|(d, _)| prover_key::read_checked(carts, &d.content.hash, label)).collect::<Result<Vec<_>, _>>()?;
        for key in &mut keys {
            cache::vouched(carts, key.next()?, store)?;
        }
        Self::keyed(family, roles, store, keys, (label, Trust::Hashed))
    }

    /// **The one construction**: pass 2 over `roles` from `store` and each
    /// role's prover key's payload `keys` past its CART files. No check but
    /// that each object decodes and rebuilds.
    fn keyed(
        family: &cache::View<'_>,
        roles: Vec<Role>,
        store: &morps_cart::store::MatrixStore,
        mut keys: Vec<prover_key::Payload<'_>>,
        (label, trust): (&[u8], Trust),
    ) -> Result<Self, LoadError> {
        let reads = keys
            .iter_mut()
            .map(|k| Ok(cache::Read::Key(Box::new(cache::Held { aux: k.next()?, fixed: k.next()?, cfg: k.next()?, schedule: k.next()? }))))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let (decoded, typed): (Vec<_>, Vec<_>) = roles.into_iter().unzip();
        let objects = cache::objects(decoded, store, reads, label)?;
        keys.into_iter().try_for_each(prover_key::Payload::end)?;
        let children = objects.iter().map(|_| std::sync::OnceLock::new()).collect();
        let sides = objects.iter().map(|_| std::sync::Mutex::new(None)).collect();
        Ok(Self { label: label.to_vec(), key: family.manifest.key(), trust, objects, typed, children, sides })
    }

    /// The family key its proofs are keyed with.
    pub fn key(&self) -> [u8; 32] {
        self.key
    }

    /// The label its transcripts open with.
    pub fn label(&self) -> &[u8] {
        &self.label
    }

    /// **A prover of `role`** of arity `K` at mode `M`, over `family`, the
    /// family it was built from: a view of this setup's objects and the
    /// role's own side, built on the first call for the role (pass 3,
    /// `assembled`, its level shape derived once) and shared by later
    /// ones. A validating setup's role is checked as its side is built
    /// (`cache::admitted`, [`ProverSetup::records`]).
    ///
    /// # Errors
    ///
    /// A role this setup does not hold, or `family` another family; a role
    /// whose mode is not `M` or whose arity is not `K`; and, of a validating
    /// setup, a check that fails.
    pub fn prover<const K: usize, M: LevelMode>(&self, family: &cache::View<'_>, role: RoleId) -> Result<ProverSetup<K, M>, LoadError> {
        let i = self.at(family, role)?;
        let mut slot = self.sides[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let built = match &*slot {
            Some(b) => b.clone(),
            None => {
                let a = assembled::<K, M>(self.typed_at(i)?, &self.objects, &self.children, i)?;
                let b: Typed = Arc::new(side::<K, M>((&self.label, self.key, self.trust), a, family, role)?);
                slot.get_or_insert(b).clone()
            }
        };
        let s = built.downcast_ref::<RoleSide<M>>().ok_or_else(|| format!("role {} is of another mode", role.0))?;
        if s.kept.artifact.arity() != K {
            return Err(format!("the artifact's level verifies {} children, the setup is of {K}", s.kept.artifact.arity()).into());
        }
        Ok(ProverSetup::of_parts(self.label.clone(), self.key, s.kept.clone(), s.groups.clone()))
    }

    /// **[`Self::prover`], this setup given up**: its objects a prover of
    /// `role` does not read dropped before the role's level shape is
    /// derived, so a setup of one prover peaks as that prover's alone.
    fn into_prover<const K: usize, M: LevelMode>(self, family: &cache::View<'_>, role: RoleId) -> Result<ProverSetup<K, M>, LoadError> {
        let i = self.at(family, role)?;
        let a = assembled::<K, M>(self.typed_at(i)?, &self.objects, &self.children, i)?;
        let Self { label, key, trust, objects, typed, children, sides } = self;
        drop((objects, typed, children, sides));
        let s = side::<K, M>((&label, key, trust), a, family, role)?;
        Ok(ProverSetup::of_parts(label, key, s.kept, s.groups))
    }

    /// The position of `role` among the roles held, `family` this setup's.
    fn at(&self, family: &cache::View<'_>, role: RoleId) -> Result<usize, LoadError> {
        if family.manifest.key() != self.key {
            return Err("a prover asked over another family than its setup's".into());
        }
        self.objects.iter().position(|o| o.d.role == role).ok_or_else(|| LoadError::Missing(format!("role {}", role.0)))
    }

    /// Role `objects[i]` at `M`'s type.
    fn typed_at<M: LevelMode>(&self, i: usize) -> Result<&TypedRole<M>, LoadError> {
        self.typed[i].downcast_ref::<TypedRole<M>>().ok_or_else(|| format!("role {} is of another mode", self.objects[i].d.role.0).into())
    }
}

/// **A role's own side from its pass 3** `a`, of a setup under `label` and
/// `key` that took its roles as `trust` says: its level shape, then its
/// artifact's bytes copied from `family`, past the setup's peak; a
/// validating setup's checked.
///
/// # Errors
///
/// As [`FamilySetup::prover`].
fn side<const K: usize, M: LevelMode>(
    (label, key, trust): (&[u8], [u8; 32], Trust),
    a: Assembled<M>,
    family: &cache::View<'_>,
    role: RoleId,
) -> Result<RoleSide<M>, LoadError> {
    morps_core::probe::mark("h.setup.level");
    let stack = (a.own.middle.clone(), a.art.system_hash()?);
    let walk = (&a.art.tape, (a.art.walk.eval_slot, &a.art.walk.block_slots[..]));
    let files: Vec<&ChildFiles> = a.groups.iter().map(|s| &*s.child.files).collect();
    let shape = with_declaration(&files, a.case.view::<M>(&a.pcs), |d, _| crate::LevelShape::of::<M, _, _>(&*a.pcs, d.cfg, d.check, walk, stack))?;
    let (bytes, hash) = family.artifact(role)?;
    if hash != a.art.hash {
        return Err(format!("role {}'s artifact is not the one its setup holds", role.0).into());
    }
    let setup = ProverSetup::<K, M>::built(label, (key, bytes.to_vec()), a.art, (a.own, a.groups), a.case, a.pcs, shape);
    if let Trust::Hashed = trust {
        cache::admitted::<M>(&setup.kept.artifact, &setup.kept.pcs, &setup.kept.case, &setup.group_files())?;
        setup.records()?;
    }
    Ok(RoleSide { kept: setup.kept, groups: setup.groups })
}

/// The setup's own side of its role's objects: its verifier's plan, its
/// schedule, its `level.system`, and its group of its own role, if any.
struct Own {
    plan: Arc<Plan>,
    schedule: Arc<[u8]>,
    middle: Arc<crate::system::Stack>,
    group: Option<usize>,
}

/// What [`assembled`] builds: the own role's artifact and PCS, its case,
/// its own side and one group side a group.
struct Assembled<M: LevelMode> {
    art: Arc<Artifact<M>>,
    pcs: Arc<morps_pcs::zk::Pcs<M::Pcs>>,
    case: CaseShape,
    own: Own,
    groups: Vec<GroupSide>,
}

/// **Pass 3** (`docs/family-setup.md` §6.2) of role `objects[i]`, at its
/// type `typed`: over every role's `objects`, one group side a group of its
/// artifact (`children`, [`cache::child_shape`], made once a role), and its
/// case at the PCS its artifact records, its objects shared into it
/// (`docs/setup-phase.md` §3.9). Nothing is searched: a record that is not
/// the proof's own is refused by the equation the setup checks.
///
/// # Errors
///
/// If the artifact verifies other than `K` children, or its PCS record does
/// not build.
fn assembled<const K: usize, M: LevelMode>(
    typed: &TypedRole<M>,
    objects: &[cache::Objects],
    children: &[std::sync::OnceLock<ChildShape>],
    i: usize,
) -> Result<Assembled<M>, LoadError> {
    let art = &typed.art;
    if art.arity() != K {
        return Err(format!("the artifact's level verifies {} children, the setup is of {K}", art.arity()).into());
    }
    let side = |r: RoleId| -> GroupSide {
        let j = objects.iter().position(|o| o.d.role == r).expect("every group's role has its objects");
        let d = &objects[j].d;
        let child = children[j].get_or_init(|| cache::child_shape(objects, j)).clone();
        GroupSide { child, opening: d.opening.clone(), calls: super::honest::deferred_calls(&d.content.tape), dummy: Arc::default() }
    };
    let groups: Vec<GroupSide> = art.groups.iter().map(|g| side(g.role)).collect();
    morps_core::probe::mark("h.setup.case");
    let cache::Objects { d, plan, schedule, lowered, aux, bare } = &objects[i];
    let record = morps_pcs::geometry::PcsShape::of_artifact(art)?;
    let unpack = bare.unpack.relaid((*bare.unpack.dense).clone(), record.grid);
    let case = CaseShape { pcs: record, lowered: lowered.clone(), cfg: bare.cfg.clone(), unpack, aux: aux.clone() };
    let middle = bare.system.as_ref().expect("a role's own level.system").0.clone();
    let own = Own { plan: plan.clone(), schedule: schedule.clone(), middle, group: art.groups.iter().position(|g| g.role == d.role) };
    morps_core::probe::mark("h.setup.shape");
    Ok(Assembled { art: art.clone(), pcs: typed.pcs.clone(), case, own, groups })
}

/// **Every group's recorded capacity is its run's** (`docs/family-setup.md`
/// §4; L16's field, tied here): the children's `Aux` of `lens` cells in
/// the run of `lowered`'s groups ([`crate::recursion::lower::Lowered::aux_run`]),
/// the last group's at `capacity` (what `D`'s start leaves), an earlier
/// group's at its gap to the next group's block.
///
/// # Errors
///
/// If the children's `Aux` does not fit the run, or a group records another
/// capacity than the run's.
pub fn capacities_recorded(
    art: &morps_artifact::artifact::Content,
    lowered: &crate::recursion::lower::Lowered,
    lens: &[usize],
    capacity: usize,
) -> Result<(), LoadError> {
    let run = lowered.aux_run(lens, capacity).map_err(|e| format!("the children's Aux at a capacity of {capacity}: {e}"))?;
    let want: Vec<usize> = run.groups.iter().map(|b| b.capacity).collect();
    if !art.groups.iter().map(|g| g.capacity as usize).eq(want.iter().copied()) {
        return Err(format!("the level part's capacities are not the {want:?} its run leaves").into());
    }
    Ok(())
}

// ------------------------------------------------- proving a proof of S

/// Everything a level's proof borrows from its case: the workload, the
/// unpack matrix's fold object and the level's declaration.
pub struct ProofParts<'a, const K: usize = 1, M: LevelMode = Pads> {
    /// The workload: the children and their openings.
    pub w: &'a DeployedWorkload<K>,
    /// The case: shape, PCS, configuration, inputs.
    pub c: &'a DeployedCase<M>,
    /// The level's declaration.
    pub d: Deployed<'a>,
    /// The unpack matrix, with every face.
    pub fold: &'a DenseFold<'a>,
}

/// Build [`ProofParts`] over `c` of `w` and run `body` on them
/// ([`with_declaration`] over `c` and `w`'s child's files); a callback
/// because of the borrow chain.
///
/// # Panics
///
/// If the case's files do not parse, or the child does not hold an object
/// its calls read.
pub fn with_proof_parts<T, const K: usize, M: LevelMode>(w: &DeployedWorkload<K>, c: &DeployedCase<M>, body: impl FnOnce(&ProofParts<'_, K, M>) -> T) -> T {
    with_declaration(&w.group_files(), c.view(), |d, fold| body(&ProofParts { w, c, d, fold }))
}

/// A level's declaration over the case `c`, its children's objects read
/// from `files`, one a group, handed to `body`: the unpack matrix's fold
/// object, the round map and each System step's matrices lifted, and the
/// statement. No workload values, so a proved level and a shape alone
/// ([`super::finder::shape`]) share it.
///
/// # Panics
///
/// If the case's files do not parse, or `files` do not hold an object the
/// calls read.
pub fn with_declaration<T, M: LevelMode>(files: &[&ChildFiles], c: CaseView<'_, M>, body: impl FnOnce(Deployed<'_>, &DenseFold<'_>) -> T) -> T {
    morps_core::probe::mark("h.parts.fold");
    with_base(&c.case.unpack, &c.case.cfg, |fold, [unpack, map]| {
        morps_core::probe::mark("h.parts.lifts");
        let bits = c.case.lowered.step().map(ScBits::of);
        let lifts = bits.as_ref().map_or_else(Vec::new, |b| b.lifted(&c.case.cfg));
        let mut deferred: Vec<&dyn FoldMatrixProver> = vec![unpack, map];
        deferred.extend(lifts.iter().map(|m| &**m));
        morps_core::probe::mark("h.parts.statement");
        c.with_statement(files, |check| {
            morps_core::probe::mark("h.parts.body");
            let d = Deployed { check, cfg: &c.case.cfg, deferred: &deferred };
            body(d, fold)
        })
    })
}

/// **A proof, proved**: its proof file, its outgoing accumulator, its
/// artifact, and itself as its parent's child, its run read over its
/// proof. Its native verifier is not run ([`Self::verify`]).
pub struct ChainProof<const K: usize = 1, M: LevelMode = Pads> {
    /// The workload it proves over: its children.
    pub(crate) w: DeployedWorkload<K>,
    /// Its case.
    pub(crate) case: DeployedCase<M>,
    /// Its outgoing accumulator, as its prover derived it.
    pub(crate) acc: Accumulator,
    /// Its verifier, recorded as an artifact.
    pub(crate) art: Recorded<M>,
    /// The proof as its parent's child, filled with [`Self::live`]; its
    /// proof is the proof's one proof ([`Self::proof`]).
    pub(crate) child: Child,
    /// The validity flag its child was filled with (`docs/recursion.md`
    /// §8).
    pub(crate) live: F128,
    /// The label its transcript opens with.
    pub(crate) label: Vec<u8>,
    /// Its shape-only objects ([`Kept`]): its level shape and its files.
    pub(crate) kept: Arc<Kept<M>>,
}

/// A level's verifier, recorded: its artifact's bytes (tape part and level
/// part, `crate::artifact::emit`,
/// `docs/verifier-artifact-format.md` §10) and their hash, kept as bytes
/// so they can be shared across threads ([`Self::artifact`] decodes them).
#[derive(Clone)]
pub struct Recorded<M: LevelMode = Pads> {
    /// The artifact's hash: the level's verifier key.
    pub hash: [u8; 32],
    /// Its canonical bytes.
    pub bytes: Vec<u8>,
    /// The mode it is recorded in.
    pub mode: std::marker::PhantomData<M>,
}

impl<M: LevelMode> Recorded<M> {
    /// **The artifact**, decoded and validated.
    ///
    /// # Panics
    ///
    /// If the bytes do not decode, which they did when recorded.
    pub fn artifact(&self) -> Artifact<M> {
        Artifact::<M>::decode(&self.bytes).unwrap_or_else(|e| panic!("the recorded artifact decodes: {e}"))
    }
}

impl<const K: usize, M: LevelMode> ChainProof<K, M> {
    /// Its proof, as its file carries it (`docs/proof-format.md` §5.4).
    pub fn proof(&self) -> &ProofFile {
        &self.child.proof
    }

    /// Its case.
    pub fn case(&self) -> &DeployedCase<M> {
        &self.case
    }

    /// Its verifier, recorded.
    pub fn art(&self) -> &Recorded<M> {
        &self.art
    }

    /// The proof as its parent's child.
    pub fn child(&self) -> &Child {
        &self.child
    }

    /// The validity flag its child was filled with.
    pub fn live(&self) -> F128 {
        self.live
    }

    /// The label its transcript opens with.
    pub fn label(&self) -> &[u8] {
        &self.label
    }

    /// **Its proof file's bytes** (`MORPSP01`, `docs/proof-format.md` §3):
    /// the header naming its artifact, its public item and its label, then
    /// [`Self::proof`]; what a parent takes as a child
    /// ([`ProverSetup::prove_step_files`]) and a verifier decides
    /// ([`VerifierSetup::verify`]).
    ///
    /// # Errors
    ///
    /// If the proof does not write under its artifact's file shape.
    pub fn file(&self) -> Result<Vec<u8>, morps_artifact::file::FileError> {
        let shape = self.art.artifact().file_shape()?;
        let header = morps_artifact::file::Header { artifact: self.art.hash, public: self.child.public.clone(), label: self.label.clone() };
        self.child.proof.write(&header, &shape)
    }

    /// **Its shape** ([`Shape`]).
    pub fn shape(&self) -> Shape {
        Shape::of(self.case.view(), self.art.hash)
    }

    /// Its state, its public input beside the key.
    pub fn state(&self) -> [u8; 32] {
        self.w.state
    }

    /// Its level shape: the compiled system and the layout
    /// ([`Deployed::derived`]), derived on first use (a setup holds the
    /// prover's part alone), its deferred calls the setup's.
    pub fn compiled_shape(&self) -> &CompiledShape {
        self.kept.compiled.get_or_init(|| {
            let mut shape =
                with_proof_parts(&self.w, &self.case, |pt| pt.d.derived::<M>(&pt.c.pcs).map(|d| d.shape)).unwrap_or_else(|e| panic!("the level's shape: {e}"));
            shape.level.deferred_calls = self.kept.shape.deferred_calls.clone();
            shape
        })
    }

    /// Its verifier's tape, decoded, as its setup holds it.
    pub fn tape(&self) -> &Tape {
        &self.kept.artifact.tape
    }
}

/// A level's shape-only objects ([`ProverSetup`]): its case less the workload's
/// values ([`CaseShape`]), its level shape, its artifact recorded and
/// decoded, its verifier's plan ([`super::honest::plan`]) and its files —
/// the same for every proof keyed alike (`docs/setup-phase.md` §3.9).
pub(crate) struct Kept<M: LevelMode = Pads> {
    pub(crate) case: CaseShape,
    /// Its level shape as its prover reads it, its `level.system` the
    /// children's middle matrix.
    pub(crate) shape: crate::LevelShape,
    /// Its walk's shape, derived on first use ([`ChainProof::compiled_shape`]):
    /// a verifier's, never its prover's.
    pub(crate) compiled: std::sync::OnceLock<CompiledShape>,
    /// `S` decoded, once: what a proof reads of it (its tape, its file
    /// shape), shared with its children's shape.
    pub(crate) artifact: Arc<Artifact<M>>,
    /// Its own PCS, built from `S` (`docs/mixed-modes.md` §3.3).
    pub(crate) pcs: Arc<morps_pcs::zk::Pcs<M::Pcs>>,
    pub(crate) art: Recorded<M>,
    /// Its verifier's plan ([`super::honest::plan`]): what its own child is
    /// gathered by.
    pub(crate) plan: Arc<Plan>,
    pub(crate) files: Arc<ChildFiles>,
    pub(crate) schedule: Arc<[u8]>,
    /// Its group of its own role, if any: the group its proofs are
    /// children of, by whose consumer a proof is filled as its own child
    /// (`docs/family-setup.md` §6.3).
    pub(crate) own: Option<usize>,
}

// A setup is shared by threads (`docs/setup-phase.md` §3.9).
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<ProverSetup<1>>();
    send_sync::<VerifierSetup<1>>();
    send_sync::<FamilySetup>();
};

/// **`ctx`'s level recorded from its shape alone**: its compiled tape
/// continued from `source`, the recording its shape was derived with
/// ([`crate::record`], `docs/zk-pads.md` §3.5), and its artifact emitted
/// with its groups' `roles` ([`crate::artifact::emit`]) and decoded. A debug build holds the tape to the re-walk's
/// (`case::rewalked`).
///
/// # Errors
///
/// If the level does not record, or its artifact does not emit or decode.
pub fn record_shape<M: LevelMode>(
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    ctx: &crate::ProofContext<'_, impl crate::Statement>,
    source: crate::Suspended,
    roles: &[morps_artifact::family::RoleId],
) -> Result<(Tape, Vec<u8>, Artifact<M>), String> {
    let tape = crate::record::<M, _, _>(pcs, ctx, source).map_err(|e| format!("the level records: {e}"))?;
    #[cfg(all(any(test, feature = "testing"), debug_assertions))]
    super::case::rewalked::<M>(pcs, ctx, &tape)?;
    let (bytes, art) = crate::artifact::emit::<M, _>(&tape, pcs, ctx, roles).map_err(|e| format!("the level's artifact emits: {e}"))?;
    Ok((tape, bytes, art))
}

/// `proved`'s run as its parent reloads it ([`super::honest::child_run`]),
/// at its PCS's code `code`; with `testing`, ending on the prover's sponge.
///
/// # Panics
///
/// If the run is refused, or ends on another sponge than the prover's.
pub(crate) fn run_atoms(
    own: (&morps_artifact::artifact::Content, &morps_core::code::OpeningCode),
    files: &super::honest::ChildFiles,
    keyed: Keyed<'_>,
    proved: &Proved,
    calls: super::honest::Calls<'_>,
    k: u64,
) -> (ChildRun, Vec<F128>) {
    morps_core::probe::mark("h.read");
    let run = files
        .with_answers(|d| super::honest::child_run(own, &proved.file, d, keyed, calls))
        .map_err(VerifyError::from)
        .and_then(|r| r)
        .unwrap_or_else(|e| panic!("level {k}'s run reads: {e}"));
    #[cfg(any(test, feature = "testing"))]
    assert_eq!(run.0.after, proved.after, "level {k}: the verifier's sponge is not the prover's");
    run
}

/// [`proof_in`] on a shape already computed ([`ProverSetup::prove`]): proved at `shape`'s
/// level shape, its run read over its tape, and its child's witness filled
/// as a prover takes it ([`super::honest::filled`]).
fn proof_of<const K: usize, M: LevelMode>(
    w: DeployedWorkload<K>,
    case: DeployedCase<M>,
    shape: Arc<Kept<M>>,
    label: &[u8],
    live: F128,
    seed: ProverSeed,
    calls: super::honest::Calls<'_>,
) -> ChainProof<K, M> {
    let kept = shape.clone();
    // A proof of a role without a group of its own role is no child of its
    // own level: its witness is filled, and its parent's prover checks it.
    let fill = |p: &Plan, t: &Tape, v: &[F128], a: &morps_core::interp::Atoms<F128>, k: Keyed<'_>, l: F128| match kept.own {
        Some(g) => super::honest::filled(p, kept.case.lowered.systems()[g], t, v, a, k, l),
        None => super::honest::witness_of(p, t, v, a, k, l),
    };
    proof_with(w, case, shape, label, live, seed, (&fill, calls))
}

/// [`proof_of`] with its child's witness filled by `fill`: the body it
/// shares with the tests' forged proofs, which fill without checking.
fn proof_with<const K: usize, M: LevelMode>(
    w: DeployedWorkload<K>,
    case: DeployedCase<M>,
    shape: Arc<Kept<M>>,
    label: &[u8],
    live: F128,
    seed: ProverSeed,
    (fill, calls): (super::honest::Fill<'_>, super::honest::Calls<'_>),
) -> ChainProof<K, M> {
    let public = w.public();
    let keyed = Keyed::new(label, &public);
    let proved =
        proved_in(&w, &case, &shape, keyed, seed, |pt, _, proved| run_atoms((&**shape.artifact, pt.c.pcs.code()), &shape.files, keyed, proved, calls, 0));
    assemble(w, case, proved, shape, label, live, fill)
}

/// **The level of `w` over `case` proved** at `kept`'s level shape under
/// `keyed` ([`prove`]), and `then` run over its parts, its shape and the
/// proof.
fn proved_in<T, const K: usize, M: LevelMode>(
    w: &DeployedWorkload<K>,
    case: &DeployedCase<M>,
    kept: &Kept<M>,
    keyed: Keyed<'_>,
    seed: ProverSeed,
    then: impl FnOnce(&ProofParts<'_, K, M>, &crate::LevelShape, &Proved) -> T,
) -> (Proved, T) {
    morps_core::probe::mark("h.parts");
    with_proof_parts(w, case, |pt| {
        let proved = prove_own(pt, kept, keyed, seed);
        let then = then(pt, &kept.shape, &proved);
        (proved, then)
    })
}

/// What a level's prover returns ([`prove`]): its proof file
/// (`docs/proof-format.md` §5).
pub(crate) struct Proved {
    acc: Accumulator,
    pub(crate) file: ProofFile,
    /// The challenge after the whole level and its opening.
    #[cfg(any(test, feature = "testing"))]
    after: F128,
}

#[cfg(any(test, feature = "testing"))]
pub(crate) use testing::prove;

/// [`prove`] at `kept`'s level shape, its public values its compiled tape's
/// run (`crate::pads::OwnRun`, `docs/zk-pads.md` §7.1).
///
/// # Panics
///
/// As [`prove`], and if its files do not answer its calls.
pub(crate) fn prove_own<const K: usize, M: LevelMode>(pt: &ProofParts<'_, K, M>, kept: &Kept<M>, keyed: Keyed<'_>, seed: ProverSeed) -> Proved {
    let tape = &kept.artifact.tape;
    let inputs = super::honest::child_inputs(tape, keyed.public).unwrap_or_else(|e| panic!("the level's inputs: {e}"));
    super::honest::own_leaves(tape, &kept.files, |leaves| prove_by(pt, &kept.shape, keyed, (seed, 0), &crate::pads::OwnRun { tape, leaves, inputs: &inputs }))
        .unwrap_or_else(|e| panic!("the level's own calls: {e}"))
}

/// [`prove`], its public values read from `public`.
fn prove_by<const K: usize, Pv: crate::pads::OwnPublic, M: LevelMode>(
    pt: &ProofParts<'_, K, M>,
    shape: &crate::LevelShape,
    keyed: Keyed<'_>,
    (seed, k): (ProverSeed, u64),
    public: &Pv,
) -> Proved {
    let c = pt.c;
    let sc: Vec<ScWitness<'_>> = pt.w.children.iter().map(|ch| ScWitness { widths: &ch.plan.widths, z: &ch.z }).collect();
    let witness = ProofWitness { inputs: &c.inputs, dense: &c.dense, aux: &c.aux, sc: &sc };
    let mut p = Prover::keyed(keyed, Plain);
    morps_core::probe::mark("fixed_point.prove");
    let (acc, file) = crate::recursion::proof::prove_proof_with::<_, M>(&c.pcs, &pt.d, shape, pt.fold, &witness, (seed, &mut p), public)
        .unwrap_or_else(|e| panic!("level {k} proves: {e}"));
    morps_core::probe::mark("fixed_point.proved");
    #[cfg(not(any(test, feature = "testing")))]
    let _ = p;
    Proved {
        acc,
        file,
        #[cfg(any(test, feature = "testing"))]
        after: p.into_parts().0.challenge(),
    }
}

/// The proof, assembled: its proof file `proved`, its child's witness filled
/// from the `run`'s atoms with validity flag `live` by `fill`, and its child
/// built.
///
/// # Panics
///
/// If the child does not fill.
pub(crate) fn assemble<const K: usize, M: LevelMode>(
    w: DeployedWorkload<K>,
    case: DeployedCase<M>,
    (proved, (run, vals)): (Proved, (ChildRun, Vec<F128>)),
    shape: Arc<Kept<M>>,
    label: &[u8],
    live: F128,
    fill: super::honest::Fill<'_>,
) -> ChainProof<K, M> {
    let public = w.public();
    let keyed = Keyed::new(label, &public);
    let Proved { acc, file, .. } = proved;
    morps_core::probe::mark("h.fill");
    let z = fill(&shape.plan, &shape.artifact.tape, &vals, &run.atoms, keyed, live).unwrap_or_else(|e| panic!("the level's verifier fills: {e}"));
    drop(vals);
    morps_core::probe::mark("h.child_assemble");
    let child = Child {
        shape: Arc::new(ChildShape {
            schedule: shape.schedule.clone(),
            artifact: shape.artifact.content(),
            plan: shape.plan.clone(),
            middle: shape.shape.stack.clone(),
            files: shape.files.clone(),
            public: public.to_vec(),
        }),
        proof: file,
        z,
        run,
    };
    ChainProof { w, case, acc, art: shape.art.clone(), child, live, label: label.to_vec(), kept: shape }
}

impl<const K: usize, M: LevelMode> ChainProof<K, M> {
    /// Whether its native verifier accepts it — its compiled tape's walk
    /// ([`crate::verify`]) — derives the
    /// prover's accumulator and ends on the prover's sponge.
    ///
    /// # Errors
    ///
    /// If the verifier refuses the proof, or derives another accumulator or
    /// sponge.
    pub fn verify(&self) -> Result<(), VerifyError> {
        let public = self.w.public();
        let keyed = Keyed::new(&self.label, &public);
        with_proof_parts(&self.w, &self.case, |pt| {
            let ctx = pt.d.context(self.compiled_shape());
            let read = crate::verify::<M, _, _>(&pt.c.pcs, &ctx, (&self.kept.artifact.tape, &self.w.key), keyed, self.proof()).map_err(at("the level"))?;
            if read.acc != self.acc {
                return Err("the level: the two sides' accumulators differ".into());
            }
            #[cfg(any(test, feature = "testing"))]
            if read.after != self.child.run.after {
                return Err("the level: the two sides' sponges differ".into());
            }
            Ok(())
        })
    }
}

// ----------------------------------------------------------------- key

/// **The key of the family of one role whose artifact hashes to `hash`**
/// (`docs/family-key.md` §3): what a setup of `S` keys its proofs with.
pub fn family_key(hash: [u8; 32]) -> [u8; 32] {
    morps_artifact::family::Manifest::one(hash).key()
}

/// **An artifact and its CART files** (`docs/setup-phase.md` §3): `S`,
/// recorded, and the CART files its tape names, `level.system` among them,
/// an application's rows in its SC file; what both setups are built from
/// ([`ProverSetup::from_key`], [`VerifierSetup::from_key`]). The verifier
/// key is `hash(S)`. Keygen outputs one ([`super::finder::keygen`]);
/// [`super::cache`] keeps it.
#[derive(Clone)]
pub struct Key<const K: usize = 1, M: LevelMode = Pads> {
    /// `S`, recorded.
    pub art: Recorded<M>,
    /// The CART files of `S`'s objects, under their SHA3-256, and keygen's
    /// prover key (`docs/setup-phase.md` §3.6).
    pub carts: cache::Files,
}

impl<const K: usize, M: LevelMode> Key<K, M> {
    /// **Role 0 of the family key `key`**, typed: a family of one's
    /// (`docs/family-setup.md` §5.2).
    ///
    /// # Panics
    ///
    /// If the family has no role.
    pub fn of_family(key: super::finder::FamilyKey) -> Self {
        let super::finder::FamilyKey { family: cache::Family { manifest, mut artifacts }, carts } = key;
        Self { art: Recorded { hash: manifest.hashes()[0], bytes: artifacts.swap_remove(0), mode: std::marker::PhantomData }, carts }
    }
}
