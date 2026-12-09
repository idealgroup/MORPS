//! **Keygen and the shape finder** (`docs/setup-phase.md` §3.5,
//! `docs/recursion.md` §9.1): [`keygen`], the one entry point that outputs
//! an artifact and its CART files, built at a declared shape ([`Declared`],
//! [`build`]), and [`find`], the one place that shape is searched. Everything
//! else takes an artifact as given (`super::setup`); only keygen's cache
//! (`super::cache::keygen_family`) calls this module. A family's roles are
//! walked together ([`keygen_family`], [`build_family`], [`find_family`]
//! over a [`FamilySpec`], `docs/family-setup.md` §3); `S` is the family of
//! one role.
//!
//! Both are analytic: a candidate (`step`) runs a proof's own code over a
//! proof of its shape with arbitrary values
//! (its compiled tape continued from its source recording, [`crate::record`]), with no workload
//! value, commitment or prover; `the_analytic_s_is_the_proven_s` pins it
//! to the proven `S`. The PCS search's options are [`dense_search_opts`]
//! and [`deployed_shape_with`]; a found shape's PCS is
//! `Pcs::build(&shape.pcs_shape())`.

use morps_artifact::mode::{Clear, Pads};
use morps_artifact::security::Target;
use morps_pcs::SearchOpts;
use morps_pcs::mode::Mode;
use morps_pcs::shape::Shape as PcsSearch;
use morps_pcs::zk::Pcs;

use super::LevelMode;

use morps_core::cs::Pcs as _;
use morps_iop::keccak::dense::DenseLayout;

/// The deployed proof's Ligero rate as a log inverse: the domain is
/// `2^DEPLOYED_LOG_INV_RATE` times the committed columns, rate 1/64. Nominal: under `Hiding` the true rate is a little above
/// 1/64, and the query count is priced at the true one
/// (`morps_pcs::SearchOpts::rate0`).
pub const DEPLOYED_LOG_INV_RATE: usize = 6;

/// The search options for the dense witness (`docs/hash-layout.md` §8.5):
/// the rate pinned at
/// [`DEPLOYED_LOG_INV_RATE`] (so no encode cap), the default objective
/// (verifier permutations), full-width regions only (a region short of the
/// box's width would cut the unpack matrix's `Affine` pieces at every row,
/// [`morps_iop::keccak::dense::dense_gather_artifact_in`]), each
/// priced at the rows it commits (the box is virtual, `docs/zk-lincheck.md`
/// §1). `tests/deployed_rate.rs` holds the rate across
/// witness sizes.
pub fn dense_search_opts() -> SearchOpts {
    search_at(Target::default())
}

/// [`dense_search_opts`] at the deployed target `target`.
pub fn search_at(target: Target) -> SearchOpts {
    SearchOpts { rate0: Some(DEPLOYED_LOG_INV_RATE), target: target.bits(), ..Default::default() }
}

/// The shape a proof commits under: `search` over the dense layout's
/// witness ([`DenseLayout::witness`]: the `Aux` block and `D`). `n_slots`
/// is the field-valued cells the proof places ([`dense_search_opts`]). Its
/// PCS ([`PcsSearch::pcs_shape`]) states the grid over the region's box
/// (`docs/zk-lincheck.md` §1): the grid's `P`-rows are the box's
/// `2^log_rows` (the level's witness block), the commitment carries the
/// region's rows.
///
/// # Errors
///
/// If no shape resolves.
pub fn deployed_shape_with<H: Mode>(search: &SearchOpts, dense: &DenseLayout, n_slots: usize) -> Result<PcsSearch<H>, String> {
    PcsSearch::search_for(&dense.witness(n_slots), search)
}

use std::sync::Arc;

use crate::wiring::padded::{AppRows, Coord, Plan};
use morps_core::F128;
use morps_core::transcript::Keyed;
use morps_pcs::geometry::PcsShape;

use super::case::Shape;
use super::case::{BaseSize, CaseOf, CaseShape, CaseShapeError, case_shape, deployed_sc_over, stand_in_shape};
#[cfg(any(test, feature = "testing"))]
use super::case::{DeployedWorkload, with_case_of};
use super::honest::{ChildFiles, ChildShape, Faces, Level};
use super::setup::{Key, Recorded, record_shape, with_declaration};
use morps_artifact::family::RoleId;
use morps_field::ZipEq;
use morps_iop::keccak::region::layout::HashLayout;

/// **`S`'s declared shape** (`docs/setup-phase.md` §3.5): what of `S`
/// feeds back into `S`, which [`build`] builds at and [`find`] searches
/// for. It names no hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declared {
    /// `S`'s PCS, as its commitment record.
    pub pcs: PcsShape,
    /// The cells each group's last child's `Aux` is committed at
    /// ([`super::proof::AuxRun`]), one a group: the last group's searched,
    /// at least its children's own `Aux`, an earlier group's the gap to the
    /// next group's block (`docs/family-setup.md` §4).
    pub capacities: Vec<usize>,
}

impl Declared {
    /// The last group's capacity: the searched one.
    ///
    /// # Panics
    ///
    /// If it declares no group.
    pub fn capacity(&self) -> usize {
        *self.capacities.last().expect("a declared group")
    }

    /// **`S`'s shape at arity `K` in `M`** with no application, as [`find`]
    /// finds it (`the_deployed_records_are_found`); `None` at another arity.
    pub fn deployed<const K: usize, M: LevelMode>(target: Target) -> Option<Self> {
        M::deployed::<K>(target)
    }
}

/// A declared PCS at rate 1/64 (`DEPLOYED_LOG_INV_RATE`), `n_queries`
/// queries, its `committed` rows in a box of `2^log_rows`.
fn rate_64(committed: usize, l_rows: usize, log_rows: usize, log_cols: usize, n_queries: usize, grind_bits: u32, fold_grind_bits: u32) -> PcsShape {
    PcsShape {
        grid: morps_core::cs::Grid { p_rows: 1usize << log_rows, committed, l_rows, log_wit_cols: log_cols },
        log_domain: log_cols + DEPLOYED_LOG_INV_RATE,
        n_queries,
        grind: morps_artifact::security::Grind::new(grind_bits, fold_grind_bits),
    }
}

impl LevelMode for Pads {
    fn deployed<const K: usize>(target: Target) -> Option<Declared> {
        match (K, target) {
            (1, Target::Bits100) => Some(Declared { pcs: rate_64(28, 5, 5, 9, 32, 15, 0), capacities: vec![5886] }),
            (2, Target::Bits100) => Some(Declared { pcs: rate_64(34, 4, 6, 10, 31, 16, 0), capacities: vec![6533] }),
            (1, Target::Bits120) => Some(Declared { pcs: rate_64(31, 5, 5, 9, 39, 16, 7), capacities: vec![6281] }),
            (2, Target::Bits120) => Some(Declared { pcs: rate_64(38, 4, 6, 10, 39, 14, 8), capacities: vec![7074] }),
            _ => None,
        }
    }
}

impl LevelMode for Clear {
    fn deployed<const K: usize>(target: Target) -> Option<Declared> {
        match (K, target) {
            (1, Target::Bits100) => Some(Declared { pcs: rate_64(26, 1, 5, 9, 31, 14, 0), capacities: vec![5482] }),
            (2, Target::Bits100) => Some(Declared { pcs: rate_64(34, 1, 6, 10, 31, 14, 0), capacities: vec![6442] }),
            (1, Target::Bits120) => Some(Declared { pcs: rate_64(28, 1, 5, 9, 38, 15, 7), capacities: vec![5571] }),
            (2, Target::Bits120) => Some(Declared { pcs: rate_64(36, 1, 6, 10, 38, 15, 8), capacities: vec![6532] }),
            _ => None,
        }
    }
}

/// **Why [`build`] refuses a declared shape** (`docs/setup-phase.md` §3.5),
/// naming the family role refused (`docs/family-setup.md` §3.5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeygenError {
    /// A build does not lay out, record or extract at the shape.
    Build {
        /// The role.
        role: RoleId,
        /// Why.
        why: String,
    },
    /// Group `group`'s filler's `Aux` of `own` cells is past the declared
    /// `capacity`.
    Aux {
        /// The role.
        role: RoleId,
        /// The group.
        group: usize,
        /// The filler's `Aux`.
        own: usize,
        /// The declared capacity.
        capacity: usize,
    },
    /// The PCS search over the role's closing witness and slots finds
    /// `pcs`, not the declared one, or the closing build stepped off to it.
    Pcs {
        /// The role.
        role: RoleId,
        /// What the search finds.
        pcs: Box<PcsShape>,
    },
    /// No two consecutive rounds build one family in `MAX_BUILDS` rounds,
    /// or declare one shape in `MAX_STEPS`.
    Open,
    /// A round of the walk (every role's artifact) or of the search (every
    /// role's declared shape) repeats an earlier round and not the one
    /// before: a cycle of `period` rounds, in which `role` is the first that
    /// moves (`docs/family-setup.md` §3.5, §3.6).
    Cycle {
        /// The role.
        role: RoleId,
        /// The rounds from a round to its repeat.
        period: usize,
    },
    /// No last capacity of group `group` of the role holds, at its PCS or
    /// one its walk closed at (`held_family`); `last` the last refusal.
    Unheld {
        /// The role.
        role: RoleId,
        /// The group.
        group: usize,
        /// The last refusal.
        last: Box<KeygenError>,
    },
}

impl std::fmt::Display for KeygenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the family does not hold its declared shape: {self:?}")
    }
}

impl std::error::Error for KeygenError {}

impl KeygenError {
    /// The role it names; `None` for [`KeygenError::Open`].
    pub fn role(&self) -> Option<RoleId> {
        match self {
            Self::Build { role, .. } | Self::Aux { role, .. } | Self::Pcs { role, .. } | Self::Cycle { role, .. } | Self::Unheld { role, .. } => Some(*role),
            Self::Open => None,
        }
    }
}

/// **What `S` costs**, read off its shape alone ([`Analytic::stats`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(any(test, feature = "testing"))]
pub struct Stats {
    /// `S`'s own verifier's `Aux`, one cell a gate of its extraction: what
    /// its parent commits of it (`ProofStats::own_aux`).
    pub own_aux: usize,
    /// Its verifier's multiplications, off its tape
    /// (`ProofStats::verifier_muls`).
    pub verifier_muls: usize,
    /// The Fiat–Shamir blocks its transcript runs, through the opening
    /// (`ProofStats::fs_blocks`).
    pub fs_blocks: usize,
    /// The permutations its parent re-hashes of one child of `S`: `S`'s own
    /// layout's workload over its `K` children, `(real · blocks)` summed, over
    /// `K`.
    pub child_perms: usize,
    /// Its proof's wire size with every query a distinct column
    /// (`FileShape::proof_bytes` at `n = n_queries`); a proof whose
    /// queries repeat a column sends fewer.
    pub proof_bytes_max: usize,
    /// Its stream's field elements: the schedule's.
    pub stream_elements: usize,
}

/// **`S`, built at its declared shape** ([`build`]).
pub struct Analytic<const K: usize = 1, M: LevelMode = Pads> {
    /// `S`'s artifact, recorded over a proof of its shape ([`crate::record`]).
    pub art: Recorded<M>,
    /// `S`, as its emission decoded it.
    pub artifact: Arc<morps_artifact::artifact::Artifact<M>>,
    /// `S`'s shape.
    pub shape: Shape,
    /// The shape it was declared at, and holds.
    pub declared: Declared,
    /// The walk's builds, from 0 over the stand-in, that did not hold the
    /// declared PCS and took the one the search finds ([`build`]); never
    /// the closing one.
    pub stepped_off: Vec<usize>,
    /// **`S` as its parent's child**, shape alone.
    pub child: ChildShape,
    /// `S`'s PCS, at its declared shape.
    pub pcs: Arc<Pcs<M::Pcs>>,
    /// `S`'s case, shape alone.
    pub case: CaseShape,
    /// `S`'s level shape: its compiled system and layout, what its prover key
    /// holds (`docs/setup-phase.md` §3.6).
    pub level: crate::CompiledShape,
    /// What its PCS search was.
    pub search: SearchOpts,
    /// The label it ran under.
    pub label: Vec<u8>,
}

impl<const K: usize, M: LevelMode> Analytic<K, M> {
    /// What `S` costs ([`Stats`]): its tape audited and placed, its layout
    /// summed, its proof's file shape counted.
    ///
    /// # Panics
    ///
    /// If the artifact does not decode or its transcript does not place.
    #[cfg(any(test, feature = "testing"))]
    pub fn stats(&self) -> Stats {
        let art = &self.artifact;
        let pcs = &self.pcs;
        let public = &self.child.public;
        let image = morps_core::absorb::place(art.tape.transcript().map(|(_, e)| e), Keyed::new(&self.label, public));
        let file = art.file_shape().expect("S's file shape");
        let perms: usize = self.shape.workload.iter().map(|&(real, blocks)| real * blocks).sum();
        Stats {
            own_aux: self.child.aux_len(),
            verifier_muls: morps_core::audit::audit_with_calls(&art.tape).muls,
            fs_blocks: image.perms(),
            child_perms: perms / K,
            proof_bytes_max: file.proof_bytes(pcs.n_queries()).expect("S's proof size"),
            stream_elements: file.stream_bytes() / morps_field::ELEM_BYTES,
        }
    }

    /// **`S`, as text**: its declared shape, then `S` and what it costs.
    #[cfg(any(test, feature = "testing"))]
    pub fn report(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let key = |k: &[u8; 32]| morps_field::hex::encode(&k[..4]);
        let _ = writeln!(out, "keygen, K = {K}, rate 1/2^{:?}: declared {:?}", self.search.rate0, self.declared);
        let sh = &self.shape;
        let _ =
            writeln!(out, "S: key {}…, workload {:?}, D {} bits, committed Aux {} cells, dims {:?}", key(&sh.key), sh.workload, sh.dense_bits, sh.aux, sh.dims);
        let (st, n) = (self.stats(), self.art.bytes.len());
        let _ = writeln!(
            out,
            "   own Aux (gates) {}, verifier muls {}, FS blocks {}, permutations a child {}, proof ≤ {} bytes ({} stream elements), artifact {n} bytes",
            st.own_aux, st.verifier_muls, st.fs_blocks, st.child_perms, st.proof_bytes_max, st.stream_elements
        );
        out
    }
}

/// **The most rounds keygen walks** at a declared shape: a candidate of
/// each role over the stand-ins at their PCS, then each over the newest
/// candidates, until a round repeats the one before it, which is the family
/// over itself (`docs/setup-phase.md` §3.5, `docs/family-setup.md` §3.5).
const MAX_BUILDS: usize = 12;

/// **The most rounds [`find`] walks** before it is declared not to
/// reach `S`.
const MAX_STEPS: u64 = 16;

/// The key keygen runs under: a placeholder, since no artifact sees the key
/// it is proved under (`docs/recursion.md` §7.4).
const PLACEHOLDER_KEY: [u8; 32] = [0; 32];

/// **`S` of arity `K` under `label`** at its pinned shape
/// ([`Declared::deployed`]), at the deployed PCS search.
///
/// # Panics
///
/// If `K` has no pinned shape, or `S` does not hold it.
pub fn shape<const K: usize, M: LevelMode>(label: &[u8]) -> Analytic<K, M> {
    let declared = Declared::deployed::<K, M>(Target::default()).unwrap_or_else(|| panic!("no pinned shape at arity {K}"));
    build::<K, M>(&dense_search_opts(), label, Arc::new(AppRows::default()), &declared).unwrap_or_else(|e| panic!("S at arity {K}: {e}"))
}

/// **`S` of arity `K` under `label` for `app`, built at `declared`**
/// (`docs/setup-phase.md` §3.5): [`build_family`] over the family of one
/// role whose one group is itself, and that role as the walk closed it.
///
/// # Errors
///
/// As [`build_family`].
pub fn build<const K: usize, M: LevelMode>(search: &SearchOpts, label: &[u8], app: Arc<AppRows>, declared: &Declared) -> Result<Analytic<K, M>, KeygenError> {
    let mut one = RoleSpec::<K, M>::own(search, label, app);
    let walked = build_family(&mut FamilySpec::new().with(&mut one), &FamilyDeclared(vec![declared.clone()]))?;
    Ok(one.analytic(&walked, RoleId(0)))
}

/// **`S`'s declared shape, searched** (`docs/setup-phase.md` §3.5):
/// [`find_family`] over the family of one role whose one group is itself.
///
/// # Errors
///
/// As [`find_family`].
pub fn find<const K: usize, M: LevelMode>(label: &[u8], app: &Arc<AppRows>, search: &SearchOpts) -> Result<Declared, KeygenError> {
    let mut one = RoleSpec::<K, M>::own(search, label, app.clone());
    find_family(&mut FamilySpec::new().with(&mut one)).map(|mut d| d.0.remove(0))
}

// ------------------------------------------------------------ the family

/// **One group of a role** (`docs/family-setup.md` §3.2): `arity` children
/// of the family role `role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupSpec {
    /// The children's role.
    pub role: RoleId,
    /// Its children.
    pub arity: usize,
}

/// **One role as keygen builds it** (`docs/family-setup.md` §3.2): its
/// arity `K` and mode `M` its type, its groups, search, application and
/// label data, and its walk's state: its previous candidate, at its mode.
pub struct RoleSpec<const K: usize, M: LevelMode> {
    /// Its groups, in group order, their arities summing to `K`.
    pub groups: Vec<GroupSpec>,
    /// Its PCS search: its rate, grind and target.
    pub search: SearchOpts,
    /// Its application (`AppRows::default()` for none).
    pub app: Arc<AppRows>,
    /// The label its transcripts open with.
    pub label: Vec<u8>,
    /// The network parameters its walk reads, its family's
    /// ([`FamilySpec::of_params`]): its stand-ins', whose count every
    /// candidate over them reads (`docs/network-parameters.md` §3.3).
    n_params: usize,
    /// The walk's previous candidate of this role, which its next builds on.
    prior: Option<Planned<M>>,
    /// The PCS of the last record built, which a build at one shape reuses.
    pcs: Option<Pcs<M::Pcs>>,
}

impl<const K: usize, M: LevelMode> RoleSpec<K, M> {
    /// The role of `groups` under `search`, `app` and `label`.
    ///
    /// # Panics
    ///
    /// If the groups' arities do not sum to `K`.
    pub fn new(groups: Vec<GroupSpec>, search: SearchOpts, app: Arc<AppRows>, label: &[u8]) -> Self {
        assert_eq!(groups.iter().map(|g| g.arity).sum::<usize>(), K, "a role of arity {K}: its groups' arities");
        Self { groups, search, app, label: label.to_vec(), n_params: 0, prior: None, pcs: None }
    }

    /// `S`: the role of arity `K` whose one group is itself, role 0.
    pub(crate) fn own(search: &SearchOpts, label: &[u8], app: Arc<AppRows>) -> Self {
        Self::new(vec![GroupSpec { role: RoleId(0), arity: K }], search.clone(), app, label)
    }

    /// **The role, as `walked` closed it** at `role`: its closing candidate,
    /// its declared shape and the builds of it that stepped off.
    ///
    /// # Panics
    ///
    /// If its walk did not close, or `role` is past `walked`'s.
    pub fn analytic(&mut self, walked: &Walked, role: RoleId) -> Analytic<K, M> {
        let r = role.0 as usize;
        let Planned { child, pcs, art, artifact, case, level: crate::Prior { shape: level, .. }, shape } =
            self.prior.take().expect("the closing candidate of a closed walk");
        let (declared, stepped_off) = (walked.declared.0[r].clone(), walked.stepped_off[r].clone());
        Analytic { art, artifact, shape, declared, stepped_off, child, pcs, case, level, search: self.search.clone(), label: self.label.clone() }
    }

    /// The PCS of the record `shape`, built once a shape.
    fn built(&mut self, shape: &PcsShape) -> Result<Pcs<M::Pcs>, String> {
        match &self.pcs {
            Some(p) if p.shape() == shape => {}
            _ => self.pcs = Some(Pcs::<M::Pcs>::build(shape)?),
        }
        Ok(self.pcs.clone().expect("a PCS built"))
    }
}

/// **How a role's candidate is built** ([`Role::step`]).
#[derive(Clone, Copy, Debug)]
pub enum Case<'a> {
    /// The walk's start for [`find_family`]: the stand-in at
    /// [`BaseSize::KEYGEN_SEED`], over no group.
    Seed,
    /// The walk's start for [`build_family`]: the stand-in at the declared
    /// PCS ([`stand_in_shape`]), over no group.
    StandIn(&'a Declared),
    /// At the declared shape; refused as [`KeygenError::Build`] if it does
    /// not hold it.
    Declared(&'a Declared),
    /// At the PCS the search finds for its witness at the declared
    /// capacity: a build that stepped off.
    SteppedOff(&'a Declared),
    /// At the PCS the search finds for its witness at its last group's
    /// children's own `Aux` ([`find_case`]), its last capacity the widest
    /// that keeps it.
    Searched,
}

/// **A role's candidate, as the walk hands it on** ([`Role::step`]),
/// mode-free: the level as its parent's child, and what the walk checks of
/// it; a stand-in's none.
#[derive(Clone)]
pub struct Candidate {
    /// The level as its parent's child.
    pub child: ChildShape,
    /// What a built candidate is; a stand-in is not built.
    pub built: Option<Built>,
}

/// **What the walk reads of a built candidate** ([`Candidate`]).
#[derive(Clone)]
pub struct Built {
    /// Its artifact's hash.
    pub hash: [u8; 32],
    /// Its artifact's bytes.
    pub bytes: Vec<u8>,
    /// Each of its own vectors' contraction parameters, in its file's order
    /// (`fixed::contraction_params`): what a parent moving another
    /// candidate's call onto them reads (`docs/family-setup.md` §3.4).
    pub params: Vec<Vec<F128>>,
    /// The shape it was built at: its PCS record and its run's capacities.
    pub at: Declared,
    /// Its last group's children's own `Aux`.
    pub exact: usize,
    /// The PCS the search finds at its slot census, which the closing
    /// candidate's must be its declared one.
    pub census: Result<PcsShape, String>,
}

/// **What the family walk calls on a role** (`docs/family-setup.md` §3.2),
/// object safe, its one implementation every [`RoleSpec`]: the one step
/// that needs the role's mode, on the role's walk state.
pub trait Role {
    /// **Its candidate, as `at` says** ([`Case`]), over the newest
    /// candidate of each role of its groups (`newest`, in role order; empty
    /// for a stand-in), as the family's role `role`; the role's previous
    /// candidate, its own state, is the one this builds on (a stand-in
    /// clears it).
    ///
    /// # Errors
    ///
    /// [`KeygenError::Aux`] if a group's filler is past its declared
    /// capacity; [`KeygenError::Build`] if the candidate does not lay out,
    /// record or extract at the case.
    fn step(&mut self, role: RoleId, newest: &[&Candidate], at: Case<'_>) -> Result<Candidate, KeygenError>;
}

impl<const K: usize, M: LevelMode> Role for RoleSpec<K, M> {
    fn step(&mut self, role: RoleId, newest: &[&Candidate], at: Case<'_>) -> Result<Candidate, KeygenError> {
        let refused = |why: String| KeygenError::Build { role, why };
        let stand_in = |child| Ok(Candidate { child, built: None });
        let pcs = match at {
            Case::Seed => {
                self.prior = None;
                let size = &BaseSize::KEYGEN_SEED;
                return base_shape::<M>(size.pcs(), &size.layout(), (&self.label, self.n_params)).map_err(refused).and_then(stand_in);
            }
            Case::StandIn(d) => {
                self.prior = None;
                let pcs = self.built(&d.pcs).map_err(refused)?;
                let commitment = super::case::opening_commitment(&pcs);
                let layout = morps_iop::keccak::region::opening::measured_layout_of(&commitment, &pcs.opening_dims(), BaseSize::KEYGEN_SEED.perms);
                return base_shape::<M>(pcs, &layout, (&self.label, self.n_params)).map_err(refused).and_then(stand_in);
            }
            Case::Declared(d) => Some(self.built(&d.pcs).map_err(refused)?),
            Case::SteppedOff(_) | Case::Searched => None,
        };
        let of = |g: &GroupSpec| newest[g.role.0 as usize];
        let groups: Vec<Group<'_>> = self
            .groups
            .iter()
            .map(|g| Group { role: g.role, arity: g.arity, filler: &of(g).child, params: of(g).built.as_ref().map(|b| &b.params[..]) })
            .collect();
        if let Case::Declared(d) | Case::SteppedOff(d) = at {
            if d.capacities.len() != groups.len() {
                return Err(refused(format!("{} capacities declared for {} groups", d.capacities.len(), groups.len())));
            }
            for (group, (g, &capacity)) in groups.iter().zip_eq(&d.capacities).enumerate() {
                if g.filler.aux_len() > capacity {
                    return Err(KeygenError::Aux { role, group, own: g.filler.aux_len(), capacity });
                }
            }
        }
        let (search, prior, label, app) = (&self.search, self.prior.as_ref(), &self.label[..], &self.app);
        let exact = groups.last().map_or(0, |g| g.filler.aux_len());
        let p = match (at, pcs) {
            (Case::Declared(d), Some(pcs)) => step::<M>(&groups, role, prior, label, app, |of, _| Ok((case_shape(of, &d.pcs, d.capacity())?, pcs.clone()))),
            (Case::SteppedOff(d), _) => {
                step::<M>(&groups, role, prior, label, app, |of, after| find_case::<M>(of, search, d.capacity(), after).map(|f| (f.case, f.pcs)))
            }
            _ => step::<M>(&groups, role, prior, label, app, |of, after| {
                let f = find_case::<M>(of, search, exact, after)?;
                let capacity = widest::<M::Pcs>(of, search, &f.case.pcs, slot_census(&f.level.shape), exact);
                Ok((case_shape(of, &f.case.pcs, capacity)?, f.pcs))
            }),
        }
        .map_err(refused)?;
        let at = Declared { pcs: p.case.pcs.clone(), capacities: p.case.aux.groups.iter().map(|b| b.capacity).collect() };
        let census = searched_pcs::<M::Pcs>(search, &p.case.unpack.dense, slot_census(&p.level.shape));
        let params = morps_iop::keccak::region::fixed::contraction_params(&p.case.lowered.hashes, &p.case.lowered.fixed).map_err(refused)?;
        let built = Built { hash: p.art.hash, bytes: p.art.bytes.clone(), params, at, exact, census };
        let child = p.child.clone();
        self.prior = Some(p);
        Ok(Candidate { child, built: Some(built) })
    }
}

/// **A family as keygen builds it** (`docs/family-setup.md` §3.2): its
/// roles in role order, each a [`Role`] chosen at its type where the
/// family is made ([`Self::with`]), with what of it is mode-free: its
/// arity, label, application, its key directory's description and its
/// validating check at its type; and its one count of network parameters
/// (F9, `docs/network-parameters.md` §3.4), every role's.
#[derive(Default)]
pub struct FamilySpec<'a> {
    pub(crate) roles: Vec<FamilyRole<'a>>,
    pub(crate) n_params: usize,
}

/// One role of a [`FamilySpec`].
pub(crate) struct FamilyRole<'a> {
    pub(crate) role: &'a mut dyn Role,
    pub(crate) arity: usize,
    pub(crate) label: Vec<u8>,
    pub(crate) app: Arc<AppRows>,
    /// What the key directory's name digests of it: its arity, label,
    /// application shape, mode magic, search and groups.
    pub(crate) id: Vec<u8>,
    pub(crate) validate: super::cache::Validate,
}

impl<'a> FamilySpec<'a> {
    /// The family of no role and no network parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// The family of no role whose every role reads `n_params` network
    /// parameters (`docs/network-parameters.md` §2.1).
    pub fn of_params(n_params: usize) -> Self {
        Self { n_params, ..Self::default() }
    }

    /// **This family with `role` as its next role**, at the family's count
    /// of network parameters.
    pub fn with<const K: usize, M: LevelMode>(mut self, role: &'a mut RoleSpec<K, M>) -> Self {
        role.n_params = self.n_params;
        let a = role.app.shape;
        let groups = role.groups.iter().flat_map(|g| [g.role.0, g.arity as u32]).flat_map(u32::to_le_bytes);
        let shape = [a.lg_rows, a.lg_t, a.hashes].into_iter().flat_map(u32::to_le_bytes);
        let id = (K as u32)
            .to_le_bytes()
            .into_iter()
            .chain(role.label.iter().copied())
            .chain(shape)
            .chain(M::MAGIC)
            .chain(format!("{:?}", role.search).into_bytes())
            .chain((self.n_params as u32).to_le_bytes());
        let id = id.chain(groups).collect();
        let (label, app) = (role.label.clone(), role.app.clone());
        self.roles.push(FamilyRole { role, arity: K, label, app, id, validate: super::cache::validate::<K, M> });
        self
    }
}

/// **A family's declared shape**: one [`Declared`] a role, in role order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyDeclared(pub Vec<Declared>);

/// **A family's walk, closed** ([`build_family`]).
pub struct Walked {
    /// The shape it was declared at, and holds.
    pub declared: FamilyDeclared,
    /// Each role's builds, by round from 0 (the one over the stand-ins),
    /// that did not hold the declared PCS and took the one the search finds;
    /// never a closing one.
    pub stepped_off: Vec<Vec<usize>>,
    /// The rounds it walked, the closing one included.
    pub rounds: usize,
    /// Each role's closing candidate.
    pub closing: Vec<Candidate>,
}

/// The `r`-th role's id.
fn id(r: usize) -> RoleId {
    RoleId(r as u32)
}

/// **The family `spec` built at `declared`** (`docs/setup-phase.md` §3.5,
/// `docs/family-setup.md` §3.5): every role from a stand-in at its declared
/// PCS, then rounds of each role, in reverse role order, over the newest
/// candidate of each of its groups' roles, until every role's artifact
/// repeats its previous; each role checked to hold its shape under its
/// search. A build before the closing round that does not hold its declared
/// PCS steps off: it takes the PCS its search finds for its witness at the
/// declared capacity, and is named in [`Walked::stepped_off`].
///
/// # Errors
///
/// [`KeygenError`] naming the role refused, with its own cause; a closing
/// build that stepped off is [`KeygenError::Pcs`] at the PCS it took.
///
/// # Panics
///
/// If `declared` declares another number of roles than `spec` has.
pub fn build_family(spec: &mut FamilySpec<'_>, declared: &FamilyDeclared) -> Result<Walked, KeygenError> {
    assert_eq!(declared.0.len(), spec.roles.len(), "one declared shape a role");
    let n = spec.roles.len();
    let mut stepped_off = vec![Vec::new(); n];
    let mut newest =
        spec.roles.iter_mut().zip_eq(&declared.0).enumerate().map(|(r, (e, d))| e.role.step(id(r), &[], Case::StandIn(d))).collect::<Result<Vec<_>, _>>()?;
    // Each round's artifacts before this one, oldest first.
    let mut before: Vec<Vec<[u8; 32]>> = Vec::new();
    for round in 0..MAX_BUILDS {
        for r in (0..n).rev() {
            let (d, refs) = (&declared.0[r], newest.iter().collect::<Vec<_>>());
            let role = &mut spec.roles[r].role;
            let c = match role.step(id(r), &refs, Case::Declared(d)) {
                Err(KeygenError::Build { .. }) => {
                    stepped_off[r].push(round);
                    role.step(id(r), &refs, Case::SteppedOff(d))?
                }
                c => c?,
            };
            newest[r] = c;
        }
        let hashes: Vec<[u8; 32]> = newest.iter().map(|c| c.built.as_ref().expect("a round's candidates are built").hash).collect();
        match before.iter().rposition(|h| *h == hashes) {
            None => {
                before.push(hashes);
                continue;
            }
            Some(k) if k + 1 < before.len() => {
                let role = (0..n).find(|&r| before[k..].iter().any(|h| h[r] != hashes[r])).unwrap_or(0);
                return Err(KeygenError::Cycle { role: id(role), period: before.len() - k });
            }
            Some(_) => {}
        }
        // A closing build that stepped off first, then each role's search at
        // its closing census; each role's own `Aux` was checked as the
        // closing round's filler.
        let off = |r: &usize| stepped_off[*r].last() == Some(&round);
        for r in (0..n).filter(off).chain((0..n).filter(|r| !off(r))) {
            let (b, d) = (newest[r].built.as_ref().expect("a round's candidates are built"), &declared.0[r]);
            let searched = b.census.clone().map_err(|why| KeygenError::Build { role: id(r), why })?;
            if off(&r) || searched != d.pcs {
                return Err(KeygenError::Pcs { role: id(r), pcs: Box::new(searched) });
            }
            if b.at.capacities != d.capacities {
                return Err(KeygenError::Build { role: id(r), why: format!("the declared capacities are not the {:?} the run leaves", b.at.capacities) });
            }
        }
        return Ok(Walked { declared: declared.clone(), stepped_off, rounds: round + 1, closing: newest });
    }
    Err(KeygenError::Open)
}

/// **The family's declared shape, searched** (`docs/setup-phase.md` §3.5,
/// `docs/family-setup.md` §3.6): every role from [`BaseSize::KEYGEN_SEED`],
/// then rounds of each role in reverse role order over the newest
/// candidates, each candidate's case searched ([`find_case`]) at its last
/// group's children's `Aux` and built at the `widest` capacity, until a
/// round declares the shape of the one before; then `held_family`. A
/// round that declares an earlier round's shape closes a cycle: its rounds,
/// the latest first, are each handed to `held_family`, and the first held
/// is the found shape.
///
/// # Errors
///
/// [`KeygenError::Cycle`] if no round of a cycle is held, naming the first
/// role whose shape moves in it; [`KeygenError::Open`] if no round repeats
/// in `MAX_STEPS`; a candidate's refusal; as `held_family`.
pub fn find_family(spec: &mut FamilySpec<'_>) -> Result<FamilyDeclared, KeygenError> {
    let n = spec.roles.len();
    let mut newest = spec.roles.iter_mut().enumerate().map(|(r, e)| e.role.step(id(r), &[], Case::Seed)).collect::<Result<Vec<_>, _>>()?;
    // Each round's declared shape, with each role's last group's children's
    // own `Aux`.
    let mut rounds: Vec<(Vec<Declared>, Vec<usize>)> = Vec::new();
    for _ in 0..MAX_STEPS {
        for r in (0..n).rev() {
            let refs = newest.iter().collect::<Vec<_>>();
            newest[r] = spec.roles[r].role.step(id(r), &refs, Case::Searched)?;
        }
        let built = newest.iter().map(|c| c.built.as_ref().expect("a round's candidates are built"));
        let (found, exact): (Vec<Declared>, Vec<usize>) = built.map(|b| (b.at.clone(), b.exact)).unzip();
        match rounds.iter().rposition(|(f, _)| *f == found) {
            None => rounds.push((found, exact)),
            Some(k) if k + 1 == rounds.len() => return held_family(spec, FamilyDeclared(found), &exact),
            Some(k) => {
                let cycle = &rounds[k..];
                for (f, e) in cycle.iter().rev() {
                    if let Ok(held) = held_family(spec, FamilyDeclared(f.clone()), e) {
                        return Ok(held);
                    }
                }
                let role = (0..n).find(|&r| cycle.iter().any(|(f, _)| f[r] != found[r])).unwrap_or(0);
                return Err(KeygenError::Cycle { role: id(role), period: cycle.len() });
            }
        }
    }
    Err(KeygenError::Open)
}

/// **The found shape at capacities keygen's builds hold**
/// (`docs/setup-phase.md` §3.5, `docs/family-setup.md` §3.7): `found`'s
/// own when [`build_family`] holds it with no build stepping off, else by
/// bisection of the last capacity of the role a refusal names, the others
/// kept, between a capacity too narrow (from `exact[r]`, the role's last
/// candidate's last group's children's own `Aux`) and one too wide (from
/// `found`'s). A build before the fixed point can be larger than it (its
/// children's claims do not yet share their points, so its transcript is
/// longer) and wants a narrower capacity, as a build that stepped off or
/// any refusal but `Aux` does; a filler's `Aux` past the capacity wants a
/// wider one, and past the widest tried, the filler's own. When no
/// capacity holds without stepping off, the first tried that holds with
/// it; else, when the role's walk closed at another PCS
/// ([`KeygenError::Pcs`]), the role is declared at that PCS and bisected
/// again.
///
/// # Errors
///
/// [`KeygenError::Unheld`] if a role's bisection closes on no capacity
/// held and its walk closed at no other PCS; [`KeygenError::Cycle`] if a
/// shape so declared was declared before; an `Aux` refusal of a group
/// before the last, or [`KeygenError::Open`], as [`build_family`].
fn held_family(spec: &mut FamilySpec<'_>, found: FamilyDeclared, exact: &[usize]) -> Result<FamilyDeclared, KeygenError> {
    let mut at = found;
    // Each role's last capacity too narrow and too wide (`None`: none known
    // too wide), and the PCS its walk first closed at, if another.
    let mut bounds: Vec<(usize, Option<usize>)> = exact.iter().zip_eq(&at.0).map(|(&e, d)| (e, Some(d.capacity()))).collect();
    let mut moved: Vec<Option<Declared>> = vec![None; at.0.len()];
    let (mut off, mut seen) = (None, vec![at.clone()]);
    loop {
        let (r, refusal) = match build_family(spec, &at) {
            Ok(w) => match w.stepped_off.iter().position(|o| !o.is_empty()) {
                None => return Ok(at),
                Some(r) => {
                    off.get_or_insert(at.clone());
                    (r, None)
                }
            },
            Err(e) => (e.role().ok_or_else(|| e.clone())?.0 as usize, Some(e)),
        };
        let (cap, last) = (at.0[r].capacity(), at.0[r].capacities.len() - 1);
        let (lo, hi) = &mut bounds[r];
        let next = match &refusal {
            Some(KeygenError::Aux { group, own, .. }) if *group == last => {
                *lo = cap;
                if hi.is_some_and(|h| h <= cap) {
                    *hi = None;
                }
                hi.map_or(Some(*own), |h| (h - cap > 1).then(|| cap + (h - cap) / 2))
            }
            Some(e @ KeygenError::Aux { .. }) => return Err(e.clone()),
            _ => {
                if let Some(KeygenError::Pcs { pcs, .. }) = &refusal {
                    moved[r].get_or_insert(Declared { pcs: (**pcs).clone(), capacities: at.0[r].capacities.clone() });
                }
                *hi = Some(cap);
                (cap.saturating_sub(*lo) > 1).then(|| *lo + (cap - *lo) / 2)
            }
        };
        if let Some(c) = next {
            *at.0[r].capacities.last_mut().expect("a declared group") = c;
            continue;
        }
        let Some(refusal) = refusal.filter(|_| off.is_none()) else {
            return Ok(off.expect("a shape held with stepping off"));
        };
        let Some(d) = moved[r].take() else {
            return Err(KeygenError::Unheld { role: id(r), group: last, last: Box::new(refusal) });
        };
        at.0[r] = d;
        if let Some(k) = seen.iter().position(|s| *s == at) {
            return Err(KeygenError::Cycle { role: id(r), period: seen.len() - k });
        }
        seen.push(at.clone());
        bounds[r] = (exact[r], Some(at.0[r].capacity()));
    }
}

/// The PCS `search` finds for the dense witness `dense` and `slots` slots.
fn searched_pcs<H: Mode>(search: &SearchOpts, dense: &DenseLayout, slots: usize) -> Result<PcsShape, String> {
    Ok(Pcs::<H>::build(&deployed_shape_with::<H>(search, dense, slots)?.pcs_shape())?.shape().clone())
}

/// **The widest capacity of `of`'s last group's last child's `Aux` that
/// keeps the PCS `pcs`**, found at `capacity` and `slots`, up to its block;
/// an earlier group's is its gap (`docs/family-setup.md` §4).
fn widest<H: Mode>(of: &CaseOf<'_>, search: &SearchOpts, pcs: &PcsShape, slots: usize, capacity: usize) -> usize {
    let nu_cells = of.lowered.systems().last().expect("a group").mats.views.nu_cells;
    let keeps = |c: usize| {
        let Ok(aux) = of.lowered.aux_run(&of.aux, c) else { return false };
        let dense = DenseLayout::with_transcript(&of.lowered.hashes.lay, morps_iop::keccak::classes::TRANSCRIPT).after_aux(aux.len());
        searched_pcs::<H>(search, &dense, slots).is_ok_and(|p| p == *pcs)
    };
    let (mut lo, mut hi) = (capacity, 1usize << nu_cells);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if keeps(mid) { lo = mid } else { hi = mid - 1 }
    }
    lo
}

/// A candidate ([`step`]): the level as its parent's child, its artifact,
/// case and shape, shape alone.
struct Planned<M: LevelMode> {
    child: ChildShape,
    pcs: Arc<Pcs<M::Pcs>>,
    art: Recorded<M>,
    artifact: Arc<morps_artifact::artifact::Artifact<M>>,
    case: CaseShape,
    shape: Shape,
    level: crate::Prior,
}

/// **One group of a candidate** (`step`): `arity` children of the shape
/// `filler`, of the family role `role` (`docs/family-setup.md` §3.3).
pub struct Group<'a> {
    /// The children's role.
    pub role: RoleId,
    /// Its children.
    pub arity: usize,
    /// Their shape.
    pub filler: &'a ChildShape,
    /// Its own vectors' contraction parameters ([`Built::params`]), when the
    /// walk built it: what a call on another role's vector moves by
    /// (`relabel`); `None` for a proof's shape.
    pub params: Option<&'a [Vec<F128>]>,
}

/// **One candidate of role `role` over `groups`** (`docs/setup-phase.md`
/// §3.5, `docs/family-setup.md` §3.3), its case built by `case_at`:
/// the groups' layouts stacked, one SC consumer a group, each group's plan
/// relabelled ([`relabel`]) until relabelling moves no call, then derived
/// once, its compile `prior`'s when its source tape is. Until the derive
/// group 0's filler's `level.system` stands in for the level's own, which
/// no relabelled call reads. An artifact that is `prior`'s has `prior`'s
/// plan, its scan under the same key. Refused if a step of it refuses, or
/// the plans do not settle in six cases.
fn step<M: LevelMode>(
    groups: &[Group<'_>],
    role: RoleId,
    prior: Option<&Planned<M>>,
    label: &[u8],
    app: &Arc<AppRows>,
    mut case_at: impl FnMut(&CaseOf<'_>, Option<&crate::Prior>) -> Result<(CaseShape, Pcs<M::Pcs>), CaseShapeError>,
) -> Result<Planned<M>, String> {
    let roles: Vec<RoleId> = groups.iter().map(|g| g.role).collect();
    let from = groups.iter().map(|g| g.filler.files.faces(g.role)).collect::<Result<Vec<_>, _>>()?;
    // Once relabelled, a group of the level's own role reads nothing below
    // its filler's own objects, and one of another role nothing below its
    // filler's System step (`docs/family-setup.md` §3.4).
    let below: Vec<Arc<ChildFiles>> = groups.iter().map(|g| Arc::new(if g.role == role { g.filler.files.bare() } else { g.filler.files.shallow() })).collect();
    let mut parts = groups.iter().map(|g| HashLayout::of(&g.filler.tape(), Keyed::new(label, &g.filler.public), g.arity)).collect::<Result<Vec<_>, _>>()?;
    // An application is group 0's (`docs/business-logic.md` §5.4).
    if !app.shape.is_none() {
        let first = parts.remove(0).with_application(app.shape.hashes as usize)?;
        parts.insert(0, first);
    }
    let layout = HashLayout::stacked(parts)?;
    let aux: Vec<usize> = groups.iter().flat_map(|g| std::iter::repeat_n(g.filler.aux_len(), g.arity)).collect();
    // `V` and `R`, of each filler's rows, which no relabelling moves; the
    // consumer's shape is the relabelled plan's (`docs/setup-phase.md` §3.9).
    let systems: Vec<_> = groups.iter().map(|g| g.filler.files.system.clone().expect("the filler's level.system")).collect();
    let mats = groups
        .iter()
        .zip_eq(&systems)
        .enumerate()
        .map(|(k, (g, system))| deployed_sc_over(&layout, k, app, (&g.filler.artifact, &g.filler.plan), system).map(|sc| sc.mats))
        .collect::<Result<Vec<_>, _>>()?;
    let after = prior.map(|p| &p.level);
    let mut case_over = |plans: &[Arc<Plan>], files: Vec<&ChildFiles>| {
        let scs = plans
            .iter()
            .zip_eq(&mats)
            .enumerate()
            .map(|(k, (plan, mats))| super::case::sc_consumer(&layout, k, app, plan, |_| Ok::<_, String>(mats.clone())))
            .collect::<Result<Vec<_>, _>>()
            .map_err(CaseShapeError::Pcs)?;
        let lowered = crate::recursion::lower::lower(&layout, &scs.iter().collect::<Vec<_>>()).map_err(|e| CaseShapeError::Pcs(e.to_string()))?;
        case_at(&CaseOf { lowered: &lowered, files, aux: aux.clone() }, after)
    };
    let (mut case, mut proof_pcs) =
        case_over(&groups.iter().map(|g| g.filler.plan.clone()).collect::<Vec<_>>(), groups.iter().map(|g| &*g.filler.files).collect())?;
    let with_roles = |own: Vec<Arc<ChildFiles>>| roles.iter().copied().zip_eq(own).collect::<Vec<_>>();
    let settled = 'settle: {
        let mut last: Option<Vec<Arc<Plan>>> = None;
        for _ in 0..6 {
            let view = case.view::<M>(&proof_pcs);
            let own = view.own_files(with_roles(below.clone()), systems[0].clone());
            let params = morps_iop::keccak::region::fixed::contraction_params(&view.case.lowered.hashes, &view.case.lowered.fixed)?;
            let to = own.faces(role)?;
            // Each role's newest vectors: the level's own, and another's its
            // group's filler's, when the walk built it.
            let vectors = |r: RoleId| match groups.iter().find(|g| g.role == r) {
                Some(g) if r != role => g.params.map(|p| (&g.filler.files.file[..], p)),
                _ => (r == role).then_some((&view.case.lowered.fixed[..], &params[..])),
            };
            let plans = groups
                .iter()
                .zip_eq(&from)
                .map(|(g, from)| relabel(&g.filler.plan, from, &to, (role, &roles), &vectors).map(Arc::new))
                .collect::<Result<Vec<_>, _>>()?;
            if last.as_ref() == Some(&plans) {
                break 'settle own;
            }
            (case, proof_pcs) = case_over(&plans, vec![&own])?;
            last = Some(plans);
        }
        return Err("the relabelled case does not settle".into());
    };

    let public = morps_core::channel::placeholder(&PLACEHOLDER_KEY, case.lowered.n_params);
    let keyed = Keyed::new(label, &public);
    // The stand-in's files go before the level is recorded.
    let crate::Derived { shape, source: mut recording } = level_at::<M>(&[&settled], &case, &proof_pcs, after).map_err(|e| e.to_string())?;
    let shape = shape.fitted::<M, _>(&proof_pcs).map_err(|e| format!("the level lays out: {e}"))?;
    let source = std::mem::take(&mut recording.tape);
    let view = case.view::<M>(&proof_pcs);
    let own = Arc::new(view.own_files(with_roles(below.clone()), (shape.level.stack.clone(), shape.level.system_hash)));
    let (tape, bytes, art) = with_declaration(&[&own], view, |d, _| record_shape(&proof_pcs, &d.context(&shape), recording, &roles))?;

    // The artifact's tape (the canonical form of the recorded one), as a
    // reloaded child plans it; `prior`'s, when the artifact is.
    let (plan, schedule) = match prior {
        Some(p) if p.art.hash == art.hash => (p.child.plan.clone(), p.child.schedule.clone()),
        _ => (Arc::new(super::honest::plan(&art, keyed)?), super::honest::schedule(&tape)),
    };
    let art = Arc::new(art);
    let middle = shape.level.stack.clone();
    // The level as its parent's child: a group of its own role's children
    // are itself, another's its filler (`docs/family-setup.md` §3.4).
    let children = below.iter().zip_eq(&roles).map(|(b, r)| if *r == role { own.clone() } else { b.clone() }).collect();
    let files = Arc::new(view.own_files(with_roles(children), (middle.clone(), shape.level.system_hash)));

    let planned = Shape::of(view, art.hash);
    let child = ChildShape { schedule, artifact: art.content(), plan, middle, files, public: public.to_vec() };
    Ok(Planned {
        child,
        pcs: Arc::new(proof_pcs),
        art: Recorded { hash: art.hash, bytes, mode: std::marker::PhantomData },
        artifact: art,
        case,
        shape: planned,
        level: crate::Prior { shape, source },
    })
}

/// **The artifact of the candidate of role `role` over `groups`** at the
/// PCS record `pcs`, the last group's last child's `Aux` at `capacity` (an
/// earlier group's at its gap), proving `app` (`AppRows::default()` for
/// none, [`step`]), and its key files under `label` ([`key_files`]): a
/// test's level over children of other roles, recorded from shapes alone,
/// as a family's keygen will make it (`docs/family-setup.md` §5).
///
/// # Errors
///
/// As [`step`] and [`key_files`].
#[cfg(any(test, feature = "testing"))]
pub fn candidate<M: LevelMode>(
    groups: &[Group<'_>],
    role: RoleId,
    app: &Arc<AppRows>,
    label: &[u8],
    pcs: &PcsShape,
    capacity: usize,
) -> Result<(Vec<u8>, super::cache::Files), String> {
    let built = Pcs::<M::Pcs>::build(pcs)?;
    let p = step::<M>(groups, role, None, label, app, |of, _| Ok((case_shape(of, pcs, capacity)?, built.clone())))?;
    let files = key_files(&p.art.hash, label, &p.child)?;
    Ok((p.art.bytes, files))
}

/// **The level's shape over `case`** at the PCS `built`, its owed calls
/// answered from `files`, unfitted ([`crate::CompiledShape::derive_unfitted`]),
/// its compile `after`'s when its source tape is; refused as
/// [`CaseShapeError::Refused`].
fn level_at<M: LevelMode>(
    files: &[&ChildFiles],
    case: &CaseShape,
    built: &Pcs<M::Pcs>,
    after: Option<&crate::Prior>,
) -> Result<crate::Derived, CaseShapeError> {
    let regions = morps_core::cs::regions::Regions::for_grid(&built.grid());
    with_declaration(files, case.view::<M>(built), |d, _| crate::CompiledShape::derive_unfitted::<M, _, _>(built, d.cfg, d.check, d.deferred, regions, after))
        .map_err(CaseShapeError::Refused)
}

/// **The case's shape, found** ([`find_case`]): the PCS search's shape,
/// the case built at its PCS and the level's shape there.
pub struct Found<M: LevelMode = Pads> {
    /// The PCS search's shape: the soundness numbers and costs it priced.
    pub shape: PcsSearch<M::Pcs>,
    /// The case at its PCS ([`case_shape`]).
    pub case: CaseShape,
    /// The PCS its record builds.
    pub pcs: Pcs<M::Pcs>,
    /// The level's shape over the case's PCS, its layout within the grid
    /// ([`crate::CompiledShape::derive_unfitted`]), and its source tape.
    pub level: crate::Prior,
}

/// **The finder's case** (`docs/setup-phase.md` §3.5): the slot count and
/// the PCS found for `of` under `search`, the last group's last child's
/// `Aux` at `capacity` — a slot count guessed, the PCS searched for it, the case
/// built there ([`case_shape`], `level_at`) and its slots counted ([`slot_census`]),
/// until the count fits its guess and the layout the grid. A derive takes
/// its compile from the one before, or `after`'s, when its source tape is
/// theirs.
///
/// # Errors
///
/// [`CaseShapeError::Refused`] if the level refuses to lay out,
/// [`CaseShapeError::Unsettled`] if the census does not settle, and
/// [`CaseShapeError::Pcs`] if the search finds no shape or a case does not
/// build at it.
pub fn find_case<M: LevelMode>(of: &CaseOf<'_>, search: &SearchOpts, capacity: usize, after: Option<&crate::Prior>) -> Result<Found<M>, CaseShapeError> {
    let aux = of.lowered.aux_run(&of.aux, capacity).map_err(|e| CaseShapeError::Pcs(format!("the children's Aux at a capacity of {capacity}: {e}")))?;
    let dl = morps_iop::keccak::dense::DenseLayout::with_transcript(&of.lowered.hashes.lay, morps_iop::keccak::classes::TRANSCRIPT).after_aux(aux.len());
    // The case at `n_slots` and the level's shape there, and whether its
    // layout fits the grid.
    let at = |n_slots: usize, after: Option<&crate::Prior>| -> Result<(Found<M>, bool), CaseShapeError> {
        let shape = deployed_shape_with(search, &dl, n_slots).map_err(CaseShapeError::Pcs)?;
        let built = Pcs::<M::Pcs>::build(&shape.pcs_shape()).map_err(CaseShapeError::Pcs)?;
        let case = case_shape(of, built.shape(), capacity)?;
        let crate::Derived { shape: level, source } = level_at::<M>(&of.files, &case, &built, after)?;
        let fits = level.level.layout.n_cells <= built.grid().packed_len();
        Ok((Found { shape, case, pcs: built, level: crate::Prior { shape: level, source: source.tape } }, fits))
    };
    let mut held: Option<Found<M>> = None;
    let mut n_slots = 4096usize;
    for _ in 0..6 {
        let (guess, _) = at(n_slots, held.as_ref().map(|f| &f.level).or(after))?;
        let want = slot_census(&guess.level.shape);
        held = Some(guess);
        if want <= n_slots {
            // The shape at the census's own count, if the layout fits it.
            let (exact, fits) = at(want, held.as_ref().map(|f| &f.level).or(after))?;
            if fits && slot_census(&exact.level.shape) <= want {
                return Ok(exact);
            }
            held = Some(exact);
        }
        n_slots = want.max(n_slots + 1).next_power_of_two();
    }
    Err(CaseShapeError::Unsettled { n_slots })
}

/// **The slot census** of the level shape `level`: the field-valued cells
/// its layout places past its witness block ([`crate::Layout`],
/// `docs/zk-pads.md` §2.1), the `n_slots` the PCS search takes.
pub fn slot_census(level: &crate::CompiledShape) -> usize {
    level.level.layout.n_cells - level.level.layout.witness.end().div_ceil(morps_field::PACKING)
}

/// [`find_case`] over a workload, at the deployed PCS search: a level over
/// an arbitrary child, for a test, bench or example.
///
/// # Errors
///
/// As [`find_case`].
#[cfg(any(test, feature = "testing"))]
pub fn find_case_over<const K: usize, M: LevelMode>(w: &DeployedWorkload<K>, capacity: usize) -> Result<Found<M>, CaseShapeError> {
    with_case_of(w, |of| find_case::<M>(of, &dense_search_opts(), capacity, None))
}

/// A role's newest vectors ([`relabel`]): its file and each vector's
/// contraction parameters.
type Vectors<'v> = (&'v [morps_iop::keccak::region::fixed::FixedVector], &'v [Vec<F128>]);

/// A child's plan with every owed call moved onto the object of its kind
/// in the newest candidate of its role (`docs/recursion.md` §9,
/// `docs/family-setup.md` §3.4): each deferred call of `plan` names an
/// object of `from` (a matrix face, a vector, a vector's contraction) of
/// some role. An object of the level's own role `own` moves onto `to`'s
/// generation-0 object of its kind and group; one of another role onto
/// generation 1's, in the level's group of that role, and a group's
/// `level.system` at its own cube onto the level's group of that group's
/// role, if any; a
/// contraction onto
/// the vector at its place in that role's `vectors` (its file and each
/// vector's parameters), unless `to` already holds the one it names. A
/// level's own `level.system` moves onto the `level.system` of the level's
/// group of its role. A point whose object is wider in `to` is padded with
/// zero coordinates (row and column halves apart); a narrower one is cut.
/// Cells, rows and views do not move.
///
/// # Errors
///
/// If a call names no object of `from`, its kind has no object in `to`, or
/// it contracts a vector of a role `vectors` does not hold.
fn relabel<'v>(
    plan: &Plan,
    from: &Faces,
    to: &Faces,
    (own, roles): (RoleId, &[RoleId]),
    vectors: &dyn Fn(RoleId) -> Option<Vectors<'v>>,
) -> Result<Plan, String> {
    use morps_core::claim::DeferredCall;
    use morps_core::leaf::Role;
    let n = |x: &F128| x.to_u128() as usize;
    // `point` fitted to `want` coordinates: its first ones, zero past them.
    let fit = |point: &[Coord], want: usize| -> Vec<Coord> { (0..want).map(|i| point.get(i).copied().unwrap_or(Coord::Const(F128::ZERO))).collect() };
    // The level of `to` an object of role `role` moves onto.
    let onto = |role: RoleId| Level { generation: usize::from(role != own), role };
    let vector_named = |digest: &[u8; 32]| from.vectors.iter().find(|(.., d)| d == digest).map(|(level, name, k, _)| (*level, name.clone(), *k));
    let mut out = plan.clone();
    let deferred: Vec<usize> = (0..out.calls.len()).filter(|&i| out.calls[i].role == Role::Deferred).collect();
    for (z, &i) in deferred.iter().enumerate() {
        let call = &plan.owed[z];
        let inputs = &plan.calls[i].point;
        let (own_call, adapted): (DeferredCall, Vec<Coord>) = match call.id.as_str() {
            morps_core::leaf::MATRIX_MLE => {
                let &(level, group, kind, _) =
                    from.matrices.iter().find(|(.., c)| c == call).ok_or_else(|| format!("relabel: no object of the filler's is {call:?}"))?;
                // A padded level's own `level.system` (kind 10) is its
                // parent's middle matrix, the one the parent's fold joins its
                // claim into (kind 4, at its own cube; `docs/zk-pads.md`
                // §12.4), in the parent's group of its role.
                // A group's `level.system` at its own cube (kind 4) is its
                // role's, and moves onto the level's group of that role, if it
                // has one; at a level's dims (kind 7) it is that level's.
                let system_role = from.groups.iter().find(|(l, g, _)| (*l, *g) == (level, group)).map(|&(.., r)| r);
                let want = match (kind, system_role.and_then(|r| roles.iter().position(|x| *x == r))) {
                    (10, _) => (onto(own), roles.iter().position(|r| *r == level.role).ok_or("relabel: a level.system of no group's role")?, 4),
                    (4, Some(at)) => (onto(own), at, 4),
                    _ => (onto(level.role), group, kind),
                };
                let (_, _, _, target) =
                    to.matrices.iter().find(|(l, g, k, _)| (*l, *g, *k) == want).ok_or_else(|| format!("relabel: the level has no matrix of kind {want:?}"))?;
                let dims = |c: &DeferredCall| c.matrix_dims().ok_or_else(|| format!("relabel: {c:?} reads no matrix at cubes"));
                let ((r_from, _), (r_to, c_to)) = (dims(call)?, dims(target)?);
                let rows = [fit(&inputs[..r_from], r_to), fit(&inputs[r_from..], c_to)].concat();
                (target.clone(), rows)
            }
            morps_iop::keccak::leaf::FIXED_CONTRACT => {
                let (level, name, k) = vector_named(&call.digest).ok_or("relabel: a contraction names no vector of the filler's")?;
                let held = to.vectors.iter().any(|(l, v, i, d)| *l == onto(level.role) && (v, *i) == (&name, k) && *d == call.digest);
                if level.role != own && held {
                    (call.clone(), inputs.to_vec())
                } else {
                    let (file, params) = vectors(level.role).ok_or("relabel: a contraction onto a vector of a role no candidate's parameters hold")?;
                    if file.get(k).is_none_or(|v| v.name != name) {
                        return Err(format!("relabel: no vector {name} at {k} of role {}", level.role.0));
                    }
                    let leaf = morps_iop::keccak::region::fixed::FixedLeaf::of_call(&file[k], &params[k])?;
                    let low = n(&call.param[0]).min(inputs.len());
                    let rows = [fit(&inputs[..low], leaf.cut_lg), fit(&inputs[low..], leaf.high.local_bits())].concat();
                    (DeferredCall { id: call.id.clone(), param: params[k].clone(), digest: file[k].digest }, rows)
                }
            }
            id => return Err(format!("relabel: {id} reads no object")),
        };
        out.owed[z] = own_call;
        out.calls[i].point = adapted.into_boxed_slice();
    }
    Ok(out)
}

// -------------------------------------------------------------- keygen

/// **Keygen** (`docs/setup-phase.md` §3.5, `docs/recursion.md` §9): `S` of
/// arity `K` under `label` whose proofs prove `app`'s transitions
/// (`docs/business-logic.md`; `AppRows::default()` for none), built from
/// shapes alone at `declared`: [`keygen_family`] over the family of one
/// role whose one group is itself, typed.
///
/// # Errors
///
/// As [`keygen_family`].
pub fn keygen<const K: usize, M: LevelMode>(label: &[u8], app: Arc<AppRows>, declared: &Declared) -> Result<Key<K, M>, KeygenError> {
    let mut one = RoleSpec::<K, M>::own(&dense_search_opts(), label, app);
    keygen_family(&mut FamilySpec::new().with(&mut one), &FamilyDeclared(vec![declared.clone()])).map(Key::of_family)
}

/// **A family's key** (`docs/family-setup.md` §5): its artifacts and
/// manifest, and the CART files of every role's objects with each role's
/// prover key, one directory ([`super::cache::kept_family`]).
pub struct FamilyKey {
    /// The family: its manifest and each role's artifact.
    pub family: super::cache::Family,
    /// The union of every role's CART files, a file two roles name once,
    /// and each role's prover key under its label.
    pub carts: super::cache::Files,
}

/// **Family keygen** (`docs/family-setup.md` §5): the family `spec` built
/// from shapes alone at `declared` ([`build_family`]), each role's
/// application's shape in its level part and its rows in its SC file
/// (`docs/verifier-artifact-format.md` §10.5), and every role's key files
/// (`key_files`). Nothing is proved, committed or hashed but the files'
/// digests.
///
/// # Errors
///
/// [`KeygenError`] if a role does not hold its declared shape, its files do
/// not emit, or its application's header rows are not checked alone
/// ([`AppRows::header_alone`]).
pub fn keygen_family(spec: &mut FamilySpec<'_>, declared: &FamilyDeclared) -> Result<FamilyKey, KeygenError> {
    if let Some(r) = spec.roles.iter().position(|e| !e.app.header_alone()) {
        let why = "the application's header rows share a row index with a transition's, or no row index is free".into();
        return Err(KeygenError::Build { role: id(r), why });
    }
    let walked = build_family(spec, declared)?;
    let mut carts = super::cache::Files::default();
    for (r, (c, e)) in walked.closing.iter().zip_eq(&spec.roles).enumerate() {
        let b = c.built.as_ref().expect("a closing candidate is built");
        carts.0.extend(key_files(&b.hash, &e.label, &c.child).map_err(|why| KeygenError::Build { role: id(r), why })?.0);
    }
    let artifacts = walked.closing.into_iter().map(|c| c.built.expect("a closing candidate is built").bytes).collect();
    let family = super::cache::Family::of(artifacts).map_err(|e| KeygenError::Build { role: id(0), why: e.to_string() })?;
    Ok(FamilyKey { family, carts })
}

impl<const K: usize, M: LevelMode> Analytic<K, M> {
    /// **Its key material, and the setup of its objects**: `S`, the CART
    /// files of its objects, and its prover key under its label, written
    /// from the walk's own objects — its children's verifier and its level
    /// shape (`docs/setup-phase.md` §3.6) — and the filler that setup proves, once
    /// (`docs/setup-phase.md` §3.3).
    ///
    /// # Errors
    ///
    /// If a file does not emit, or the setup does not build.
    pub fn key(self) -> Result<(Key<K, M>, super::setup::ProverSetup<K, M>), String> {
        let art = self.art.clone();
        // A key's setup takes its case's unpack matrix and configuration to
        // be its own objects: [`build`] checked that `S` over `S` is `S`.
        let carts = key_files(&art.hash, &self.label, &self.child)?;
        let setup = super::setup::ProverSetup::of_keygen(self).map_err(|e| e.to_string())?;
        Ok((Key { art, carts }, setup))
    }
}

/// **A level's key files** (`docs/setup-phase.md` §3.6), the level of hash
/// `hash` as its parent's child `child`: the CART files its files reach,
/// and its prover key under `label`, written from its own objects — the
/// `Aux` cells before `D`, its deferred vectors, configuration and schedule.
///
/// # Errors
///
/// If a file does not emit, or the level verifies no child.
fn key_files(hash: &[u8; 32], label: &[u8], child: &ChildShape) -> Result<super::cache::Files, String> {
    let mut carts = super::cache::carts(&child.files)?;
    let super::honest::Below::Groups(..) = &child.files.below else {
        return Err("a key's children verify a child".into());
    };
    // The files as `carts` emitted them, each named by its digest there:
    // framed, their matrices hashed once.
    let held = carts.with_ext(morps_cart::FILE_EXT).map(|(name, bytes)| -> Result<_, String> {
        let file = morps_cart::CartFile::held(morps_cart::AlignedBytes::from_slice(bytes)).map_err(|e| e.to_string())?;
        let hashes = morps_cart::canon::content_hashes(&file.artifact()).map_err(|e| e.to_string())?;
        Ok(super::prover_key::HeldCart { name: name.to_string(), len: bytes.len(), sum: super::prover_key::checksum(bytes), hashes })
    });
    let held = held.collect::<Result<Vec<_>, _>>()?;
    let files = &child.files;
    let objects = super::prover_key::objects(&held, files.unpack.dense.aux_cells(), files, &child.schedule);
    carts.insert(super::prover_key::name(hash, label), &super::prover_key::encode(hash, label, objects));
    Ok(carts)
}

/// The shape of a base of a recursion committed with `pcs` over `layout`
/// ([`stand_in_shape`]): the first child of [`find`] and [`build`].
///
/// # Errors
///
/// If the shape does not record or extract.
fn base_shape<M: LevelMode>(pcs: Pcs<M::Pcs>, layout: &HashLayout, (label, n_params): (&[u8], usize)) -> Result<ChildShape, String> {
    stand_in_shape::<M>(pcs, layout, label, (&PLACEHOLDER_KEY, n_params))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deployed shape commits its region's rows and states its box
    /// (`docs/zk-lincheck.md` §1): full-width regions priced at the rows they
    /// commit, the grid over the box ([`morps_pcs::ZkShape::pcs_shape`]), at the pinned rate
    /// ([`DEPLOYED_LOG_INV_RATE`]).
    #[test]
    fn a_deployed_shape_commits_its_regions_rows() {
        use morps_iop::keccak::sponge::{HashClass, Salt};
        let class = |hashes: usize, payload_len: usize| HashClass { hashes, payload_len, tag: morps_hash::domain::MERKLE_NODE, salt: Salt::Unsalted };
        let mut virtual_rows = 0usize;
        for (classes, n_slots) in
            [(vec![class(1000, 65), class(39, 300)], 256usize), (vec![class(768, 65), class(32, 1024)], 2048), (vec![class(600, 40), class(7, 400)], 8192)]
        {
            let dense = DenseLayout::fresh_sponge(&morps_iop::keccak::sponge::layout(&classes));
            let full = deployed_shape_with::<morps_artifact::mode::Hiding>(&dense_search_opts(), &dense, n_slots).expect("a deployed shape");
            let r = full.grid;
            let (box_rows, log_box) = (r.p_rows, r.p_rows.trailing_zeros() as usize);
            assert_eq!(full.layout().wit_cols, r.wit_cols(), "the dense region is ragged in columns");
            assert!(r.committed <= box_rows, "the region is past its box");
            assert_eq!(full.rows, r.committed + r.l_rows, "the row count and the region disagree");
            assert_eq!(full.rate0(), DEPLOYED_LOG_INV_RATE, "the rate is not pinned");
            // The grid is the box; the commitment is the region.
            let pcs = morps_pcs::ZkPcs::build(&full.pcs_shape()).expect("the deployed shape builds");
            assert_eq!(pcs.grid().l_base_bits(), 1usize << (log_box + r.log_wit_cols + morps_field::LOG_PACKING), "the grid's P-rows are not the whole box");
            // The commitment is the region's rows, and the hiding
            // layout's zero pad rows the box's virtual rows absorb
            // ([`morps_pcs::ZkPcs::build`]).
            let pads = (pcs.layout().support_rows() - r.committed - r.l_rows).min(box_rows - r.committed);
            let p_rows = r.committed + pads;
            assert_eq!(pcs.layout().p_rows(), p_rows, "the commitment is not the region's rows and pads");
            virtual_rows += usize::from(p_rows < box_rows);
            // And its grid is the region it was, with those pads, and so
            // is the record's.
            let grid = pcs.grid();
            assert_eq!((grid.committed, grid.log_wit_cols, grid.p_rows), (p_rows, r.log_wit_cols, box_rows));
            let record = morps_artifact::artifact::Geometry::of(&grid).expect("a row box");
            assert_eq!(record.grid().expect("the grid reads back"), grid);
        }
        eprintln!("{virtual_rows} of 3 deployed shapes have virtual rows");
    }

    /// **[`held_family`] moves a capacity both ways** (`docs/family-setup.md`
    /// §3.7), at the padded `S₂`, analytic: declared one under its first
    /// filler's `Aux` it widens past its bracket to that filler's own, the
    /// narrowest capacity held (one under it, the closing build's search
    /// finds a PCS a row narrower); declared past its widest it narrows to
    /// the first capacity its bisection holds; each held with no build
    /// stepping off.
    #[test]
    fn held_moves_a_capacity_both_ways() {
        let declared = Declared::deployed::<2, Pads>(Target::default()).expect("S₂'s pinned shape");
        let mut one = RoleSpec::<2, Pads>::own(&dense_search_opts(), b"morps-chain", Default::default());
        let at = |capacity: usize| FamilyDeclared(vec![Declared { capacities: vec![capacity], ..declared.clone() }]);
        let mut held =
            |capacity: usize, exact: usize| held_family(&mut FamilySpec::new().with(&mut one), at(capacity), &[exact]).expect("S₂ held").0[0].capacity();
        let own = shape::<2, Pads>(b"morps-chain").child.aux_len();
        let (up, down) = (held(own, own - 1), held(declared.capacity() + 1000, own));
        assert_eq!((own, up, down), (6557, 6559, 7315), "S₂'s own Aux, and the capacities held from under and from past");
        let mut one = RoleSpec::<2, Pads>::own(&dense_search_opts(), b"morps-chain", Default::default());
        let mut build = |capacity: usize| build_family(&mut FamilySpec::new().with(&mut one), &at(capacity)).map(|w| w.stepped_off);
        // One under, the closing build's `Aux` fits a row fewer, and its
        // search finds that PCS, not the declared one.
        assert!(
            matches!(build(up - 1), Err(KeygenError::Pcs { pcs, .. }) if pcs.grid.committed + 1 == declared.pcs.grid.committed),
            "one under the first filler's Aux"
        );
        assert_eq!((build(up), build(down)), (Ok(vec![vec![]]), Ok(vec![vec![]])), "held with no build stepping off");
    }
}
