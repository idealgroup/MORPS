//! **A family's setup, proving one role, deciding any** (`docs/public-api.md`
//! §2.5, §2.6): [`Setup`] is a family's setup over a [`KeyDir`] it takes
//! (`docs/setup-memory.md` §4), built once a process; [`Prover`] is a
//! view of it for one role (`docs/setup-phase.md` §3.2,
//! `docs/family-setup.md` §6), then a proof a call over the children's
//! proof files; [`Verifier`] is the decider with the family admitted,
//! deciding a proof of any role at a state.

use std::sync::Arc;

use morps_artifact::security::Target;
use morps_cart::store::MatrixStore;
use morps_decider::{Decider, Expected, State};
use morps_snark::recursion::cache::{self, LoadError};
use morps_snark::recursion::setup::{FamilySetup, ProverSetup};

use crate::app::{Rows, Step};
use crate::{Error, KeyDir, Mode, Params, ProverSeed, RoleId};

/// **A family's setup** (`docs/setup-memory.md` §4), built once a
/// process from its key directory: every role's objects (decoded artifacts,
/// plans, `level.system`s, SC matrices, vectors), shared by every prover
/// made from it ([`Self::prover`]). Mode-free: a role's mode and arity are
/// its prover's types. A clone shares it; a prover outlives it.
#[derive(Clone)]
pub struct Setup(Arc<Shared>);

/// What a [`Setup`] shares: the family's setup, its directory less its
/// prover keys (its provers' artifacts, its verifier's files), and the
/// store of the directory's CART files, hashed and validated, once made.
struct Shared {
    family: FamilySetup,
    keys: KeyDir,
    store: std::sync::OnceLock<MatrixStore>,
}

impl Setup {
    /// **The trusting setup of every role of `keys`** under `label`, the
    /// directory taken as valid: one [`Self::checked`], [`Family::check`] or
    /// keygen accepted. Every role's prover key is read once and
    /// dropped with the setup's passes.
    ///
    /// # Errors
    ///
    /// [`Error::Key`]: no manifest, no prover key of `label` for a role, a
    /// file a role names missing.
    ///
    /// [`Family::check`]: crate::Family::check
    pub fn new(keys: KeyDir, label: &[u8]) -> Result<Self, Error> {
        let family = FamilySetup::new(&cache::family_view(&keys.0).map_err(Error::key)?, &keys.0, label).map_err(Error::key)?;
        Ok(Self::of(family, keys, std::sync::OnceLock::new()))
    }

    /// **The validating setup** of every role of `keys`: every file hashed
    /// and checked ([`FamilySetup::checked`]), and each role, as its prover
    /// is first built, its case checked and its level shown to record its
    /// artifact byte for byte. Where a directory is accepted from elsewhere.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], and every check the validating load makes.
    pub fn checked(keys: KeyDir, label: &[u8]) -> Result<Self, Error> {
        let store = cache::store_of(&keys.0).map_err(Error::key)?;
        let family = FamilySetup::checked(&cache::family_view(&keys.0).map_err(Error::key)?, &store, &keys.0, label).map_err(Error::key)?;
        Ok(Self::of(family, keys, store.into()))
    }

    /// The setup of `family`, its directory `keys` kept less its prover keys.
    fn of(family: FamilySetup, keys: KeyDir, store: std::sync::OnceLock<MatrixStore>) -> Self {
        Self(Arc::new(Shared { family, keys: keys.for_verifier(), store }))
    }

    /// The family key.
    pub fn key(&self) -> [u8; 32] {
        self.0.family.key()
    }

    /// **A prover of `role`** under the network parameters `params`, of
    /// arity `K` at mode `M`: a view of this setup and the role's own side
    /// (its case and level shape), built on the first call for the role and
    /// shared by later ones, at any network (`docs/network-parameters.md`
    /// §4.3).
    ///
    /// # Errors
    ///
    /// [`Error::Key`] for a role past the family, one whose mode is not `M`
    /// or whose arity is not `K`, parameters of another count than the
    /// family's, and a validating setup's check of the role.
    pub fn prover<const K: usize, M: Mode>(&self, role: RoleId, params: &Params) -> Result<Prover<K, M>, Error> {
        let family = cache::family_view(&self.0.keys.0).map_err(Error::key)?;
        self.0.family.prover(&family, role).and_then(|s| s.at_params(&params.bytes())).map(Prover).map_err(Error::key)
    }

    /// **The family's verifier** under the network parameters `params`
    /// (`docs/setup-memory.md` §7): the decider over this setup's CART
    /// files, the family admitted, as [`Verifier::new`] builds it. Its store holds the setup's bytes, not a copy; it is the
    /// validating setup's, or, of a trusting one, made here once, every file
    /// hashed and validated: a verdict rests on the matrices being the ones
    /// the artifacts name, which a trusting setup does not check.
    ///
    /// # Errors
    ///
    /// As [`Verifier::new`].
    pub fn verifier(&self, params: &Params) -> Result<Verifier, Error> {
        self.verifier_at(Target::default(), params)
    }

    /// [`Setup::verifier`] holding every role to `target`.
    ///
    /// # Errors
    ///
    /// As [`Verifier::at`].
    pub fn verifier_at(&self, target: Target, params: &Params) -> Result<Verifier, Error> {
        let store = match self.0.store.get() {
            Some(store) => store.clone(),
            None => {
                let store = cache::store_of(&self.0.keys.0).map_err(Error::key)?;
                self.0.store.get_or_init(|| store).clone()
            }
        };
        Verifier::over(store, &cache::family_view(&self.0.keys.0).map_err(Error::key)?, self.0.family.label(), params, target)
    }
}

/// **A prover for one role of a family**, of arity `K` at mode `M`: a view
/// of its family's [`Setup`], built once and reused by every proof.
pub struct Prover<const K: usize, M: Mode>(pub(crate) ProverSetup<K, M>);

impl<const K: usize, M: Mode> Prover<K, M> {
    /// **The trusting setup** of `role` over `keys` under `label`: the
    /// prover of `role` at `params` of [`Setup::new`] over a copy of `keys`,
    /// for a process that proves one role.
    ///
    /// # Errors
    ///
    /// As [`Setup::new`] and [`Setup::prover`].
    pub fn new(keys: &KeyDir, role: RoleId, label: &[u8], params: &Params) -> Result<Self, Error> {
        Setup::new(keys.clone(), label)?.prover(role, params)
    }

    /// **The validating setup** of `role`: the prover of `role` of
    /// [`Setup::checked`] over a copy of `keys`.
    ///
    /// # Errors
    ///
    /// As [`Setup::checked`] and [`Setup::prover`].
    pub fn checked(keys: &KeyDir, role: RoleId, label: &[u8], params: &Params) -> Result<Self, Error> {
        Setup::checked(keys.clone(), label)?.prover(role, params)
    }

    /// Whether this role's key proves `rows` ([`ProverSetup::proves`]).
    pub fn proves(&self, rows: &Rows) -> bool {
        self.0.proves(&rows.0)
    }

    /// The family key its proofs run under.
    pub fn key(&self) -> [u8; 32] {
        self.0.key()
    }

    /// **The step judged before a proof** ([`ProverSetup::check_step_files`]):
    /// each child's file parsed at its slot's group's role's shape, its
    /// header checked against the key, the label and the network
    /// parameters, and reloaded; then the step's transition checked at the
    /// children's states and the parameters. In every
    /// build: a caller that wants a false step refused, not proved, calls
    /// this first.
    ///
    /// # Errors
    ///
    /// [`Error::Child`] for a file refused (not a proof of its group's
    /// role, another key, label or network, bytes its run refuses); [`Error::Step`]
    /// for a payload count not the key's or a selected row that fails.
    pub fn check(&self, children: [Option<&[u8]>; K], step: &Step) -> Result<(), Error> {
        self.0.check_step_files(children, step).map_err(Error::judged)
    }

    /// **A proof of `step` over `children`**, each a proof file of its
    /// slot's group's role, in slot order, or `None` for an empty slot,
    /// its randomness drawn from `seed` ([`ProverSetup::prove_step_file`]).
    /// Returns the proof file (`MORPSP01`).
    ///
    /// The children and the step are taken as valid: a child
    /// is not decided and, without debug assertions, the transition is not
    /// checked; over a false one the result is a proof no verifier accepts.
    ///
    /// # Errors
    ///
    /// As [`Self::check`]'s parse of the children, a step the workload does
    /// not place ([`Error::Step`]), and with debug assertions its
    /// transition check.
    pub fn prove(&self, children: [Option<&[u8]>; K], step: &Step, seed: ProverSeed) -> Result<Vec<u8>, Error> {
        self.0.prove_step_file(children, step, seed).map_err(Error::judged)
    }
}

/// **The verifier of a family**: the decider over the family's CART files,
/// the family admitted, built once. It decides a proof of any role.
pub struct Verifier {
    /// The decider, the family admitted.
    decider: Decider,
    /// The label a proof must have run under.
    label: Vec<u8>,
    /// The family key.
    key: [u8; 32],
    /// The network parameters a proof must have run under.
    params: Params,
}

impl Verifier {
    /// **The decider over `keys`' CART files** with the family admitted
    /// ([`Decider::admit_family`]), each role's opening held to the
    /// default security target ([`Verifier::at`] names another), deciding proofs under the network
    /// parameters `params`. It reads no prover key.
    ///
    /// # Errors
    ///
    /// [`Error::Key`] for a file refused, a role not admitted
    /// (`docs/family-key.md` §7.2) or short of the target, and parameters
    /// of another count than the family's.
    pub fn new(keys: &KeyDir, label: &[u8], params: &Params) -> Result<Self, Error> {
        Self::at(Target::default(), keys, label, params)
    }

    /// [`Verifier::new`] holding every role's opening to `target`: a key
    /// found at a lower target is refused.
    ///
    /// # Errors
    ///
    /// As [`Verifier::new`].
    pub fn at(target: Target, keys: &KeyDir, label: &[u8], params: &Params) -> Result<Self, Error> {
        let family = cache::family_view(&keys.0).map_err(Error::key)?;
        Self::over(cache::store_of(&keys.0).map_err(Error::key)?, &family, label, params, target)
    }

    /// The decider over `store` with `family` admitted, every role at
    /// `target` and of `params`' count (F9 made it one).
    fn over(store: MatrixStore, family: &cache::View<'_>, label: &[u8], params: &Params, target: Target) -> Result<Self, Error> {
        let mut decider = Decider::new(store, morps_snark::recursion::leaf_table());
        let key = decider.admit_family(&family.manifest.encode(), &family.artifacts).map_err(Error::key)?;
        for hash in family.manifest.hashes() {
            let admitted = decider.admitted(hash).map_err(Error::key)?;
            admitted.security().and_then(|s| s.reaches(target.bits())).map_err(|e| Error::key(LoadError::Insecure(e)))?;
            let n = morps_core::channel::n_params(admitted.content().tape.inputs);
            if n != params.words().len() {
                return Err(Error::Key(format!("{} network parameters, the family reads {n}", params.words().len())));
            }
        }
        Ok(Self { decider, label: label.to_vec(), key, params: params.clone() })
    }

    /// The family key.
    pub fn key(&self) -> [u8; 32] {
        self.key
    }

    /// The network parameters it decides proofs under.
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// **Whether `proof` is a proof of role `role` of this family at
    /// `state`**: the decider's verdict ([`Decider::decide`]), whose `Ok`
    /// leaves nothing to check (`docs/public-api.md` §2.6,
    /// `docs/accumulation-soundness.md` §1.5).
    ///
    /// # Errors
    ///
    /// [`Error::Proof`] for bytes off the role's file shape; [`Error::Role`]
    /// for a proof of another role; [`Error::Header`] for another family,
    /// label, network or state; [`Error::Rejected`] for a run the tape, the
    /// opening or the query half refuses.
    pub fn verify(&self, proof: &[u8], role: RoleId, state: &[u8; 32]) -> Result<(), Error> {
        let expect = Expected { label: &self.label, params: &self.params.bytes(), state: State::Is(*state), role };
        self.decider.decide(proof, expect).map(drop).map_err(Error::decided)
    }
}

// A setup, its provers and its verifier are shared by threads
// (`docs/setup-memory.md` §4.5).
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Setup>();
    send_sync::<Prover<2, crate::Clear>>();
    send_sync::<Prover<1, crate::Pads>>();
    send_sync::<Verifier>();
};
