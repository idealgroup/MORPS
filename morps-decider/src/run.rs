//! Running a verifier artifact with its matrices read from files.
//!
//! This is where the three pieces meet. A decoded artifact carries a tape and
//! a matrix table; the store holds CART files; and for every call whose
//! `matrix` reference is set, the decider builds the leaf generically instead
//! of the caller supplying one. Everything else the caller still supplies,
//! because everything else closes over a challenge-derived table rather than
//! a committed matrix.
//!
//! What makes this generic is that the decider never asks *which* matrix a
//! leaf wants — the artifact says, by index into its own table
//! (`docs/verifier-artifact-format.md` §5). All the decider needs is the
//! leaf's **shape**: whether the call wants the matrix evaluated in its row
//! variables only, leaving the columns as a vector, in both, applied to
//! the call's inputs as a plain matrix–vector product, or — for a vector,
//! a one-column matrix — contracted against a weight its `param` spells
//! as strided boxes. It is
//! keyed
//! by registry id in the [`LeafTable`] the decider is built with
//! ([`Decider::new`]), which is the whole of the per-leaf knowledge here —
//! each crate's table of its own ids (`morps_core::leaf`), audited once, not
//! code per matrix, and a `param` that carries no convention. (Bit order is not per leaf: every
//! point in the workspace reads variable `k` as index bit `k`.)
//!
//! **A level is decided from its artifact and its proof alone**
//! ([`Decider::decide`], `docs/verifier-artifact-format.md` §10):
//! the decider admits each level's artifact once ([`Decider::admit`]), in
//! the mode its magic names ([`Admitted`]: `MORPSA20` padded, `MORPSC20`
//! clear), and runs its compiled tape in no mode (it does not audit it: a
//! holder of the statement audits the artifact it holds), and
//! answers every call of its tape itself — a matrix from its file (the
//! compiled system `level.system` among them), the vector MLEs from their
//! params, `pcs.p_hat` from its param (its coefficients are its call's
//! arguments), the opening's row half from the proof's `ū` — and runs its
//! query set over the proof's trailer.
//! Nobody supplies a leaf. What the level hands on is decided in the
//! same run: admission holds every output of the tape to a value the run
//! computes ([`Error::Undecided`]).

use morps_field::ZipEq;
use std::collections::HashMap;
use std::sync::Arc;

use morps_artifact::artifact::{Artifact, ArtifactError, Content, Rule};
use morps_artifact::calls::{Answers, Call};
use morps_artifact::family::{Manifest, RoleId};
use morps_artifact::file::{Header, ProofFile, artifact_file_name};
use morps_artifact::mode::{Clear, ModeTag, PadMode, Pads};
use morps_cart::store::MatrixStore;
use morps_cart::{Artifact as CartArtifact, Matrix};
use morps_core::artifact::{Hashed, KeyedTape};
use morps_core::claim::Placement;
use morps_core::interp::{self, ProofWalk};
use morps_core::leaf::{EvalShape, LeafTable};
use morps_core::sym::{Arith, Leaf};
use morps_core::trace::{LeafCall, Node, Tape};
use morps_core::transcript::{Keyed, Transcript};
use morps_core::{F128, VerifyError};
#[cfg(any(test, feature = "testing"))]
use morps_core::{
    channel::Replay,
    claim::{Accumulator, ProofConfig, lift_point},
};

use crate::error::{Error, Result};
use crate::leaf::{Contraction, SparseColumn, matrix_mle};

/// The decider's inputs do not fit the run: never the proof's fault.
fn setup(what: String) -> Error {
    Error::Verify(VerifyError::Setup(what))
}

/// `cache`'s object of content hash `hash`, else `make`'s, kept: built once
/// a decider, at admission.
fn cached<V, E>(cache: &mut HashMap<[u8; 32], Arc<V>>, hash: &[u8; 32], make: impl FnOnce() -> std::result::Result<V, E>) -> std::result::Result<Arc<V>, E> {
    if let Some(v) = cache.get(hash) {
        return Ok(v.clone());
    }
    let v = Arc::new(make()?);
    cache.insert(*hash, v.clone());
    Ok(v)
}

/// **The first output of `tape` the decider would hand on undecided**, and
/// the atom that makes it so: an output is what a level hands its parent
/// (its claims' points and values), and with no parent nothing checks it
/// after the run. So each must be built only of constants, public inputs,
/// challenges and the outputs of calls naming a matrix — which the decider
/// answers from the file, so a claim made of them is true by construction
/// (`docs/accumulation-soundness.md` §1.4). A sent element, a true value, a
/// committed cell or a call the proof answers (the opening's row half) is
/// not.
fn undecided(tape: &Tape) -> Option<(usize, &'static str)> {
    let dag = &tape.dag;
    let mut seen = vec![false; dag.len()];
    for (j, &o) in tape.outputs.iter().enumerate() {
        for n in dag.cone([o], |n| seen[n.index()]) {
            seen[n.index()] = true;
            let what = match dag.node(n) {
                Node::Msg(_) => "a sent element",
                Node::Truth(_) => "a true value",
                Node::Z(_) => "a committed cell",
                Node::Leaf { call, .. } if tape.calls.get(call as usize).is_none_or(|c| c.matrix.is_none()) => "a call no file answers",
                _ => continue,
            };
            return Some((j, what));
        }
    }
    None
}

/// **A matrix-context call, admitted** ([`Decider::admit`]): its id, its
/// param decoded and checked against its matrix, and the tables it
/// evaluates through, by owned index into the tape's matrix table.
struct AdmittedLeaf {
    id: &'static str,
    /// The tape's matrix table entry the call reads.
    entry: usize,
    /// The recorded call's `param`, returned verbatim — the interpreter
    /// refuses a supplied leaf whose param differs from the call's, and it
    /// is right to: two calls of one id differ only there.
    param: Vec<F128>,
    eval: Eval,
}

/// An [`AdmittedLeaf`] over its matrix, viewed for one run.
struct MatrixLeaf<'a> {
    leaf: &'a AdmittedLeaf,
    matrix: &'a Matrix<'a>,
}

/// **What admission builds of an artifact** beyond its decoding: one leaf
/// per call naming a matrix, and its opening's code.
struct Prepared {
    leaves: Vec<Option<AdmittedLeaf>>,
    code: morps_core::code::OpeningCode,
}

/// How a [`MatrixLeaf`] evaluates `matrix`, by its [`EvalShape`], with what
/// its param declares, decoded and checked once at build.
enum Eval {
    /// `M~(x, y)`, `x` the first `split` inputs, `matrix` placed as
    /// declared ([`Placement::from_param`]).
    Mle { split: usize, placement: Placement },
    /// [`Eval::Mle`] of an all-`Affine` body, walked from its nodes
    /// ([`Decider`]'s, one per content hash): `Matrix::mle_at` held across
    /// runs.
    Affine { split: usize, placement: Placement, mle: Arc<morps_cart::AffineMle> },
    /// `M·x`.
    Linear,
    /// The weight's layout, read off `param`, and the vector's stored
    /// entries ([`Decider`]'s, one per content hash).
    Contract(Contraction, Arc<SparseColumn>),
}

impl Leaf for MatrixLeaf<'_> {
    fn id(&self) -> &'static str {
        self.leaf.id
    }

    fn param(&self) -> Vec<F128> {
        self.leaf.param.clone()
    }

    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        match &self.leaf.eval {
            Eval::Mle { split, placement } => {
                let (x, y) = inputs.split_at(*split);
                let v = placement.mle(x, y, |x, y| matrix_mle(self.matrix, x, y));
                vec![v.expect("shape checked when the leaf was built")]
            }
            Eval::Affine { split, placement, mle } => {
                let (x, y) = inputs.split_at(*split);
                let v = placement.mle(x, y, |x, y| Ok::<_, std::convert::Infallible>(mle.mle(x, y)));
                vec![v.expect("infallible")]
            }
            Eval::Linear => self.matrix.apply(inputs).expect("shape checked when the leaf was built"),
            Eval::Contract(c, column) => vec![c.eval_column(column, inputs).expect("shape checked when the leaf was built")],
        }
    }
}

/// What a run is asked of: the caller's half of an
/// [`interp::Instance`] — the leaves it answers itself. The tape's inputs
/// are not the caller's: they are the public item the run's sponge absorbed
/// ([`interp::public_inputs`]).
#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Copy)]
pub struct Request<'a> {
    /// One entry per call: `Some(leaf)` for a call the caller answers,
    /// `None` for one the decider should. A `None` on a call with no
    /// matrix reference is an error, and so is a `Some` on a call that
    /// has one — the artifact says who answers, and disagreeing with it
    /// silently would defeat the point of recording it.
    pub supplied: &'a [Option<&'a dyn Leaf>],
}

#[cfg(any(test, feature = "testing"))]
impl Request<'_> {
    /// Who answers each call: the file its matrix names, or the leaf
    /// supplied.
    fn answers(&self) -> Vec<Answer<'_>> {
        self.supplied.iter().map(|s| s.map_or(Answer::File, Answer::Leaf)).collect()
    }
}

/// **Who answers one call of a tape**: the file its matrix reference
/// names, or a leaf in hand.
#[derive(Clone, Copy)]
enum Answer<'a> {
    File,
    Leaf(&'a dyn Leaf),
}

/// **What a caller expects of a proof file** ([`Decider::decide`]): the
/// label it ran under, the network parameters, the public state it attests
/// and the role of its family it is a proof of (`docs/family-key.md` §6,
/// `docs/network-parameters.md` §4.2). The header names all four, but a
/// header is the prover's to write, so a caller says which it accepts.
/// [`Decider::decide`] refuses a header that does not meet this before
/// anything runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expected<'a> {
    /// The label the proof must have run under.
    pub label: &'a [u8],
    /// The parameters' bytes, sixteen an element, the proof must have run
    /// under: empty for a family of none.
    pub params: &'a [u8],
    /// The public state it must attest.
    pub state: State,
    /// The role it must be a proof of.
    pub role: RoleId,
}

/// **The public state a caller accepts** ([`Expected`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// A public item that is the key alone: a level that is no step of a
    /// chain, whose transcript absorbed no state.
    KeyOnly,
    /// This state.
    Is([u8; 32]),
    /// Any state: the caller reads it off the header.
    Any,
}

impl State {
    /// Whether the public item `public` (the key, then the parameters and
    /// the state when it has one: the state its last 32 bytes) meets this.
    /// The key itself is the artifact's to check.
    pub fn admits(self, public: &[u8]) -> bool {
        let keyed = public.len() > 32 && morps_core::transcript::is_public_len(public.len());
        match self {
            State::KeyOnly => public.len() == 32,
            State::Is(s) => keyed && public[public.len() - 32..] == s,
            State::Any => keyed,
        }
    }
}

/// The parameters' bytes of the public item `public`: those between the
/// key and the state, none for a key alone.
fn params_of(public: &[u8]) -> &[u8] {
    public.get(32..public.len().saturating_sub(32)).unwrap_or_default()
}

/// **The public item's length a proof of `art` carries**
/// (`docs/proof-format.md` §3.1): the key alone, or the key, the
/// artifact's parameter elements (the inputs its tape reads past the key's
/// and the state's) and the state.
///
/// # Errors
///
/// [`morps_artifact::file::FileError::Public`] for another length.
fn public_len_is_the_roles(art: &Content, len: usize) -> Result<()> {
    let n = morps_core::channel::n_params(art.tape.inputs);
    if morps_core::transcript::is_public_len(len) && (len == 32 || len == morps_core::transcript::public_bytes(n)) {
        Ok(())
    } else {
        Err(Error::File(morps_artifact::file::FileError::Public(len)))
    }
}

/// **A level decided from its proof file** ([`Decider::decide`]): the run
/// the file's header names, the tape's padded run and the sponge after
/// the whole proof. Nothing in it is left to check.
pub struct Decided {
    /// The header: the artifact, the public item and the label the proof
    /// ran under, the label and state being what the caller's [`Expected`]
    /// admitted.
    pub header: Header,
    /// The level's run: its rows, the opening's terminal, its outputs —
    /// each a value the run computed, so the claims they make are decided
    /// ([`Error::Undecided`]).
    pub run: ProofWalk,
    /// The sponge after the proof, the query half included.
    pub sponge: Transcript,
}

/// **A level artifact the decider admitted**: its content, decoded in the
/// mode its magic names, and that mode as a value (`docs/mixed-modes.md`
/// §3.2). Nothing after admission is generic in the mode: the tape
/// states its opening, its salt among it.
#[derive(Debug)]
pub struct Admitted {
    content: Arc<Content>,
    mode: ModeTag,
}

impl Admitted {
    /// `art` admitted (`Artifact::decode_hashed`) in the mode its
    /// magic names: `MORPSA20` padded (`docs/zk-pads.md` §9.1), `MORPSC20`
    /// its clear twin.
    ///
    /// # Errors
    ///
    /// [`Rule::Tape`] for bytes that open with no level mode's magic; the
    /// mode's admission's.
    pub fn admit(art: Hashed<'_>) -> std::result::Result<Self, ArtifactError> {
        let (content, mode) = match art.bytes().get(..8) {
            Some(m) if m == Pads::MAGIC => (Artifact::<Pads>::decode_hashed(art)?.content(), ModeTag::Pads),
            Some(m) if m == Clear::MAGIC => (Artifact::<Clear>::decode_hashed(art)?.content(), ModeTag::Clear),
            _ => return Err(ArtifactError { rule: Rule::Tape, msg: "the bytes open with no level mode's magic".into() }),
        };
        Ok(Self { content, mode })
    }

    /// Its content.
    pub fn content(&self) -> &Content {
        &self.content
    }

    /// Its mode, as the magic names it.
    pub fn mode(&self) -> ModeTag {
        self.mode
    }

    /// **What its opening's challenges are worth** at the default Johnson
    /// slack ([`morps_artifact::security::Security::at`] the opening's numbers its
    /// tape states, `Artifact::dims`): a report
    /// for the caller to show beside a verdict. The decider admits and
    /// decides an artifact whatever it reports (`docs/pcs-interface.md` §9).
    ///
    /// # Errors
    ///
    /// [`morps_artifact::security::Insecure::NoRadius`] for a rate with no positive radius.
    pub fn security(&self) -> std::result::Result<morps_artifact::security::Security, morps_artifact::security::Insecure> {
        morps_artifact::security::Security::at(&self.content.dims, morps_artifact::security::DEFAULT_ETA)
    }
}

impl KeyedTape for Admitted {
    fn tape(&self) -> &Tape {
        &self.content.tape
    }
    fn hash(&self) -> [u8; 32] {
        self.content.hash
    }
}

/// Runs verifier artifacts, answering their matrix-context calls from files.
///
/// **Its store of level artifacts** (`docs/verifier-artifact-format.md`
/// §11, §12): each admitted once, by its hash, held decoded, and run by
/// the hash a proof's header names ([`Self::decide`]); and its families
/// by their keys (`docs/family-key.md` §7), which a proof's key selects.
pub struct Decider {
    store: MatrixStore,
    /// Each registry id's shape and role.
    leaves: LeafTable,
    artifacts: HashMap<[u8; 32], (Admitted, Prepared)>,
    families: HashMap<[u8; 32], Manifest>,
    /// The tables its admitted leaves evaluate through.
    tables: Tables,
}

impl Decider {
    /// A decider over `store`. Each call's shape is the leaf's, from
    /// `leaves` ([`LeafTable::shape`]), which also gives a level artifact's
    /// calls their roles at admission; nothing else about reading a matrix
    /// is a choice.
    pub fn new(store: MatrixStore, leaves: LeafTable) -> Self {
        Self { store, leaves, artifacts: HashMap::new(), families: HashMap::new(), tables: Tables::default() }
    }

    /// **Admit a level's artifact as a family of one role**
    /// ([`Self::admit_family`] of [`Manifest::one`] of its hash). Returns
    /// the artifact's hash, which a proof's header names and
    /// [`Self::admitted`] takes.
    ///
    /// # Errors
    ///
    /// As [`Self::admit_family`].
    pub fn admit(&mut self, bytes: &[u8]) -> Result<[u8; 32]> {
        let hash = Hashed::of(bytes).hash();
        self.admit_family(&Manifest::one(hash).encode(), &[bytes])?;
        Ok(hash)
    }

    /// **Admit a family** (`docs/family-key.md` §7): its manifest (F1, F2)
    /// and exactly the artifacts it names (F4), every one admitted as
    /// `Self::admit_artifact` admits it, and every group of every role held
    /// to the family (`Self::groups_hold`: F5, F6, F8). Returns the
    /// family's key, which a proof's public item names.
    ///
    /// # Errors
    ///
    /// [`Error::Manifest`]; [`Error::NotInFamily`] for an artifact the
    /// manifest does not name, [`Error::MissingRole`] for a role whose
    /// artifact is not among `artifacts`, both before any is admitted; each
    /// artifact's refusal; and `Self::groups_hold`'s.
    pub fn admit_family(&mut self, manifest: &[u8], artifacts: &[&[u8]]) -> Result<[u8; 32]> {
        let m = Manifest::decode(manifest).map_err(Error::Manifest)?;
        let hashed: Vec<Hashed<'_>> = artifacts.iter().map(|b| Hashed::of(b)).collect();
        if let Some(h) = hashed.iter().map(Hashed::hash).find(|h| m.role_of(h).is_none()) {
            return Err(Error::NotInFamily(h));
        }
        if let Some(r) = m.hashes().iter().position(|h| hashed.iter().all(|a| a.hash() != *h)) {
            return Err(Error::MissingRole(RoleId(r as u32)));
        }
        for art in hashed {
            self.admit_artifact(art)?;
        }
        self.one_params(&m)?;
        self.groups_hold(&m)?;
        let key = m.key();
        self.families.insert(key, m);
        Ok(key)
    }

    /// **One parameter count a family** (F9, `docs/network-parameters.md`
    /// §3.4): every role's tape reads the same parameter elements, each
    /// role admitted.
    ///
    /// # Errors
    ///
    /// [`Error::ParamCount`] naming the first role whose count is not role
    /// 0's.
    fn one_params(&self, m: &Manifest) -> Result<()> {
        let count = |h: &[u8; 32]| self.prepared(h).map(|(a, _)| morps_core::channel::n_params(a.content().tape.inputs));
        let hashes = m.hashes();
        let first = hashes.first().map(count).transpose()?.unwrap_or(0);
        for h in hashes {
            let found = count(h)?;
            if found != first {
                return Err(Error::ParamCount { artifact: *h, expected: first, found });
            }
        }
        Ok(())
    }

    /// **Every group of every role of `m` held to the family**
    /// (`docs/verifier-artifact-format.md` §11, `docs/family-key.md` §7.2),
    /// each role admitted: a group's role is one of the family's (F5), its
    /// mode is its role's artifact's magic's (F6), and the roles' compiled
    /// systems (`Content::system_hash`) appear in the level's declared table
    /// in group order, each after the one before (F8). A stand-in group
    /// (`RoleId::NONE`) is held to none of them.
    ///
    /// # Errors
    ///
    /// [`Error::GroupRole`], [`Error::GroupMode`], [`Error::GroupSystem`],
    /// each naming the level and the group.
    fn groups_hold(&self, m: &Manifest) -> Result<()> {
        let admitted = |h: &[u8; 32]| self.prepared(h).map(|(a, _)| a);
        for parent in m.hashes() {
            let content = admitted(parent)?.content();
            let mut after = 0;
            for (group, g) in content.groups.iter().enumerate().filter(|(_, g)| g.role != RoleId::NONE) {
                let child = m.artifact(g.role).ok_or(Error::GroupRole { artifact: *parent, group })?;
                let child = admitted(child)?;
                if child.mode() != g.mode {
                    return Err(Error::GroupMode { artifact: *parent, group });
                }
                let system = child.content().system_hash().map_err(Error::Artifact)?;
                let at = content.tape.deferred.iter().skip(after).position(|h| *h == system).ok_or(Error::GroupSystem { artifact: *parent, group })?;
                after += at + 1;
            }
        }
        Ok(())
    }

    /// **Admit a level's artifact** (`docs/verifier-artifact-format.md`
    /// §11): its bytes decoded in the mode their
    /// magic names ([`Admitted::admit`]) under the padded grammar's rules
    /// (`Artifact::decode`), every output of its tape a value the decider
    /// computes, and everything that is a function of the artifact and the
    /// store built: its file shape and each call's leaf, its param decoded
    /// and checked against its matrix, its tables built. Paid once an
    /// artifact: bytes already admitted are not admitted again.
    ///
    /// # Errors
    ///
    /// [`Error::Artifact`] naming the rule the bytes break;
    /// [`Error::Undecided`] for an output the run would hand on unchecked;
    /// [`Error::UnknownMatrix`] for a matrix the store does not hold, and a
    /// call's refusal of its matrix or param.
    fn admit_artifact(&mut self, art: Hashed<'_>) -> Result<()> {
        let key = art.hash();
        if !self.artifacts.contains_key(&key) {
            let admitted = Admitted::admit(art).map_err(Error::Artifact)?;
            if let Some((output, reads)) = undecided(admitted.tape()) {
                return Err(Error::Undecided { output, reads });
            }
            let prepared = self.prepare(&admitted)?;
            self.artifacts.insert(key, (admitted, prepared));
        }
        Ok(())
    }

    /// `admitted`'s [`Prepared`]: a leaf for each call naming a matrix,
    /// built over the store.
    fn prepare(&mut self, admitted: &Admitted) -> Result<Prepared> {
        let tape = admitted.tape();
        let leaves = tape
            .calls
            .iter()
            .enumerate()
            .map(|(i, call)| call.matrix.map(|e| self.tables.build(&self.store, &self.leaves, i, call, e as usize, &tape.matrices[e as usize])).transpose())
            .collect::<Result<_>>()?;
        let code = morps_artifact::calls::code(admitted.content()).map_err(Error::BadArtifact)?;
        Ok(Prepared { leaves, code })
    }

    /// **Admit every family of a directory** (`docs/proof-format.md` §3.6,
    /// `docs/family-key.md` §8): each manifest it holds
    /// ([`crate::Dir::manifests`]), stored under its key (F3,
    /// `morps_artifact::family::manifest_file_name`), admitted with the
    /// artifacts it names ([`Self::admit_family`]), each found under its
    /// hash (`morps_artifact::file::artifact_file_name`) — which is how a
    /// proof's header finds it. Every artifact of the directory is some
    /// family's. Returns the keys, in the order given. The same directory's
    /// `.cart` files are the store's ([`MatrixStore::from_files`]), built
    /// before the decider.
    ///
    /// # Errors
    ///
    /// [`Error::BadArtifact`] for a manifest or an artifact stored under
    /// another name than its key or hash; [`Error::MissingRole`] for a role
    /// whose artifact the directory lacks; [`Error::NotInFamily`] for an
    /// artifact no manifest names; and [`Self::admit_family`]'s.
    pub fn admit_dir(&mut self, dir: &crate::Dir) -> Result<Vec<[u8; 32]>> {
        let named = |p: &std::path::Path, name: &str| p.file_name().is_some_and(|n| *n == *name);
        for (p, bytes) in &dir.artifacts {
            if !named(p, &artifact_file_name(&Hashed::of(bytes).hash())) {
                return Err(Error::BadArtifact(format!("{} is stored under another name than its hash", p.display())));
            }
        }
        let mut keys = Vec::new();
        let mut named_by = std::collections::HashSet::new();
        for (p, bytes) in &dir.manifests {
            let m = Manifest::decode(bytes).map_err(Error::Manifest)?;
            let name = morps_artifact::family::manifest_file_name(&m.key());
            if !named(p, &name) {
                return Err(Error::BadArtifact(format!("{} is stored under another name than its key, {name}", p.display())));
            }
            let arts = m
                .hashes()
                .iter()
                .enumerate()
                .map(|(r, h)| {
                    named_by.insert(*h);
                    dir.artifacts.iter().find(|(p, _)| named(p, &artifact_file_name(h))).map(|(_, b)| &b[..]).ok_or(Error::MissingRole(RoleId(r as u32)))
                })
                .collect::<Result<Vec<_>>>()?;
            keys.push(self.admit_family(bytes, &arts)?);
        }
        match dir.artifacts.iter().map(|(_, b)| Hashed::of(b).hash()).find(|h| !named_by.contains(h)) {
            Some(h) => Err(Error::NotInFamily(h)),
            None => Ok(keys),
        }
    }

    /// **The family admitted under `key`**.
    ///
    /// # Errors
    ///
    /// [`Error::Key`] if none was.
    pub fn family(&self, key: &[u8; 32]) -> Result<&Manifest> {
        self.families.get(key).ok_or(Error::Key { found: *key })
    }

    /// **The role of the artifact of hash `hash` in the family the public
    /// item `public` is keyed with** (F7).
    ///
    /// # Errors
    ///
    /// [`Error::Key`] for a key no admitted family has, [`Error::NotInFamily`]
    /// for an artifact that is no role of it.
    fn role_in(&self, public: &[u8], hash: &[u8; 32]) -> Result<RoleId> {
        let found: [u8; 32] = public.get(..32).and_then(|k| k.try_into().ok()).ok_or(Error::File(morps_artifact::file::FileError::Public(public.len())))?;
        self.family(&found)?.role_of(hash).ok_or(Error::NotInFamily(*hash))
    }

    /// **The level artifact admitted under its hash `key`**, decoded, in its mode.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownArtifact`] if none was.
    pub fn admitted(&self, key: &[u8; 32]) -> Result<&Admitted> {
        self.prepared(key).map(|(a, _)| a)
    }

    /// The artifact admitted under `key` and what admission built of it.
    fn prepared(&self, key: &[u8; 32]) -> Result<(&Admitted, &Prepared)> {
        self.artifacts.get(key).map(|(a, p)| (a, p)).ok_or(Error::UnknownArtifact(*key))
    }

    /// The store this decider resolves against.
    pub fn store(&self) -> &MatrixStore {
        &self.store
    }

    /// **A test oracle: an accumulator's matrix claims against the
    /// files.** [`Self::decide`] needs none of it (its outputs are the
    /// files' values); a test holds the accumulator a prover or the native
    /// verifier built against them. Every
    /// [`MatClaim`](morps_core::claim::MatClaim) of `acc`, one per
    /// matrix in configuration order, against the file `cfg.digests`
    /// names for it — the file placed as the configuration declares it
    /// ([`ProofConfig::placed`]). A matrix carried at the level's dims
    /// sits at the low corner of [`ProofConfig::dims`], which a level
    /// holds it at and refuses to hold it anywhere else; its claim sits
    /// at its claim dims (`morps_snark::CompiledShape::claim_dims`), inside the
    /// level's, and is read there zero-extended — the high coordinates
    /// its host did not walk. A
    /// matrix carried at its own cubes is its file at exactly those
    /// cubes, and its claim is at them (`docs/recursion.md`
    /// §3.7).
    ///
    /// # Errors
    ///
    /// [`Error::UnknownMatrix`] for a declared hash no file answers for,
    /// [`Error::Shape`] for a matrix or a claim wider than the level's
    /// cubes, [`Error::Verify`] for an accumulator of the wrong width or a
    /// claim that is not a tensor claim ([`VerifyError::Setup`]), and for a
    /// false one, `Reject { at: "matrix claim", index }` naming the matrix.
    #[cfg(any(test, feature = "testing"))]
    pub fn decide_claims(&self, cfg: &ProofConfig, acc: &Accumulator) -> Result<()> {
        if acc.claims.len() != cfg.n_matrices() {
            return Err(setup(format!("{} matrix claims for {} declared matrices", acc.claims.len(), cfg.n_matrices())));
        }
        if cfg.placed.len() != cfg.n_matrices() {
            return Err(setup(format!("{} placements for {} declared matrices", cfg.placed.len(), cfg.n_matrices())));
        }
        let (rows, cols) = cfg.dims;
        for (k, cl) in acc.claims.iter().enumerate() {
            if !cl.is_tensor() {
                return Err(setup(format!("claim {k} is not a tensor claim")));
            }
            if let morps_core::claim::Placed::Own(r, c) = cfg.placed[k] {
                let file = crate::leaf::cubes(&self.store, &cfg.digests[k])?;
                if file != (r, c) || (cl.at.rows().len(), cl.at.cols().len()) != (r, c) {
                    return Err(Error::Shape {
                        what: format!(
                            "matrix {k} is carried at its own ({r}, {c}): the file is {file:?}, the claim at {} x {}",
                            cl.at.rows().len(),
                            cl.at.cols().len()
                        ),
                    });
                }
                if crate::leaf::mle(&self.store, &cfg.digests[k], Placement::Own, cl.at.rows(), cl.at.cols())? != cl.value {
                    return Err(VerifyError::Reject { at: "matrix claim", index: k }.into());
                }
                continue;
            }
            if cl.at.rows().len() > rows || cl.at.cols().len() > cols {
                return Err(Error::Shape {
                    what: format!("claim {k} is at {} x {} variables, the level at {rows} x {cols}", cl.at.rows().len(), cl.at.cols().len()),
                });
            }
            let file = crate::leaf::cubes(&self.store, &cfg.digests[k])?;
            if file.0 > rows || file.1 > cols {
                return Err(Error::Shape { what: format!("matrix {k} is {} x {}, wider than the level", file.0, file.1) });
            }
            let placement = Placement::Own.within(file, 0, cfg.dims);
            let (x, y) = (lift_point(cl.at.rows(), rows), lift_point(cl.at.cols(), cols));
            if crate::leaf::mle(&self.store, &cfg.digests[k], placement, &x, &y)? != cl.value {
                return Err(VerifyError::Reject { at: "matrix claim", index: k }.into());
            }
        }
        Ok(())
    }

    /// **A test oracle: an accumulator's owed claims against the files**
    /// (`docs/recursion.md` §4.5), as [`Self::decide_claims`] is for its
    /// matrix claims. Each is a deferred call at
    /// a public point, named by its id, its param and its digest
    /// ([`morps_core::claim::DeferredCall`]), so it is decided exactly as
    /// the call would be answered — the digest resolved through the store
    /// and the file evaluated with the shape the id selects ([`EvalShape`]). A matrix is read at the placement its call
    /// declares in its param, exactly as the call's own leaf reads it; a
    /// contraction at its vector's file's own cubes. Nothing is
    /// inferred from a size.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownMatrix`] for a digest no file answers for,
    /// [`Error::Shape`] for a point or a param the file does not fit,
    /// and [`Error::Verify`]: `Reject { at: "owed claim", index }` naming
    /// the claim when one is simply false, a [`VerifyError::Setup`] when
    /// its id is no deferred evaluation.
    #[cfg(any(test, feature = "testing"))]
    pub fn decide_owed(&self, acc: &Accumulator) -> Result<()> {
        for (k, cl) in acc.owed.iter().enumerate() {
            let c = &cl.call;
            let width = |what: &str| Error::Shape { what: format!("owed claim {k} ({}): {what}", c.id) };
            let got = match self.leaves.shape(&c.id) {
                Some(EvalShape::Mle) => {
                    let (dims, placement) = Placement::from_param(&c.param).map_err(|e| width(&e))?;
                    if cl.point.len() != dims.0 + dims.1 {
                        return Err(width("a point that is not its declared cubes"));
                    }
                    let (x, y) = cl.point.split_at(dims.0);
                    crate::leaf::mle(&self.store, &c.digest, placement, x, y)?
                }
                Some(EvalShape::Contract) => {
                    let con = Contraction::decode(&c.param)?;
                    self.store.with_matrix(&c.digest, |m| {
                        if m.num_cols() != 1 || m.num_rows() != 1u64 << con.index_bits() {
                            return Err(width("a contracted vector's file is not the call's index"));
                        }
                        con.eval_column(&SparseColumn::of(m)?, &cl.point)
                    })??
                }
                _ => return Err(setup(format!("owed claim {k} names {}, which is no deferred evaluation", c.id))),
            };
            if got != cl.value {
                return Err(VerifyError::Reject { at: "owed claim", index: k }.into());
            }
        }
        Ok(())
    }

    /// Which calls this decider will answer, by index into `tape.calls`.
    #[cfg(any(test, feature = "testing"))]
    pub fn matrix_calls(tape: &Tape) -> Vec<usize> {
        tape.calls.iter().enumerate().filter(|(_, c)| c.matrix.is_some()).map(|(i, _)| i).collect()
    }

    /// Run `artifact`'s tape against one proof, deciding it. `sponge` is
    /// the caller's: a whole verifier's run starts it as
    /// `Transcript::keyed(Keyed::new(label, &key))`, `key` the key of
    /// the artifact's family. The tape's inputs are the
    /// public item `sponge` absorbed ([`interp::public_inputs`]): a tape
    /// reading more than it holds is refused. A tape runner for tests:
    /// its outputs are whatever the supplied leaves make them.
    #[cfg(any(test, feature = "testing"))]
    pub fn run<R: Replay>(&self, artifact: &impl KeyedTape, req: &Request<'_>, sponge: &mut Transcript, replay: R) -> Result<Vec<F128>> {
        let (tape, mut tables) = (artifact.tape(), Tables::default());
        let inputs = interp::public_inputs(tape.inputs, sponge)?;
        let built = tape
            .calls
            .iter()
            .enumerate()
            .map(|(i, c)| c.matrix.map(|e| tables.build(&self.store, &self.leaves, i, c, e as usize, &tape.matrices[e as usize])).transpose())
            .collect::<Result<Vec<_>>>()?;
        self.with_leaves(tape, &built, &req.answers(), |leaves| {
            let inst = interp::Instance { leaves, inputs: &inputs };
            interp::run(artifact.tape(), &inst, &mut interp::Queries::none(), sponge, replay).map_err(Error::Verify)
        })
    }

    /// **[`Self::decide`]'s run over a parsed file, for tests**: the
    /// level admitted under `key`, run with `keyed`'s label and public
    /// item as given — no header, so no [`Expected`] — every check
    /// [`Self::decide`] makes after the header's. Returns the run and the
    /// sponge after the whole proof.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownArtifact`], and [`Self::decide`]'s after the
    /// header's.
    #[cfg(any(test, feature = "testing"))]
    pub fn run_proof(&self, key: &[u8; 32], keyed: Keyed<'_>, file: &ProofFile) -> Result<(ProofWalk, Transcript)> {
        let (admitted, p) = self.prepared(key)?;
        self.run_in(admitted.content(), p, keyed, file)
    }

    /// The run [`Self::decide`] makes over a pure-pad level's artifact
    /// (`docs/zk-pads.md` §7.2): its compiled tape interpreted in the padded
    /// meaning at the mode's pad scale (`morps_core::interp::run_proof`),
    /// every matrix from its file (`level.system` among them, by its content
    /// hash), the leaves `pcs.p_hat` and the vector MLEs from their params,
    /// the opening's row half from `ū`; then the opening's relations
    /// decided and its query half.
    fn run_in(&self, art: &Content, p: &Prepared, keyed: Keyed<'_>, file: &ProofFile) -> Result<(ProofWalk, Transcript)> {
        let (run, _, sponge) = self.walk_in(art, p, keyed, file)?;
        if let Some(j) = run.checks.iter().position(|c| !c.is_zero()) {
            return Err(VerifyError::Reject { at: "opening", index: j }.into());
        }
        Ok((run, sponge))
    }

    /// `run_in` with the opening's terminal undecided: the run and its
    /// atoms, nothing decided but the query set, and the sponge
    /// where the tape left it.
    fn walk_in(&self, art: &Content, p: &Prepared, keyed: Keyed<'_>, file: &ProofFile) -> Result<(ProofWalk, interp::Atoms<F128>, Transcript)> {
        let public = keyed.public;
        public_len_is_the_roles(art, public.len())?;
        self.role_in(public, &art.hash)?;
        let answers = Answers::of(&art.tape, &file.stream).map_err(setup)?;
        let answer = |(i, (call, k)): (usize, (&LeafCall, &Call))| match k {
            Call::File => Ok(Answer::File),
            _ => answers
                .leaf(i, &call.id)
                .map(Answer::Leaf)
                .ok_or_else(|| setup(format!("call {i} ({}) names no matrix and is no call of the opening's row half", call.id))),
        };
        let each = art.tape.calls.iter().zip_eq(answers.calls()).enumerate().map(answer).collect::<Result<Vec<_>>>()?;
        let mut sponge = Transcript::keyed(keyed);
        let (run, atoms, _) = self.with_leaves(&art.tape, &p.leaves, &each, |leaves| {
            morps_artifact::calls::run(art, &p.code, leaves, file, &mut sponge, morps_core::query::PlainHash).map_err(Error::Verify)
        })?;
        Ok((run, atoms, sponge))
    }

    /// **The level's tape run over a proof, deciding nothing**: the
    /// artifact admitted under `key` run in its padded meaning over
    /// `file`'s stream exactly as [`Self::run_proof`] runs it (the key
    /// check, every leaf the decider's), returning
    /// the run — every relation as a row over the commitment, the opening's
    /// row half's among them, none decided — and the run's atoms as the
    /// plain meaning reads them (`morps_core::interp::run_proof`).
    /// For a caller that evaluates the level's relations itself: the
    /// compile step's differential (`docs/zk-pads.md` §16), which
    /// compares them with the compiled system's at chosen committed values.
    ///
    /// # Errors
    ///
    /// As [`Self::run_proof`], less the opening's terminal.
    #[cfg(any(test, feature = "testing"))]
    pub fn walk(&self, key: &[u8; 32], keyed: Keyed<'_>, file: &ProofFile) -> Result<(ProofWalk, interp::Atoms<F128>)> {
        let (admitted, p) = self.prepared(key)?;
        self.walk_in(admitted.content(), p, keyed, file).map(|(r, a, _)| (r, a))
    }

    /// **Decide a level from its proof file's bytes**
    /// (`docs/proof-format.md` §4 E, `docs/recursion.md` §7.3,
    /// `docs/verifier-artifact-format.md` §10): the whole decision on a
    /// proof with no parent. The header's artifact hash selects an
    /// admitted artifact ([`Error::UnknownArtifact`] if none is), whose
    /// [`FileShape`](morps_artifact::file::FileShape) — its tape, the
    /// opening record its query half states, its salt among it, nothing
    /// else — the bytes are parsed under. Then the recursion's outermost
    /// check (`docs/family-key.md` §7.2, F7): the key the proof's
    /// transcript absorbed must be an admitted family's, the artifact a
    /// role of it, and that role `expect.role`. The header must meet
    /// `expect`: its label is `expect.label` and its state is one
    /// `expect.state` admits ([`State::admits`]). Then the artifact's compiled tape run in its padded meaning at
    /// its mode's pad scale over the stream (`morps_core::interp::run_proof`)
    /// on a sponge keyed with the header's label and public item (a state
    /// other than the one the proof ran at moves the sponge), the opening's
    /// query set, over the proof's trailer as advice
    /// (`morps_core::query::Opened::advice`) and the PCS's code
    /// (`morps_core::code::OpeningCode`).
    ///
    /// **Every call is the decider's**: a matrix from its file
    /// (`level.system` among them, by its content hash); the vector MLEs
    /// from their params; the opening's row half from its calls' params and
    /// the stream's `ū` (`morps_artifact::leaf::RowLeaves`); `pcs.p_hat`
    /// from its param, its coefficients its call's arguments. The
    /// opening's row half's relations must hold and the query half's
    /// tables must accept.
    ///
    /// **What the level hands on is decided in the same run.** Admission
    /// held every output of the tape to constants, the public item,
    /// challenges and the outputs of calls the files answer
    /// ([`Error::Undecided`]): the lincheck's point, each host's row point
    /// and its matrices' values, the statement-folded and owed claims, the
    /// fold's point and terminals. So the outgoing accumulator — its
    /// matrix claims and its owed claims, the ones about the level's
    /// children among them — is the files' values at the run's challenges,
    /// true by construction (`docs/accumulation-soundness.md` §1.4), and an
    /// `Ok` leaves the caller nothing to check.
    ///
    /// # Errors
    ///
    /// [`Error::File`] for bytes off the shape or a public item of another
    /// length than the role's, before anything runs;
    /// [`Error::UnknownArtifact`]; [`Error::Key`] for a proof under no
    /// admitted family's key, [`Error::NotInFamily`] for an artifact that
    /// is no role of that family, [`Error::Role`] for another role than
    /// `expect`'s, then [`Error::Label`], [`Error::Params`] and
    /// [`Error::State`] for a header `expect` does not admit, all before
    /// anything runs;
    /// [`Error::Verify`] for a stream the tape refuses, an opening relation
    /// that fails (`Reject { at: "opening", index }`) or a query half that
    /// refuses; and a matrix's refusals.
    pub fn decide(&self, bytes: &[u8], expect: Expected<'_>) -> Result<Decided> {
        let key = Header::artifact_of(bytes).map_err(Error::File)?;
        let (admitted, p) = self.prepared(&key)?;
        self.decide_in(admitted.content(), p, bytes, expect)
    }

    /// [`Self::decide`] over a pure-pad level's artifact.
    fn decide_in(&self, art: &Content, p: &Prepared, bytes: &[u8], expect: Expected<'_>) -> Result<Decided> {
        let shape = art.file_shape().map_err(Error::File)?;
        let (header, file) = ProofFile::parse(bytes, &shape).map_err(Error::File)?;
        public_len_is_the_roles(art, header.public.len())?;
        let role = self.role_in(&header.public, &art.hash)?;
        if role != expect.role {
            return Err(Error::Role { expected: expect.role, found: role });
        }
        if header.label != expect.label {
            return Err(Error::Label { expected: expect.label.to_vec(), found: header.label });
        }
        if params_of(&header.public) != expect.params {
            return Err(Error::Params { expected: expect.params.to_vec(), found: params_of(&header.public).to_vec() });
        }
        if !expect.state.admits(&header.public) {
            return Err(Error::State { expected: expect.state, found: header.public });
        }
        let (run, sponge) = self.run_in(art, p, Keyed::new(&header.label, &header.public), &file)?;
        Ok(Decided { header, run, sponge })
    }

    /// Resolve the table, view each admitted leaf's matrix, and hand the
    /// full leaf list to `f` — the part of a run that is the decider's.
    ///
    /// `built` holds the admitted leaf of each call naming a matrix
    /// ([`Prepared`]); `answers` says who answers each call ([`Answer`]); the
    /// list handed to `f` has one leaf a call, in call order.
    fn with_leaves<T>(&self, tape: &Tape, built: &[Option<AdmittedLeaf>], answers: &[Answer<'_>], f: impl FnOnce(&[&dyn Leaf]) -> Result<T>) -> Result<T> {
        if answers.len() != tape.calls.len() {
            return Err(setup(format!("the tape has {} calls, {} leaves were supplied", tape.calls.len(), answers.len())));
        }
        // The store validated every file and hashed every matrix when it
        // indexed them, and admission resolved each: these are views.
        let carts: Vec<CartArtifact<'_>> = tape.matrices.iter().map(|h| Ok(self.store.file_for(h)?.0.artifact())).collect::<Result<_>>()?;
        let matrices: Vec<Matrix<'_>> = tape
            .matrices
            .iter()
            .zip_eq(&carts)
            .map(|(h, cart)| cart.matrix(self.store.file_for(h)?.1).map_err(|e| Error::BadArtifact(e.to_string())))
            .collect::<Result<_>>()?;
        let viewed: Vec<Option<MatrixLeaf<'_>>> = tape
            .calls
            .iter()
            .zip_eq(built.iter().zip_eq(answers))
            .enumerate()
            .map(|(i, (call, (b, answer)))| match (b, answer) {
                (Some(leaf), Answer::File) => Ok(Some(MatrixLeaf { leaf, matrix: &matrices[leaf.entry] })),
                (None, Answer::Leaf(_)) => Ok(None),
                (Some(_), Answer::Leaf(_)) => {
                    Err(setup(format!("call {i} ({}) names a matrix, so the artifact answers it — a supplied leaf there would override the file", call.id)))
                }
                (None, Answer::File) => Err(setup(format!("call {i} ({}) has no matrix reference, so it needs a supplied leaf", call.id))),
            })
            .collect::<Result<_>>()?;
        let leaves: Vec<&dyn Leaf> = viewed
            .iter()
            .zip_eq(answers)
            .filter_map(|(b, answer)| match (b, answer) {
                (Some(m), _) => Some(m as &dyn Leaf),
                (None, Answer::Leaf(l)) => Some(*l),
                _ => None,
            })
            .collect();
        f(&leaves)
    }
}

/// **The tables admitted leaves evaluate through**, each by its matrix's
/// content hash: a contracted vector's stored entries ([`SparseColumn`]),
/// and an all-`Affine` matrix's nodes ([`morps_cart::Matrix::affine_mle`]).
/// Each a function of the matrix
/// alone, built once a decider and kept; filled only where the matrix has
/// just been resolved under that hash, so never trusted for another.
#[derive(Default)]
struct Tables {
    columns: HashMap<[u8; 32], Arc<SparseColumn>>,
    affine: HashMap<[u8; 32], Arc<morps_cart::AffineMle>>,
}

impl Tables {
    /// **Call `i`'s leaf**, of matrix table entry `entry` with content hash
    /// `hash`, from the store's file: its shape the leaf table's, its param
    /// decoded and checked against the matrix, its tables built.
    ///
    /// # Errors
    ///
    /// A matrix the store does not hold, a call whose id has no shape, or
    /// a param or matrix the shape refuses.
    fn build(&mut self, store: &MatrixStore, kinds: &LeafTable, i: usize, call: &LeafCall, entry: usize, hash: &[u8; 32]) -> Result<AdmittedLeaf> {
        let (file, at, _) = store.file_for(hash)?;
        let cart = file.artifact();
        let matrix = &cart.matrix(at).map_err(|e| Error::BadArtifact(e.to_string()))?;
        let (id, shape) = kinds
            .get(&call.id)
            .and_then(|k| Some((k.id, k.shape?)))
            .ok_or_else(|| setup(format!("call {i} names matrix context under id {:?}, which the decider has no shape for", call.id)))?;
        let shape_err = |e: String| Error::Shape { what: format!("call {i}: {e}") };
        let eval = match shape {
            EvalShape::Mle => {
                // The call's cubes and how the file's matrix sits in them,
                // both as declared: a size mismatch the param does not
                // account for is refused, never read as a lift.
                let (dims, placed) = Placement::from_param(&call.param).map_err(|e| setup(format!("call {i} ({}): {e}", call.id)))?;
                let file = crate::leaf::cubes_of(matrix).map_err(|e| shape_err(e.to_string()))?;
                crate::leaf::check_placement(placed, file, dims).map_err(|e| shape_err(e.to_string()))?;
                if call.inputs.len() != dims.0 + dims.1 {
                    return Err(Error::Shape { what: format!("call {i} has {} inputs for {} x {} variables", call.inputs.len(), dims.0, dims.1) });
                }
                match cached(&mut self.affine, hash, || matrix.affine_mle().ok_or(())) {
                    Ok(mle) => Eval::Affine { split: dims.0, placement: placed, mle },
                    Err(()) => Eval::Mle { split: dims.0, placement: placed },
                }
            }
            EvalShape::Linear => {
                // `param = [n_in, n_out]` is the matrix's dimensions, and
                // `Matrix::apply` is the whole of the evaluation.
                let dims = match call.param.as_slice() {
                    [n_in, n_out] => (n_in.to_u128(), n_out.to_u128()),
                    _ => return Err(setup(format!("call {i}: a Linear-shaped leaf needs param [n_in, n_out], this one has {} entries", call.param.len()))),
                };
                if dims != (matrix.num_cols() as u128, matrix.num_rows() as u128) {
                    return Err(Error::Shape {
                        what: format!("call {i} wants a {} x {} matrix, its matrix is {} x {}", dims.1, dims.0, matrix.num_rows(), matrix.num_cols()),
                    });
                }
                Eval::Linear
            }
            EvalShape::Contract => {
                if matrix.num_cols() != 1 {
                    return Err(Error::Shape { what: format!("call {i} contracts a vector, its matrix has {} columns", matrix.num_cols()) });
                }
                let c = Contraction::decode(&call.param).map_err(|e| setup(format!("call {i}: {e}")))?;
                if matrix.num_rows() != 1u64 << c.index_bits() {
                    return Err(Error::Shape { what: format!("call {i} contracts over 2^{} entries, its vector has {}", c.index_bits(), matrix.num_rows()) });
                }
                Eval::Contract(c, cached(&mut self.columns, hash, || SparseColumn::of(matrix))?)
            }
        };
        Ok(AdmittedLeaf { id, entry, param: call.param.clone(), eval })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_cart::AlignedBytes;
    use morps_core::trace::{Build, NodeId};
    use morps_core::wire::ProofReader;
    use morps_snark::testing::on_disk::{SEED, on_disk_pads, world};

    /// **The query half runs on the tape, over the trailer**: the decider's
    /// run ends where the native verifier does, its `ū` is the stream's at
    /// its offset, and a trailer with one opened symbol moved is refused by
    /// the tape's tables.
    #[test]
    fn the_query_half_runs_on_the_tape() {
        let files = on_disk_pads::<Pads>(&world(SEED)).files;
        let mut store = MatrixStore::new();
        for (i, cart) in files.carts.iter().enumerate() {
            store.add(format!("{i}.cart").into(), AlignedBytes::from_slice(cart)).unwrap();
        }
        let mut decider = Decider::new(store, LeafTable::new(&[morps_core::leaf::KINDS, morps_artifact::leaf::KINDS]));
        let key = decider.admit(&files.artifact).expect("the artifact admits");
        let (admitted, p) = decider.prepared(&key).expect("admitted");
        let art = admitted.content();
        let shape = art.file_shape().expect("the file's shape");
        let (header, file) = ProofFile::parse(&files.proof, &shape).expect("the file parses");
        let keyed = Keyed::new(&header.label, &header.public);
        let (_, _, mut after) = decider.walk_in(art, p, keyed, &file).expect("the tape runs");
        assert_eq!(after.challenge(), files.after, "the decider ends where the native verifier does");
        let mut cols: Vec<_> = file.opened.columns().map(|(salt, c)| (*salt, c.to_vec())).collect();
        cols[0].1[0] += F128::ONE;
        let moved = ProofFile {
            stream: file.stream.clone(),
            opened: morps_core::query::Opened::from_parts(cols, file.opened.siblings().to_vec()),
            deferred: file.deferred.clone(),
        };
        assert!(matches!(decider.walk_in(art, p, keyed, &moved), Err(Error::Verify(VerifyError::Reject { at: "pcs merkle", .. }))), "a moved opened symbol");
    }

    /// **The row half's params are the verifier's** (L11,
    /// `docs/verifier-artifact-format.md` §7.1): a `pcs.p_hat` cell repeated or
    /// past its cube and a `pcs.row_mle` piece past the row are refused at
    /// admission; two `pcs.p_hat` cells swapped, or a `pcs.row_mle` piece read
    /// one element on, are admitted, and the honest prover's proof under that
    /// artifact's key is refused by its run.
    #[test]
    fn the_row_halfs_params_bind_the_run() {
        use morps_artifact::artifact::{Artifact, Rule};
        use morps_snark::testing::on_disk::{Inputs, WorldProof};
        let w = world(SEED);
        let lv = WorldProof::<Pads>::new(&w);
        let honest = lv.artifact(&w);
        let mut store = MatrixStore::new();
        for (i, cart) in lv.carts(&w).iter().enumerate() {
            store.add(format!("{i}.cart").into(), AlignedBytes::from_slice(cart)).unwrap();
        }
        let mut decider = Decider::new(store, LeafTable::new(&[morps_core::leaf::KINDS, morps_artifact::leaf::KINDS]));
        let edited = |id: &str, edit: &dyn Fn(&mut Vec<F128>)| {
            let mut art = Artifact::<Pads>::decode(&honest).unwrap();
            edit(&mut art.tape.calls.iter_mut().find(|c| c.id == id).expect("the call").param);
            art.encode()
        };
        let one = F128::ONE;
        let err = decider
            .admit(&edited(morps_artifact::leaf::ROW_MLE, &|p| *p.last_mut().unwrap() = F128::from_u128(1 << 20)))
            .expect_err("a row_mle piece past the row");
        assert!(matches!(err, Error::Artifact(ref e) if e.rule == Rule::L11), "a row_mle piece past the row: {err}");
        // The call one argument short: refused by its count.
        let why = "pcs.row_mle's point";
        let mut art = Artifact::<Pads>::decode(&honest).unwrap();
        art.tape.calls.iter_mut().find(|c| c.id == morps_artifact::leaf::ROW_MLE).expect("the call").inputs.pop();
        let err = decider.admit(&art.encode()).expect_err(why);
        assert!(matches!(err, Error::Artifact(ref e) if e.rule == Rule::L11 && e.msg.starts_with(why)), "{why} one short: {err}");
        let what = "a row_mle piece read one on";
        let key = decider
            .admit(&edited(morps_artifact::leaf::ROW_MLE, &|p| {
                p[2] += one;
                p[3] = F128::from_u128(p[3].to_u128() - 1);
            }))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let family = Manifest::one(key).key();
        let (_, file) = lv.prove(&w, &Inputs::of(&w, 2), &family);
        let got = decider.run_proof(&key, Keyed::new(morps_snark::testing::on_disk::LABEL, &family), &file);
        assert!(matches!(got, Err(Error::Verify(VerifyError::Reject { at: "opening", .. }))), "{what}: the honest proof under the moved params is accepted");
        let key = decider.admit(&honest).unwrap();
        let family = Manifest::one(key).key();
        let (_, file) = lv.prove(&w, &Inputs::of(&w, 2), &family);
        decider.run_proof(&key, Keyed::new(morps_snark::testing::on_disk::LABEL, &family), &file).expect("the honest artifact's run accepts");
    }

    /// **What a level hands on is decided, or the artifact is refused**
    /// (`Error::Undecided`): an output moved onto a sent element, onto the
    /// opening's row claim (a call the proof answers) or onto a challenge
    /// times a sent element is refused at admission. Admitted around the
    /// check, the honest prover's proof under that artifact's key runs to
    /// an accept whose output is the prover's element, which no check of
    /// the run reads: the hole the check closes.
    #[test]
    fn an_output_the_run_does_not_compute_is_refused() {
        use morps_snark::testing::on_disk::{Inputs, LABEL, WorldProof};
        let w = world(SEED);
        let lv = WorldProof::<Pads>::new(&w);
        let honest = lv.artifact(&w);
        let mut store = MatrixStore::new();
        for (i, cart) in lv.carts(&w).iter().enumerate() {
            store.add(format!("{i}.cart").into(), AlignedBytes::from_slice(cart)).unwrap();
        }
        let mut decider = Decider::new(store, LeafTable::new(&[morps_core::leaf::KINDS, morps_artifact::leaf::KINDS]));
        let art = Artifact::<Pads>::decode(&honest).unwrap();
        // The last output: a file's value (a fold terminal), as the
        // honest artifact has it.
        let j = art.tape.outputs.len() - 1;
        assert!(undecided(&art.tape).is_none(), "the honest artifact hands on only what its run computes");
        let row_mle = art.tape.calls.iter().position(|c| c.id == morps_artifact::leaf::ROW_MLE).expect("the row claim's call") as u32;
        type Make = fn(&Build, u32) -> NodeId;
        let cases: [(&str, Make, &str); 3] = [
            ("a sent element", |nb, _| nb.msg(0), "a sent element"),
            ("the row claim", |nb, row| nb.leaf(row, 0), "a call no file answers"),
            ("a challenge times a sent element", |nb, _| nb.mul(nb.ch(0), nb.msg(0)), "a sent element"),
        ];
        for (what, node, reads) in cases {
            let mut moved = Artifact::<Pads>::decode(&honest).unwrap();
            let nb = Build::on(std::mem::take(&mut moved.tape.dag));
            moved.tape.outputs[j] = node(&nb, row_mle);
            moved.tape.dag = nb.dag();
            let bytes = moved.encode();
            assert_eq!(decider.admit(&bytes), Err(Error::Undecided { output: j, reads }), "{what}");
            // Around the check, as admission was before it.
            let art = Hashed::of(&bytes);
            let key = art.hash();
            let admitted = Admitted::admit(art).unwrap_or_else(|e| panic!("{what}: {e}"));
            let prepared = decider.prepare(&admitted).unwrap_or_else(|e| panic!("{what}: {e}"));
            decider.artifacts.insert(key, (admitted, prepared));
            let family = Manifest::one(key).key();
            decider.families.insert(family, Manifest::one(key));
            let (_, file) = lv.prove(&w, &Inputs::of(&w, 2), &family);
            let (run, _) = decider.run_proof(&key, Keyed::new(LABEL, &family), &file).unwrap_or_else(|e| panic!("{what}: {e}"));
            if what == "a sent element" {
                let first = ProofReader::new(&file.stream).next(1).expect("an element")[0];
                assert_eq!(run.outputs[j], first, "{what}: the run hands on the prover's element");
            }
        }
    }
}
