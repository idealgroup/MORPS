//! The key directory (`docs/recursion.md` §9.2): an artifact and its CART
//! files — `S` (`MORPSA20` or `MORPSC20`, under its hash) and the CART files
//! of its objects, its `level.system` among them ([`kept`], [`found`]),
//! keygen's output kept ([`keygen`]) — in one directory of
//! `docs/proof-format.md` §3.6's layout; a family's the same, a role each
//! ([`kept_family`], [`found_family`], [`keygen_family`],
//! `docs/family-setup.md` §5), the one-role functions them at a family of one.
//!
//! The directory is data here: [`Files`], its files by name. [`kept`] and
//! [`found`] work on that and do no IO, [`Files::encode`] writes it as one
//! string of bytes (`MORPSD01`); [`read`] and [`write()`] move it to and from
//! disk, and [`keygen`], the one caller of the finder, runs keygen through a
//! directory with them. A setup's roles' objects are built and assembled here
//! (`docs/family-setup.md` §6.2: `objects`, `child_shape`). A child is
//! rebuilt from its proof file by `reload`, what it rebuilds and checks being
//! `docs/proof-format.md` §8; a child whose artifact is not its group's
//! role's is refused.

use crate::recursion::LevelMode;
use morps_field::ZipEq;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::system::SystemFileError;
use crate::wiring::padded::Plan;
use morps_artifact::artifact::{ArtifactError, Content};
use morps_artifact::file::{ARTIFACT_EXT, FileError, ProofFile, artifact_file_name};
use morps_cart::AlignedBytes;
use morps_cart::store::{MatrixStore, StoreError};
use morps_core::F128;
use morps_core::VerifyError;
use morps_core::absorb::Image;
use morps_core::artifact::Hashed;
use morps_core::transcript::Keyed;

use super::consumer::{ScConsumer, ScStep};
use super::finder::{FamilySpec, RoleSpec};
use super::honest::{Below, Child, ChildFiles, ChildShape};
use super::prover_key;
use super::setup::{Key, ProverSetup};
use morps_iop::keccak::region::layout::HashLayout;

/// **Why a cache entry, a setup or a proof file is refused**: by what was
/// read — the directory, the artifact, a proof file, a CART file — and,
/// for a proof, the verifier's own [`VerifyError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// The directory holds no file of this name, or no CART file of a
    /// matrix the artifact names.
    Missing(String),
    /// The artifact does not decode.
    Artifact(ArtifactError),
    /// A proof file, named by `file`, does not parse.
    File {
        /// The file, or the child it is.
        file: String,
        /// Why.
        err: FileError,
    },
    /// A CART file, named by `file`, does not parse.
    Cart {
        /// The file.
        file: String,
        /// Why.
        err: morps_cart::Error,
    },
    /// The store's `level.system` file does not read back.
    System(SystemFileError),
    /// The store's SC matrices' file does not read back.
    ScFile(SystemFileError),
    /// A proof file, named by its argument, whose header names another
    /// artifact, label or public item.
    Header(String),
    /// A proof, named by `file`, is refused.
    Proof {
        /// The file, or the child it is.
        file: String,
        /// Why.
        err: VerifyError,
    },
    /// The artifact's PCS does not reach the deployed security target
    /// ([`morps_pcs::zk::Pcs::reaches`]).
    Insecure(morps_artifact::security::Insecure),
    /// The objects do not rebuild, or one disagrees with another: never a
    /// file's bytes alone.
    Setup(String),
    /// A directory's bytes do not decode ([`Files::decode`]).
    Directory(String),
    /// The prover key is refused (`docs/setup-phase.md` §3.6).
    ProverKey(super::prover_key::KeyRefusal),
    /// The level shape a setup builds from `S` is not the one its level
    /// derives (`ProverSetup::records`).
    LevelShape,
    /// The SC file's `V` and `R` are not the rows the pass makes of `S`
    /// (`ProverSetup::records`).
    ScRows,
    /// A child's proof file, in slot `slot`, refused before proving.
    Child {
        /// The slot.
        slot: usize,
        /// Why.
        err: Box<LoadError>,
    },
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(name) => write!(f, "{name}: no such file"),
            Self::Artifact(e) => write!(f, "the artifact: {e}"),
            Self::File { file, err } => write!(f, "{file}: {err}"),
            Self::Cart { file, err } => write!(f, "{file}: {err}"),
            Self::System(e) => write!(f, "the artifact's level.system: {e}"),
            Self::ScFile(e) => write!(f, "the artifact's SC matrices: {e}"),
            Self::Header(file) => write!(f, "{file}: its header names another artifact, label or public item"),
            Self::Proof { file, err } => write!(f, "{file}: {err}"),
            Self::Insecure(e) => write!(f, "the artifact's PCS does not reach the deployed target: {e}"),
            Self::Setup(s) => f.write_str(s),
            Self::Directory(s) => write!(f, "the directory's bytes: {s}"),
            Self::ProverKey(e) => write!(f, "the prover key: {e}"),
            Self::LevelShape => f.write_str("the level shape built from S is not the one its level derives"),
            Self::ScRows => f.write_str("the SC file's V and R are not the rows the pass makes of S"),
            Self::Child { slot, err } => write!(f, "child {slot}: {err}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<String> for LoadError {
    fn from(s: String) -> Self {
        Self::Setup(s)
    }
}

impl From<&str> for LoadError {
    fn from(s: &str) -> Self {
        Self::Setup(s.to_string())
    }
}

impl From<ArtifactError> for LoadError {
    fn from(e: ArtifactError) -> Self {
        Self::Artifact(e)
    }
}

/// The magic a directory's bytes open with ([`Files::encode`]).
pub const DIRECTORY_MAGIC: &[u8; 8] = b"MORPSD01";

/// **A cache directory in memory**: its files' bytes by file name, what
/// [`read`] loads and [`write`](fn@write) stores, and what
/// [`Files::encode`] writes as one string of bytes.
/// Each file is held once, in aligned storage a store shares rather than
/// copies, so a clone copies no file.
#[derive(Clone, Default)]
pub struct Files(pub BTreeMap<String, Arc<AlignedBytes>>);

impl Files {
    /// The file `name`'s bytes.
    fn get(&self, name: &str) -> Result<&[u8], LoadError> {
        self.0.get(name).map(|b| &b[..]).ok_or_else(|| LoadError::Missing(name.to_string()))
    }

    /// The file `name`, `bytes` copied once into aligned storage, replacing
    /// any file of that name.
    pub fn insert(&mut self, name: String, bytes: &[u8]) {
        self.0.insert(name, Arc::new(AlignedBytes::from_slice(bytes)));
    }

    /// **A file handed in**: `name`, a plain file name (`docs/proof-format.md`
    /// §3.7) this directory does not hold yet, and `bytes`, copied once into
    /// aligned storage, so the caller's buffer may go as the next arrives.
    ///
    /// # Errors
    ///
    /// [`LoadError::Directory`] for a name that is not a plain file name or
    /// is held already.
    pub fn add(&mut self, name: String, bytes: &[u8]) -> Result<(), LoadError> {
        let err = |s: &str| Err(LoadError::Directory(format!("{name}: {s}")));
        if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\']) {
            return err("not a plain file name");
        }
        if self.0.contains_key(&name) {
            return err("a name held twice");
        }
        self.insert(name, bytes);
        Ok(())
    }

    /// **The directory as bytes** (`docs/proof-format.md` §3.7, `MORPSD01`):
    /// its files in name order, each its name and its bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = DIRECTORY_MAGIC.to_vec();
        out.extend((self.0.len() as u32).to_le_bytes());
        for (name, bytes) in &self.0 {
            out.extend((name.len() as u32).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend((bytes.len() as u64).to_le_bytes());
            out.extend(&bytes[..]);
        }
        out
    }

    /// **A directory from its bytes** ([`Self::encode`]), canonical: names
    /// in strictly increasing order, each a plain file name (`docs/proof-format.md`
    /// §3.7), and no byte after the last file.
    ///
    /// # Errors
    ///
    /// [`LoadError::Directory`] for any bytes [`Self::encode`] does not write.
    pub fn decode(bytes: &[u8]) -> Result<Self, LoadError> {
        let err = |s: &str| LoadError::Directory(s.to_string());
        let mut r = morps_core::bytes::Reader::new(bytes.strip_prefix(DIRECTORY_MAGIC).ok_or_else(|| err("not a MORPSD01 directory"))?);
        let truncated = || err("truncated");
        let mut files = Self::default();
        for _ in 0..r.u32().ok_or_else(truncated)? {
            let name = r.u32().and_then(|n| r.take(n as usize)).ok_or_else(truncated)?;
            let name = std::str::from_utf8(name).map_err(|_| err("a name that is not UTF-8"))?.to_string();
            if files.0.last_key_value().is_some_and(|(last, _)| *last >= name) {
                return Err(err("names out of order"));
            }
            let body = r.array().map(u64::from_le_bytes).and_then(|n| r.take(usize::try_from(n).ok()?)).ok_or_else(truncated)?;
            files.add(name, body)?;
        }
        if r.left() != 0 {
            return Err(err("bytes after the last file"));
        }
        Ok(files)
    }

    /// The files with extension `ext`, in name order.
    pub(crate) fn with_ext<'a>(&'a self, ext: &'a str) -> impl Iterator<Item = (&'a str, &'a [u8])> + 'a {
        self.0.iter().filter(move |(n, _)| Path::new(n).extension().is_some_and(|x| x == ext)).map(|(n, b)| (n.as_str(), &b[..]))
    }
}

/// **Read the directory `dir`** into memory: every file directly inside it.
///
/// # Errors
///
/// If the directory or an entry of it does not list
/// ([`morps_cart::list_dir`]), a name is not UTF-8, or a file does not read.
pub fn read(dir: &Path) -> Result<Files, String> {
    let mut files = Files::default();
    for path in morps_cart::list_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.into_iter().filter(|p| p.is_file()) {
        let name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("{}: not a UTF-8 name", path.display()))?;
        files.insert(name.to_string(), &std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?);
    }
    Ok(files)
}

/// **Write `files` as the directory `dir`**, replacing what was there:
/// written into a sibling directory and renamed into place.
///
/// # Errors
///
/// If a file does not write, or the directory does not rename.
pub fn write(dir: &Path, files: &Files) -> Result<(), String> {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let tmp = dir.with_extension(format!("tmp-{}-{nanos}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let written = std::fs::create_dir_all(&tmp)
        .map_err(|e| format!("{}: {e}", tmp.display()))
        .and_then(|()| files.0.iter().try_for_each(|(name, b)| std::fs::write(tmp.join(name), &b[..]).map_err(|e| format!("{name}: {e}"))));
    if let Err(e) = written {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    let _ = std::fs::remove_dir_all(dir);
    std::fs::rename(&tmp, dir).map_err(|e| {
        let _ = std::fs::remove_dir_all(&tmp);
        format!("{}: {e}", dir.display())
    })
}

use morps_field::hex::encode as hex;

// ------------------------------------------------------------- the store

/// A directory's CART files by content hash, in name order: the one store
/// ([`MatrixStore`]) a process shares (`docs/setup-phase.md` §3.8), every
/// file hashed and validated, its bytes the directory's, not a copy.
pub fn store_of(dir: &Files) -> Result<MatrixStore, LoadError> {
    let carts = dir.0.iter().filter(|(n, _)| Path::new(n).extension().is_some_and(|x| x == morps_cart::FILE_EXT));
    Ok(MatrixStore::from_files(carts.map(|(n, b)| (PathBuf::from(n), b.clone())))?)
}

/// **The store of `carts` prover keys vouch for** (`held`, their
/// [`prover_key::HeldCart`]s, a file two name once; `docs/setup-phase.md`
/// §3.2): each file framed,
/// its digest its name and its content hashes the key's, nothing checked,
/// validated or hashed. Only a trusting prover's setup reads it; every
/// other reader hashes ([`store_of`]), and a validating setup checks the
/// key's records against that store ([`vouched`]).
///
/// # Errors
///
/// [`LoadError::Missing`] for a file missing,
/// [`KeyRefusal::Cart`](prover_key::KeyRefusal::Cart) for a name that is no
/// digest, and as [`MatrixStore::add_held`].
pub(crate) fn held_store(carts: &Files, held: impl IntoIterator<Item = prover_key::HeldCart>) -> Result<MatrixStore, LoadError> {
    let (mut store, mut seen) = (MatrixStore::new(), std::collections::BTreeSet::new());
    for f in held.into_iter().filter(|f| seen.insert(f.name.clone())) {
        let bytes = carts.0.get(&f.name).ok_or_else(|| LoadError::Missing(f.name.clone()))?.clone();
        let digest = held_digest(&f.name).ok_or(LoadError::ProverKey(prover_key::KeyRefusal::Cart))?;
        store.add_held(PathBuf::from(f.name), bytes, digest, f.hashes)?;
    }
    Ok(store)
}

/// The digest a CART file's name states.
fn held_digest(name: &str) -> Option<[u8; 32]> {
    name.strip_suffix(&format!(".{}", morps_cart::FILE_EXT)).and_then(morps_field::hex::decode).and_then(|d| d.try_into().ok())
}

/// **Whether a prover key's records of its CART files are `carts`' and
/// `store`'s** (`held`; `docs/setup-phase.md` §3.1): each file present, of
/// the length and [`prover_key::checksum`] the key records, and its content
/// hashes the ones `store` computed. What a trusting setup then takes as
/// given ([`held_store`]).
///
/// # Errors
///
/// [`LoadError::Missing`] for a file missing, and
/// [`KeyRefusal::Cart`](prover_key::KeyRefusal::Cart) for one not the key's.
pub(crate) fn vouched(carts: &Files, held: Vec<prover_key::HeldCart>, store: &MatrixStore) -> Result<(), LoadError> {
    for f in held {
        let bytes = carts.get(&f.name)?;
        let hashes = store.files().find(|(p, ..)| p.to_str() == Some(f.name.as_str())).map(|(.., h)| h);
        if held_digest(&f.name).is_none() || bytes.len() != f.len || prover_key::checksum(bytes) != f.sum || hashes != Some(&f.hashes[..]) {
            return Err(LoadError::ProverKey(prover_key::KeyRefusal::Cart));
        }
    }
    Ok(())
}

impl From<StoreError> for LoadError {
    fn from(e: StoreError) -> Self {
        match e {
            StoreError::BadFile { path, err } => Self::Cart { file: path.display().to_string(), err },
            StoreError::UnknownMatrix(h) => Self::Missing(format!("the CART file of matrix {}", hex(&h))),
            StoreError::MisnamedFile { path, expected, found } => {
                Self::Cart { file: path.display().to_string(), err: morps_cart::Error::DigestMismatch { expected, found } }
            }
            StoreError::DuplicateFile { path, first } => Self::Setup(format!("{} holds the same bytes as {}", path.display(), first.display())),
        }
    }
}

/// [`store_files`] as a directory: each CART file under its SHA3-256, as
/// the key directory names them, for a reader that takes a directory
/// ([`ProverSetup::new`]).
///
/// # Errors
///
/// As [`store_files`].
pub fn carts(files: &ChildFiles) -> Result<Files, String> {
    let mut dir = Files::default();
    for cart in store_files(files)? {
        dir.0.entry(format!("{}.{}", hex(&morps_cart::file_digest(&cart)), morps_cart::FILE_EXT)).or_insert_with(|| Arc::new(AlignedBytes::from_slice(&cart)));
    }
    Ok(dir)
}

/// Every CART file a level's files can name, through the descendants' files
/// they reach ([`Below`]): each one's unpack matrix, deferred vectors, opening's code,
/// own `level.system`, and, at a level that verifies a child, its SC
/// consumer's matrices, and the round map, `Φ` and the opening's untwisted
/// duals.
///
/// # Errors
///
/// If a file does not emit.
pub fn store_files(files: &ChildFiles) -> Result<Vec<Vec<u8>>, String> {
    use crate::recursion::cart::{frobenius_artifact, sc_matrices_artifact};
    use morps_iop::keccak::cart::{file_vectors_artifact, keccak_m_artifact};
    let mut out = vec![frobenius_artifact()?, keccak_m_artifact()?];
    out.push(morps_artifact::leaf::untwisted_duals_artifact());
    // A level's objects are named by its configuration's digests and its SC
    // consumer's by their object: one emitted, every artifact's of the same
    // is (a proof of `S` has `S`'s objects in every descendant).
    let mut seen: Vec<&[[u8; 32]]> = Vec::new();
    let mut scs = Vec::new();
    // Every level, its groups depth first.
    let mut todo = vec![files];
    while let Some(generation) = todo.pop() {
        if !seen.contains(&generation.cfg.digests.as_slice()) {
            seen.push(&generation.cfg.digests);
            out.push(generation.unpack.file.bytes().to_vec());
            out.push(file_vectors_artifact(&generation.file)?);
            let code = &generation.code;
            out.push(morps_core::code::encode_matrix_artifact(code.log_row_len as u32, code.log_encode_len as u32)?);
            if let Some((stack, _)) = &generation.system {
                out.push(crate::system::system_artifact(stack)?);
            }
        }
        if let Below::Groups(groups, stacked) = &generation.below {
            match stacked {
                // Past one group, the stacked `V` and `R` the level declares,
                // and no group's own file: no tape names one.
                Some(st) => out.push(st.file()?),
                // One group's own file, by its bytes.
                None => {
                    for b in groups {
                        if scs.iter().any(|s| Arc::ptr_eq(s, &b.sc)) {
                            continue;
                        }
                        scs.push(b.sc.clone());
                        let file = sc_matrices_artifact(&b.sc.views, &b.sc.rest)?;
                        if !out.contains(&file) {
                            out.push(file);
                        }
                    }
                }
            }
            todo.extend(groups.iter().rev().map(|b| &*b.files));
        }
    }
    Ok(out)
}

// ------------------------------------------------------------- the entry

/// A child of `art`'s from its proof: its witness and the challenge after it
/// filled by one run of its compiled tape over `proof`
/// ([`honest::reloaded`](super::honest::reloaded)) for a parent at
/// `parent`, of the shape [`child_shape`] assembled under `keyed`'s public item,
/// the calls `calls` names not evaluated, its query set at `shape`'s PCS's
/// code, checked against `sc`'s rows in a debug build.
///
/// # Errors
///
/// If the run does not fill ([`honest::reloaded`](super::honest::reloaded)'s
/// refusal).
pub(super) fn reload(
    (shape, code): (&ChildShape, &morps_core::code::OpeningCode),
    sc: &crate::recursion::consumer::ScConsumer,
    proof: ProofFile,
    keyed: Keyed<'_>,
    (live, calls): (F128, super::honest::Calls<'_>),
) -> Result<Child, VerifyError> {
    let (z, run) =
        shape.files.with_answers(|deferred| super::honest::reloaded((&shape.artifact, code), (&shape.plan, sc), &proof, deferred, keyed, live, calls))??;
    let shape = ChildShape { public: keyed.public.to_vec(), ..shape.clone() };
    Ok(Child { shape: Arc::new(shape), proof, z, run })
}

// ------------------------------------------------------------- assembly

/// **A role of a family as a setup decodes it** (`docs/family-setup.md`
/// §6.2, pass 1; `super::setup::role_child`): its content, and its
/// opening's code made at its mode, which a parent's group records.
pub(crate) struct Decoded {
    /// Its family role.
    pub role: morps_artifact::family::RoleId,
    /// Its mode, as a group naming it records it (F6).
    pub mode: morps_artifact::mode::ModeTag,
    /// Its artifact, its mode dropped.
    pub content: Arc<Content>,
    /// Its opening's code, which a reload of its proof opens against.
    pub opening: Arc<morps_core::code::OpeningCode>,
    /// Its opening's statement (`pcs.encode`'s dims).
    pub code: morps_iop::lookup_encode::OpeningStatement,
}

/// A level's compiled system and its content hash.
type System = (Arc<crate::system::Stack>, [u8; 32]);

/// **Where a role's derived objects come from**: derived from its files, or
/// its prover key's copy ([`Held`], `docs/setup-phase.md` §3.6). Either way
/// `level.system`, `V` and `R` are read from the files and `R`'s
/// application rows placed.
pub(crate) enum Read {
    /// The SC file's bit forms checked ([`crate::recursion::cart::bit_forms_in`]),
    /// the start off the unpack matrix's runs; the configuration and the
    /// schedule derived.
    Files,
    /// The role's prover key's, which keygen made from the same files.
    Key(Box<Held>),
}

/// **What a role's prover key holds of its objects** (`docs/setup-phase.md`
/// §3.6): the `Aux` cells before `D`, and what its files derive ([`Built`]).
pub(crate) struct Held {
    pub aux: usize,
    pub fixed: Vec<morps_iop::keccak::region::fixed::FixedVector>,
    pub cfg: morps_core::claim::ProofConfig,
    pub schedule: Arc<[u8]>,
}

/// **A role's deferred vectors, configuration and schedule**: derived from
/// its layout, its lowering and its tape, or its prover key's ([`Held`]).
enum Built {
    Derived,
    Held { fixed: Vec<morps_iop::keccak::region::fixed::FixedVector>, cfg: morps_core::claim::ProofConfig, schedule: Arc<[u8]> },
}

impl Built {
    /// The groups of `layout`, verified by `step`'s, lowered
    /// ([`crate::recursion::lower::lower_with`]).
    fn lower(&mut self, layout: HashLayout, step: ScStep) -> Result<crate::recursion::lower::Lowered, crate::recursion::lower::LowerError> {
        let fixed = match self {
            Self::Derived => morps_iop::keccak::region::fixed::vectors(&layout),
            Self::Held { fixed, .. } => std::mem::take(fixed),
        };
        crate::recursion::lower::lower_with(layout, step, fixed)
    }

    /// The configuration of `lowered` ([`crate::recursion::lower::Lowered::config`],
    /// the `Aux` run's blocks at `at`) and `tape`'s schedule
    /// ([`super::honest::schedule`]): derived, the configuration over the
    /// unpack matrix `unpack`'s dense layout and region emit (its hash
    /// `unpack`'s when the bytes are), which [`admitted`] holds to the
    /// artifact's declared table; or the held ones, moved.
    fn finish(
        self,
        lowered: &crate::recursion::lower::Lowered,
        unpack: &super::honest::UnpackMatrix,
        tape: &morps_core::trace::Tape,
        at: &[usize],
    ) -> Result<(morps_core::claim::ProofConfig, Arc<[u8]>), String> {
        match self {
            Self::Derived => {
                let bytes = morps_iop::keccak::dense::dense_gather_artifact_in(
                    &lowered.hashes.lay,
                    &unpack.dense,
                    morps_iop::keccak::dense::DenseBox::new(&unpack.grid),
                )?;
                Ok((lowered.config(&unpack.sharing(&bytes, (*unpack.dense).clone(), unpack.grid)?, at)?, super::honest::schedule(tape)))
            }
            Self::Held { cfg, schedule, .. } => Ok((cfg, schedule)),
        }
    }
}

/// **One role's own objects** (`docs/family-setup.md` §6.2, pass 2): its
/// level lowered over its groups, its children's `Aux` run, its schedule,
/// and its files with nothing below them ([`ChildFiles::bare`]'s: its
/// unpack matrix, configuration, deferred vectors, code and
/// `level.system`). Its child shape is assembled from them and its groups'
/// roles' ([`child_shape`]), and a setup's own case from them.
pub(crate) struct Objects {
    /// What pass 1 decoded.
    pub d: Decoded,
    /// Its verifier's plan ([`super::honest::plan_in`]).
    pub plan: Arc<Plan>,
    /// Its schedule ([`super::honest::schedule`]).
    pub schedule: Arc<[u8]>,
    /// Its level over its groups, shared with its own case.
    pub lowered: Arc<crate::recursion::lower::Lowered>,
    /// Its children's `Aux` run, every group's capacity the one its level
    /// part records ([`super::setup::capacities_recorded`]).
    pub aux: super::proof::AuxRun,
    /// Its files, nothing below them.
    pub bare: Arc<ChildFiles>,
}

impl Objects {
    /// Its files, group `g`'s children's `below` of the group's role
    /// ([`Below::Groups`]), past one group with its stacked `V` and `R`.
    fn files(&self, below: impl Fn(morps_artifact::family::RoleId) -> Arc<ChildFiles>) -> ChildFiles {
        let groups = self.lowered.systems().into_iter().zip_eq(&self.d.content.groups);
        let groups = groups.map(|(sc, g)| super::honest::BelowGroup { role: g.role, sc: sc.mats.clone(), files: below(g.role) }).collect();
        ChildFiles { below: Below::Groups(groups, self.lowered.step().and_then(|s| s.stacked.clone())), ..self.bare.bare() }
    }
}

/// **Every role's own objects** (`docs/family-setup.md` §6.2, pass 2):
/// `decoded`'s roles (pass 1) under `label`, from `store`, role
/// `decoded[i]`'s held or derived as `reads[i]` says: each role's
/// transcript placed under a public item of a key's and a state's length
/// (the layout and the plan read its length alone, `docs/recursion.md`
/// §7.4, [`super::honest::image`]), each role's hash layout over its
/// groups' roles' tapes ([`layout_of`]) and its verifier's plan, the
/// images dropped, each role's `level.system` read once, and its level
/// ([`objects_of`]).
///
/// # Errors
///
/// A group of a role `decoded` lacks, and as [`objects_of`].
pub(crate) fn objects(decoded: Vec<Decoded>, store: &MatrixStore, reads: Vec<Read>, label: &[u8]) -> Result<Vec<Objects>, LoadError> {
    let at = |r: morps_artifact::family::RoleId| decoded.iter().position(|d| d.role == r).ok_or_else(|| LoadError::Missing(format!("role {}", r.0)));
    let groups = decoded.iter().map(|d| d.content.groups.iter().map(|g| at(g.role)).collect::<Result<Vec<_>, _>>()).collect::<Result<Vec<_>, _>>()?;
    morps_core::probe::mark("h.setup.child");
    let images: Vec<Image> = decoded
        .iter()
        .map(|d| {
            let n = morps_core::channel::n_params(d.content.tape.inputs);
            super::honest::image(&d.content.tape, Keyed::new(label, &morps_core::channel::placeholder(&d.content.hash, n)))
        })
        .collect();
    morps_core::probe::mark("h.setup.layout");
    let layouts = decoded
        .iter()
        .zip_eq(&groups)
        .map(|(d, gs)| {
            let gs: Vec<(&Content, &Image, usize)> = gs.iter().zip_eq(&d.content.groups).map(|(&j, g)| (&*decoded[j].content, &images[j], g.arity)).collect();
            layout_of(&d.content, &gs, store)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let plans = decoded.iter().zip_eq(&images).map(|(d, image)| super::honest::plan_in(&d.content, image).map(Arc::new)).collect::<Result<Vec<_>, String>>()?;
    drop(images);
    morps_core::probe::mark("h.setup.system");
    let systems = decoded.iter().map(|d| system_in(store, d.content.system_hash()?)).collect::<Result<Vec<_>, LoadError>>()?;
    let mut built: Vec<_> = decoded.into_iter().zip_eq(layouts).zip_eq(reads).map(Some).collect();
    let mut objects: Vec<Option<Objects>> = built.iter().map(|_| None).collect();
    // A role of one group first: a group past one then holds the `V` and
    // `R` its level read rather than a second copy
    // ([`crate::recursion::cart::held_or_built`]).
    let mut order: Vec<usize> = (0..built.len()).collect();
    order.sort_by_key(|&i| groups[i].len());
    let mut views = Vec::new();
    for i in order {
        let ((d, layout), read) = built[i].take().expect("each role once");
        let gs: Vec<(&Arc<Plan>, &System)> = groups[i].iter().map(|&j| (&plans[j], &systems[j])).collect();
        objects[i] = Some(objects_of((d, plans[i].clone()), layout, &gs, (systems[i].clone(), &mut views), store, read)?);
    }
    Ok(objects.into_iter().map(|o| o.expect("every role built")).collect())
}

/// **The hash layout of `art`'s level**: each group's `arity` copies of
/// its role's tape over its transcript's image (`docs/setup-phase.md` §3.9,
/// [`super::honest::image`]), stacked, with `art`'s application; every
/// matrix `art`'s tape names resolved in `store`.
///
/// # Errors
///
/// If a matrix does not resolve, or the layout does not build.
fn layout_of(art: &Content, groups: &[(&Content, &Image, usize)], store: &MatrixStore) -> Result<HashLayout, LoadError> {
    for h in art.tape.matrices.iter().chain(&art.tape.deferred) {
        store.file_for(h)?;
    }
    let mut parts = groups.iter().map(|(child, image, arity)| HashLayout::of_placed(&child.tape, image, *arity)).collect::<Result<Vec<_>, _>>()?;
    // An application is group 0's (`docs/business-logic.md` §5.4).
    if !art.application.is_none() {
        let first = parts.remove(0).with_application(art.application.hashes as usize)?;
        parts.insert(0, first);
    }
    Ok(HashLayout::stacked(parts)?)
}

/// **The `level.system` of hash `hash`** in `store`.
///
/// # Errors
///
/// If the store's file does not read back, or holds another matrix.
fn system_in(store: &MatrixStore, hash: [u8; 32]) -> Result<System, LoadError> {
    let (file, _, hashes) = store.file_for(&hash)?;
    let (middle, id) = crate::system::system_of(file).map_err(LoadError::System)?;
    if hashes[id as usize] != hash {
        return Err("the store's level.system is not the role's".into());
    }
    Ok((Arc::new(middle), hash))
}

/// **One role's own objects** from what pass 1 decoded of it and its plan
/// (`d`), its
/// hash layout `layout` ([`layout_of`]), each group's role's plan and
/// `level.system` (`groups`), its own `level.system` `system` and `store`,
/// derived or held as `read` says: each group's SC consumer, its `V` and
/// `R` read from the SC file holding both bit forms the level declares
/// (one group's own; past one group the stacked file, split,
/// [`crate::recursion::cart::split_in`]),
/// the lowering, `D`'s start, the `Aux` run whose last capacity it leaves
/// (every group's held to the level part's), the unpack matrix, the
/// configuration and the schedule. What a validating setup checks of them
/// is [`admitted`].
///
/// # Errors
///
/// The SC file missing ([`LoadError::Missing`]) or refused
/// ([`LoadError::ScFile`]), a recorded capacity not the run's, or an object
/// that does not rebuild.
fn objects_of(
    (d, plan): (Decoded, Arc<Plan>),
    layout: HashLayout,
    groups: &[(&Arc<Plan>, &System)],
    (system, held): (System, &mut Vec<Arc<crate::wiring::padded::Views>>),
    store: &MatrixStore,
    read: Read,
) -> Result<Objects, LoadError> {
    use crate::recursion::consumer::{Sc, ScMatrices};
    use crate::recursion::lower::Matrices;
    use morps_iop::keccak::classes::TRANSCRIPT;
    let content = d.content.clone();
    let art = &*content;
    let app = Arc::new(crate::wiring::padded::AppRows::of_shape(art.application));
    morps_core::probe::mark("h.setup.vr");
    let scs =
        groups.iter().enumerate().map(|(g, (plan, _))| Sc::of(&layout, g, &app, plan, Sc::row_map(plan, &layout, g)?)).collect::<Result<Vec<_>, String>>()?;
    let dims: Vec<_> = scs
        .iter()
        .zip_eq(groups)
        .map(|(sc, (plan, _))| (sc.shape.nu, morps_core::mle::log2_ceil(plan.widths.aux as usize), sc.shape.rest.nu_elems()))
        .collect();
    let n = groups.len();
    let declared = |i: usize| art.tape.deferred.get(i).copied().ok_or("the artifact declares no SC matrices");
    let (views, rest) = (declared(Matrices::system(0, n).views)?, declared(Matrices::system(0, n).rest)?);
    // The file holding both: two levels over one role's children with
    // different applications share `V`, not `R`.
    store.file_for(&views)?;
    store.file_for(&rest)?;
    let (_, file, hashes) =
        store.files().find(|(_, _, hs)| hs.contains(&views) && hs.contains(&rest)).ok_or("no SC file holds the declared V and R together")?;
    let a = file.artifact();
    let (mats, stacked): (Vec<Arc<ScMatrices>>, _) = match (&dims[..], groups) {
        ([one], [(_, (middle, hash))]) => {
            let m = ScMatrices::read(&a, hashes, *one, middle.clone(), *hash).map_err(LoadError::ScFile)?;
            held.push(m.views.clone());
            (vec![Arc::new(m)], None)
        }
        _ => {
            let (split, stacked) = crate::recursion::cart::split_in(&a, hashes, &dims, held).map_err(LoadError::ScFile)?;
            let stacked = Arc::new(stacked);
            let at = |g: usize| (g, (dims[g].0, dims[g].2));
            let mats =
                split.into_iter().zip_eq(groups).enumerate().map(|(g, (v, (_, system)))| Arc::new(ScMatrices::in_stack(v, at(g), (*system).clone(), &stacked)));
            (mats.collect(), Some(stacked))
        }
    };
    let scs: Vec<ScConsumer> = scs.into_iter().zip_eq(mats).enumerate().map(|(g, (sc, mats))| ScConsumer { sc, index: Matrices::system(g, n), mats }).collect();
    let step = ScStep::with(scs, stacked).map_err(|e| String::from(crate::recursion::lower::LowerError::Stack(e)))?;
    let (aux, mut built) = match read {
        Read::Files => {
            crate::recursion::cart::bit_forms_in(&a, hashes).map_err(LoadError::ScFile)?;
            (aux_of(art, store)?, Built::Derived)
        }
        Read::Key(held) => {
            let Held { aux, fixed, cfg, schedule } = *held;
            (aux, Built::Held { fixed, cfg, schedule })
        }
    };
    morps_core::probe::mark("h.setup.lower");
    let lowered = built.lower(layout, step).map_err(String::from)?;
    // The children's `Aux` run: `D`'s start leaves the last group's capacity.
    let lens: Vec<usize> = art.groups.iter().zip_eq(groups).flat_map(|(g, (plan, _))| std::iter::repeat_n(plan.widths.aux as usize, g.arity)).collect();
    let before = lowered.aux_run(&lens, *lens.last().ok_or("a level of no child")?).map(|r| r.len() - r.capacity())?;
    let capacity = aux.checked_sub(before).ok_or("the level's Aux run is shorter than its children's blocks")?;
    super::setup::capacities_recorded(art, &lowered, &lens, capacity)?;
    let run = lowered.aux_run(&lens, capacity)?;
    morps_core::probe::mark("h.setup.unpack");
    let grid = art.geometry.grid().map_err(|e| format!("the grid: {e}"))?;
    let unpack_h = *art.tape.deferred.first().ok_or("the artifact declares no matrix")?;
    let dense = morps_iop::keccak::dense::DenseLayout::with_transcript(&lowered.hashes.lay, TRANSCRIPT).after_aux(aux);
    let unpack = super::honest::UnpackMatrix::from_file(store.file_for(&unpack_h)?.0, dense, grid, unpack_h)?;
    let (cfg, schedule) = built.finish(&lowered, &unpack, &art.tape, &run.groups.iter().map(|b| b.at).collect::<Vec<_>>())?;
    let bare = ChildFiles {
        unpack,
        cfg: Arc::new(cfg),
        file: lowered.fixed.clone(),
        code: d.code,
        system: Some(system),
        below: Below::Base,
        tables: Default::default(),
    };
    Ok(Objects { d, plan, schedule, lowered: Arc::new(lowered), aux: run, bare: Arc::new(bare) })
}

/// **Role `objects[i]`'s child shape** (`docs/family-setup.md` §6.2, pass
/// 3): its own objects, and below each group its children's own objects —
/// bare in a group of its own role, in another's with their own groups'
/// bare below them ([`ChildFiles::shallow`]'s, §3.4) — so nothing below its
/// children's children is read and mutual recursion has no regress; its
/// public item of a key's and a state's length.
///
/// # Panics
///
/// If a group's role is not among `objects`, which [`objects`] refused.
pub(crate) fn child_shape(objects: &[Objects], i: usize) -> ChildShape {
    let of = |r: morps_artifact::family::RoleId| objects.iter().find(|o| o.d.role == r).expect("every group's role has its objects");
    let o = &objects[i];
    let files = o.files(|r| if r == o.d.role { o.bare.clone() } else { Arc::new(of(r).files(|x| of(x).bare.clone())) });
    let public = morps_core::channel::placeholder(&o.d.content.hash, morps_core::channel::n_params(o.d.content.tape.inputs));
    let middle = o.bare.system.as_ref().expect("a role's own level.system").0.clone();
    ChildShape { schedule: o.schedule.clone(), artifact: o.d.content.clone(), plan: o.plan.clone(), middle, files: Arc::new(files), public: public.to_vec() }
}

/// **What a validating setup checks of the case it built**
/// (`docs/setup-phase.md` §3.1), `case` of `art` over its groups'
/// children's files `groups`: `art`'s opening reaches the lowest deployed
/// security target (a verifier holds a key to its own, `morps::Verifier::at`), `R`'s application rows place entry by entry, the configuration
/// declares the artifact's table, every vector the tape's contractions
/// read is rebuilt, its own or a descendant's, no leaf but a vector MLE reads
/// an input ([`super::honest::own_inputs`]), and every product and mark is
/// one a root reaches ([`crate::wiring::padded::reached`], L15, which a
/// child's one-pass plan takes as given). A trusting setup takes these as
/// keygen's.
///
/// # Errors
///
/// [`LoadError::Insecure`], [`LoadError::ScFile`] for rows that do not
/// place, and [`LoadError::Setup`] for the rest, L15 among them.
pub(crate) fn admitted<M: LevelMode>(
    art: &Content,
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    case: &super::case::CaseShape,
    groups: &[&ChildFiles],
) -> Result<(), LoadError> {
    fn holds(files: &ChildFiles, h: &[u8; 32]) -> bool {
        files.file.iter().any(|v| v.digest == *h) || matches!(&files.below, Below::Groups(gs, _) if gs.iter().any(|b| holds(&b.files, h)))
    }
    pcs.reaches(morps_artifact::security::Target::ALL[0].bits(), morps_artifact::security::DEFAULT_ETA).map_err(LoadError::Insecure)?;
    // A group without an application holds no application's rows, and past
    // one group its `R` is the stacked one's columns: only group 0's rows
    // are placed (`docs/business-logic.md` §5.4, `consumer::GroupRest`).
    let stacked = case.lowered.step().is_some_and(|s| s.stacked.is_some());
    for (g, sc) in case.lowered.systems().into_iter().enumerate() {
        let placed = match (stacked, sc.sc.shape.app.shape.is_none()) {
            (true, true) => Ok(()),
            (true, false) if g > 0 => Err("an application's rows on a group other than the first".into()),
            _ => sc.sc.shape.app_terms(&sc.mats.rest).and_then(|mut terms| terms.try_for_each(|t| t.map(drop))),
        };
        placed.map_err(|e| LoadError::ScFile(SystemFileError::Shape(e)))?;
    }
    if case.cfg.digests != art.tape.deferred {
        return Err("the rebuilt configuration does not declare the artifact's table".into());
    }
    for c in art.tape.calls.iter().filter(|c| c.id == morps_iop::keccak::leaf::FIXED_CONTRACT) {
        let h = art.tape.matrix_of(c).ok_or("a contraction names no vector")?;
        if !case.lowered.fixed.iter().any(|v| v.digest == *h) && !groups.iter().any(|f| holds(f, h)) {
            return Err(format!("the tape contracts a vector {} the level does not rebuild", hex(h)).into());
        }
    }
    super::honest::own_inputs(&art.tape)?;
    crate::wiring::padded::reached(&art.tape, &super::leaf_table())?;
    Ok(())
}

/// **The `Aux` cells before `D`** in `art`'s run: the unpack matrix's first
/// column is `D`'s first lane, at run bit `128·aux`
/// (`morps_iop::keccak::dense`'s header).
///
/// # Errors
///
/// If the unpack matrix is not lane runs, or its first lane is off the
/// region or not after whole `Aux` cells.
fn aux_of(art: &Content, store: &MatrixStore) -> Result<usize, LoadError> {
    let grid = art.geometry.grid().map_err(|e| format!("the grid: {e}"))?;
    let unpack_h = *art.tape.deferred.first().ok_or("the artifact declares no matrix")?;
    let first_lane =
        store.with_matrix(&unpack_h, |m| m.runs().and_then(|runs| runs.iter().map(|r| r.col0 as usize).min()))?.ok_or("the unpack matrix is not lane runs")?;
    let start = morps_iop::keccak::dense::DenseBox::new(&grid).dense_bit(64 * first_lane).ok_or("the unpack matrix's first lane is off the region")?;
    if start % 128 != 0 {
        return Err(format!("D starts at run bit {start}, not after whole Aux cells").into());
    }
    Ok(start / 128)
}

// ------------------------------------------------------------ keygen

/// **The key directory of the family `spec`**: `fixed-point-cache` under
/// the build's `target` (`CARGO_TARGET_DIR` when set, else the
/// workspace's), named by [`key_dir_name`]. A cache, not a pin: its entry
/// is validated on every read ([`found_family`]), its rows against the
/// caller's ([`keygen_family_in`]).
fn key_dir(spec: &FamilySpec<'_>) -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("target"), PathBuf::from);
    target.join("fixed-point-cache").join(key_dir_name(spec))
}

/// [`key_dir`]'s name (`docs/family-setup.md` §5.2): each role's arity,
/// `k{K}`, joined by dots, then a digest of each role's description in role
/// order (its arity, label, application shape, mode magic, search and
/// groups), and with an application `-rows-` and a digest of each role's
/// [`rows_digest`], so two applications of one shape keep two entries.
fn key_dir_name(spec: &FamilySpec<'_>) -> String {
    let ids = spec.roles.iter().flat_map(|e| (e.id.len() as u32).to_le_bytes().into_iter().chain(e.id.iter().copied()));
    let id = morps_cart::file_digest(&b"morps.keygen.family".iter().copied().chain(ids).collect::<Vec<_>>());
    let arities: Vec<String> = spec.roles.iter().map(|e| format!("k{}", e.arity)).collect();
    let name = format!("{}-{}", arities.join("."), hex(&id[..12]));
    if spec.roles.iter().all(|e| e.app.shape.is_none()) {
        return name;
    }
    let rows: Vec<u8> = spec.roles.iter().flat_map(|e| rows_digest(&e.app)).collect();
    format!("{name}-rows-{}", hex(&morps_cart::file_digest(&rows)[..12]))
}

/// The SHA3-256 of `app`'s rows: each entry in the rows' order (sorted,
/// each `(view, row, atom)` once), as its view, row, atom (a tag and an
/// index) and coefficient, little-endian at fixed widths: the digest a
/// family's key directory names its rows by, which an application pins.
pub fn rows_digest(app: &crate::wiring::padded::AppRows) -> [u8; 32] {
    use crate::wiring::padded::Atom;
    let mut bytes = b"morps.keygen.rows".to_vec();
    for e in &app.entries {
        let (tag, index) = match e.atom {
            Atom::One => (0u8, 0),
            Atom::Own(i) => (1, u32::from(i)),
            Atom::Preimage(i) => (2, i),
            Atom::Digest(i) => (3, i),
            Atom::ChildState(i) => (4, i),
            Atom::Param(i) => (5, u32::from(i)),
        };
        bytes.push(e.view as u8);
        bytes.extend(e.row.to_le_bytes());
        bytes.push(tag);
        bytes.extend(index.to_le_bytes());
        bytes.extend(e.coef.to_le_bytes());
    }
    morps_cart::file_digest(&bytes)
}

/// **An artifact and its CART files as a directory**: `S`'s family of one
/// ([`Family::with_carts`]): `S` under its hash, the manifest under its key
/// (`docs/family-key.md` §8) and the CART files of its objects under
/// theirs. No proof.
pub fn kept<const K: usize, M: LevelMode>(key: &Key<K, M>) -> Files {
    let family = Family { manifest: morps_artifact::family::Manifest::one(key.art.hash), artifacts: vec![key.art.bytes.clone()] };
    family.with_carts(&key.carts)
}

/// **A family key as a directory** (`docs/family-setup.md` §5.2): each
/// role's artifact under its hash, the manifest under its key, and the
/// union of the roles' CART files and prover keys. No proof.
pub fn kept_family(key: &super::finder::FamilyKey) -> Files {
    key.family.with_carts(&key.carts)
}

/// **A role's validating check, at its type** (`docs/family-setup.md`
/// §5.2, `validate`): role `role` of the family over the directory's
/// files under the label at the family's count of network parameters,
/// validated, and whether its proofs prove the application.
pub type Validate = fn(&Family, morps_artifact::family::RoleId, &Files, &[u8], usize, &crate::wiring::padded::AppRows) -> Result<bool, LoadError>;

/// **Role `role` of `family`, validated** ([`Validate`]): the validating
/// setup of `role` builds from `dir` under `label`
/// ([`ProverSetup::over_family`]), its level recording the role's artifact
/// byte for byte ([`ProverSetup::records`]) and reading `n_params`
/// network parameters; then whether it proves `app`
/// ([`ProverSetup::proves`]).
///
/// # Errors
///
/// As [`ProverSetup::over_family`], and a role reading another count of
/// network parameters.
pub(crate) fn validate<const K: usize, M: LevelMode>(
    family: &Family,
    role: morps_artifact::family::RoleId,
    dir: &Files,
    label: &[u8],
    n_params: usize,
    app: &crate::wiring::padded::AppRows,
) -> Result<bool, LoadError> {
    let setup = ProverSetup::<K, M>::over_family(family, role, store_of(dir)?, dir, label)?;
    let n = setup.case().lowered.n_params;
    if n != n_params {
        return Err(format!("role {} reads {n} network parameters, the family {n_params}", role.0).into());
    }
    Ok(setup.proves(app))
}

/// **A family in memory** (`docs/family-key.md` §2, §9): its manifest and
/// each role's artifact's bytes, in role order, undecoded — roles differ in
/// mode, and each consumer decodes the one it needs at its magic's.
pub struct Family {
    /// The manifest.
    pub manifest: morps_artifact::family::Manifest,
    /// Each role's artifact, in role order.
    pub artifacts: Vec<Vec<u8>>,
}

impl Family {
    /// The family of `artifacts`, role `r` at position `r`.
    ///
    /// # Errors
    ///
    /// The manifest's refusal (F1, F2): no artifact, or one twice.
    pub fn of(artifacts: Vec<Vec<u8>>) -> Result<Self, LoadError> {
        let manifest = morps_artifact::family::Manifest::new(artifacts.iter().map(|a| morps_core::artifact::hash(a)).collect())
            .map_err(|e| LoadError::Setup(e.to_string()))?;
        Ok(Self { manifest, artifacts })
    }

    /// Its artifacts borrowed ([`View`]).
    pub(crate) fn view(&self) -> View<'_> {
        View { manifest: self.manifest.clone(), artifacts: self.artifacts.iter().map(Vec::as_slice).collect() }
    }

    /// Role `role`'s artifact.
    ///
    /// # Errors
    ///
    /// [`LoadError::Missing`] for a role past the family.
    pub fn artifact(&self, role: morps_artifact::family::RoleId) -> Result<&[u8], LoadError> {
        self.artifacts.get(role.0 as usize).map(Vec::as_slice).ok_or_else(|| LoadError::Missing(format!("role {}", role.0)))
    }

    /// **As a directory**: each role's artifact under its hash, the manifest
    /// under its key, beside `carts` (`docs/family-key.md` §8).
    pub fn with_carts(&self, carts: &Files) -> Files {
        let mut dir = carts.clone();
        for (a, h) in self.artifacts.iter().zip_eq(self.manifest.hashes()) {
            dir.insert(artifact_file_name(h), a);
        }
        dir.insert(morps_artifact::family::manifest_file_name(&self.manifest.key()), &self.manifest.encode());
        dir
    }
}

/// **A family, its artifacts borrowed**: what a setup reads of one
/// (a [`Family`]'s, [`family_view`], or one role over a caller's
/// artifact).
#[derive(Clone)]
pub struct View<'a> {
    /// The manifest.
    pub manifest: morps_artifact::family::Manifest,
    /// Each role's artifact, in role order.
    pub artifacts: Vec<&'a [u8]>,
}

impl<'a> From<&'a Family> for View<'a> {
    fn from(family: &'a Family) -> Self {
        family.view()
    }
}

impl<'a> View<'a> {
    /// **The family of one role of `artifact`**, of hash `hash`.
    pub(crate) fn one(hash: [u8; 32], artifact: &'a [u8]) -> Self {
        Self { manifest: morps_artifact::family::Manifest::one(hash), artifacts: vec![artifact] }
    }

    /// Role `role`'s artifact and the hash its manifest names.
    ///
    /// # Errors
    ///
    /// [`LoadError::Missing`] for a role past the family.
    pub(crate) fn artifact(&self, role: morps_artifact::family::RoleId) -> Result<(&'a [u8], [u8; 32]), LoadError> {
        let missing = || LoadError::Missing(format!("role {}", role.0));
        Ok((*self.artifacts.get(role.0 as usize).ok_or_else(missing)?, *self.manifest.artifact(role).ok_or_else(missing)?))
    }
}

/// **The family of `dir`** (`docs/family-key.md` §8): its one manifest,
/// stored under its key, and each role's artifact, stored under its hash.
///
/// # Errors
///
/// No manifest or more than one, a manifest refused or under another name
/// than its key, a role whose artifact `dir` lacks, or an artifact the
/// manifest does not name.
pub fn family_parts(dir: &Files) -> Result<Family, LoadError> {
    family_view(dir).map(|v| Family { manifest: v.manifest, artifacts: v.artifacts.iter().map(|a| a.to_vec()).collect() })
}

/// **[`family_parts`], borrowed from `dir`**: nothing copied.
///
/// # Errors
///
/// As [`family_parts`].
pub fn family_view(dir: &Files) -> Result<View<'_>, LoadError> {
    let mut manifests = dir.with_ext(morps_artifact::family::EXT);
    let (name, bytes) = manifests.next().ok_or_else(|| LoadError::Missing("the manifest".into()))?;
    if manifests.next().is_some() {
        return Err("the directory holds more than one manifest".into());
    }
    let manifest = morps_artifact::family::Manifest::decode(bytes).map_err(|e| LoadError::Setup(e.to_string()))?;
    if name != morps_artifact::family::manifest_file_name(&manifest.key()) {
        return Err(format!("{name} is not stored under its key").into());
    }
    let artifacts = manifest
        .hashes()
        .iter()
        .enumerate()
        .map(|(r, h)| dir.0.get(&artifact_file_name(h)).map(|b| &b[..]).ok_or_else(|| LoadError::Missing(format!("role {r}'s artifact"))))
        .collect::<Result<Vec<_>, _>>()?;
    if dir.with_ext(ARTIFACT_EXT).count() != artifacts.len() {
        return Err("the directory holds an artifact its manifest does not name".into());
    }
    Ok(View { manifest, artifacts })
}

/// **An artifact and its CART files from `dir`**, validated: [`found_family`]
/// over `S`'s family of one under `label`, typed.
///
/// # Errors
///
/// As [`found_family`].
pub fn found<const K: usize, M: LevelMode>(dir: &Files, label: &[u8]) -> Result<Key<K, M>, LoadError> {
    let mut one = RoleSpec::<K, M>::own(&super::finder::dense_search_opts(), label, Default::default());
    found_family(dir, &FamilySpec::new().with(&mut one)).map(Key::of_family)
}

/// **A family key from `dir`**, validated (`docs/family-setup.md` §5.2): its
/// family ([`family_parts`]), of `spec`'s roles, and every role validated
/// at its type ([`Validate`]: its validating setup builds from `dir` under
/// its label and its level records its artifact byte for byte). What a
/// trusting setup ([`ProverSetup::of_family`]) then takes as given.
///
/// # Errors
///
/// As [`family_parts`], a family of another number of roles, a role's
/// setup that does not build (a stale or tampered entry), or a level that
/// does not record its artifact (a stale entry, or another label).
pub fn found_family(dir: &Files, spec: &FamilySpec<'_>) -> Result<super::finder::FamilyKey, LoadError> {
    entry_family(dir, spec).map(|(key, _)| key)
}

/// **[`found_family`], and whether every role's setup proves its
/// application** ([`ProverSetup::proves`]): the validating load a key
/// directory from elsewhere is checked by.
///
/// # Errors
///
/// As [`found_family`].
pub fn entry_family(dir: &Files, spec: &FamilySpec<'_>) -> Result<(super::finder::FamilyKey, bool), LoadError> {
    let family = family_parts(dir)?;
    if family.artifacts.len() != spec.roles.len() {
        return Err(format!("the directory's family has {} roles, the spec {}", family.artifacts.len(), spec.roles.len()).into());
    }
    let mut proves = true;
    for (r, e) in spec.roles.iter().enumerate() {
        proves &= (e.validate)(&family, morps_artifact::family::RoleId(r as u32), dir, &e.label, spec.n_params, &e.app)?;
    }
    let kept = |n: &String| [morps_cart::FILE_EXT, super::prover_key::EXT].iter().any(|ext| Path::new(n).extension().is_some_and(|x| x == *ext));
    let carts = Files(dir.0.iter().filter(|(n, _)| kept(n)).map(|(n, b)| (n.clone(), b.clone())).collect());
    Ok((super::finder::FamilyKey { family, carts }, proves))
}

/// **The artifact of `dir`**, as a validating setup takes it beside `dir`
/// itself as its CART files ([`ProverSetup::over`], which validates them;
/// borrowed, not copied, `docs/setup-phase.md` §3.9): its one artifact,
/// stored under its hash, with that hash.
///
/// # Errors
///
/// No artifact or more than one, or an artifact not stored under its hash.
pub fn parts(dir: &Files) -> Result<Hashed<'_>, LoadError> {
    let (name, bytes) = one_artifact(dir)?;
    let stored = Hashed::of(bytes);
    if name != artifact_file_name(&stored.hash()) {
        return Err(format!("{name} is not stored under its hash").into());
    }
    Ok(stored)
}

/// **The artifact of `dir`'s bytes**, as a trusting setup takes it
/// ([`ProverSetup::new`]): its one artifact, not hashed.
///
/// # Errors
///
/// No artifact or more than one.
pub fn held_parts(dir: &Files) -> Result<&[u8], LoadError> {
    one_artifact(dir).map(|(_, bytes)| bytes)
}

/// `dir`'s one artifact, its name and its bytes.
fn one_artifact(dir: &Files) -> Result<(&str, &[u8]), LoadError> {
    let mut arts = dir.with_ext(ARTIFACT_EXT);
    let art = arts.next().ok_or_else(|| LoadError::Missing("the artifact".into()))?;
    if arts.next().is_some() {
        return Err("the directory holds more than one artifact".into());
    }
    Ok(art)
}

/// What [`keygen`] did with its directory.
pub enum Outcome {
    /// The directory's entry validated ([`found`]) and is the result.
    Reloaded,
    /// The directory did not read or its entry was refused (`why`), so
    /// keygen ran afresh; `kept` is whether its entry was written back.
    Generated {
        /// Why the directory's entry was not used.
        why: String,
        /// Whether the new entry was written back.
        kept: Result<(), String>,
    },
}

impl std::fmt::Display for Outcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Outcome::Reloaded => write!(f, "reloaded and checked"),
            Outcome::Generated { why, kept: Ok(()) } => write!(f, "{why}; generated and kept"),
            Outcome::Generated { why, kept: Err(e) } => write!(f, "{why}; generated, not kept: {e}"),
        }
    }
}

/// **The artifact of arity `K` under `label` proving `app`, and its CART
/// files**: the one entry point to keygen of one role
/// (`AppRows::default()` for no application): [`keygen_in`] at `S`'s
/// family's key directory (`key_dir`).
///
/// # Panics
///
/// As [`keygen_in`].
pub fn keygen<const K: usize, M: LevelMode>(label: &[u8], app: Arc<crate::wiring::padded::AppRows>) -> (Key<K, M>, Outcome) {
    let dir = key_dir(&FamilySpec::new().with(&mut RoleSpec::<K, M>::own(&super::finder::dense_search_opts(), label, app.clone())));
    keygen_in::<K, M>(&dir, label, app)
}

/// [`keygen`] through the directory `dir`, which a test of the cache
/// names: [`keygen_family_in`] over `S`'s family of one, at the pinned
/// shape or, with an application, the one found ([`super::finder::find`]).
///
/// # Panics
///
/// As [`keygen_family_in`].
pub fn keygen_in<const K: usize, M: LevelMode>(dir: &Path, label: &[u8], app: Arc<crate::wiring::padded::AppRows>) -> (Key<K, M>, Outcome) {
    let none = app.shape.is_none();
    let mut one = RoleSpec::<K, M>::own(&super::finder::dense_search_opts(), label, app);
    let declared = |s: &mut FamilySpec<'_>| match super::finder::Declared::deployed::<K, M>(Default::default()).filter(|_| none) {
        Some(d) => Ok(super::finder::FamilyDeclared(vec![d])),
        None => super::finder::find_family(s),
    };
    let (key, outcome) = keygen_family_in(dir, &mut FamilySpec::new().with(&mut one), declared);
    (Key::of_family(key), outcome)
}

/// **The family key of `spec` through its key directory** (`key_dir`):
/// [`keygen_family_in`] there.
///
/// # Panics
///
/// As [`keygen_family_in`].
pub fn keygen_family(
    spec: &mut FamilySpec<'_>,
    declared: impl FnOnce(&mut FamilySpec<'_>) -> Result<super::finder::FamilyDeclared, super::finder::KeygenError>,
) -> (super::finder::FamilyKey, Outcome) {
    let dir = key_dir(spec);
    keygen_family_in(&dir, spec, declared)
}

/// **The family key of `spec` through the directory `dir`**
/// (`docs/family-setup.md` §5): `dir` read and its entry reloaded when it
/// validates ([`found_family`]) and every role's setup proves its
/// application ([`ProverSetup::proves`]); else [`super::finder::keygen_family`]
/// runs once at the shape `declared` gives, and its output
/// ([`kept_family`]) is written over the directory ([`write`](fn@write)).
/// A failed write is reported in the [`Outcome`] and the result returned.
///
/// # Panics
///
/// If `declared` refuses, or as [`super::finder::keygen_family`], when they
/// run.
pub fn keygen_family_in(
    dir: &Path,
    spec: &mut FamilySpec<'_>,
    declared: impl FnOnce(&mut FamilySpec<'_>) -> Result<super::finder::FamilyDeclared, super::finder::KeygenError>,
) -> (super::finder::FamilyKey, Outcome) {
    let reloaded = read(dir).map_err(LoadError::Setup).and_then(|files| entry_family(&files, spec));
    let why = match reloaded {
        Ok((found, true)) => return (found, Outcome::Reloaded),
        Ok(_) => "the entry proves another application".to_string(),
        Err(why) => why.to_string(),
    };
    let found = declared(spec).and_then(|d| super::finder::keygen_family(spec, &d)).unwrap_or_else(|e| panic!("keygen: {e}"));
    let kept = write(dir, &kept_family(&found));
    (found, Outcome::Generated { why, kept })
}
