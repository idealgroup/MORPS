//! What can go wrong between an artifact and its matrices: every
//! failure of indexing, resolving, verifying, shaping or running, as one
//! enum whose `Display` names the file or hash involved, so a missing or
//! corrupt delivery is identifiable from the message alone.

use std::fmt;
use std::path::PathBuf;

use morps_core::VerifyError;

/// `Result` with the decider's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

use morps_field::hex::encode as hex;

/// Every way a decider run can fail. The variants follow the run's
/// order — indexing the store, resolving the table, building the
/// leaves, running the tape — and a proof that is simply wrong surfaces
/// as [`Error::Verify`] carrying the run's refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A file or directory could not be read.
    Io {
        /// What was being read.
        path: PathBuf,
        /// The OS's account of it.
        what: String,
    },
    /// A file in the store is not a valid CART artifact.
    BadFile {
        /// The offending file.
        path: PathBuf,
        /// The parser's account of it.
        what: String,
    },
    /// A file named by a digest whose bytes do not hash to it
    /// (`docs/cart-format.md` §8), found before the file is parsed.
    MisnamedFile {
        /// The offending file.
        path: PathBuf,
        /// What its bytes hash to.
        found: [u8; 32],
    },
    /// The same file was indexed twice.
    DuplicateFile {
        /// The path indexed second.
        path: PathBuf,
        /// The path already holding the same bytes.
        first: PathBuf,
    },
    /// A matrix-table entry no file in the store answers for.
    UnknownMatrix([u8; 32]),
    /// The verifier artifact itself would not decode.
    BadArtifact(String),
    /// **A level's artifact refused** (`docs/verifier-artifact-format.md`
    /// §11): at admission (L1–L9, B1, B2).
    Artifact(morps_artifact::artifact::ArtifactError),
    /// **A level's artifact would hand on a value no check decides**,
    /// refused at admission: an output of its tape — a claim's point or
    /// value the level hands its parent — reads something the decider's
    /// run does not compute, so a proof's `Ok` would leave it unchecked.
    Undecided {
        /// The output, by index into the tape's outputs.
        output: usize,
        /// What it reads: a sent element, a pad, a committed cell or a
        /// call no file answers.
        reads: &'static str,
    },
    /// **A proof file refused as bytes** (`docs/proof-format.md` §4): the
    /// rule of its reading the file breaks, before any of it runs.
    File(morps_artifact::file::FileError),
    /// No level artifact of this hash was admitted to the decider — or a
    /// proof file's header names one that was not.
    UnknownArtifact([u8; 32]),
    /// **A family's manifest refused** (`docs/family-key.md` §2.2, F1, F2).
    Manifest(morps_artifact::family::FamilyError),
    /// **A role of a family whose artifact was not handed in**
    /// (`docs/family-key.md` §7.2, F4).
    MissingRole(morps_artifact::family::RoleId),
    /// **An artifact that is no role of the family** it was handed in with,
    /// or that a proof's key names (F4, F7).
    NotInFamily([u8; 32]),
    /// **The proof's public key is no admitted family's**: the outermost
    /// check of a recursion (`docs/recursion.md` §7.3,
    /// `docs/family-key.md` §7.2, F7) — the key every transcript of the
    /// chain absorbed must be the key of a family the decider holds.
    Key {
        /// The key the proof claims.
        found: [u8; 32],
    },
    /// **A group whose role is no role of the family** (F5).
    GroupRole {
        /// The level's artifact.
        artifact: [u8; 32],
        /// The group.
        group: usize,
    },
    /// **A group whose mode is not its role's artifact's** (F6).
    GroupMode {
        /// The level's artifact.
        artifact: [u8; 32],
        /// The group.
        group: usize,
    },
    /// **A group whose role's compiled system the level's declared table
    /// does not name in group order** (F8).
    GroupSystem {
        /// The level's artifact.
        artifact: [u8; 32],
        /// The group.
        group: usize,
    },
    /// **A role whose tape reads another count of network parameters than
    /// the family's first role** (F9, `docs/network-parameters.md` §3.4).
    ParamCount {
        /// The role's artifact.
        artifact: [u8; 32],
        /// Role 0's count.
        expected: usize,
        /// This role's.
        found: usize,
    },
    /// **A proof of another role than the caller expects**
    /// ([`crate::Expected`], F7).
    Role {
        /// The caller's.
        expected: morps_artifact::family::RoleId,
        /// The header's artifact's, in its family.
        found: morps_artifact::family::RoleId,
    },
    /// **A proof file's header names another label than the caller
    /// expects** ([`crate::Expected`]).
    Label {
        /// The caller's label.
        expected: Vec<u8>,
        /// The header's.
        found: Vec<u8>,
    },
    /// **A proof file's header names other network parameters than the
    /// caller expects** ([`crate::Expected`], `docs/network-parameters.md`
    /// §4.2).
    Params {
        /// The caller's parameter bytes.
        expected: Vec<u8>,
        /// The header's.
        found: Vec<u8>,
    },
    /// **A proof file's header names a state the caller does not accept**
    /// ([`crate::State`]).
    State {
        /// What the caller accepts.
        expected: crate::State,
        /// The header's public item.
        found: Vec<u8>,
    },
    /// A matrix's shape does not fit the leaf that wants to use it.
    Shape {
        /// Which dimension, and what it should have been.
        what: String,
    },
    /// The tape's run refused the proof, or its inputs did not fit the run
    /// ([`VerifyError::Setup`]).
    Verify(VerifyError),
}

impl std::error::Error for Error {}

impl Error {
    /// **The family rule that refused**, by the name
    /// `morps_snark::testing::admission::FamilyCase` and
    /// `python/morpsa/interp.py` give it (`docs/family-key.md` §7.2); `None`
    /// for any other refusal.
    pub fn family_rule(&self) -> Option<&'static str> {
        match self {
            Error::Manifest(e) => Some(e.rule()),
            Error::MissingRole(_) => Some("MissingRole"),
            Error::NotInFamily(_) => Some("NotInFamily"),
            Error::Key { .. } => Some("Key"),
            Error::Role { .. } => Some("Role"),
            Error::Params { .. } => Some("Params"),
            Error::GroupRole { .. } => Some("F5"),
            Error::GroupMode { .. } => Some("F6"),
            Error::GroupSystem { .. } => Some("F8"),
            Error::ParamCount { .. } => Some("F9"),
            _ => None,
        }
    }
}

impl From<morps_cart::store::StoreError> for Error {
    fn from(e: morps_cart::store::StoreError) -> Self {
        use morps_cart::store::StoreError as S;
        match e {
            S::BadFile { path, err } => Error::BadFile { path, what: err.to_string() },
            S::MisnamedFile { path, found, .. } => Error::MisnamedFile { path, found },
            S::DuplicateFile { path, first } => Error::DuplicateFile { path, first },
            S::UnknownMatrix(h) => Error::UnknownMatrix(h),
        }
    }
}

impl From<VerifyError> for Error {
    fn from(e: VerifyError) -> Self {
        Error::Verify(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, what } => write!(f, "{}: {what}", path.display()),
            Error::BadFile { path, what } => {
                write!(f, "{}: not a usable matrix file: {what}", path.display())
            }
            Error::DuplicateFile { path, first } => write!(f, "{} holds the same bytes as {}; index one of them", path.display(), first.display()),
            Error::MisnamedFile { path, found } => {
                write!(f, "{} is named by a digest, but its bytes hash to {}", path.display(), hex(found))
            }
            Error::UnknownMatrix(h) => write!(f, "no matrix in the store hashes to {}; the artifact needs a file this store does not have", hex(h)),
            Error::BadArtifact(what) => write!(f, "verifier artifact: {what}"),
            Error::Artifact(e) => write!(f, "{e}"),
            Error::Undecided { output, reads } => {
                write!(f, "the artifact's output {output} reads {reads}, which the decider does not decide")
            }
            Error::File(e) => write!(f, "{e}"),
            Error::UnknownArtifact(h) => write!(f, "no level artifact of hash {} was admitted", hex(h)),
            Error::Manifest(e) => write!(f, "{e}"),
            Error::MissingRole(r) => write!(f, "role {} of the family: its artifact was not handed in", r.0),
            Error::NotInFamily(h) => write!(f, "the artifact {} is no role of its family", hex(h)),
            Error::Key { found } => write!(f, "the proof's public key {} is no admitted family's", hex(found)),
            Error::GroupRole { artifact, group } => write!(f, "group {group} of {}: its role is no role of the family", hex(artifact)),
            Error::GroupMode { artifact, group } => write!(f, "group {group} of {}: its mode is not its role's artifact's", hex(artifact)),
            Error::GroupSystem { artifact, group } => {
                write!(f, "group {group} of {}: its role's compiled system is not in its declared table in group order", hex(artifact))
            }
            Error::ParamCount { artifact, expected, found } => {
                write!(f, "the role {} reads {found} network parameters, the family's first {expected}", hex(artifact))
            }
            Error::Role { expected, found } => write!(f, "a proof of role {}, not the expected {}", found.0, expected.0),
            Error::Label { expected, found } => {
                write!(f, "the proof ran under the label {:?}, not the expected {:?}", String::from_utf8_lossy(found), String::from_utf8_lossy(expected))
            }
            Error::Params { expected, found } => write!(f, "the proof ran under the parameters {}, not the expected {}", hex(found), hex(expected)),
            Error::State { expected, found } => {
                write!(f, "the proof's public item ({} bytes) is no state {expected:?} admits", found.len())
            }
            Error::Shape { what } => write!(f, "matrix does not fit its leaf: {what}"),
            Error::Verify(e) => write!(f, "{e}"),
        }
    }
}
