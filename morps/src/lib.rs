//! **MORPS as a library** (`README.md`, `docs/public-api.md` §2): a family
//! of recursive proofs declared, keygen'd, proved by role and decided,
//! over bytes. An application depends on this crate alone.
//!
//! - **[`app`]** defines an application: its transitions over
//!   [`app::Cs`], stacked as [`app::Rows`].
//! - **[`Family`]** declares the roles, each at its arity and [`Mode`] as
//!   types over its [`Group`]s; [`Family::keygen`] makes its [`KeyDir`],
//!   the key directory as one string of bytes, and [`Family::check`] is the
//!   validating load of one from elsewhere.
//! - **[`Setup`]** is the family's setup over the directory, built once a
//!   process and shared; [`Setup::prover`] a role's prover of it at a
//!   network's [`Params`].
//! - **[`Prover`]** is one role's view of the setup; [`Prover::prove`]
//!   a proof of a step over child proof files or empty slots, at a
//!   [`ProverSeed`] the caller draws, and [`Prover::check`] the step judged
//!   first.
//! - **[`Verifier`]** is the decider over the whole family; the `Ok` of
//!   [`Verifier::verify`] at a role and a state is the whole verdict
//!   (`docs/public-api.md` §2.6).
//! - **[`Error`]** is every refusal: a caller's bytes never panic.
//!
//! No IO, clock or randomness of its own; wasm is a compile target of it,
//! and keygen's cache is the caller's harness.

pub mod app;
mod family;
mod prove;
#[cfg(feature = "testing")]
pub mod testing;

pub use family::{Family, Group, KeyDir, Search};
pub use prove::{Prover, Setup, Verifier};

use morps_snark::recursion::cache::LoadError;

pub use morps_artifact::family::RoleId;
pub use morps_artifact::mode::{Clear, Pads};
pub use morps_artifact::security::Target;
pub use morps_hash::prg::ProverSeed;

/// **A network's parameters** (`docs/network-parameters.md` §2.1): one
/// 64-bit word an element, as many as the family declares
/// ([`Family::params`]). Values, not shape: no key holds them, so one key
/// directory serves every network; a prover and a verifier are bound to one
/// ([`Setup::prover`], [`Setup::verifier`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Params(Vec<u64>);

impl Params {
    /// The parameters `words`, element `i` word `i`.
    pub fn new(words: impl Into<Vec<u64>>) -> Self {
        Self(words.into())
    }

    /// Its words, element by element.
    pub fn words(&self) -> &[u64] {
        &self.0
    }

    /// Its elements' bytes as a public item holds them: sixteen an element,
    /// the word in the low eight.
    fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|&w| u128::from(w).to_le_bytes()).collect()
    }
}

/// **A level mode**: [`Pads`] (zero knowledge, padded) or [`Clear`]. Sealed:
/// these two only (`docs/public-api.md` §2.3).
pub trait Mode: morps_snark::recursion::LevelMode + sealed::Sealed {}
impl Mode for Pads {}
impl Mode for Clear {}

mod sealed {
    /// Only this crate's modes are [`super::Mode`]s.
    pub trait Sealed {}
    impl Sealed for super::Pads {}
    impl Sealed for super::Clear {}
}

/// **Every refusal** (`docs/public-api.md` §2.7): what an application
/// branches on, each with the refusing layer's message. A caller's bytes
/// (a key directory, a child, a step, a proof) never panic.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A key directory refused: its bytes, a missing or refused file, a role
    /// not admitted, at another mode or arity, or short of the target.
    Key(String),
    /// Keygen refused, naming the role when one is at fault.
    Keygen {
        /// The role.
        role: Option<RoleId>,
        /// Why.
        why: String,
    },
    /// A child's proof file refused before proving: not a proof of its
    /// group's role, under another key or label, or bytes its run refuses.
    Child {
        /// Its slot.
        slot: usize,
        /// Why.
        why: String,
    },
    /// A step refused: its payload count, a selected row that fails, or a
    /// workload it does not place.
    Step(String),
    /// A proof's bytes are off its role's file shape.
    Proof(String),
    /// A proof of another role than the one expected.
    Role {
        /// The caller's.
        expected: RoleId,
        /// The proof's.
        found: RoleId,
    },
    /// A proof under another family, label, network parameters or state.
    Header(String),
    /// The verdict refuses, at the sub-protocol named.
    Rejected {
        /// The sub-protocol.
        at: &'static str,
    },
}

impl Error {
    /// [`Error::Key`], by its message.
    fn key(e: impl std::fmt::Display) -> Self {
        Self::Key(e.to_string())
    }

    /// A prover's refusal of children and a step: [`Error::Child`] by its
    /// slot, else [`Error::Step`].
    fn judged(e: LoadError) -> Self {
        match e {
            LoadError::Child { slot, err } => Self::Child { slot, why: err.to_string() },
            e => Self::Step(e.to_string()),
        }
    }

    /// The decider's refusal of a proof.
    fn decided(e: morps_decider::Error) -> Self {
        use morps_decider::Error as D;
        match e {
            D::Role { expected, found } => Self::Role { expected, found },
            D::Key { .. } | D::Label { .. } | D::Params { .. } | D::State { .. } | D::NotInFamily(_) | D::UnknownArtifact(_) => Self::Header(e.to_string()),
            D::Verify(morps_core::VerifyError::Reject { at, .. }) => Self::Rejected { at },
            e => Self::Proof(e.to_string()),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Key(s) | Self::Step(s) | Self::Proof(s) | Self::Header(s) => f.write_str(s),
            Self::Keygen { role: Some(r), why } => write!(f, "role {}: {why}", r.0),
            Self::Keygen { role: None, why } => f.write_str(why),
            Self::Child { slot, why } => write!(f, "child {slot}: {why}"),
            Self::Role { expected, found } => write!(f, "a proof of role {}, not the expected {}", found.0, expected.0),
            Self::Rejected { at } => write!(f, "refused by {at}"),
        }
    }
}

impl std::error::Error for Error {}
