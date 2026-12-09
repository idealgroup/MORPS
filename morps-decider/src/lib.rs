//! The generic decider: run a verifier artifact's tape with matrices read
//! from CART files.
//!
//! A **verifier artifact** (`morps_core::artifact`) carries a tape and a
//! table of matrix content hashes; a **matrix store** ([`MatrixStore`](morps_cart::store::MatrixStore))
//! resolves those hashes against CART files, verifying each before use; a
//! **generic leaf** ([`leaf`]) answers a matrix-context call, by the
//! evaluation `docs/matrix-folding.md` §8.2 allows or, for
//! `core.linear_map`, the matrix applied to the call's inputs
//! (`docs/zk-lincheck.md` §7.4). Adding a matrix is a data change
//! (`docs/matrix-folding.md` §8.1). The tape says what to run; this crate
//! decides nothing about a protocol, except that a level's artifact
//! ([`Admitted`]) states its opening on its tape, so every call and the
//! query set are answered too (`docs/verifier-artifact-format.md` §10).
//!
//! Deciding a proof with no parent is three steps:
//!
//! - **the files**: [`MatrixStore::from_files`](morps_cart::store::MatrixStore::from_files) over [`Dir::read`], the
//!   crate's one IO;
//! - **the family**: [`Decider::admit_dir`] (each manifest stored under its
//!   key, each artifact under its hash, `docs/proof-format.md` §3.6,
//!   `docs/family-key.md` §7), [`Decider::admit_family`] or
//!   [`Decider::admit`] (one artifact as a family of one);
//! - **the proof**: [`Decider::decide`] against what the caller expects
//!   ([`Expected`]: the family's key and the role among it); an `Ok` leaves
//!   nothing to check.
//!
//! The narrower runs and the test oracles are behind the `testing` feature.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

pub mod dir;
pub mod error;
pub mod leaf;
pub mod run;

pub use dir::Dir;
pub use error::{Error, Result};
pub use leaf::{Contraction, SparseColumn, matrix_mle};
pub use morps_artifact::family::{Manifest, RoleId};
#[cfg(any(test, feature = "testing"))]
pub use run::Request;
pub use run::{Admitted, Decided, Decider, Expected, State};
