//! The deployed proof and the recursion over it, on the Keccak statement
//! of [`morps_iop`].
//!
//! A deployed proof ([`proof`]) is the selector level statement
//! ([`selector::RegionStatement`], `docs/selector-level.md`) and its level over
//! one commitment, one transcript and one opening; its consumers
//! ([`consumer`]) claim the hash tables' tiles, among them the SC consumer,
//! which checks a child's verifier (`docs/recursion.md`
//! §3). `morps_iop` holds what the statement is made of — the chain,
//! the hash tables and their regions, the dense layout — and this module
//! what verifies a child: the consumers, the level, the child's owed claims
//! and the SC consumer's matrices.
//!
//! ## Modules
//!
//! - [`consumer`] — who claims each tile: the query check, the path
//!   steering, the SC consumer and the stand-in.
//! - [`selector`] — the selector pipeline as a level statement
//!   ([`selector::RegionStatement`], `selector::RegionStatementProver`).
//! - [`lower`] — the lowering as built: a child's steps and the parent's
//!   matrices, read off the layout's walk (`docs/lowering.md` §1, §4).
//! - [`owed`] — the claims a verified child owes, folded by its parent.
//! - [`sc`] — the SC consumer's sumcheck: a child verifier's constraints
//!   as one Hadamard sumcheck over its rows, then the short
//!   sumcheck that pays what it owes.
//! - [`app`] — an application's rows: the state transitions a proof
//!   proves beside its children (`docs/business-logic.md`).
//! - [`cart`] — the SC consumer's matrices as CART artifacts (`Φ`, the
//!   SC file).
//! - [`proof`] — the deployed proof (above).
//! - [`honest`] — the honest deployed workload: a real child's opening,
//!   read back from the child's own proof.
//! - [`case`] — a proof's case: the workload over its children and the
//!   shape built from it.
//! - `fixtures` — the canned inputs the tests, benches and examples run
//!   over (feature `fixtures`).
//! - [`finder`] — the shape finder: keygen, the one entry point that
//!   outputs an artifact and its CART files.
//! - [`setup`] — the prover's and the verifier's setups, built from an
//!   artifact and its CART files as given.
//! - [`prover_key`] — the prover key: a setup's costly objects, written by
//!   keygen and read back (`docs/setup-phase.md` §3.6).
//! - [`cache`] — the key directory: an artifact, its CART files and
//!   children's proofs as files.
//! - `chain` — the test harness (feature `testing`): proofs over any
//!   child, one at a time.

pub mod app;
pub mod cache;
pub mod cart;
pub mod case;
#[cfg(any(test, feature = "testing"))]
pub mod chain;
pub mod consumer;
pub mod finder;
#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;
pub mod honest;
pub mod lower;
pub mod owed;
pub mod proof;
pub mod prover_key;
pub mod sc;
pub mod selector;
pub mod setup;

/// **The pure-pad mode a recursion runs in** (`docs/recursion.md` §1,
/// `docs/zk-pads.md` §8): [`morps_artifact::mode::Pads`] or
/// [`morps_artifact::mode::Clear`], a level's own; its children's need
/// not be its own (`docs/mixed-modes.md`).
/// Its one item is the declared shape `S` is pinned at
/// ([`finder::Declared::deployed`]).
pub trait LevelMode: crate::Draw<Pcs: morps_pcs::mode::Mode + Send + Sync> + Send + Sync {
    /// `S`'s declared shape at arity `K` and `target` with no application,
    /// as [`finder::find`] finds it; `None` at another arity.
    fn deployed<const K: usize>(target: morps_artifact::security::Target) -> Option<finder::Declared>;
}

/// Every crate's leaf kinds (`morps_core::leaf::KINDS`,
/// `morps_artifact::leaf::KINDS`, `morps_iop::keccak::leaf::KINDS`): the table a
/// level's extraction, its artifact's admission and the decider take.
pub fn leaf_table() -> morps_core::leaf::LeafTable {
    morps_core::leaf::LeafTable::new(&[morps_core::leaf::KINDS, morps_artifact::leaf::KINDS, morps_iop::keccak::leaf::KINDS])
}
