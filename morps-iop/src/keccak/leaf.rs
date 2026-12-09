//! The chain's leaf set: every public precomputation its verifiers do
//! outside [`Arith`](morps_core::sym::Arith) arithmetic, under the stable
//! names the artifact's leaf registry carries
//! (`docs/verifier-artifact-format.md` §7).
//!
//! The chain has none of its own: every layer below the output layer
//! defers its terminal to the chain's accumulation, the output layer's
//! weight is a selector's terms, read by one `level.expanded_mle` call
//! ([`crate::keccak::region::select::Landed::output_call`]), and the
//! accumulation's terminal is `morps_core`'s `level.matrix_mle` on
//! `keccak.m` ([`crate::keccak::chain::map_leaf`]). This crate registers the
//! fixed-bytes claims' deferred-vector leaf, re-exported here so this
//! module names every `keccak.` id the crate owns.
//! The retired `keccak.` ids, never reused, are listed in
//! `docs/verifier-artifact-format.md` §7.2.

use morps_core::leaf::{EvalShape, LeafKind, Role};

/// `keccak.fixed_contract`'s id ([`FixedLeaf`](crate::keccak::region::fixed::FixedLeaf)).
pub const FIXED_CONTRACT: &str = "keccak.fixed_contract";

/// Every registry id this crate implements: `keccak.fixed_contract`
/// ([`FixedLeaf`](crate::keccak::region::fixed::FixedLeaf)), a deferred evaluation the decider reads as a
/// contraction.
pub const KINDS: &[LeafKind] = &[LeafKind { id: FIXED_CONTRACT, role: Some(Role::Deferred), shape: Some(EvalShape::Contract) }];
