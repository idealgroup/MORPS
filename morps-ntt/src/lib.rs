#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]
// unit tests may zip unequal lengths; library code may not (clippy.toml)

// Copyright 2024-2025 Irreducible, Inc.
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! `morps-ntt`: the additive (Lin–Chung–Han) NTT over F_{2^128}, the one
//! implementation in MORPS, in two modules.
//!
//! - [`basis`]: the encoding matrix `E[j, i] = X̂_i(ω_j)` by its basis
//!   tables, scalar and small: the entry formula, the row evaluation a
//!   decider's `code.at` runs ([`basis::Matrix::code_at`]), the transposed
//!   network, and the closed forms the fold reads. Everything a verifier
//!   needs.
//! - [`transform`]: the fast forward transform ([`AdditiveNttF128`])
//!   and its kernels, over the same [`basis::Tables`]: the code the PCS
//!   commits under, and `E·m` for anyone who wants the whole codeword
//!   ([`transform::encode`]).
//!
//! The domains are the standard subspace `{0,…,2^ℓ−1}` and the proper coset
//! `x^64 + V` ([`basis::Domain`]), which the CART descriptors
//! `morps_cart::format::types::ntt_domain::{SUBSPACE, STANDARD_COSET}` name;
//! `morps_cart::ntt` checks a descriptor and calls this crate.
//!
//! # Provenance
//!
//! [`transform`] is vendored: flock's `ntt::additive_ntt_f128` (from
//! <https://github.com/succinctlabs/flock> rev `e636760`, whose algorithm
//! skeleton is in turn derived from binius64's `NeighborsLastReference`).
//! Upstream licence headers are kept; MORPS-local changes are commented at
//! each site with `MORPS:`. [`basis`] is MORPS's own. The field basis —
//! GHASH form, no bit reflection, so nothing converts — is
//! `morps_field::gf2_128`'s header.
//!
//! # The reference
//!
//! The entry formula is the definition. `basis`'s tests check the
//! transform, the transposed network, the row evaluation and the closed
//! forms against it; the Python mirror (`python/morpsa/cart.py`) is an
//! independent second implementation of the same matrix, run against the
//! Rust fixtures.
//!
//! # One block at a time
//!
//! Every interleaved transform runs on a [`Block`] of a larger one: the
//! whole transform is [`Block::WHOLE`]. The PCS commit encodes its
//! codeword a few coset blocks at a time (`docs/pcs-interface.md` §7)
//! through the `_block_` entry points, which run the whole transform's
//! kernels with the block's twiddles.
//!
//! # Threads
//!
//! The caller's rayon pool. Pool choice cannot change output bits: every
//! sub-group is written deterministically.

pub mod basis;
pub mod transform;

pub use transform::AdditiveNttF128;

/// **Which part of a transform a buffer holds**: block `index` of layer
/// `layer`, the `2^{log_d − layer}` consecutive positions from
/// `index · 2^{log_d − layer}` of a transform of `2^{log_d}` positions,
/// `log_d` being `layer` plus the buffer's own log length. From layer
/// `layer` on, a block's outputs depend on that block alone, so it runs
/// those layers on its own: its local block `k` at layer `layer + j` is
/// the transform's block `(index << j) | k`. [`Block::WHOLE`] is the whole
/// transform.
///
/// What a low-rate encoding runs a coset block at a time: past the
/// replicated layers every block holds the same message, and the block's
/// outputs are its slice of the codeword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// The layer the block is one of `2^layer` at.
    pub layer: usize,
    /// Its index among them, `< 2^layer`.
    pub index: usize,
}

impl Block {
    /// The whole transform: the one block of layer 0.
    pub const WHOLE: Block = Block { layer: 0, index: 0 };

    /// The transform's `(layer, block)` at local layer `j`, local block `k`.
    #[inline(always)]
    pub(crate) fn global(self, j: usize, k: usize) -> (usize, usize) {
        (self.layer + j, (self.index << j) | k)
    }

    /// The block's log length for a buffer of `n` positions, after checking
    /// it fits a transform of at most `2^max_log_d` positions and `start`
    /// (a transform layer) lies in it.
    pub(crate) fn check(self, n: usize, max_log_d: usize, start: usize) -> usize {
        assert!(n.is_power_of_two(), "length must be a positive power of 2");
        let local = n.trailing_zeros() as usize;
        assert!(self.layer + local <= max_log_d, "transform longer than the domain");
        assert!(self.index < 1usize << self.layer, "block index past its layer");
        assert!(self.layer <= start && start <= self.layer + local, "start layer outside the block");
        local
    }
}
