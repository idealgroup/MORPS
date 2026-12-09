//! The protocol core of MORPS: everything a verifier needs that is not
//! a statement. The statement crates (morps-iop, morps-pcs) depend on
//! this and not on each other; the roof document is `docs/design.md`.
//!
//! The layers, bottom up:
//!
//! - **Fiat-Shamir.** [`transcript`] is the framed Keccak duplex
//!   (`docs/hash-function.md` §3, §4), [`channel`] types its messages
//!   (`docs/transcript.md`), [`wire`] and [`bytes`] are the proof's byte
//!   stream (`docs/proof-format.md`), and [`absorb`] places a tape's
//!   transcript bytes in a Keccak absorb chain.
//! - **Under the engines** (`morps_sumcheck`): [`round`], [`mle`],
//!   [`kernels`], [`bytetab`] and [`code`], the Encode matrix.
//! - **Value domains.** [`sym`]: one verifier per protocol, at
//!   `sym::Native` to decide, recorded to trace, and [`sym::Padded`], the
//!   padded meaning of a compiled level (`docs/zk-pads.md` §5, §7.2); the
//!   prover's sinks send clear or padded.
//! - **Recording.** [`trace`] keeps a [`trace::Tape`], [`artifact`]
//!   serializes and validates it (`docs/verifier-artifact.md`), [`interp`]
//!   executes it against a proof, [`relate`] states its checks as the
//!   relations `morps_snark::system` proves (`docs/zk-pads.md` §4), and
//!   `audit` prices it statically (`docs/tape-dag.md` §4).
//! - **Measurement.** [`probe`] names phases for a measurement binary;
//!   [`morps_field::par`] decides whether a region is cut into rayon tasks.
//!
//! The field is [`morps_field`], re-exported as [`F128`]; `testing`
//! (feature `testing`) holds the shared seeded generators, never protocol
//! code.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

/// The challenge field: GF(2^128) in the 0x87 polynomial-basis
/// representation ([`morps_field::F128`]), one type shared with the PCS.
/// Witness bits embed as ZERO/ONE.
pub type F128 = morps_field::F128;
pub use error::{StreamError, VerifyError};

pub mod absorb;
pub mod artifact;
#[cfg(any(test, feature = "testing"))]
pub mod audit;
pub mod bits;
pub mod bytes;
pub mod bytetab;
pub mod channel;
pub mod claim;
pub mod code;
pub mod cs;
pub mod error;
pub mod expanded;
pub mod forms;
pub mod fxhash;
pub mod honesty;
pub mod interp;
pub mod kernels;
pub mod leaf;
pub mod mle;
pub mod probe;
pub mod query;
pub mod relate;
pub mod round;
pub mod sym;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod trace;
pub mod transcript;
pub mod wire;
