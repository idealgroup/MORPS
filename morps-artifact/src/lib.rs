//! What a verifier of a deployed proof reads besides `morps-core`
//! (`docs/module-hierarchy.md`): a level's artifact, its format and
//! admission ([`artifact`]), the family its key names ([`family`]), the modes it is read in ([`mode`]), how its
//! calls are answered ([`calls`]), the proof file ([`file`](mod@file)), the opening's
//! leaves ([`leaf`]) and what an opening is worth ([`security`]). Data and
//! pure functions over it; no prover.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

pub mod artifact;
pub mod calls;
pub mod family;
pub mod file;
pub mod leaf;
pub mod mode;
pub mod security;
