//! The engines of MORPS (`docs/module-hierarchy.md`): transparent IOPs
//! over `morps_core`'s handles, which hold no zero knowledge of their own.
//!
//! - [`fold`] folds matrix-evaluation claims (`docs/matrix-folding.md` §3);
//!   [`linrows`] is the level lincheck (§4); [`sumcheck`] is the degree-2
//!   product sumcheck the lincheck streams through, and [`stream`] its
//!   low-memory backend; [`hadamard`] is the Hadamard sumcheck a parent
//!   runs over a child verifier's constraints.
//! - [`matrix`] holds the matrices the engines read, and [`eqmat`] the one
//!   matrix-against-eq primitive both sides of a lincheck use.
//! - [`accumulate`] is the engine side of one accumulation step
//!   (`docs/matrix-folding.md` §5); the driver that composes the engines
//!   under a commitment is `morps_snark`.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

pub mod accumulate;
pub mod eqmat;
pub mod fold;
pub mod hadamard;
pub mod linrows;
pub mod matrix;
pub mod stream;
pub mod sumcheck;
