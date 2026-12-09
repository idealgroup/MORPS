//! **The pure-pad level** (`docs/zk-pads.md` §0): a level proved with one pad
//! per sent element and verified by its compiled tape's walk (a decider
//! interprets the tape itself).
//!
//! ```text
//! shape   source tape (cap ‖ IOP, at Trace) ── compile ── [U;A;B], ULayout ── the grid (§2.1)
//! prove   draw level.pads ── pack ── commit ── cap ── IOP on the Padding sink
//!         ── λ ── p ── the system (§5) ── the five constraints ── open
//! verify  the compiled tape's walk in the padded meaning (§3.3, §7.2)
//! ```
//!
//! Two modes, each a type (`docs/transcript.md` rule 4): [`Pads`] (`MORPSA20`,
//! a hiding PCS) and its clear twin [`Clear`] (`MORPSC20`, a plain PCS, zero
//! pads; §8). Both run the protocols as transparent IOPs: the padding sink
//! pads what they send, and the compile turns their checks into the system.

use super::*;
use crate::system::compile::Compiled;
use crate::system::{Stack, ULayout};
use morps_core::claim::MapVal as _;
use morps_field::ZipEq;

mod batch;
mod layout;
mod prove;
mod shape;
mod trace;
mod verify;

#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "testing"))]
pub use layout::slot_pads;
pub use layout::{Layout, PadRun};
#[cfg(any(test, feature = "fixtures"))]
pub(crate) use prove::Walked;
#[cfg(any(test, feature = "fixtures"))]
pub use prove::prove;
pub(crate) use prove::{OwnPublic, OwnRun, prove_with};
#[cfg(any(test, feature = "testing"))]
pub use shape::source_tape;
pub use shape::{CompiledShape, Derived, LevelShape, Prior, ProofContext, Source, Suspended};
pub use trace::record;
#[cfg(any(test, feature = "fixtures"))]
pub use trace::trace;
#[cfg(any(test, feature = "testing"))]
pub use verify::native_relations;
pub use verify::{Verified, verify};

/// **How a pure-pad mode draws its pads** (`docs/zk-pads.md` §8): the
/// prover's half of a [`PadMode`]. A mode proves over any [`Pcs`] whose
/// marker is the mode's (`P: Pcs<Mode = M::Pcs>`).
pub trait Draw: PadMode {
    /// `n` pads off `rng`, in order: uniform under [`Pads`]; zeros under
    /// [`Clear`], which draws nothing.
    fn pads(n: usize, rng: &mut PrgStream) -> Vec<F128>;
}

impl Draw for Pads {
    fn pads(n: usize, rng: &mut PrgStream) -> Vec<F128> {
        (0..n).map(|_| rng.f128()).collect()
    }
}

impl Draw for Clear {
    fn pads(n: usize, _: &mut PrgStream) -> Vec<F128> {
        vec![F128::ZERO; n]
    }
}
