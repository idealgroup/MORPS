//! The level driver: one accumulation step (`docs/matrix-folding.md` §5,
//! `docs/zk-pads.md` §0). The level's witness and the children's claims are
//! committed as one grid, the lincheck and the fold run over it, and the
//! surface is opened against the commitment.
//!
//! ```text
//! layout ── pads ── pack ── commit ── cap
//!   S   (a statement's host: claim rows about the witness)
//!   LC  (one sink strategy across the sub-arguments, lincheck and fold)
//!   F   (incoming claims as Slot::Z cells; terminals are leaf outputs)
//!   p   (the compiled system: the p program, phase one, phase two)
//!   O   open: the five constraints of the pure-pad batch
//! ```
//!
//! Generic over the pure-pad mode ([`PadMode`]: [`Pads`] over a hiding PCS,
//! [`Clear`] at zero pads over a plain one) and over the PCS ([`Pcs`] of the
//! mode's marker, `docs/pcs-interface.md` §1.1). The transcript is keyed
//! ([`Prover::keyed`], [`Verifier::keyed`]; `docs/transcript.md` §2.1).
//!
//! [`rows`] is the level's IOP walk from the cap to the fold's terminals,
//! generic over the domain; recorded at [`Trace`] it is the source tape the
//! compile reads. The verifier never sees the children: incoming claims are
//! committed `Slot::Z` cells (`docs/transcript.md` rule 3).
//!
//! [`recursion`] is the deployed proof over the Keccak statement and the
//! recursion over it (`docs/recursion.md` §1).

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

use morps_artifact::mode::{Clear, PadMode, Pads};
use morps_core::F128;
use morps_core::channel::{Prover, Verifier};
use morps_core::claim::{Accumulator, OwedClaim, ProofConfig};
use morps_core::claim::{MatClaim, MatPoint, MatrixId};
use morps_core::sym::{self, Affine, Arith, Domain, Fixed, Leaf, Plain, Sinks};
use morps_core::trace::{Tape, Trace, Traced};
use morps_core::wire::ProofReader;
use morps_hash::Digest;
use morps_hash::prg::{PrgStream, ProverSeed};
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::fold::{self, Rider, RiderIn, ZNumbering};
use morps_sumcheck::linrows::{self, RowClaim};
use morps_sumcheck::matrix::FoldMatrixProver;

use morps_artifact::file::ProofFile;
use morps_core::cs::regions::{Regions, Span};
use morps_core::cs::{CellShape, Constraint, FieldTensor, Grid, Pcs};
use morps_core::error::VerifyError;
use morps_core::sym::Slot;
use morps_field::LOG_PACKING;

/// An item public under the `testing` feature and crate-internal otherwise:
/// what hands a caller-chosen witness to the raw prover, so a production
/// build proves only through the setups.
macro_rules! testing_pub {
    ($(#[$attr:meta])* $kind:ident $($item:tt)*) => {
        #[cfg(any(test, feature = "testing"))]
        $(#[$attr])* pub $kind $($item)*
        #[cfg(not(any(test, feature = "testing")))]
        $(#[$attr])* pub(crate) $kind $($item)*
    };
}

pub mod artifact;
mod hosting;
mod input;
mod layout;
mod pads;
mod prove;
pub mod recursion;
mod statement;
pub mod system;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod walk;
/// A tape as a constraint system (`docs/recursion.md` §2.2), extracted.
pub mod wiring {
    pub mod padded;
}

pub use hosting::HostedOut;
use hosting::{Hosting, RowFaces, check_deferred, landing_rows, late_landing, lin_rows, place_rows};
pub use input::{PackedWitness, ProveIn, WitnessIn};
pub use layout::LayoutError;
use layout::witness_block;
use morps_core::cs::{read_commitment, send_commitment};
#[cfg(any(test, feature = "testing"))]
pub use pads::native_relations;
#[cfg(any(test, feature = "fixtures"))]
pub use pads::prove;
#[cfg(any(test, feature = "testing"))]
pub use pads::slot_pads;
#[cfg(any(test, feature = "testing"))]
pub use pads::source_tape;
#[cfg(any(test, feature = "fixtures"))]
pub use pads::trace;
pub use pads::{CompiledShape, Derived, Draw, Layout, LevelShape, PadRun, Prior, ProofContext, Source, Suspended, Verified, record, verify};
pub use prove::ProveOut;
use prove::{IopIn, IopOut, prove_iop};
pub use statement::{
    BlockClaim, Folded, GroupShape, Hosted, LateRider, NoStatement, PerHost, Statement, StatementHost, StatementIn, StatementOut, StatementProver,
    StatementProving,
};
use walk::outgoing;
#[cfg(any(test, feature = "fixtures"))]
use walk::reads_from_start;
pub use walk::{ProofRun, Walk, rows};
