//! A level's artifact's shared parts (`docs/verifier-artifact-format.md`
//! §10–§13): the errors and rules every loader reports ([`Rule`],
//! [`ArtifactError`]) and the geometry record ([`Geometry`], §10.2) a setup
//! builds a level's `Pcs` from. The level artifact itself is the pure-pad one, `MORPSA20`
//! for a [`crate::mode::Pads`] level and `MORPSC20` for a
//! [`crate::mode::Clear`] one ([`Artifact`], `docs/zk-pads.md` §9).

use morps_core::F128;
use morps_core::artifact::{KeyedTape, decode_tape_as, reads_cap};
use morps_core::bytes::{Need, Reader, Writer, ensure};
use morps_core::channel::Tag;
use morps_core::trace::{Event, Tape};

mod pads;
pub use pads::{Application, Artifact, Content, Geometry, Group, MAX_LOG, WalkFacts, cap_reads};

// ------------------------------------------------------------- the errors

/// Which rule refused an artifact (`docs/verifier-artifact-format.md` §11),
/// or which other check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// The tape part (§2–§6): `morps_core::artifact::decode_tape`'s refusal.
    Tape,
    /// The level part runs past the end of the bytes.
    Truncated,
    /// L1, presence: a level part iff the tape reads a `Cap`; the cap's
    /// reads first, clear, arity 2, a power of two of them.
    L1,
    /// L9, nothing after the level part.
    L9,
    /// L10, the query set is the tape's: one set
    /// ([`morps_core::query::QuerySet`]) over the tape's `Cap` and `UBar`
    /// reads, row rounds and nonces.
    L10,
    /// L11, the row half's param: `pcs.row_mle`'s lane map inside its cube.
    L11,
    /// L13, the application (§10.5): all zero, or `hashes` a power of two
    /// of at least 4, `lg_t ≤ 6` and `lg_rows + lg_t < 31`.
    L13,
    /// L14, the walk (§10.6): its slots elements a kind-0 read reads, none
    /// twice.
    L14,
    /// L16, the groups (§10): each of at least one child, its mode a mode,
    /// and its role `NONE` exactly when its capacity is zero.
    L16,
    /// A setup's refusal (§10.2): the geometry record and the tape do not
    /// build one PCS.
    Setup,
    /// The emitter: a level whose objects have no level part (a `Pcs` the
    /// shape does not rebuild).
    Emit,
    /// The audit (§12): the statement does not shape over the artifact's
    /// PCS, or makes another arity.
    Audit,
}

/// Why a level's artifact is refused: the rule, and what broke it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactError {
    /// The rule of §11 (or the check) that refused it.
    pub rule: Rule,
    /// What the bytes or the objects said.
    pub msg: String,
}

impl std::fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "level artifact, {:?}: {}", self.rule, self.msg)
    }
}

impl std::error::Error for ArtifactError {}

impl Rule {
    /// The refusal `msg` under this rule.
    fn err(self, msg: impl Into<String>) -> ArtifactError {
        ArtifactError { rule: self, msg: msg.into() }
    }
}

// ------------------------------------------------------ the opening's reads

/// The row `ū` a proof's `stream` carries for a level's `tape`: the `UBar`
/// reads' elements, where the tape's schedule puts them. `None` for a stream
/// shorter than the schedule.
pub fn u_bar_of(tape: &Tape, stream: &[u8]) -> Option<Vec<F128>> {
    let (mut elem, mut u_bar) = (0usize, Vec::new());
    for (tag, arity) in tape.reads().filter_map(|e| e.read()) {
        if tag == Tag::UBar as u8 {
            let bytes = stream.get(16 * elem..16 * (elem + arity as usize))?;
            u_bar.extend(bytes.as_chunks::<16>().0.iter().map(|b| F128::from_le_bytes(*b)));
        }
        elem += arity as usize;
    }
    Some(u_bar)
}

// ----------------------------------------------------------- the bytes

/// A [`Writer`] whose `u32` fields are counts: a `usize` that fits.
#[derive(Default)]
struct W(Writer);

impl W {
    fn u32(&mut self, v: usize) {
        self.0.u32(u32::try_from(v).expect("a count that fits a u32"));
    }
}

/// A [`Need`] whose read past the end is [`Rule::Truncated`], in the part it is at.
type Rdr<'a> = Need<'a, ArtifactError>;
