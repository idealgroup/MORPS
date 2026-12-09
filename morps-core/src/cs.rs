//! **The constraint system a PCS proves** (`docs/pcs-interface.md` §2),
//! named without a PCS: what a statement's witness is ([`Witness`]) and
//! its allocator ([`regions`]), the witness's box and the region a PCS
//! commits in it ([`Grid`]), the claims an
//! opening answers ([`Constraint`], [`LinearClaim`]) and their definition
//! ([`evaluate`], [`check`]), the commitment's messages
//! ([`send_commitment`], [`read_commitment`]), and the PCS a driver proves
//! over ([`Pcs`], `docs/pcs-interface.md` §1.1).

mod constraint;
mod eval;
mod grid;
pub mod regions;

#[cfg(any(test, feature = "testing"))]
pub use constraint::lift_batch;
pub use constraint::{CellShape, Constraint, FieldTensor, Folded, Rank1};
pub use eval::{check, evaluate};
pub use grid::Grid;

use crate::channel::{Cap, Count, Message, Prover, Shape, Sink, Verifier};
use crate::sym::{Arith, Domain, Fixed, Sinks, Source};
use crate::{F128, VerifyError};
use morps_hash::Digest;
use morps_hash::prg::ProverSeed;

/// What the caller has (`docs/pcs-interface.md` §4.2): the bit witness, its
/// replication unit and its field-valued slots. A shape search turns it into
/// a width, a bit box, a region in the box, an `L`-row block for the slots,
/// and the domain, rate and query numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Witness {
    /// The bit witness's length on the box axis.
    pub n_bits: usize,
    /// The replication unit in bits: the granule the statement's matrices repeat
    /// over, which a row boundary may not split (a Keccak state is `2^12` bits).
    /// A power of two, in bits so that it does not depend on the width.
    pub unit_bits: usize,
    /// Field-valued element slots the proof commits (pads, `z` cells), placed in the `L`-row block above the bit region.
    pub n_slots: usize,
}

impl Witness {
    /// A witness with no slots.
    pub fn new(n_bits: usize, unit_bits: usize) -> Self {
        Self { n_bits, unit_bits, n_slots: 0 }
    }
    /// The same with a slot count.
    pub fn with_slots(mut self, n_slots: usize) -> Self {
        self.n_slots = n_slots;
        self
    }
    /// Units the witness spans: `⌈n_bits / unit_bits⌉`.
    pub fn units(&self) -> usize {
        self.n_bits.div_ceil(self.unit_bits)
    }
}

/// A linear query as the verifier states it: the element-variable `point`,
/// the 128 slot `weights` the caller's lincheck reduced its public weight
/// to, and `value = Σ_j weights[j]·s_hat[j]`. [`Constraint::linear`] turns
/// one into a [`Constraint`].
#[derive(Clone, Debug)]
#[must_use = "a linear query the opening must answer"]
pub struct LinearClaim {
    /// The element-variable point, LSB-first (`point[k]` is the
    /// coordinate of element-index bit `k`), over the grid's cells in
    /// `[cols ‖ rows]` order.
    pub point: Vec<F128>,
    /// The 128 slot weights the caller's lincheck reduced its public
    /// weight to at `point` (for a point evaluation, the eq table of its
    /// in-cell coordinates, `intra[b]` that of bit `b`; `docs/packing-field.md`
    /// §4.5).
    pub weights: Vec<F128>,
    /// The claimed `Σ_j weights[j]·s_hat[j]`.
    pub value: F128,
}

/// The commitment's phase, a proof's first: one [`Cap`] per digest; `var` is
/// the digest count (`docs/proof-format.md` §2.1).
pub const COMMITMENT: Shape = Shape::new(&[(Cap::KIND, Count::Var)]);

/// The prover's first messages: the commitment's digests, one [`Cap`] each,
/// in the clear at every mode (`docs/pcs-interface.md` §1.1).
pub fn send_commitment<S: Sinks>(digests: &[morps_hash::Digest], p: &mut Prover<S>) {
    p.run_phase(COMMITMENT, digests.len(), |k| {
        for entry in digests {
            k.clear_message(Cap::of(entry));
        }
    });
}

/// The verifier's read of [`send_commitment`]'s messages off the handle's
/// stream: `n` digests (each message is a digest's two little-endian
/// halves, `docs/proof-format.md` §5.2). A recording domain records them,
/// the padded one numbers their slots without a pad.
///
/// # Errors
///
/// A short stream, or an entry with no clear value.
pub fn read_commitment<D: Domain>(n: usize, v: &mut Verifier<D>) -> Result<Fixed<Vec<morps_hash::Digest>>, VerifyError> {
    let half = |x: &D::Val| x.public().ok_or("a cap entry: a clear read with no value");
    let entries = v.run_phase(COMMITMENT, n, |src| {
        let mut entry = || -> Result<_, VerifyError> {
            let m = src.clear_message::<Cap>()?;
            Ok(Cap::digest(&[half(&m[0])?, half(&m[1])?]))
        };
        (0..n).map(|_| entry()).collect::<Result<Vec<_>, VerifyError>>()
    })?;
    Ok(Fixed::new(entries))
}

crate::message!(
    /// The answers of one fold round's two out-of-domain samples
    /// (`docs/beep-opening.md` §2): `[b_{1,0}, b_{1,1}, b_{2,0}, b_{2,1}]`,
    /// sample `s`'s evader on the word's two halves. Sent in the clear at
    /// every mode: the commitment's sample's after the cap ([`SAMPLE`]), and
    /// the opening's after each row round but the last.
    SampleAnswers, crate::channel::Tag::SampleAnswers, { b10, b11, b20, b21 }
);

/// The commitment's sample's phase (`docs/beep-opening.md` §3.2 row 2): its
/// points are squeezed first, then `var` [`SampleAnswers`].
pub const SAMPLE: Shape = Shape::new(&[(SampleAnswers::KIND, Count::Var)]);

/// What a PCS squeezes and reads straight after its cap, before its caller's
/// first challenge (`docs/beep-opening.md` §3.2 rows 1–2): `points`
/// challenges, then `answers` [`SampleAnswers`] messages. A level's slots
/// count the answers with the cap's: clear, no pad.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleShape {
    /// Challenges squeezed after the cap.
    pub points: usize,
    /// [`SampleAnswers`] messages read after them.
    pub answers: usize,
}

impl SampleShape {
    /// No sample: nothing squeezed or read.
    pub const NONE: Self = Self { points: 0, answers: 0 };

    /// The elements the answers take on the stream.
    pub fn elements(&self) -> usize {
        SAMPLE.elements(self.answers)
    }
}

/// The commitment's sample as read ([`read_sample`]): its points and its
/// answers' elements, in stream order; empty for a PCS with none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sample<V> {
    /// The squeezed points.
    pub points: Vec<V>,
    /// The answers' elements, as the stream carried them.
    pub answers: Vec<V>,
}

/// The verifier's half of [`Pcs::sample`], after [`read_commitment`]: the
/// points squeezed, then the answers read in the clear.
///
/// # Errors
///
/// A short stream.
pub fn read_sample<D: Domain>(shape: SampleShape, v: &mut Verifier<D>) -> Result<Sample<D::Val>, VerifyError> {
    let points = v.challenges(shape.points);
    let answers = v.run_phase(SAMPLE, shape.answers, |src| {
        let mut out = Vec::with_capacity(shape.elements());
        for _ in 0..shape.answers {
            out.extend_from_slice(&src.clear_message::<SampleAnswers>()?[..SampleAnswers::ARITY]);
        }
        Ok(out)
    })?;
    Ok(Sample { points, answers })
}

/// **A polynomial commitment over the witness's box**
/// (`docs/pcs-interface.md` §1.1): what a driver proves and verifies over,
/// with no geometry of its own matrix in view. A PCS commits the cells of
/// its [`Grid`], sends that commitment first ([`send_commitment`]), and
/// opens a batch of [`Constraint`]s last, after every challenge the batch
/// names; both sides take the batch in the same order.
///
/// Everything an opening randomizes is drawn in [`Pcs::commit`] from the
/// proof's seed, before the first challenge; whatever it sends after is a
/// function of that and of the challenges (`docs/pcs-interface.md` §1.3). Its
/// own checks it states through the verifier's handle, so a domain that
/// hides values turns them into its relations as it does every verifier's.
pub trait Pcs {
    /// The hiding marker a pad mode names (`P: Pcs<Mode = M::Pcs>`).
    type Mode: Copy + 'static;
    /// What [`Pcs::commit`] keeps for [`Pcs::open`]: every random value of
    /// the opening among it.
    type ProverData;
    /// What [`Pcs::sample`] returns for [`Pcs::open`]: the commitment's
    /// sample's points (`()` for a PCS with none).
    type Sampled;
    /// The proof file's trailer, beside the stream.
    type Opened;
    /// The witness's box this PCS was built for.
    fn grid(&self) -> Grid;
    /// Digests the commitment sends, the proof's first messages.
    fn commitment_len(&self) -> usize;
    /// Commit to `cells`, the box's [`Grid::packed_len`] words, drawing every
    /// random value of the opening from `seed`: the commitment's digests and
    /// what the opening needs.
    fn commit(&self, cells: &[F128], seed: ProverSeed) -> (Vec<Digest>, Self::ProverData);
    /// What the commitment's sample squeezes and sends ([`SampleShape`]):
    /// none by default.
    fn sample_shape(&self) -> SampleShape {
        SampleShape::NONE
    }
    /// **The commitment's sample** (`docs/beep-opening.md` §3.2 rows 1–2),
    /// sent by whoever sent the cap, straight after it: the points squeezed
    /// and the answers sent in the clear. Returns the points, which the
    /// caller hands to [`Pcs::open`].
    fn sample<S: Sinks>(&self, pd: &Self::ProverData, p: &mut Prover<S>) -> Self::Sampled;
    /// Open `batch` on the handle: every message after the batch's values
    /// were bound, at [`crate::sym::Plain`] whatever `S` is (the opening's
    /// messages carry no pads). `sampled` is what [`Pcs::sample`] returned
    /// on this handle. `hints` are the prover's folds of rank-1 terms
    /// ([`Folded`]), which a PCS may ignore. Returns the trailer.
    fn open<S: Sinks>(&self, pd: &Self::ProverData, sampled: &Self::Sampled, batch: &[Constraint], hints: &[Folded<'_>], p: &mut Prover<S>) -> Self::Opened;
    /// The trailer as the advice the verifier's handle reads
    /// ([`Verifier::with_advice`]).
    fn advice<'a>(&self, opened: &'a Self::Opened) -> crate::query::Advice<'a>;
    /// The opening's verifier, after the batch: draws its own challenges and
    /// reads its own messages and the handle's advice. `commitment` is the
    /// commitment's digests as the domain's elements, two a digest, read off
    /// the stream before the first challenge ([`read_commitment`]), and
    /// `sample` the commitment's sample read after it ([`read_sample`] at
    /// [`Pcs::sample_shape`]).
    ///
    /// # Errors
    ///
    /// A batch that does not fit the box, and every refusal of the opening.
    fn verify<D: Domain>(&self, commitment: &[D::Val], sample: &Sample<D::Val>, batch: &[Constraint<D::Val>], v: &mut Verifier<D>) -> Result<(), VerifyError>;
}
