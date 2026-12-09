use super::trace::{Compiled, compiled_walk};
use super::*;

/// What one walk of a pure-pad level's verifier leaves ([`read_run`]): the
/// opening's relations on hidden values (constant rows, undecided), the
/// outgoing accumulator's values (the walk's outputs), the atoms of the
/// compiled tape's run, and the sponge's challenge after the whole level.
struct Read {
    rows: Vec<Fixed<Affine<sym::Seen>>>,
    outputs: Vec<F128>,
    atoms: morps_core::interp::Atoms<F128>,
    after: F128,
}

/// The value of a public `x`.
fn known(x: &impl Arith, what: &str) -> Result<F128, VerifyError> {
    x.public().ok_or_else(|| VerifyError::Setup(format!("{what} is hidden")))
}

/// The compiled tape's walk: the walk's run, the opening's verdict, the
/// relations on hidden values, the atoms, and the handle after the opening
/// ([`walk_rows`]).
pub(super) struct RowsWalked<'r, M: Draw> {
    run: ProofRun<Fixed<Affine<sym::Seen>>>,
    /// The opening's verdict: its reads and squeezes are among the atoms
    /// whatever it decided.
    opening: Result<(), VerifyError>,
    /// The relations the walk left on hidden values, undecided.
    pub(super) rows: Vec<Fixed<Affine<sym::Seen>>>,
    /// `K₁`, `K₂` as the walk's padded domain holds them.
    #[cfg_attr(not(any(test, feature = "testing")), allow(dead_code, reason = "read by `native_relations`, a testing entry point"))]
    relations: Vec<Affine<Fixed<Affine<sym::Seen>>>>,
    /// The compiled tape's run's atoms over the proof.
    pub(super) atoms: morps_core::interp::Atoms<F128>,
    v: Verifier<'r, Compiled<M>>,
}

/// **A pure-pad level's verifier, one walk** (`docs/zk-pads.md` §7.2):
/// [`compiled_walk`] at [`Compiled`] over `file` on a sponge keyed with
/// `keyed`, its trailer the advice ([`Pcs::advice`]) — the walk
/// [`trace`] records as the compiled tape, call for call, so its atoms
/// are that tape's run's over `file`. The opening's verdict is kept and the
/// relations on hidden values are left undecided. The key must be `key`,
/// and the walk must make the tape's counts of reads, squeezes and calls
/// (an opening that refused before its end is reported instead).
pub(super) fn walk_rows<'r, M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    (tape, key): (&Tape, &[u8; 32]),
    keyed: morps_core::transcript::Keyed<'_>,
    file: &'r ProofFile<P::Opened>,
) -> Result<RowsWalked<'r, M>, VerifyError> {
    if keyed.public.get(..32) != Some(&key[..]) {
        return Err(VerifyError::Setup("the proof's public item is not this artifact's key".into()));
    }
    let mut v = Verifier::over(morps_core::transcript::Transcript::keyed(keyed), Compiled::<M>::at_scale(), ProofReader::new(&file.stream))
        .with_advice(pcs.advice(&file.opened));
    let (run, opening, relations) = compiled_walk::<M, P, S, Compiled<M>>(pcs, ctx, &mut v)?;
    let rows = v.domain_mut().take_rows();
    let atoms = v.domain().atoms().clone();
    let counts = (atoms.msgs.len(), atoms.challenges.len(), atoms.leaves.len());
    if counts != (tape.msgs as usize, tape.challenges as usize, tape.calls.len()) {
        opening?;
        return Err(VerifyError::Setup(format!("the walk's (reads, squeezes, calls) {counts:?} are not its tape's")));
    }
    Ok(RowsWalked { run, opening, rows, relations, atoms, v })
}

/// [`walk_rows`], the opening's verdict, the walk's outputs read, and the
/// sponge's challenge after it.
fn read_run<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    tape: (&Tape, &[u8; 32]),
    keyed: morps_core::transcript::Keyed<'_>,
    file: &ProofFile<P::Opened>,
) -> Result<Read, VerifyError> {
    let RowsWalked { run, opening, rows, atoms, v, .. } = walk_rows::<M, P, S>(pcs, ctx, tape, keyed, file)?;
    opening?;
    let outputs = run.outputs().map(|o| known(o, "an output")).collect::<Result<_, _>>()?;
    let (mut sponge, _) = v.into_parts();
    Ok(Read { rows, outputs, atoms, after: sponge.challenge() })
}

/// `K₁`, `K₂` as the native verifier's padded domain holds them over `file`,
/// nothing decided but the opening: the reference a run of the tape's relations section is
/// compared with (`docs/zk-pads.md` §5.5).
///
/// # Errors
///
/// As [`walk_rows`].
#[cfg(any(test, feature = "testing"))]
pub fn native_relations<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    tape: (&Tape, &[u8; 32]),
    keyed: morps_core::transcript::Keyed<'_>,
    file: &ProofFile<P::Opened>,
) -> Result<Vec<Affine<F128>>, VerifyError> {
    let mut walked = walk_rows::<M, P, S>(pcs, ctx, tape, keyed, file)?;
    std::mem::replace(&mut walked.opening, Ok(()))?;
    let public = |x: &Fixed<Affine<sym::Seen>>| known(x, "a relation's part");
    walked.relations.iter().map(|r| r.try_map(&mut |c| public(c))).collect()
}

/// The verdict on relations a walk emitted: every one holds, or the first
/// that fails is refused at `opening` by its index.
pub(super) fn rows_hold(rows: &[Fixed<Affine<sym::Seen>>]) -> Result<(), VerifyError> {
    match rows.iter().position(|r| !r.get().is_zero()) {
        Some(j) => Err(VerifyError::Reject { at: "opening", index: j }),
        None => Ok(()),
    }
}

/// **What a verified pure-pad level hands a parent that reads it**
/// ([`verify`]): its outgoing accumulator, the run's atoms (the
/// elements read, the challenges, the leaves' outputs — what a parent's
/// padded extraction is filled from, `docs/zk-pads.md` §12.2) and the
/// challenge after the whole level and its opening.
pub struct Verified {
    /// The outgoing accumulator.
    pub acc: Accumulator,
    /// The compiled tape's atoms over the proof.
    pub atoms: morps_core::interp::Atoms<F128>,
    /// The sponge's next challenge after the opening.
    pub after: F128,
}

/// **Verify one pure-pad level** (`docs/zk-pads.md` §7.2): its compiled
/// verifier walked once over `file` on a sponge keyed with `keyed` (the key
/// must be `key`, the hash of `tape`'s artifact; the walk makes `tape`'s
/// schedule), the opening's relations decided, and the outgoing accumulator
/// read off the walk's outputs ([`ProofRun::accumulator_at`] through the
/// shape's walk), kept with what a parent reads ([`Verified`]). `pcs`
/// must be the one the shape was laid out over.
///
/// # Errors
///
/// A proof under another key; the walk's refusals (a stream it refuses, the
/// opening's, a count that is not the tape's); a relation that fails.
pub fn verify<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    tape: (&Tape, &[u8; 32]),
    keyed: morps_core::transcript::Keyed<'_>,
    file: &ProofFile<P::Opened>,
) -> Result<Verified, VerifyError> {
    let Read { rows, outputs, atoms, after } = read_run::<M, P, S>(pcs, ctx, tape, keyed, file)?;
    rows_hold(&rows)?;
    let acc = ctx.shape.accumulator_at(ctx.cfg, &outputs)?;
    Ok(Verified { acc, atoms, after })
}
