use super::batch::{BatchClaims, opening_batch};
use super::*;
use crate::system::{Landed, Terminal};
use morps_core::trace::{Node, Recorded};

/// The domain a pure-pad level's verifier runs in at mode `M`
/// (`docs/zk-pads.md` §7.2): the padded meaning of its compiled tape — an
/// element read is its value, a system read's truth carries its pad at `M`'s
/// scale, a relation is a row over the pads — with a committed cell hidden
/// ([`sym::Seen`]), which only the IOP's dropped checks read.
pub(super) type Compiled<M> = sym::Padded<sym::Seen, <M as PadMode>::Scale>;

/// What the system's verifier hands the batch ([`CompiledDomain::system`]):
/// what it landed, and `K₁`, `K₂`.
pub(super) type SystemRows<V> = (Landed<V>, Vec<Affine<V>>);

/// What the system's verifier reads off the IOP walk ([`system_inputs`]): `p`, then `x`.
pub(super) type SystemInputs<V> = (Vec<V>, Vec<V>);

/// **The two domains the compiled verifier runs in** (`docs/zk-pads.md`
/// §7.2): [`Trace`], which records it as the compiled tape, and
/// [`Compiled`], which runs it over a proof. They differ in what the IOP's
/// checks become, how the run's atoms are held, and how the system's two
/// relations reach the batch.
pub(super) trait CompiledDomain: Domain + Sized {
    /// The IOP walked: its checks dropped — the system states them (§3.2) —
    /// and its outputs declared where the domain records them.
    fn end_iop(v: &mut Verifier<'_, Self>, run: &ProofRun<Self::Val>);
    /// An atom of the run so far: an element read, a challenge, an input, a
    /// leaf's output.
    fn atom(v: &Verifier<'_, Self>, a: Recorded) -> Option<Self::Val>;
    /// The system's verifier (§5) on `v` over `leaves`: what it landed, and
    /// `K₁`, `K₂` as the batch states them, rows over the system's pads with
    /// the run's slots.
    fn system<M: Draw>(v: &mut Verifier<'_, Self>, lay: &Layout, leaves: &Terminal<'_, Self::Val>) -> Result<SystemRows<Self::Val>, VerifyError>;
}

impl CompiledDomain for Trace {
    fn end_iop(v: &mut Verifier<'_, Self>, run: &ProofRun<Fixed<Traced>>) {
        let dom = v.domain_mut();
        dom.drop_checks();
        for x in run.outputs() {
            dom.output(x.get());
        }
    }
    fn atom(v: &Verifier<'_, Self>, a: Recorded) -> Option<Fixed<Traced>> {
        v.recorded(a)
    }
    /// The recorded checks stated as the tape's relations (§5.5,
    /// [`morps_core::relate::relate`]).
    fn system<M: Draw>(v: &mut Verifier<'_, Self>, lay: &Layout, leaves: &Terminal<'_, Fixed<Traced>>) -> Result<SystemRows<Fixed<Traced>>, VerifyError> {
        let landed = crate::system::verify(v, &lay.u, leaves)?;
        Ok((landed, morps_core::relate::relate::<M::Scale, _>(v.domain_mut())?))
    }
}

impl<R: sym::PadScale> CompiledDomain for sym::Padded<sym::Seen, R> {
    fn end_iop(v: &mut Verifier<'_, Self>, _: &ProofRun<Fixed<Affine<sym::Seen>>>) {
        v.domain_mut().take_rows();
    }
    fn atom(v: &Verifier<'_, Self>, a: Recorded) -> Option<Fixed<Affine<sym::Seen>>> {
        v.recorded(a)
    }
    /// The rows are the domain's own, already over the run's slots (the walk
    /// numbers every element from the cap).
    fn system<M: Draw>(v: &mut Verifier<'_, Self>, lay: &Layout, leaves: &Terminal<'_, Self::Val>) -> Result<SystemRows<Self::Val>, VerifyError> {
        let landed = crate::system::verify(v, &lay.u, leaves)?;
        let rows = v.domain_mut().take_rows().iter().map(|r| r.split().map(|c| (*c).form())).collect();
        Ok((landed, rows))
    }
}

/// What [`compiled_walk`] leaves: the walk's run, the opening's verdict, and
/// `K₁`, `K₂` as the domain holds them.
pub(super) type Walked<D> = (ProofRun<<D as Domain>::Val>, Result<(), VerifyError>, Vec<Affine<<D as Domain>::Val>>);

/// What [`after_iop`] leaves: the opening's verdict, and `K₁`, `K₂`.
type AfterIop<D> = (Result<(), VerifyError>, Vec<Affine<<D as Domain>::Val>>);

/// **The IOP walked in the compiled meaning**: the level's verifier walk
/// ([`rows`]) on `v`, ended as the domain ends it
/// ([`CompiledDomain::end_iop`]), over exactly the IOP's elements: what a
/// prover computes `p` from, and the first part of the compiled verifier.
///
/// # Errors
///
/// The walk's refusals; an IOP of another length than the layout's.
pub(super) fn walk_iop<D: CompiledDomain, S: Statement>(walk: &Walk<'_, S>, lay: &Layout, v: &mut Verifier<'_, D>) -> Result<ProofRun<D::Val>, VerifyError> {
    let run = crate::rows(walk, v)?;
    end_iop(lay, v, &run)?;
    Ok(run)
}

/// The IOP's walk `run` on `v` ended as the domain ends it
/// ([`CompiledDomain::end_iop`]), over exactly the IOP's elements.
///
/// # Errors
///
/// An IOP of another length than the layout's.
fn end_iop<D: CompiledDomain>(lay: &Layout, v: &mut Verifier<'_, D>, run: &ProofRun<D::Val>) -> Result<(), VerifyError> {
    D::end_iop(v, run);
    let last = lay.system_slot() as u32;
    if D::atom(v, Recorded::Msg(last - 1)).is_none() || D::atom(v, Recorded::Msg(last)).is_some() {
        return Err(VerifyError::Setup("the IOP's elements are not the shape's".into()));
    }
    Ok(())
}

/// **The compiled verifier, through its row half** (`docs/zk-pads.md` §3.2,
/// §7.2), in the domain `v` names: the cap and the IOP exactly as the source
/// tape's, every check dropped ([`walk_iop`]); `λ`; the `p` program on the
/// run's atoms and `x` the IOP's elements as sent; the system's verifier
/// (§5: `n_g` padded rounds, the clear landing, `g`, `n_y` padded rounds,
/// `y_hid`, the three leaf calls), whose two checks `K₁`, `K₂` are the
/// batch's rows; and the opening over the five constraints (§5.6), last,
/// over the cap the walk read (the run's first elements), its sample and the
/// handle's advice, its verdict kept: its reads and squeezes are among the
/// atoms whatever it decided. At [`Trace`] it records the compiled tape; at
/// [`Compiled`] it is the level's native verifier.
///
/// # Errors
///
/// The walk's refusals before the opening; a shape the walk does not match.
pub(super) fn compiled_walk<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement, D: CompiledDomain>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    v: &mut Verifier<'_, D>,
) -> Result<Walked<D>, VerifyError> {
    let run = walk_iop(&ctx.walk(pcs), &ctx.shape.level.layout, v)?;
    let (opening, rows) = after_iop::<M, P, S, D>(pcs, ctx, v, &run)?;
    Ok((run, opening, rows))
}

/// [`compiled_walk`] after its IOP's walk `run` on `v`: `λ`, `p` and `x`,
/// the system's verifier, the batch and the opening; the opening's verdict
/// and `K₁`, `K₂`.
///
/// # Errors
///
/// As [`compiled_walk`].
fn after_iop<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement, D: CompiledDomain>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    v: &mut Verifier<'_, D>,
    run: &ProofRun<D::Val>,
) -> Result<AfterIop<D>, VerifyError> {
    let shape = ctx.shape;
    let lay = &shape.level.layout;
    let grid = pcs.grid();
    let px = system_inputs(shape, v)?;
    let (landed, rows) = system_walk::<M, D>(shape, v, px)?;

    // The batch, from the rows and the walk's values.
    let weights = v.formula(&sym::EqTable, &run.r[..morps_field::LOG_PACKING])?;
    let y_sent = recorded(v, Recorded::Msg(lay.y_slot()))?;
    let claims = BatchClaims {
        r: run.r.clone(),
        eval: (weights, run.eval.clone()),
        blocks: run.blocks.iter().map(|b| (b.point.clone(), b.value.clone())).collect(),
        rows: rows.clone(),
        hidden: (landed.hidden.point.clone(), y_sent),
    };
    let batch = opening_batch::<M, _>(&grid, &shape.level, claims)?;
    let n_cap = morps_core::cs::COMMITMENT.elements(pcs.commitment_len()) as u32;
    let cap: Vec<D::Val> = (0..n_cap).map(|c| recorded(v, Recorded::Msg(c))).collect::<Result<_, _>>()?;
    let opening = pcs.verify(&cap, &run.sample, &batch, v);
    Ok((opening, rows))
}

/// **`λ`, `p` and `x`** on a handle [`walk_iop`] walked: `λ` squeezed, `p`
/// the `p` program on the run's atoms, its constants the compile's, and `x`
/// the IOP's elements as sent, each atom read by its slot (§7.2): the
/// first half of [`compiled_walk`]'s middle; the prover runs it on its own
/// IOP walk, for `u`, before it sends the system.
///
/// # Errors
///
/// An atom the run did not make.
pub(super) fn system_inputs<D: CompiledDomain>(shape: &CompiledShape, v: &mut Verifier<'_, D>) -> Result<SystemInputs<D::Val>, VerifyError> {
    let (lay, compiled) = (&shape.level.layout, &shape.compiled);
    let (lambda, first) = (v.challenges(compiled.lambda_coords()), compiled.lambda_challenge());
    let ops = compiled.program.dag.values(|n, _| match n {
        Node::Const(c) => Ok(v.constant(compiled.program.dag.value(c))),
        Node::Input(i) => recorded(v, Recorded::Input(i)),
        Node::Challenge(j) if j >= first => Ok(lambda[(j - first) as usize].clone()),
        Node::Challenge(j) => recorded(v, Recorded::Challenge(j)),
        Node::Leaf { call, out } => recorded(v, Recorded::Leaf { call, out }),
        _ => unreachable!("a program's atoms are constants, inputs, challenges and leaf outputs"),
    })?;
    let p: Vec<D::Val> = compiled.p.iter().map(|q| q.op.map_or_else(|| v.constant(F128::ONE), |o| ops[o as usize].clone())).collect();
    let x: Vec<D::Val> = (0..lay.n_iop).map(|c| recorded(v, Recorded::Msg(lay.iop_slot(c)))).collect::<Result<_, _>>()?;
    Ok((p, x))
}

/// **The system's verifier** (§5) on `v`, after [`system_inputs`], over `p`
/// and `x`: what it landed, and `K₁`, `K₂`. The prover runs it over its own
/// system stream.
///
/// # Errors
///
/// The system verifier's refusals.
pub(super) fn system_walk<M: Draw, D: CompiledDomain>(
    shape: &CompiledShape,
    v: &mut Verifier<'_, D>,
    (p, x): SystemInputs<D::Val>,
) -> Result<SystemRows<D::Val>, VerifyError> {
    let system_leaf = morps_sumcheck::accumulate::MatrixMleLeaf { matrix: shape.level.stack.matrix(), digest: shape.level.system_hash };
    D::system::<M>(v, &shape.level.layout, &Terminal { system: &system_leaf, p: &p, x: &x })
}

/// An atom of the run so far ([`CompiledDomain::atom`]), or the refusal.
fn recorded<D: CompiledDomain>(v: &Verifier<'_, D>, a: Recorded) -> Result<D::Val, VerifyError> {
    D::atom(v, a).ok_or_else(|| VerifyError::Setup(format!("{a:?} is not recorded")))
}

/// **The compiled tape** (`docs/zk-pads.md` §3.2), recorded in one run over a
/// proof of the level at mode `M`: [`compiled_walk`] at [`Trace`] — the cap
/// and the IOP exactly as the source tape's, every read padded (kind 0) and
/// every check dropped; `λ`; the `p` program, as the nodes
/// `level.coeff_mle`'s arguments are (§4.3); the system's verifier, whose
/// two checks `K₁`, `K₂` are its relations (`pcs.p_hat`'s context); and the
/// opening over the five constraints (§5.6), whose table checks read no
/// advice. Its outputs: the
/// walk's. The tape is drained ([`Trace::take_tape`]); same shape, any proof ⇒ same tape.
/// The reference [`record`] is held to (`docs/zk-pads.md` §3.5).
///
/// # Errors
///
/// The walk's refusals; a shape the walk does not match.
#[cfg(any(test, feature = "fixtures"))]
pub fn trace<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    file: &ProofFile,
    v: &mut Verifier<Trace>,
) -> Result<Tape, VerifyError> {
    reads_from_start(file, v)?;
    let (_, opening, _) = compiled_walk::<M, P, S, Trace>(pcs, ctx, v)?;
    opening?;
    let dom = v.domain_mut();
    dom.declare(&ctx.cfg.digests);
    Ok(dom.take_tape())
}

/// **The compiled tape, continued from its source recording**
/// (`docs/zk-pads.md` §3.5): `source`, the recording `ctx`'s shape was
/// derived with ([`super::Derived`], its tape not read), read as sent ([`Trace::into_sent`]),
/// its IOP ended at [`Trace`] (its checks dropped, its walk's outputs
/// declared), then `compiled_walk` after its IOP on top, over a stream of
/// zeros. Uncompacted ([`Trace::take_recorded`]): its canonical form is
/// `trace`'s tape's.
///
/// # Errors
///
/// A recording that reads an element both ways
/// ([`morps_core::trace::ReadAsBoth`]); the walk's refusals after its IOP.
pub fn record<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(pcs: &P, ctx: &ProofContext<'_, S>, source: super::Suspended) -> Result<Tape, VerifyError> {
    let super::Suspended { tape, v, run } = source;
    drop(tape);
    let (tr, dom) = v.into_parts();
    let dom = dom.into_sent().map_err(|e| VerifyError::Setup(format!("{e:?}")))?;
    let mut v = Verifier::over(tr, dom, morps_core::wire::ProofReader::zeros());
    end_iop(&ctx.shape.level.layout, &mut v, &run)?;
    after_iop::<M, P, S, Trace>(pcs, ctx, &mut v, &run)?.0?;
    let dom = v.domain_mut();
    dom.declare(&ctx.cfg.digests);
    Ok(dom.take_recorded())
}
