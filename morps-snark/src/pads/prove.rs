use super::batch::{BatchClaims, opening_batch};
use super::layout::PadLayout;
use super::*;
use morps_core::interp::{Instance, Known, Staged};
use morps_core::transcript::Transcript;

/// **Prove one pure-pad level** (`docs/zk-pads.md` §7.1) by a prover
/// without its compiled tape: [`prove_with`], its public values its own IOP
/// walked ([`Walked`]).
///
/// # Errors
///
/// As [`prove_with`].
#[cfg(any(test, feature = "fixtures"))]
pub fn prove<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement, Sp: StatementProver>(
    pcs: &P,
    ctx: &ProofContext<'_, S>,
    wit: &ProveIn<'_, Sp>,
    seed: ProverSeed,
    p: &mut Prover<Plain>,
) -> Result<ProveOut<P::Opened>, String> {
    let level = ProofContext { cfg: ctx.cfg, deferred: ctx.deferred, shape: &ctx.shape.level, statement: ctx.statement };
    prove_with::<M, P, S, Sp, Walked<'_>>(pcs, &level, wit, seed, p, &Walked(ctx.shape))
}

/// **Prove one pure-pad level** (`docs/zk-pads.md` §7.1): the children's
/// accumulators in, the outgoing accumulator and the proof file out. In
/// order: draw `level.pads` (§2.1; nothing drawn under the clear twin);
/// pack the grid and commit, every random value of the level drawn before
/// the cap; the cap in the clear, then the IOP through the [`sym::Padding`]
/// sink; `λ`, then `p` from the `p` program on the run's public atoms,
/// `u` and the system (§5) through the same sink; the five constraints
/// (§5.6), `K₁` and `K₂` over the prover's own stream, opened through the
/// PCS. The public values come from `public` ([`OwnPublic`], §7.1).
///
/// The witness comes dense or packed ([`WitnessIn`]); packed, the
/// commitment takes its words directly and the lincheck streams over them.
/// The wire is the same.
///
/// # Errors
///
/// A context or witness the shape does not fit; an honest-prover check that
/// fails (the system's sum is not zero: the witness does not satisfy the
/// level); `public`'s refusal.
pub(crate) fn prove_with<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement, Sp: StatementProver, Pv: OwnPublic>(
    pcs: &P,
    ctx: &ProofContext<'_, S, LevelShape>,
    wit: &ProveIn<'_, Sp>,
    seed: ProverSeed,
    p: &mut Prover<Plain>,
    public: &Pv,
) -> Result<ProveOut<P::Opened>, String> {
    let (start, drawn) = (p.log().len(), p.drawn().len());
    let ProofContext { cfg, deferred, shape, statement } = *ctx;
    let ProveIn { bits, children, statement: stmt_prover } = *wit;
    let matrices: &[&dyn FoldMatrixProver] = &match bits {
        #[cfg(any(test, feature = "fixtures"))]
        WitnessIn::Dense { matrices, .. } => std::borrow::Cow::Borrowed(matrices),
        WitnessIn::Packed(pk) => std::borrow::Cow::Owned(pk.matrices.iter().map(|m| *m as &dyn FoldMatrixProver).collect()),
    };
    morps_core::probe::mark("level.layout");
    let hosting = Hosting::of(cfg, &statement.host())?;
    morps_sumcheck::accumulate::check_inputs(cfg, matrices, children, &hosting.claim_dims);
    check_deferred(cfg, deferred)?;
    let grid = pcs.grid();
    let lay = &shape.layout;
    lay.fits(grid.packed_len()).map_err(|e| e.to_string())?;
    let u_lay = &lay.u;

    // Every random value of the level, from one stream, before the commit.
    morps_core::probe::mark("level.grid");
    let pads = PadLayout::of_seed::<M>(lay, &seed);
    let incoming: Vec<MatClaim> = children.iter().flat_map(|c| c.claims.iter().cloned()).collect();
    let mut z = stmt_prover.cells().map_err(|e| format!("the level statement's cells: {e}"))?;
    if z.len() != hosting.cells {
        return Err(format!("the level statement commits {} cells, its host declares {}", z.len(), hosting.cells));
    }
    z.extend(fold::z_vector(&incoming));
    let mut cells = vec![F128::ZERO; grid.packed_len()];
    let words: &[u64] = &match bits {
        #[cfg(any(test, feature = "fixtures"))]
        WitnessIn::Dense { witness: w, .. } => std::borrow::Cow::Owned(morps_core::bits::Bits::from_fn(w.len(), |i| !w[i].is_zero()).into_words()),
        WitnessIn::Packed(pk) => std::borrow::Cow::Borrowed(pk.words),
    };
    lay.pack_words_into(&mut cells, words, &z, &pads);
    morps_core::probe::mark("level.commit");
    let (commitment, pd) = pcs.commit(&cells, seed);
    // Only the debug check of the opening batch reads the cells again.
    let cells = cfg!(debug_assertions).then_some(cells);
    let opened_tr = p.snapshot();

    // The pads by slot: none on the cap's, the IOP's `m`, the system's `h`
    // with the landing's three left unread.
    let by_slot = pads.by_slot(lay).into_iter().map(|p| p.unwrap_or(F128::ZERO)).collect();
    let mut mask = sym::PadCursor::new(by_slot);
    let ctxw = ctx.walk(pcs);
    let bracket = p.with_sinks(sym::Padding::new(&mut mask), |p| -> Result<_, String> {
        send_commitment(&commitment, p);
        let sampled = pcs.sample(&pd, p);
        let iop = prove_iop(p, IopIn { cfg, hosting: &hosting, matrices, incoming: &incoming, statement: stmt_prover, bits, keep: morps_field::LOG_PACKING })?;
        // `λ`'s coordinates, then `p` and `x`, the system's public inputs (§7.1).
        let drew = p.drawn().len() - drawn;
        let _ = p.challenges((shape.p_challenges as usize).checked_sub(drew).ok_or("the IOP drew more challenges than p reads")?);
        morps_core::probe::mark("level.p");
        let (pv, x, held) = public.system_inputs::<M, S>(&ctxw, shape, &opened_tr, OwnLog::of(p, start, drawn))?;
        let u = u_lay.u(&pv, &x, &pads.m, &z[..shape.z_cells as usize], pads.d);
        morps_core::honest_assert_eq!(shape.stack.gate_sum(&u), F128::ZERO, "the pure-pad level's system sum");
        morps_core::probe::mark("level.system");
        let sys_start = p.log().len() - start;
        let landed = crate::system::prove(p, &shape.stack, u_lay, &u);
        // The hidden half's point and `y_hid` as sent, its last element.
        morps_core::probe::mark("level.terminal");
        let y_sent = OwnLog::of(p, start, drawn).msg(lay.y_slot()).ok_or("the prover sent no y_hid")?;
        let hidden = (landed.hidden.point, y_sent);
        // `K₁`, `K₂` and the deferred outputs its parent reads
        // (`docs/proof-format.md` §3.8), over what the prover sent.
        let (rows, deferred) = public.terminal::<M>(held, shape, OwnLog::of(p, start, drawn), sys_start, (&hidden.0, hidden.1))?;
        Ok((sampled, iop, (hidden, rows), deferred))
    });
    let (sampled, iop, (hidden, rows), deferred) = bracket?;
    debug_assert_eq!(mask.next_slot() as usize, lay.slots(), "every slot claimed, every pad spent once");
    let IopOut { lin: (lin_out, lin_fold), fold: fold_out, hosts, mapped, owed, blocks } = iop;
    let acc = outgoing(cfg, &hosting, fold_out.as_ref(), &hosts, (&mapped, owed));
    let intra = &lin_out.r[..morps_field::LOG_PACKING];
    let claims = BatchClaims {
        r: lin_out.r.clone(),
        eval: (morps_core::mle::eq_table_in(intra), lin_out.eval),
        // A block claim's value as sent (`φ + m_φ`): what the verifier reads
        // and the constraint equates its tensor plus `m_φ` with.
        blocks: blocks.iter().zip_eq(&shape.block_slots).map(|(b, &t)| (b.point.clone(), b.value + pads.m[t as usize - lay.n_cap])).collect(),
        rows,
        hidden,
    };
    let batch = opening_batch::<M, F128>(&grid, shape, claims)?;
    if let Some(cells) = cells.as_ref().filter(|_| morps_core::honesty::honest()) {
        let got = morps_core::cs::evaluate(&grid, cells, &batch)?;
        let wrong: Vec<usize> = got.iter().zip_eq(&batch).enumerate().filter(|(_, (g, c))| **g != c.value).map(|(i, _)| i).collect();
        assert!(wrong.is_empty(), "the pure-pad batch: constraints {wrong:?} of {} do not hold on the committed cells", batch.len());
    }
    morps_core::probe::mark("level.opening");
    let opened = pcs.open(&pd, &sampled, &batch, &[morps_core::cs::Folded { at: 0, residual: &lin_fold }], p);
    morps_core::probe::mark("level.end");
    Ok((acc, ProofFile { stream: p.log()[start..].to_vec(), opened, deferred }))
}

// ----------------------------------------------------------- the own run

/// The prover's own stream so far, its log and its draws from the level's
/// first: its compiled tape's atoms (§7.1).
#[derive(Clone, Copy)]
pub(crate) struct OwnLog<'a> {
    log: &'a [u8],
    drawn: &'a [F128],
}

impl<'a> OwnLog<'a> {
    /// `p`'s since its log's byte `start` and its draw `drawn`.
    pub(crate) fn of<S: Sinks>(p: &'a Prover<S>, start: usize, drawn: usize) -> Self {
        Self { log: &p.log()[start..], drawn: &p.drawn()[drawn..] }
    }
}

impl Known for OwnLog<'_> {
    fn msg(&self, t: u32) -> Option<F128> {
        let e = morps_field::ELEM_BYTES;
        let at = t as usize * e;
        Some(F128::from_le_bytes(self.log.get(at..at + e)?.try_into().ok()?))
    }
    fn challenge(&self, j: u32) -> Option<F128> {
        self.drawn.get(j as usize).copied()
    }
}

/// `p` and `x`, and what a source holds from its first stage to its second.
pub(crate) type FirstStage<H> = Result<(Vec<F128>, Vec<F128>, H), String>;

/// **Where a level's prover reads its public values** (§7.1): `p` and `x`
/// once `λ` is drawn, then `K₁`, `K₂` as rows and the deferred outputs once
/// the system is sent (from byte `system` of the log). A type: [`OwnRun`],
/// or `Walked` (tests and fixtures) for a prover without its compiled tape.
pub(crate) trait OwnPublic {
    /// What the first stage hands the second.
    type Held<M: Draw>;
    /// The first stage.
    fn system_inputs<M: Draw, S: Statement>(&self, walk: &Walk<'_, S>, shape: &LevelShape, opened: &Transcript, own: OwnLog<'_>) -> FirstStage<Self::Held<M>>;
    /// The second stage; `hidden` is the system prover's landing.
    fn terminal<M: Draw>(
        &self,
        held: Self::Held<M>,
        shape: &LevelShape,
        own: OwnLog<'_>,
        system: usize,
        hidden: (&[F128], F128),
    ) -> Result<(Vec<Affine<F128>>, Vec<F128>), String>;
}

/// The prover's own IOP walked as its verifier walks it (§7.2), on a copy of
/// its transcript, then the system's verifier over what it sent: the walk's
/// shape it walks at.
#[cfg(any(test, feature = "fixtures"))]
pub(crate) struct Walked<'a>(pub(crate) &'a CompiledShape);

#[cfg(any(test, feature = "fixtures"))]
impl OwnPublic for Walked<'_> {
    type Held<M: Draw> = (Transcript, super::trace::Compiled<M>, super::trace::SystemInputs<Fixed<Affine<sym::Seen>>>);

    fn system_inputs<M: Draw, S: Statement>(&self, walk: &Walk<'_, S>, _: &LevelShape, opened: &Transcript, own: OwnLog<'_>) -> FirstStage<Self::Held<M>> {
        let shape = self.0;
        let mut w = Verifier::over(opened.clone(), super::trace::Compiled::<M>::at_scale(), ProofReader::new(own.log));
        super::trace::walk_iop(walk, &shape.level.layout, &mut w).map_err(|e| format!("the prover's own stream walks its IOP: {e}"))?;
        let (pw, xw) = super::trace::system_inputs(shape, &mut w).map_err(|e| e.to_string())?;
        let (tr, dom) = w.into_parts();
        let (p, x) = (pw.iter().map(clear).collect::<Result<_, _>>()?, xw.iter().map(clear).collect::<Result<_, _>>()?);
        Ok((p, x, (tr, dom, (pw, xw))))
    }

    fn terminal<M: Draw>(
        &self,
        (tr, dom, px): Self::Held<M>,
        _: &LevelShape,
        own: OwnLog<'_>,
        system: usize,
        hidden: (&[F128], F128),
    ) -> Result<(Vec<Affine<F128>>, Vec<F128>), String> {
        let shape = self.0;
        let mut v = Verifier::over(tr, dom, ProofReader::new(&own.log[system..]));
        let (landed, rows) = super::trace::system_walk::<M, super::trace::Compiled<M>>(shape, &mut v, px)
            .and_then(|l| v.finish().map(|()| l))
            .map_err(|e| format!("the system's verifier over the prover's stream: {e}"))?;
        debug_assert!(
            landed.hidden.point.iter().map(clear).collect::<Result<Vec<_>, _>>().ok().as_deref() == Some(hidden.0)
                && landed.hidden.eval.constant_part().public() == Some(hidden.1),
            "the system's landing is not its verifier's"
        );
        let made = &v.domain().atoms().leaves;
        let deferred = shape
            .level
            .deferred_calls
            .iter()
            .map(|&k| made.get(k as usize).ok_or_else(|| format!("the prover's walk made no call {k}")))
            .collect::<Result<Vec<_>, _>>()?;
        let rows = rows.iter().map(|r| r.try_map(&mut clear)).collect::<Result<_, String>>()?;
        Ok((rows, deferred.into_iter().flatten().copied().collect()))
    }
}

/// A walked value in the clear.
#[cfg(any(test, feature = "fixtures"))]
fn clear(x: &Fixed<Affine<sym::Seen>>) -> Result<F128, String> {
    x.public().ok_or_else(|| format!("the system's verifier made a hidden value: {x:?}"))
}

/// **The prover's compiled tape run over its own stream in stages** (§7.1,
/// [`Staged`]), its calls answered by `leaves`, its inputs the public item:
/// after `λ` the cone of `level.coeff_mle`'s vector arguments, `p`; after
/// the system the relations and the deferred calls.
pub(crate) struct OwnRun<'a> {
    pub(crate) tape: &'a Tape,
    pub(crate) leaves: &'a [&'a dyn Leaf],
    pub(crate) inputs: &'a [F128],
}

impl<'a> OwnPublic for OwnRun<'a> {
    type Held<M: Draw> = Staged<'a>;

    fn system_inputs<M: Draw, S: Statement>(&self, _: &Walk<'_, S>, shape: &LevelShape, _: &Transcript, own: OwnLog<'_>) -> FirstStage<Self::Held<M>> {
        let tape = self.tape;
        let mut run = Staged::new(tape, Instance { leaves: self.leaves, inputs: self.inputs }).map_err(|e| e.to_string())?;
        let k = tape.calls.iter().position(|c| c.id == morps_core::leaf::COEFF_MLE).ok_or("the compiled tape makes no level.coeff_mle call")?;
        let len = tape.calls[k].param.get(1).map(|n| n.to_u128() as usize).ok_or("level.coeff_mle's params are not [l, n]")?;
        let roots = tape.calls[k].inputs.get(..len).ok_or("level.coeff_mle has fewer arguments than its vector")?;
        let roots = roots.iter().map(|a| match *a {
            morps_core::trace::Arg::Node(id) => Ok(id),
            morps_core::trace::Arg::Span { .. } => Err("level.coeff_mle's vector reads a span"),
        });
        let roots: Vec<_> = roots.collect::<Result<_, _>>()?;
        let vals = run.advance(&own, &roots, &[]).map_err(|e| format!("the level's own run, after λ: {e}"))?;
        let p = roots.iter().map(|n| vals[n.index()]).collect();
        let lay = &shape.layout;
        let x = (0..lay.n_iop).map(|c| own.msg(lay.iop_slot(c)).ok_or("the IOP's elements are not sent")).collect::<Result<_, _>>()?;
        Ok((p, x, run))
    }

    fn terminal<M: Draw>(
        &self,
        mut run: Staged<'a>,
        shape: &LevelShape,
        own: OwnLog<'_>,
        _: usize,
        _: (&[F128], F128),
    ) -> Result<(Vec<Affine<F128>>, Vec<F128>), String> {
        let roots: Vec<_> = self.tape.relation_nodes().collect();
        let calls: Vec<usize> = shape.deferred_calls.iter().map(|&k| k as usize).collect();
        let vals = run.advance(&own, &roots, &calls).map_err(|e| format!("the level's own run, after the system: {e}"))?;
        Ok((run.rows(&vals), calls.iter().flat_map(|&k| run.outputs(k).unwrap_or_default().iter().copied()).collect()))
    }
}
