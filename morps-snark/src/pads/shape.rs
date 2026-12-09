use super::*;
use crate::system::compile::compile;
use morps_core::trace::Truth;

/// What both sides of a pure-pad level agree on before any proof exists:
/// the configuration, the matrices, the shape and the statement (the
/// level's context). `Sh` is the shape it is read at: the walk's
/// ([`CompiledShape`]) or the prover's ([`LevelShape`]).
pub struct ProofContext<'a, S, Sh = CompiledShape> {
    /// The level's configuration.
    pub cfg: &'a ProofConfig,
    /// The level's matrices, in configuration order.
    pub deferred: &'a [&'a dyn FoldMatrixProver],
    /// The level's shape: its compiled system and its layout.
    pub shape: &'a Sh,
    /// The statement proved inside the level ([`NoStatement`] for none).
    pub statement: &'a S,
}

impl<S, Sh> Clone for ProofContext<'_, S, Sh> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, Sh> Copy for ProofContext<'_, S, Sh> {}

impl<'a, S, Sh> ProofContext<'a, S, Sh> {
    /// The walk's context.
    pub(super) fn walk<P: Pcs>(&self, pcs: &P) -> Walk<'_, S> {
        Walk { cfg: self.cfg, cap_len: pcs.commitment_len(), sample: pcs.sample_shape(), deferred: self.deferred, statement: self.statement }
    }
}

/// **A level's shape as its prover reads it** (`docs/zk-pads.md`
/// §7.1): `level.system`, where everything is committed and which sent
/// elements the batch reads. A function of the level's artifact, its
/// `level.system` and its configuration ([`Self::of`]); the walk's shape
/// holds one ([`CompiledShape::level`]).
#[derive(Clone, Debug, PartialEq)]
pub struct LevelShape {
    /// `[U;A;B]`, the CART matrix `level.system`: the compile's, until a
    /// setup puts its file's in its place (`docs/setup-phase.md` §3.1).
    pub stack: std::sync::Arc<Stack>,
    /// `level.system`'s content hash (`crate::system::system_hash`).
    pub system_hash: [u8; 32],
    /// Where everything is committed, `u`'s layout (the compile's,
    /// `Compiled::layout`) with it.
    pub layout: Layout,
    /// The statement's committed block's cells the system reads.
    pub z_cells: u32,
    /// The lincheck's evaluation element (its slot, `Msg(t)`): the
    /// evaluation claim's value as sent, its pad at coefficient one (§5.6,
    /// constraint 0).
    pub eval_slot: u32,
    /// Each block claim's value element ([`BlockClaim`]).
    pub block_slots: Vec<u32>,
    /// Each matrix's claim dims, in configuration order (the statement's
    /// host's, [`StatementHost`]).
    pub claim_dims: Vec<(usize, usize)>,
    /// The calls of the level's compiled tape whose outputs its proof file
    /// carries as its deferred outputs, in call order
    /// (`docs/proof-format.md` §3.8, `recursion::honest::deferred_calls`): none
    /// until a setup places them.
    pub deferred_calls: Vec<u32>,
    /// The challenges `p` reads, the IOP's then `λ`'s coordinates: the
    /// prover draws `λ`'s up to it (§7.1). A derive counts the compile's
    /// primitives, a setup the challenges among `level.coeff_mle`'s vector
    /// arguments.
    pub p_challenges: u32,
}

impl LevelShape {
    /// The batch's application constraints (§5.6): the evaluation claim, the
    /// block claims, `K₁`, `K₂` and the hidden half.
    pub fn n_app(&self) -> usize {
        4 + self.block_slots.len()
    }

    /// **The prover's shape of the level `tape` is the compiled tape of**:
    /// `u`'s layout from `level.system`'s gate box (`stack`'s),
    /// `level.coeff_mle`'s and `level.sent_mle`'s vectors and the statement
    /// block, the grid laid as a derive lays it over `pcs`, and `walk`'s
    /// slots (the artifact's walk facts). What a setup builds in place of a
    /// derivation; a derive's equals it ([`CompiledShape::level`]).
    ///
    /// # Errors
    ///
    /// A tape without the two vector calls, a statement that does not host,
    /// or a layout that does not fit.
    pub fn of<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
        pcs: &P,
        cfg: &ProofConfig,
        statement: &S,
        (tape, (eval_slot, block_slots)): (&Tape, (u32, &[u32])),
        (stack, system_hash): (std::sync::Arc<Stack>, [u8; 32]),
    ) -> Result<Self, String> {
        let hosting = Hosting::of(cfg, &statement.host())?;
        let vector = |id: &str| match tape.calls.iter().find(|c| c.id == id).map(|c| c.param.as_slice()) {
            Some([l, n]) => Ok((l.to_u128() as usize, n.to_u128() as usize)),
            _ => Err(format!("the level's tape makes no {id} call of params [l, n]")),
        };
        let ((l_p, n_p), (l_x, n_x)) = (vector(morps_core::leaf::COEFF_MLE)?, vector(morps_core::leaf::SENT_MLE)?);
        let p_args = tape.calls.iter().find(|c| c.id == morps_core::leaf::COEFF_MLE).and_then(|c| c.inputs.get(..n_p)).unwrap_or_default();
        let p_challenges = p_args
            .iter()
            .filter(|a| matches!(a, morps_core::trace::Arg::Node(id) if matches!(tape.dag.node(*id), morps_core::trace::Node::Challenge(_))))
            .count() as u32;
        let n_z = hosting.z().cells();
        let u = ULayout::new(stack.n_g(), l_p, l_x, n_x, (n_z > 0).then(|| morps_core::mle::log2_ceil(n_z))).map_err(|e| format!("u's layout: {e:?}"))?;
        let n_cap = morps_core::cs::COMMITMENT.elements(pcs.commitment_len()) + pcs.sample_shape().elements();
        let layout = Layout::laid::<M>(&mut Regions::for_grid(&pcs.grid()), cfg.dims.1, n_cap, (n_z, hosting.cells), u).map_err(|e| e.to_string())?;
        layout.fits(pcs.grid().packed_len()).map_err(|e| e.to_string())?;
        Ok(Self {
            stack,
            system_hash,
            layout,
            z_cells: n_z as u32,
            eval_slot,
            block_slots: block_slots.to_vec(),
            claim_dims: hosting.claim_dims,
            deferred_calls: Vec::new(),
            p_challenges,
        })
    }
}

/// **A pure-pad level's shape** (`docs/zk-pads.md` §4, §2): the source tape
/// (the textbook verifier's cap and IOP, recorded at `Trace` — an internal
/// object, never a key, §3.1), what the compile made of it, the stacked
/// matrix `level.system` and its content hash, where everything is
/// committed, and which sent elements the batch reads. A function of the
/// level's configuration, statement and PCS: [`Self::derived`] records the
/// source tape over a stream of zeros, the tape being the shape's. Its
/// prover's part is its [`LevelShape`] ([`Self::level`]).
pub struct CompiledShape {
    /// What its prover reads.
    pub level: LevelShape,
    /// The source tape: cap and IOP, the walk's outputs then the lincheck's
    /// evaluation as its last output (the one of hidden degree 1, §4.7).
    pub source: Source,
    /// The compiled system (§4).
    pub compiled: Compiled,
    /// The walk's shape, its recording's values a constant node's or one
    /// ([`ProofRun::shape_values`]): what the outgoing accumulator is read
    /// through ([`ProofRun::accumulator_at`]).
    pub(super) run: ProofRun<F128>,
}

// A shape and its tape cross threads (`docs/setup-phase.md` §3.9).
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Tape>();
    send_sync::<CompiledShape>();
};

/// **A shape's source tape as it keeps it**: its bytes
/// ([`morps_core::artifact::encode_tape`], the prover key's), decoded only
/// where it is read whole ([`Self::tape`]), and its inputs' count, which a
/// proof reads.
#[derive(Clone, PartialEq, Eq)]
pub struct Source {
    bytes: Box<[u8]>,
    inputs: u32,
}

impl Source {
    /// `tape`, encoded: its canonical form's bytes, written without
    /// canonicalising again.
    pub fn of(tape: &morps_core::artifact::Canonical) -> Self {
        Self { bytes: tape.bytes(morps_core::artifact::MAGIC).into(), inputs: tape.inputs }
    }

    /// The tape's inputs.
    pub fn inputs(&self) -> u32 {
        self.inputs
    }

    /// Its bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The tape, decoded: its canonical form (§4.8).
    ///
    /// # Errors
    ///
    /// If the bytes do not decode, which a key a validating setup accepted
    /// never holds.
    pub fn tape(&self) -> Result<Tape, String> {
        morps_core::artifact::decode_tape(&self.bytes).map(|(t, _)| t)
    }
}

impl std::fmt::Debug for CompiledShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledShape").field("layout", &self.level.layout).field("eval_slot", &self.level.eval_slot).finish_non_exhaustive()
    }
}

/// The source tape recorded on `v` (§3.1): the walk at `Trace`, its
/// outputs then the lincheck's evaluation declared, the configuration's
/// digests; with the evaluation's and the block claims' value elements.
/// The recording stays in `v`.
fn record_source<S: Statement>(walk: &Walk<'_, S>, v: &mut Verifier<Trace<Truth>>) -> Result<SourceWalk, VerifyError> {
    let run = crate::rows(walk, v)?;
    let shape = run.shape_values(|x: &Fixed<Traced>| x.get().constant().unwrap_or(F128::ONE));
    let dom = v.domain_mut();
    for x in run.outputs() {
        dom.output(x.get());
    }
    dom.output(run.eval.get());
    let msg = |x: &Fixed<Traced>, what: &str| x.get().element().ok_or_else(|| VerifyError::Setup(format!("{what} is not one sent element")));
    let eval = msg(&run.eval, "the lincheck's evaluation")?;
    let blocks = run.blocks.iter().map(|b| msg(&b.value, "a block claim's value")).collect::<Result<Vec<_>, _>>()?;
    dom.declare(&walk.cfg.digests);
    Ok((run, eval, blocks, shape))
}

/// What [`record_source`] leaves beside its recording: the walk's run in
/// it, the evaluation's and the block claims' value elements, and the
/// walk's shape.
type SourceWalk = (ProofRun<Fixed<Traced>>, u32, Vec<u32>, ProofRun<F128>);

/// **The source tape recorded over a proof** (`docs/zk-pads.md` §3.1): the
/// textbook verifier's walk at `Trace` on `v` — a handle keyed as the proof
/// was, over its stream from the cap — as [`CompiledShape::derived`] records it
/// over a stream of zeros. The walk is data-independent, so this is the
/// shape's source tape whatever proof `v` reads; the tests check it.
///
/// # Errors
///
/// The walk's refusals.
#[cfg(any(test, feature = "testing"))]
pub fn source_tape<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
    pcs: &P,
    cfg: &ProofConfig,
    statement: &S,
    deferred: &[&dyn FoldMatrixProver],
    v: &mut Verifier<Trace<Truth>>,
) -> Result<Tape, VerifyError> {
    let walk = Walk { cfg, cap_len: pcs.commitment_len(), sample: pcs.sample_shape(), deferred, statement };
    record_source::<S>(&walk, v)?;
    Ok(v.domain_mut().take_tape())
}

/// **A level's shape and its source recording, suspended**
/// ([`CompiledShape::derived`], `docs/zk-pads.md` §3.5).
pub struct Derived {
    /// The shape.
    pub shape: CompiledShape,
    /// The recording its source tape was made by, which the compiled tape
    /// continues ([`crate::pads::record`]).
    pub source: Suspended,
}

/// **A source recording suspended after its walk**: its tape as recorded
/// (uncompacted, [`Trace::recorded_tape`]), and the handle it was recorded
/// on with the walk's run in it.
pub struct Suspended {
    /// The source tape, its table as recorded.
    pub tape: Tape,
    pub(super) v: Verifier<'static, Trace<Truth>>,
    pub(super) run: ProofRun<Fixed<Traced>>,
}

/// **A shape and the source tape it was derived from, as recorded**: what
/// a later derive takes from one before it, and what a finder holds.
pub struct Prior {
    /// The shape.
    pub shape: CompiledShape,
    /// Its source tape.
    pub source: Tape,
}

impl Suspended {
    /// Its tape, the recording dropped.
    pub fn into_tape(self) -> Tape {
        self.tape
    }
}

impl CompiledShape {
    /// The shape of the level `cfg`, `statement` and `deferred` describe over
    /// `pcs` at mode `M`, its regions continuing `regions`, with its source
    /// recording.
    ///
    /// Records the source tape (the walk at `Trace` over a stream of zeros,
    /// the evaluation declared last), compiles it
    /// (`crate::system::compile`, §4), checks that its
    /// one hidden output is the evaluation the batch consumes (§4.7), and
    /// lays the grid out.
    ///
    /// # Errors
    ///
    /// The walk's or the compile's refusal, a hidden output other than the
    /// evaluation, an IOP element that is not padded, or a layout that does
    /// not fit.
    pub fn derived<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
        pcs: &P,
        cfg: &ProofConfig,
        statement: &S,
        deferred: &[&dyn FoldMatrixProver],
        regions: Regions,
    ) -> Result<Derived, String> {
        let Derived { shape, source } = Self::derive_unfitted::<M, P, S>(pcs, cfg, statement, deferred, regions, None)?;
        Ok(Derived { shape: shape.fitted::<M, P>(pcs)?, source })
    }

    /// `self`, its layout checked to fit `pcs`'s grid.
    pub(crate) fn fitted<M: Draw, P: Pcs<Mode = M::Pcs>>(self, pcs: &P) -> Result<Self, String> {
        self.level.layout.fits(pcs.grid().packed_len()).map_err(|e| e.to_string())?;
        debug_assert_eq!(self.level.layout.check_zk::<M>(pcs.grid()), Ok(()), "the layout's zero-knowledge facts");
        Ok(self)
    }

    /// [`Self::derived`] without its last check, that the layout fits
    /// `pcs`'s grid ([`Layout::fits`]): for a shape search sizing the
    /// grid to the layout ([`Layout::n_cells`]). The source tape is ordered
    /// once, over its table as recorded (`docs/zk-pads.md` §3.5); the
    /// compile, its `level.system` and that matrix's hash are functions of
    /// the tape alone, so when it records as `after`'s, field by field, they
    /// are `after`'s and nothing is ordered or compiled.
    ///
    /// # Errors
    ///
    /// As [`Self::derived`], less a layout that does not fit.
    pub fn derive_unfitted<M: Draw, P: Pcs<Mode = M::Pcs>, S: Statement>(
        pcs: &P,
        cfg: &ProofConfig,
        statement: &S,
        deferred: &[&dyn FoldMatrixProver],
        mut regions: Regions,
        after: Option<&Prior>,
    ) -> Result<Derived, String> {
        check_deferred(cfg, deferred)?;
        let hosting = Hosting::of(cfg, &statement.host())?;
        let walk = Walk { cfg, cap_len: pcs.commitment_len(), sample: pcs.sample_shape(), deferred, statement };
        let mut v = Verifier::new(b"morps-pads-source", Trace::<Truth>::default(), ProofReader::zeros());
        let (walked, eval_slot, block_slots, run) = record_source::<S>(&walk, &mut v).map_err(|e| e.to_string())?;
        let source = v.domain().recorded_tape();
        let (bytes, compiled, stack, system_hash) = match after {
            Some(a) if a.source == source => (a.shape.source.clone(), a.shape.compiled.clone(), a.shape.level.stack.clone(), a.shape.level.system_hash),
            _ => {
                let canonical = morps_core::artifact::Canonical::of(&source);
                let bytes = Source::of(&canonical);
                let compiled = compile(canonical).map_err(|e| format!("the compile: {e}"))?;
                let (stack, system_hash) = compiled.system.clone();
                (bytes, compiled, stack, system_hash)
            }
        };
        // The one hidden output is the evaluation, declared last (§4.7).
        let last = source.outputs.len() as u32 - 1;
        if compiled.hidden_outputs != [last] {
            return Err(format!(
                "a pure-pad level hands its batch exactly one hidden output, the evaluation; the compile lists {:?} (the evaluation is output {last})",
                compiled.hidden_outputs
            ));
        }
        let n_cap = morps_core::cs::COMMITMENT.elements(pcs.commitment_len()) + pcs.sample_shape().elements();
        let padded_from_cap = compiled.elements.iter().enumerate().all(|(t, e)| match e {
            crate::system::compile::Element::Cap => t < n_cap,
            crate::system::compile::Element::Padded(c) => *c as usize + n_cap == t,
        });
        if !padded_from_cap || compiled.elements.len() != n_cap + compiled.layout.n_pads {
            return Err("a pure-pad level's source tape is the cap and its sample, then every IOP element padded, in order".into());
        }
        let n_z = hosting.z().cells();
        let layout = Layout::laid::<M>(&mut regions, cfg.dims.1, n_cap, (n_z, hosting.cells), compiled.layout.clone()).map_err(|e| e.to_string())?;
        let z_cells = compiled.z_cells;
        let p_challenges = compiled.lambda_challenge() + compiled.lambda_coords() as u32;
        let level = LevelShape {
            stack,
            system_hash,
            layout,
            z_cells,
            eval_slot,
            block_slots,
            claim_dims: hosting.claim_dims,
            deferred_calls: Vec::new(),
            p_challenges,
        };
        let shape = Self { level, source: bytes, compiled, run };
        Ok(Derived { shape, source: Suspended { tape: source, v, run: walked } })
    }

    /// **The outgoing accumulator a run of the level's compiled tape
    /// declares**: `values`, the run's outputs in order, read through the
    /// walk's shape
    /// ([`ProofRun::accumulator_at`]). What a decider's run hands its parent.
    ///
    /// # Errors
    ///
    /// Fewer values than the walk declares outputs.
    pub fn accumulator_at(&self, cfg: &ProofConfig, values: &[F128]) -> Result<Accumulator, String> {
        self.run.accumulator_at(cfg, values)
    }

    /// The elements the level's walk reads, part by part: the cap, the
    /// statement, the lincheck, the fold ([`ProofRun::spans`]).
    pub fn spans(&self) -> [usize; 4] {
        self.run.spans
    }
}
