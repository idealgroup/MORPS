use super::*;

/// What the level driver returns: the outgoing accumulator and the proof
/// file (`docs/proof-format.md` §5.4): the handle's byte log from the
/// level's first message, and the trailer. The header is the caller's
/// ([`morps_artifact::file`]).
pub type ProveOut<O = morps_core::query::Opened> = (Accumulator, ProofFile<O>);

/// What the IOP of a level proved ([`prove_iop`]): the lincheck's output and
/// its kept fold, the fold's, the hosted claims, the statement's outgoing
/// claims and its block claims, in the prover's values.
pub(super) struct IopOut {
    pub(super) lin: (linrows::LinOutput, linrows::Kept),
    pub(super) fold: Option<fold::FoldOutput>,
    pub(super) hosts: Vec<HostedOut<F128>>,
    pub(super) mapped: Vec<(MatrixId, MatClaim)>,
    pub(super) owed: Vec<OwedClaim>,
    pub(super) blocks: Vec<BlockClaim>,
}

/// What [`prove_iop`] runs over.
pub(super) struct IopIn<'a, Sp> {
    pub(super) cfg: &'a ProofConfig,
    pub(super) hosting: &'a Hosting,
    pub(super) matrices: &'a [&'a dyn FoldMatrixProver],
    pub(super) incoming: &'a [MatClaim],
    pub(super) statement: &'a Sp,
    pub(super) bits: WitnessIn<'a>,
    /// The packing width's `log₂`: what the lincheck keeps unfolded.
    pub(super) keep: usize,
}

/// **The level's IOP, after the cap**:
/// the level statement, the lincheck over its claim rows with the riders,
/// then the fold over the committed claims that do not ride — on whatever
/// sinks the handle carries (`docs/transcript.md` §4: the engines cannot
/// tell). The pure-pad mode runs it through its `Padding` sink
/// (`docs/zk-pads.md` §7.1).
pub(super) fn prove_iop<S: Sinks, Sp: StatementProver>(p: &mut Prover<S>, input: IopIn<'_, Sp>) -> Result<IopOut, String> {
    let IopIn { cfg, hosting, matrices, incoming, statement: stmt_prover, bits, keep } = input;
    // The level statement first: after the commitment is bound, on the
    // mode's sinks — the verifier replays it at the same point of its walk.
    // The children's claims on its hosted matrices ride its host with
    // their row halves, built in the host's order. Its claim rows join
    // the lincheck below.
    morps_core::probe::mark("level.riders.row");
    let riders = hosting.per_host(|k, order| Rider::rows_of(matrices[k.matrix.0], &incoming[k.at], order));
    morps_core::probe::mark("level.statement");
    let in_folded = hosting.stmt_folded_in(incoming);
    let w = StatementProving { riders, folded: &in_folded, matrices };
    // The statement's block claims are the walk's to state (they enter the
    // batch, `pads::batch::opening_batch`): the prover's are its honest values.
    let StatementOut { rows, riders, mapped: out_mapped, owed: out_owed, late, late_pairs, blocks } =
        stmt_prover.prove(p, w).map_err(|e| format!("the level statement: {e}"))?;
    let row_claims = place_rows(cfg, hosting, matrices, rows)?;
    morps_core::probe::mark("level.riders.col");
    let landing = landing_rows(hosting, &row_claims)?;
    // Their column halves ride the lincheck from where the host left
    // them, against `Mᵀ·eq(r)` at the host's landing point — the
    // statement's claim row on the matrix: every rider's, in the
    // layout's order. A landing row's face is built once
    // ([`RowFaces`]): its riders' table, and the lincheck's terminal
    // reads the row's leaf off it.
    let faces = RowFaces::new(row_claims.len());
    let mut col_riders: Vec<Rider> = hosting
        .col_rides(&landing, riders)?
        .into_iter()
        .map(|(k, i, value)| faces.rider(matrices[k.matrix.0], i, &row_claims[i].row, incoming[k.at].at.cols(), value))
        .collect();
    // The statement's late riders after them, from where its host
    // left them, onto the same claim rows, its pairs among them.
    let pairs = crate::statement::pairs_from(late_pairs, col_riders.len());
    for l in &late {
        let i = late_landing(hosting, &landing, l, cfg.dims.1)?;
        col_riders.push(faces.rider(matrices[l.matrix], i, &row_claims[i].row, &l.col, l.value));
    }
    let faces = faces.into_faces();

    morps_core::probe::mark("level.lincheck");
    // Over the matrices carried at the level's dims only
    // ([`ProofConfig::lin_matrices`]).
    let stmt = morps_sumcheck::accumulate::lin_statement(cfg);
    let lin_defs = cfg.lin_matrices();
    let lin_claims = lin_rows(cfg, &row_claims)?;
    // The witness table the lincheck keeps at the in-cell split is the
    // evaluation claim's fold ([`morps_core::cs::Folded`]): the claim's
    // point is `r` lifted over the grid and split at the seven in-cell
    // coordinates (`eval_point`), and the rounds bind the top variable
    // first, so after all but seven of them the witness side is
    // `Σ_y eq(r_hi, y)·bit_j(cell y)`, slot by slot.
    let (lin_out, lin_kept) = match bits {
        #[cfg(any(test, feature = "fixtures"))]
        WitnessIn::Dense { witness: w, .. } => {
            let mats: Vec<&dyn FoldMatrixProver> = lin_defs.iter().map(|&d| matrices[d]).collect();
            let dense = linrows::Materialized { matrices: &mats, witness: w, keep, faces: &faces };
            linrows::prove_with_riders(&stmt, &lin_claims, &mut col_riders, &pairs, &dense, p)
        }
        WitnessIn::Packed(pk) => {
            let mats: Vec<&dyn morps_sumcheck::matrix::ColumnWeight> = lin_defs.iter().map(|&d| pk.matrices[d]).collect();
            let streamed = linrows::Streamed { matrices: &mats, words: pk.words, ell: pk.ell, keep, faces: &faces };
            linrows::prove_streamed_with_riders(&stmt, &lin_claims, &mut col_riders, &pairs, &streamed, p)
        }
    };

    // The fold, over the committed claims that do not ride, each its
    // own stream, at the fold's local matrix numbering. Nothing to
    // fold, no fold.
    morps_core::probe::mark("level.fold");
    let claims: Vec<MatClaim> = hosting.folded.iter().map(|k| incoming[k.at].clone()).collect();
    let fold_out = if claims.is_empty() {
        None
    } else {
        let fstmt = hosting.fold_statement(cfg);
        let local_mats: Vec<&dyn FoldMatrixProver> = hosting.fold_defs.iter().map(|d| matrices[d.0]).collect();
        Some(fold::prove(&fstmt, &local_mats, &claims, p))
    };
    // The hosted claims: each claim row's deferred call, at its point.
    let hosts = hosting.hosted(&row_claims, &landing, &lin_out.r, &lin_out.leaves);
    Ok(IopOut { lin: (lin_out, lin_kept), fold: fold_out, hosts, mapped: out_mapped, owed: out_owed, blocks })
}
