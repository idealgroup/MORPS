use super::*;
use morps_field::ZipEq;

/// What the level's walk produces, in its domain: the lincheck point, the
/// hosts' claims, and the fold's point and terminals.
pub struct ProofRun<V> {
    /// The cap the walk read off the stream, which the opening's query half
    /// checks the trailer against.
    pub cap: Fixed<Vec<Digest>>,
    /// The commitment's sample read after the cap ([`Pcs::sample`],
    /// `docs/beep-opening.md` §3.2), which the opening takes.
    pub sample: morps_core::cs::Sample<V>,
    /// The lincheck's point (one coordinate per witness variable).
    pub r: Vec<V>,
    /// The witness's evaluation at `r` as the lincheck read it, which the
    /// opening's first constraint claims.
    pub eval: V,
    /// The fold's point and terminals, when anything folded.
    pub fold: Option<fold::FoldOutput<V>>,
    /// The hosted matrices' outgoing claims, at their hosts' row points and `r`.
    pub hosts: Vec<HostedOut<V>>,
    /// The outgoing claims on matrices the statement accumulates entirely
    /// ([`StatementHost::folded`]), by config index.
    pub mapped: Vec<(MatrixId, MatClaim<V>)>,
    /// The claims the statement took over from the child it verified,
    /// folded to its own points ([`OwedClaim`]).
    pub owed: Vec<OwedClaim<V>>,
    /// The statement's claims on its committed block ([`BlockClaim`]),
    /// which the opening proves.
    pub blocks: Vec<BlockClaim<V>>,
    /// The elements the walk read, part by part: the cap and its sample, the statement,
    /// the lincheck, the fold (`docs/proof-format.md` §2: the stream's runs
    /// in order).
    pub spans: [usize; 4],
    pub(super) hosting: Hosting,
}

impl<V> ProofRun<V> {
    /// What the tape declares as outputs, in order: the lincheck point; each
    /// host's row point and its matrices' values; the statement-folded and owed
    /// claims; then the fold's point and terminals, when anything folds.
    pub fn outputs(&self) -> impl Iterator<Item = &V> {
        let hosted = self
            .hosts
            .iter()
            .flat_map(|h| h.row.iter().chain(&h.values))
            .chain(self.mapped.iter().flat_map(|(_, c)| c.at.betas().iter().chain(std::iter::once(&c.value))))
            .chain(self.owed.iter().flat_map(|c| c.point.iter().chain(std::iter::once(&c.value))));
        let folded = self.fold.iter().flat_map(|f| f.rho_rows.iter().chain(&f.rho_cols).chain(&f.terminals));
        self.r.iter().chain(hosted).chain(folded)
    }
}

impl<V> ProofRun<V> {
    /// **The run's shape as field elements** (what [`Self::accumulator_at`]
    /// reads of a run): every value `f` of its own — for a recorded run,
    /// a constant node's value and one elsewhere, so a structural zero stays
    /// zero.
    pub(crate) fn shape_values(&self, f: impl Fn(&V) -> F128) -> ProofRun<F128> {
        use morps_core::claim::MapVal;
        let mut g = |v: &V| -> Result<F128, std::convert::Infallible> { Ok(f(v)) };
        fn ok<T>(r: Result<T, std::convert::Infallible>) -> T {
            match r {
                Ok(x) => x,
                Err(e) => match e {},
            }
        }
        ProofRun {
            cap: self.cap.clone(),
            sample: morps_core::cs::Sample { points: self.sample.points.iter().map(&f).collect(), answers: self.sample.answers.iter().map(&f).collect() },
            r: self.r.iter().map(&f).collect(),
            eval: f(&self.eval),
            fold: self.fold.as_ref().map(|x| ok(x.try_map(&mut g))),
            hosts: self.hosts.iter().map(|h| ok(h.try_map(&mut g))).collect(),
            mapped: self.mapped.iter().map(|(id, c)| (*id, ok(c.try_map(&mut g)))).collect(),
            owed: self.owed.iter().map(|c| ok(c.try_map(&mut g))).collect(),
            blocks: self.blocks.iter().map(|b| BlockClaim { point: b.point.iter().map(&f).collect(), value: f(&b.value) }).collect(),
            spans: self.spans,
            hosting: self.hosting.clone(),
        }
    }
}

impl<V: Arith> ProofRun<V> {
    /// **The outgoing accumulator a run with these declared outputs hands
    /// its parent**: `values`, read in [`Self::outputs`] order, stand where
    /// this run's own outputs stood, and the claims are built from them
    /// alone (`docs/matrix-folding.md` §13.4) — a hosted matrix's at its
    /// row point and the lincheck's point (its diagonal column coordinates
    /// zero, where this run's are), a statement-folded one's where the
    /// statement left it, a folded one's at the fold's point, and the owed
    /// claims. Nothing else of the run is read but its shape, so the
    /// accumulator is a function of the outputs: what a run that declares
    /// them, the decider's among them, has decided. `values` may run past
    /// the walk's outputs (a level's tape declares the seam's after them);
    /// the rest is not read.
    ///
    /// # Errors
    ///
    /// If `values` holds fewer elements than the run declares outputs.
    pub fn accumulator_at(&self, cfg: &ProofConfig, values: &[F128]) -> Result<Accumulator, String> {
        let mut it = values.iter().copied();
        let mut take = |n: usize| -> Result<Vec<F128>, String> {
            let got: Vec<F128> = it.by_ref().take(n).collect();
            if got.len() == n { Ok(got) } else { Err(format!("{} values, the run declares more outputs", values.len())) }
        };
        let r = take(self.r.len())?;
        let mut hosts = Vec::with_capacity(self.hosts.len());
        for h in &self.hosts {
            let row = take(h.row.len())?;
            let vals = take(h.values.len())?;
            let col = h.col.iter().zip_eq(&r).map(|(c, &x)| if c.is_zero() { F128::ZERO } else { x }).collect();
            hosts.push(HostedOut { matrices: h.matrices.clone(), row, col, values: vals });
        }
        let mut mapped = Vec::with_capacity(self.mapped.len());
        for (id, c) in &self.mapped {
            let betas = take(c.at.betas().len())?;
            let value = take(1)?[0];
            mapped.push((*id, MatClaim::tensor(MatPoint::from_betas(betas, c.at.dims().1), value)));
        }
        let mut owed = Vec::with_capacity(self.owed.len());
        for c in &self.owed {
            let point = take(c.point.len())?;
            owed.push(OwedClaim { call: c.call.clone(), point, value: take(1)?[0] });
        }
        let fold = match &self.fold {
            None => None,
            Some(f) => Some(fold::FoldOutput { rho_rows: take(f.rho_rows.len())?, rho_cols: take(f.rho_cols.len())?, terminals: take(f.terminals.len())? }),
        };
        Ok(outgoing(cfg, &self.hosting, fold.as_ref(), &hosts, (&mapped, owed)))
    }
}

/// What the walk knows beyond the proof: the configuration, the cap's
/// length, the matrices and the statement.
pub struct Walk<'a, S> {
    /// The level's configuration.
    pub cfg: &'a ProofConfig,
    /// The entries of the commitment's cap ([`Pcs::commitment_len`]), read before
    /// anything is squeezed.
    pub cap_len: usize,
    /// The commitment's sample after it ([`Pcs::sample_shape`]).
    pub sample: morps_core::cs::SampleShape,
    /// The matrices, in configuration order ([`ProofContext::deferred`](super::ProofContext::deferred)).
    pub deferred: &'a [&'a dyn FoldMatrixProver],
    /// The level statement, replayed first in the bracket
    /// ([`Statement::check`]).
    pub statement: &'a S,
}

impl<S> Clone for Walk<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S> Copy for Walk<'_, S> {}

/// The level's verifier from the cap to the fold's terminals at mode `M`,
/// generic over the domain: the cap, the level statement, the lincheck
/// over its claim rows, then the fold over the incoming claims. Every message
/// is read off the handle's stream (`docs/proof-format.md` §5).
pub fn rows<D: Domain, S: Statement>(walk: &Walk<'_, S>, v: &mut Verifier<D>) -> Result<ProofRun<D::Val>, VerifyError> {
    let Walk { cfg, cap_len, sample, deferred, statement } = *walk;
    let start = v.served();
    // The cap, the prover's first messages, in the clear, then the
    // commitment's sample (`docs/beep-opening.md` §3.2 rows 1–2).
    let cap = read_commitment(cap_len, v)?;
    let sample = morps_core::cs::read_sample(sample, v)?;
    let after_cap = v.served();
    // The verifier's phase marks (`morps_core::probe`), names only: a
    // measurement binary attributes a recorded tape to them.
    morps_core::probe::mark("v.level.statement");
    let hosting = Hosting::of(cfg, &statement.host())?;
    // Every incoming claim as the domain reads it — the commitment's z
    // cells — in the canonical order,
    // each at its matrix's claim dims: the cubes its host walks, so no
    // coordinate goes unread.
    let incoming = fold::committed_claims(v, &cap, &hosting.z())?;
    let nu_c = cfg.dims.1;
    // The level statement, where the prover ran it: first after the cap,
    // in this walk's domain — its relations decided or recorded as the
    // domain does, and the claims riding its host carried to its landing
    // point.
    // It leaves the claims on the matrices it accumulates entirely
    // (`mapped`, by config index).
    let in_folded = hosting.stmt_folded_in(&incoming);
    let ins = StatementIn { riders: hosting.stmt_riders_in(&incoming), folded: &in_folded, cap: &cap };
    let StatementOut { rows, riders: stmt_values, mapped, owed, late, late_pairs, blocks } = statement.check(ins, v)?;
    let after_statement = v.served();
    if blocks.len() != hosting.cell_claims {
        return Err(format!("the statement made {} claims on its committed block, its host declares {}", blocks.len(), hosting.cell_claims).into());
    }
    let row_claims = place_rows(cfg, &hosting, deferred, rows)?;
    let landing = landing_rows(&hosting, &row_claims)?;
    // Every rider's column half, the statement host's: the layout's
    // order.
    let mut col_riders: Vec<linrows::LinRider<D::Val>> = hosting
        .col_rides(&landing, stmt_values)?
        .into_iter()
        .map(|(k, lands_on, sigma)| linrows::LinRider { rider: RiderIn { betas: incoming[k.at].at.cols().to_vec(), sigma }, lands_on })
        .collect();
    // The statement's late riders after them ([`LateRider`]), its pairs
    // among them.
    let pairs = crate::statement::pairs_from(late_pairs, col_riders.len());
    for l in late {
        let lands_on = late_landing(&hosting, &landing, &l, nu_c)?;
        col_riders.push(linrows::LinRider { rider: RiderIn { betas: l.col, sigma: l.value }, lands_on });
    }
    // Over the matrices carried at the level's dims only.
    morps_core::probe::mark("v.level.lincheck");
    let lin_deferred: Vec<&dyn FoldMatrixProver> = cfg.lin_matrices().iter().map(|&d| deferred[d]).collect();
    let lin_out =
        linrows::check_with_riders(&morps_sumcheck::accumulate::lin_statement(cfg), &lin_rows(cfg, &row_claims)?, &col_riders, &pairs, &lin_deferred, v)?;
    let after_lin = v.served();
    // The fold, over the committed claims that do not ride, at its local
    // numbering, each its own stream.
    let lifted: Vec<MatClaim<D::Val>> = hosting.folded.iter().map(|k| incoming[k.at].clone()).collect();
    morps_core::probe::mark("v.level.fold");
    let fold = if lifted.is_empty() {
        None
    } else {
        let fstmt = hosting.fold_statement(cfg);
        let leaves = hosting.fold_leaves(cfg, deferred);
        let terminals: Vec<&dyn Leaf> = leaves.iter().map(|l| l as &dyn Leaf).collect();
        Some(fold::check("the level's fold", &fstmt, &lifted, &terminals, v)?)
    };
    let after_fold = v.served();
    // The hosted claims: each claim row's deferred call, at its point.
    let hosts = hosting.hosted(&row_claims, &landing, &lin_out.r, &lin_out.leaves);
    morps_core::probe::mark("v.level.end");
    let spans = [after_cap - start, after_statement - after_cap, after_lin - after_statement, after_fold - after_lin];
    Ok(ProofRun { cap, sample, r: lin_out.r, eval: lin_out.eval, fold, hosts, mapped, owed, blocks, spans, hosting })
}

/// The outgoing accumulator, one claim per matrix at its claim dims
/// (`docs/matrix-folding.md` §13.4): a hosted matrix's at the host's and the
/// lincheck's points, a statement-folded one's where the statement left it,
/// a folded one's at the fold's point; the owed claims pass through.
pub(super) fn outgoing(
    cfg: &ProofConfig,
    hosting: &Hosting,
    fold: Option<&fold::FoldOutput>,
    hosts: &[HostedOut<F128>],
    (mapped, owed): (&[(MatrixId, MatClaim<F128>)], Vec<OwedClaim>),
) -> Accumulator {
    let hosted = |d: MatrixId| hosts.iter().find_map(|h| h.matrices.iter().position(|&x| x == d.0).map(|i| (&h.row, &h.col, h.values[i])));
    // A matrix the statement accumulated entirely brings its own claim,
    // named by config index, at its own cubes (`docs/matrix-folding.md`
    // §13.12).
    let accumulated = |d: MatrixId| {
        if !hosting.stmt_folded.contains(&d) {
            return None;
        }
        let (r, c) = hosting.claim_dims[d.0];
        mapped.iter().find(|(id, _)| *id == d).map(|(_, x)| {
            assert_eq!(x.at.dims(), (r, c), "a statement-folded claim at its matrix's own cubes");
            MatClaim::tensor(x.at.clone(), x.value)
        })
    };
    let claims = (0..cfg.n_matrices())
        .map(MatrixId)
        .map(|d| match accumulated(d) {
            Some(c) => c,
            None => match hosted(d) {
                Some((row, col, value)) => MatClaim::tensor(MatPoint::new(row, col), value),
                None => {
                    let f = fold.expect("a folded matrix has a fold");
                    MatClaim::tensor(f.point(), f.terminals[hosting.local(d)])
                }
            },
        })
        .collect();
    Accumulator { claims, owed }
}

/// Whether `v` reads `file`'s stream from its start: the handle's remaining
/// bytes are the whole stream.
#[cfg(any(test, feature = "fixtures"))]
pub(super) fn reads_from_start<O, D: Domain>(file: &ProofFile<O>, v: &Verifier<D>) -> Result<(), VerifyError> {
    if v.remaining() != file.stream.len() {
        return Err(format!("the handle has {} bytes of stream to read, the file's stream is {}", v.remaining(), file.stream.len()).into());
    }
    Ok(())
}
