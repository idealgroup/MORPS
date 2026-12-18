//! The prover's rounds over one fold.

use super::*;
use morps_field::ZipEq;

/// One fold's prover, a round at a time: [`RoundsProver::send`] a round's
/// messages, [`RoundsProver::bind`] its challenge, and after the last round
/// [`RoundsProver::finish`]. The caller squeezes the challenge between the
/// two (a [`Schedule`], after every fold's messages for that round).
///
/// **Per table, not per claim** ([`crate::eqmat`]). A claim's phase-one
/// table `M·eq(col)` depends on its matrix and column point alone, so
/// claims sharing both share one table (a level's published claims all sit
/// at the lincheck's point). The clear batch's messages are linear in each
/// claim's weight, so claims sharing a table share one weight,
/// `Σ_j λ_j·eq(row_j)`, folded at the phase boundary to the scalar the
/// group's column weight is scaled by. Committed claims keep their own
/// scalars but share their zeroizers' eq tables, one running table per
/// distinct point. Every table comes from [`FoldMatrixProver::apply_eq`]
/// and [`FoldMatrixProver::transpose_eq_table`], so a lifted matrix is
/// applied at its own size and a matrix of few nonzeros keeps its second
/// phase by entry ([`FoldTable::Sparse`]). None of this changes a message.
///
/// **A matrix with a closed form holds no table** when no clear claim
/// reads it ([`FoldMatrixProver::closed_mle`]): a committed claim's message
/// is the eq-stripped round over `M·eq(col)` then `Mᵀ·eq(ρ_r)`, which is a
/// [`Rider`]'s round over `M̃(·, col)` then `M̃(ρ_r, ·)` (same scalars, same
/// running value), so each such claim runs as two riders
/// ([`Rider::rows_of`], then [`Rider::cols_of`]: the matrix's sparse rows
/// and power form folded where it offers them, else its closed form
/// evaluated a round) and its matrix's terminal is the closed form at
/// `(ρ_r, ρ_c)`. The clear batch keeps the tables: its weights are any
/// vector.
pub(super) struct RoundsProver<'a, 'm> {
    matrices: &'a [&'m dyn FoldMatrixProver],
    claims: &'a [MatClaim],
    /// Each claim's matrix ([`FoldStatement::matrix_of`]).
    matrix_of: &'a [usize],
    n_committed: usize,
    nu_r: usize,
    nu_c: usize,
    /// Each matrix's path ([`Path`]).
    paths: Vec<Path>,
    /// Phase one's tables, one per (matrix, column weight), each its live
    /// prefix.
    tables: Vec<LiveTable>,
    /// Each committed claim's stream.
    streams: Vec<Stream>,
    /// Phase two's tables, one per tabled matrix, from the boundary on.
    phase2: Vec<FoldTable>,
    /// Every claim's running value.
    sigmas: Vec<F128>,
    /// The clear batch's running value.
    batched: F128,
    /// The clear batch, one [`Group`] per table.
    groups: Vec<Group<'a>>,
    /// The committed claims' zeroizers over the current phase.
    eqs: Vec<Zeroizer>,
    /// The joint point, filled from the end.
    rho_r: Vec<F128>,
    rho_c: Vec<F128>,
    /// The next round, and the one [`Self::send`] last sent: its block
    /// coordinate, its committed scalars and the batch's pair.
    round: usize,
    cur: usize,
    true_f: Vec<F128>,
    pair: (F128, F128),
    /// The streams a schedule's group sends for it ([`Schedule`]).
    pub(super) muted: Vec<usize>,
}

/// A clear-batch group: its table, its first claim (for its matrix and
/// column weight), that claim's matrix, its phase-two slot and its explicit
/// weight.
struct Group<'a> {
    table: usize,
    claim: &'a MatClaim,
    matrix: usize,
    slot: usize,
    w: Vec<F128>,
}

/// A claim's phase-one table `M·w`, `w` its column weight, as its live
/// prefix. A tensor claim's is [`FoldMatrixProver::apply_eq_live`] at its
/// column point. A weight of eq terms at one point after merging
/// ([`super::claim::col_terms`]) is that point's table, scaled: the
/// matrix's own `apply_eq_live` rather than the dense weight applied and
/// trimmed. Any other weight (a block table, or terms at several points,
/// which would cost an apply each) is built dense and applied once.
pub(super) fn phase_one_table(m: &dyn FoldMatrixProver, cl: &MatClaim, nu_c: usize) -> LiveTable {
    if cl.is_tensor() {
        return m.apply_eq_live(cl.at.cols());
    }
    match super::claim::col_terms(cl, nu_c) {
        Some(t) if t.terms.is_empty() => LiveTable::from_prefix(m.nu_rows(), Vec::new()),
        Some(t) if t.terms.len() == 1 => {
            let (s, p) = &t.terms[0];
            m.apply_eq_live(p).scaled(*s)
        }
        _ => LiveTable::trimmed(m.apply(&col_weight(cl, nu_c, F128::ONE))),
    }
}

impl<'a, 'm> RoundsProver<'a, 'm> {
    /// The fold's state before its first round, `lam` the clear batch's
    /// weights ([`batch_weights`]).
    pub(super) fn new(job: &FoldJob<'a, 'm>, lam: &[F128]) -> Self {
        // A stripped clear claim runs as a stream beside the committed ones
        // ([`PublicStream::Stripped`]): from here on `n_committed` counts the
        // streams.
        let (matrices, claims, matrix_of, n_committed) = (job.matrices, job.claims, &job.stmt.matrix_of[..], job.stmt.n_streams());
        // Validated once, by `prove_scheduled` (`schedule::shape`).
        let (nu_r, nu_c) = job.stmt.dims;
        assert!(claims[..n_committed].iter().all(MatClaim::is_tensor), "fold: a committed or stripped claim is a tensor claim");
        assert_eq!(lam.len(), claims.len() - n_committed, "fold: one batching weight a batched claim");
        let tensor = MatClaim::is_tensor;
        // Each matrix's path: from its closed form when no clear claim reads
        // it and it offers one, else from its tables — the phase-two table of
        // the `slot`-th such matrix, in matrix order.
        let mut n_slots = 0;
        let paths: Vec<Path> = matrices
            .iter()
            .enumerate()
            .map(|(j, m)| {
                let read_clear = (0..claims.len()).any(|k| matrix_of[k] == j && (k >= n_committed || !claims[k].is_tensor()));
                match if read_clear { None } else { m.closed_mle() } {
                    Some(form) => Path::Closed(form),
                    None => {
                        n_slots += 1;
                        Path::Tables { slot: n_slots - 1 }
                    }
                }
            })
            .collect();

        // Phase-one tables, one per (matrix, column weight): a tensor claim is
        // keyed by its matrix and column point, and shares; a claim carrying a
        // table or extra terms gets its own; a riding claim has none.
        // The tables are named here, in first-use order, and built after,
        // a task a table: each is its own matrix application.
        let mut keys: Vec<Option<(usize, &[F128])>> = Vec::new();
        let mut builds: Vec<usize> = Vec::new();
        let mut table_for = |k: usize| -> usize {
            let cl = &claims[k];
            let key = tensor(cl).then_some((matrix_of[k], cl.at.cols()));
            if let Some(g) = key.and_then(|k| keys.iter().position(|x| *x == Some(k))) {
                return g;
            }
            keys.push(key);
            builds.push(k);
            builds.len() - 1
        };
        // Each committed claim's stream, by its matrix's path; its zeroizer
        // index is set per phase ([`set_zeroizers`]). A riding claim binds
        // its rows top first, the fold's own order.
        let natural: Vec<usize> = (0..nu_r).rev().collect();
        let mut streams: Vec<Stream> = (0..n_committed)
            .map(|k| {
                let cl = &claims[k];
                match paths[matrix_of[k]] {
                    Path::Tables { slot } => Stream::Tables { table: table_for(k), slot, eq: 0 },
                    Path::Closed(_) => Stream::Rides(Rider::rows_of(matrices[matrix_of[k]], cl, &natural)),
                }
            })
            .collect();
        let clear_tables: Vec<usize> = (n_committed..claims.len()).map(&mut table_for).collect();
        let tables: Vec<LiveTable> = builds.par_iter().map(|&k| phase_one_table(matrices[matrix_of[k]], &claims[k], nu_c)).collect();
        let sigmas: Vec<F128> = claims.iter().map(|cl| cl.value).collect();
        let batched: F128 = dot(lam, &sigmas[n_committed..]);
        // The clear batch, one group per table: its claims' row weights summed
        // with their batching weights folded in, as an explicit vector folded
        // alongside the table (over the row cube in phase one, re-seeded over the
        // column cube at the boundary). The eq factor of every bound coordinate
        // lives in the folded weight, so the weight can be any vector and the
        // sum-rule bookkeeping is exact. Each group keeps its first claim, for its
        // matrix and column weight.
        let mut groups: Vec<Group> = Vec::new();
        let mut rows: Vec<crate::eqmat::EqSum> = Vec::new();
        for (j, cl) in claims[n_committed..].iter().enumerate() {
            let table = clear_tables[j];
            let g = groups.iter().position(|g| g.table == table).unwrap_or_else(|| {
                let matrix = matrix_of[n_committed + j];
                let Path::Tables { slot } = paths[matrix] else { unreachable!("a matrix a clear claim reads folds from its tables") };
                groups.push(Group { table, claim: cl, matrix, slot, w: Vec::new() });
                rows.push(crate::eqmat::EqSum::new());
                groups.len() - 1
            });
            rows[g].push(lam[j], cl.at.rows().to_vec());
        }
        groups.par_iter_mut().zip_eq(rows.par_iter()).for_each(|(g, r)| g.w = r.table(nu_r));

        // The committed claims' zeroizer tables over the rows: every row
        // zeroizer is dense.
        let eqs = set_zeroizers(&mut streams, claims, |cl, _| (cl.at.rows(), true));

        Self {
            matrices,
            claims,
            matrix_of,
            n_committed,
            nu_r,
            nu_c,
            paths,
            tables,
            streams,
            phase2: Vec::new(),
            sigmas,
            batched,
            groups,
            eqs,
            // Filled from the end: each block is bound top bit first.
            rho_r: vec![F128::ZERO; nu_r],
            rho_c: vec![F128::ZERO; nu_c],
            round: 0,
            cur: 0,
            true_f: Vec::with_capacity(n_committed),
            muted: Vec::new(),
            pair: (F128::ZERO, F128::ZERO),
        }
    }

    /// Its rounds, `ν_rows + ν_cols`.
    fn rounds(&self) -> usize {
        self.nu_r + self.nu_c
    }

    /// Stream `k`'s scalar of the round [`Self::send`] last sent.
    pub(super) fn scalar(&self, k: usize) -> F128 {
        self.true_f[k]
    }

    fn n_batched(&self) -> usize {
        self.claims.len() - self.n_committed
    }

    /// **The next round's messages**: every committed claim's scalar, then
    /// the clear batch's pair when there is one.
    pub(super) fn send<K: Sink>(&mut self, sink: &mut K) {
        let (i, nu_r, nu_c) = (self.round, self.nu_r, self.nu_c);
        assert!(i < self.rounds(), "fold: a round past the last");
        let claims = self.claims;
        let tensor = MatClaim::is_tensor;
        if i == nu_r {
            morps_core::probe::mark("fold.phase2");
            // Phase boundary: one transpose per tabled *matrix* at the
            // shared bound point, in slot order; phase-one tables are
            // dropped.
            let mut at_rho = crate::eqmat::EqSum::new();
            at_rho.push(F128::ONE, self.rho_r.clone());
            let tabled: Vec<&dyn FoldMatrixProver> = tabled(self.matrices, &self.paths).collect();
            self.phase2 = tabled.par_iter().map(|m| m.transpose_eq_table(&at_rho)).collect();
            self.tables.clear();
            // A riding claim's column half, from the value its row half
            // left: `M̃(ρ_r, ·)` at its column point.
            for (k, s) in self.streams.iter_mut().enumerate() {
                if let Stream::Rides(r) = s {
                    let cl = &claims[k];
                    *r = Rider::cols_of(self.matrices[self.matrix_of[k]], &self.rho_r, cl.at.cols(), self.sigmas[k]);
                }
            }
            // Re-seed each group's weight over the column cube, scaled by
            // what phase one left of it: its row weight folded to one
            // entry, `Σ_j λ_j·eq(β_j, ρ_r)`.
            self.groups.par_iter_mut().for_each(|Group { claim: cl, w, .. }| {
                debug_assert_eq!(w.len(), 1, "phase one folded the row weight to a scalar");
                let scale = w[0];
                *w = if tensor(cl) {
                    let mut c = vec![F128::ZERO; 1usize << nu_c];
                    morps_core::mle::eq_scatter(cl.at.cols(), scale, &mut c);
                    c
                } else {
                    col_weight(cl, nu_c, scale)
                };
            });
            // Over the columns a point every one of whose claims is on a
            // sparse table is held split ([`Zeroizer::split`]): its tables
            // read it at their entries.
            let phase2 = &self.phase2;
            self.eqs = set_zeroizers(&mut self.streams, claims, |cl, slot| (cl.at.cols(), matches!(phase2[slot], FoldTable::Dense(_))));
        }
        // Within the block: round `phase_i` binds block bit
        // `phase_nu − 1 − phase_i`; the block's still-unbound
        // coordinates are the ones below it. Each zeroizer table sums out
        // its top coordinate — `eq(β, 0) + eq(β, 1) = 1` — to cover them.
        let (phase_i, phase_nu) = if i < nu_r { (i, nu_r) } else { (i - nu_r, nu_c) };
        let cur = phase_nu - 1 - phase_i;
        self.cur = cur;
        for e in self.eqs.iter_mut() {
            e.sum_top();
            debug_assert_eq!(e.len(), 1usize << cur);
        }
        // The eq-stripped step, for the committed claims only (their weight is
        // a tensor and their message one scalar each), a task a stream, sent in
        // stream order. The clear batch keeps its own weights and sync check below.
        let (tables, phase2, eqs) = (&self.tables, &self.phase2, &self.eqs);
        // The streams are the leading (committed) claims'.
        let n = self.streams.len();
        // A stream's scalar reads at most its table's `2^{cur+1}` entries,
        // about a nanosecond each.
        let per = morps_field::par::min_len(n, n << (cur + 1));
        // Streams on one table at one point send one scalar, computed once:
        // each tabled stream's first such stream.
        let key = |s: &Stream| match s {
            Stream::Tables { table, slot, eq } => Some((if i < nu_r { *table } else { *slot }, *eq)),
            Stream::Rides(_) => None,
        };
        let first: Vec<usize> = (0..n).map(|k| key(&self.streams[k]).and_then(|q| (0..k).find(|&j| key(&self.streams[j]) == Some(q))).unwrap_or(k)).collect();
        // Each stream's scalar, and (debug builds) a tabled one's `h(0)`.
        let (mut true_f, mut lows): (Vec<F128>, Vec<Option<F128>>) = self
            .streams
            .par_iter_mut()
            .enumerate()
            .with_min_len(per)
            .map(|(k, stream)| {
                match stream {
                    // A riding claim's scalar is its rider's, which checks its
                    // own chain.
                    Stream::Rides(r) => (r.scalar(), None),
                    Stream::Tables { .. } if first[k] != k => (F128::ZERO, None),
                    Stream::Tables { table, slot, eq } => {
                        let eq_low = &eqs[*eq];
                        let f = if i < nu_r { tables[*table].round_scalar(eq_low) } else { phase2[*slot].round_scalar(eq_low) };
                        #[cfg(debug_assertions)]
                        let u = Some(if i < nu_r { tables[*table].low_dot(eq_low) } else { phase2[*slot].low_dot(eq_low) });
                        #[cfg(not(debug_assertions))]
                        let u = None;
                        (f, u)
                    }
                }
            })
            .unzip();
        for (k, &j) in first.iter().enumerate().filter(|(k, j)| k != *j) {
            (true_f[k], lows[k]) = (true_f[j], lows[j]);
        }
        // Internal consistency: σ_i = h(0) + β_i·f, which holds when the
        // claim is true (an honesty check, on the driving thread).
        for (k, (&f, u)) in true_f.iter().zip_eq(&lows).enumerate() {
            if let Some(u) = u {
                let beta_phase: &[F128] = if i < nu_r { claims[k].at.rows() } else { claims[k].at.cols() };
                morps_core::honest_assert_eq!(self.sigmas[k], *u + beta_phase[cur] * f, "fold prover chain out of sync at round {i}");
            }
        }
        // Committed claims keep their own stream: one scalar each.
        for (k, &f) in true_f.iter().enumerate() {
            if !self.muted.contains(&k) {
                sink.message(FoldScalar::new([f]));
            }
        }
        self.true_f = true_f;
        // The clear claims share one stream, a degree-2 sum-rule sumcheck. For
        // claim j the round polynomial is
        //
        //     g_j(X) = w_j(X)·t_j(X) = (1 + β_j + X)·(T0_j + X·(T0_j + T1_j)),
        //
        // T0/T1 the eq-weighted low and high halves of its table. Given the
        // running sum (c1 = σ + c2 in characteristic 2) the batch sends
        // (Σ_j eq(μ,j) c0_j, Σ_j eq(μ,j) c2_j): two scalars per round however many
        // claims, linear in each weight. Not eq-stripped: stripping puts the
        // claim's point into the verifier's step, which binds a committed point
        // and which a public one does not need, and the sum-rule form lets the
        // weight be any vector (the bracket-weighted claims a folded chain hands
        // over are not tensors).
        if self.n_batched() > 0 {
            // A task a group, the pairs added up.
            // About a nanosecond an entry of a group's weight.
            let nwv = self.groups.iter().map(|g| g.w.len()).sum::<usize>();
            let pair = self
                .groups
                .par_iter()
                .with_min_len(morps_field::par::min_len(self.groups.len(), nwv))
                .map(|g| {
                    // g(X) = Σ_i w(X,i)·t(X,i), both factors linear in X:
                    //   c0 = Σ w_lo·t_lo,   c2 = Σ (w_lo + w_hi)·(t_lo + t_hi),
                    // and c1 the verifier recovers from the running sum.
                    if i < nu_r { self.tables[g.table].pair(&g.w) } else { self.phase2[g.slot].pair(&g.w) }
                })
                .reduce(|| (F128::ZERO, F128::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
            // What the running sum must be if every earlier round was
            // right: the batch of each group's full remaining sum (an
            // honesty check: a false clear claim leaves it).
            #[cfg(debug_assertions)]
            morps_core::honest_assert_eq!(
                self.batched,
                self.groups.iter().fold(F128::ZERO, |a, g| { a + if i < nu_r { self.tables[g.table].dot(&g.w) } else { self.phase2[g.slot].dot(&g.w) } }),
                "clear batch out of sync at round {i}"
            );
            sink.message(FoldScalar::new([pair.0]));
            sink.message(FoldScalar::new([pair.1]));
            self.pair = pair;
        }
    }

    /// The round's challenge, squeezed after its messages: the clear batch's
    /// recovery and its weights folded, every committed claim's chain
    /// advanced, the point recorded and every live table folded.
    pub(super) fn bind(&mut self, c: &Challenge) {
        let alpha = c.alpha();
        if self.n_batched() > 0 {
            // Mirror the verifier: c1 from the running sum, then g(α).
            let (c0, c2) = self.pair;
            (_, self.batched) = morps_core::round::sum_round(&self.batched, &[c0, c2], &alpha);
            // The weights fold with their tables.
            // Half a nanosecond an entry.
            let nwv = self.groups.iter().map(|g| g.w.len()).sum::<usize>();
            let per = morps_field::par::min_len(self.groups.len(), nwv / 2);
            self.groups.par_iter_mut().with_min_len(per).for_each(|g| fold_top_par(&mut g.w, alpha));
        }
        self.finish_round(alpha);
        for (s, &f) in self.streams.iter_mut().zip_eq(&self.true_f) {
            if let Stream::Rides(r) = s {
                r.bind(c, f);
            }
        }
        self.round += 1;
    }

    /// The end of a round, after its challenge: record it in the joint
    /// point, advance each committed claim's chain, and fold every live
    /// table.
    fn finish_round(&mut self, alpha: F128) {
        let (i, nu_r, nu_c, cur) = (self.round, self.nu_r, self.nu_c, self.cur);
        if i < nu_r {
            self.rho_r[cur] = alpha;
        } else {
            self.rho_c[cur] = alpha;
        }
        // Round i's zeroizer is coordinate `ν_tot − 1 − i` of the joint point
        // `col ‖ row` ([`MatPoint::betas`]), read in place.
        let at = nu_r + nu_c - 1 - i;
        for (k, (sigma, f)) in self.sigmas[..self.true_f.len()].iter_mut().zip_eq(&self.true_f).enumerate() {
            let cl = &self.claims[k];
            let beta = cl.at.betas()[at];
            *sigma = rider_step(sigma, &alpha, &beta, f);
        }
        // The live tables fold in place, a task a table when they hold
        // enough work ([`morps_field::par::min_len`]). A sparse phase-two
        // table's fold builds its successor beside it, so those go one at a
        // time (a dense one cuts its own fold into tasks).
        if i < nu_r {
            // About a nanosecond a live entry.
            let per = morps_field::par::min_len(self.tables.len(), self.tables.iter().map(|t| t.live().len()).sum());
            self.tables.par_iter_mut().with_min_len(per).for_each(|t| t.fold_top(alpha));
        } else {
            self.phase2.iter_mut().for_each(|t| t.fold_top(alpha));
        }
    }

    /// After the last round: the per-matrix terminals and the joint point
    /// `(ρ_rows, ρ_cols)`.
    pub(super) fn finish(mut self) -> (Vec<F128>, (Vec<F128>, Vec<F128>)) {
        assert_eq!(self.round, self.rounds(), "fold: finished before its last round");
        // Degenerate nu_cols = 0: the phase boundary never fired; seed the
        // tabled matrices' terminals directly (a one-entry contraction).
        // A tensor claim's phase-one table is `M·eq(∅)`, the column itself,
        // and every round folded it: its one entry is `M̃(ρ_r)` already.
        // Only a matrix no tensor claim reads rebuilds it from `eq(ρ_r)`.
        if self.nu_c == 0 {
            let tensor = MatClaim::is_tensor;
            let committed = self.streams.iter().zip_eq(&self.claims[..self.streams.len()]).filter_map(|(s, cl)| match s {
                Stream::Tables { table, slot, .. } if tensor(cl) => Some((*slot, *table)),
                _ => None,
            });
            let clear = self.groups.iter().filter(|g| tensor(g.claim)).map(|g| (g.slot, g.table));
            let folded: Vec<(usize, usize)> = committed.chain(clear).collect();
            let (tables, rho_r) = (&self.tables, &self.rho_r);
            self.phase2 = tabled(self.matrices, &self.paths)
                .enumerate()
                .map(|(slot, m)| match folded.iter().find(|&&(s, _)| s == slot) {
                    Some(&(_, t)) => FoldTable::Dense(vec![tables[t].terminal()]),
                    None => FoldTable::Dense(m.apply_transpose(&eq_table(rho_r))),
                })
                .collect();
        }
        let (rho_r, rho_c) = (&self.rho_r, &self.rho_c);
        // Published terminals: per matrix, M̃(ρ_r, ρ_c) — the fully folded
        // shared phase-2 table, or the closed form there. Each claim's chain
        // must land on its matrix's terminal (debug-asserted; the merge).
        let terminals: Vec<F128> = self
            .paths
            .iter()
            .map(|p| match p {
                Path::Tables { slot } => self.phase2[*slot].terminal(),
                Path::Closed(form) => form.mle(rho_r, rho_c),
            })
            .collect();
        for (k, sigma) in self.sigmas.iter().enumerate().take(self.n_committed) {
            morps_core::honest_assert_eq!(*sigma, terminals[self.matrix_of[k]], "claim {k}'s chain must land on its matrix's terminal");
        }
        if self.n_batched() > 0 {
            // Sum-rule form lands on the weight's extension at the landing
            // point times the terminal — and that extension is the fully
            // folded weight vector's one remaining entry, per group.
            let want: F128 = self.groups.iter().fold(F128::ZERO, |a, g| {
                debug_assert_eq!(g.w.len(), 1);
                a + g.w[0] * terminals[g.matrix]
            });
            morps_core::honest_assert_eq!(self.batched, want, "the batched chain must land on Σ_j eq(μ,j)·w̃_j(ρ)·terminal");
        }
        (terminals, (self.rho_r, self.rho_c))
    }
}

/// How one matrix folds in [`RoundsProver`].
enum Path {
    /// From its tables: phase-one tables per column weight, then the
    /// phase-two table `Mᵀ·eq(ρ_r)` at `slot` of the tabled matrices.
    Tables { slot: usize },
    /// From its closed form: no table, its committed claims ride
    /// ([`Stream::Rides`]) and its terminal is the form at `(ρ_r, ρ_c)`.
    Closed(Box<dyn ClosedMle>),
}

/// How one committed claim sends its scalar in [`RoundsProver`].
enum Stream {
    /// Against its matrix's tables: phase one's `table`, phase two's at
    /// `slot` ([`Path::Tables`]), and the current phase's zeroizer `eq`
    /// ([`set_zeroizers`]).
    Tables { table: usize, slot: usize, eq: usize },
    /// As a closed rider: over `M̃(·, col)` in phase one, replaced at the
    /// boundary by one over `M̃(ρ_r, ·)`.
    Rides(Rider),
}

/// The tabled matrices, in slot order ([`Path::Tables`]).
fn tabled<'a, 'm: 'a>(matrices: &'a [&'m dyn FoldMatrixProver], paths: &'a [Path]) -> impl Iterator<Item = &'m dyn FoldMatrixProver> + 'a {
    matrices.iter().zip_eq(paths).filter(|(_, p)| matches!(p, Path::Tables { .. })).map(|(m, _)| *m)
}

/// The committed claims' zeroizer tables over one phase's block: one per
/// distinct point, summed down one coordinate before each round's use.
/// `point` gives a tabled claim's point in this phase and whether its table
/// reads the zeroizer densely (else it is held split, [`Zeroizer::split`],
/// as it is past [`DENSE_ZEROIZER_MAX`](super::table::DENSE_ZEROIZER_MAX) coordinates either way); each such
/// claim's [`Stream::Tables`] `eq` is set to its point's index. A riding
/// claim holds its own point.
fn set_zeroizers<'c>(streams: &mut [Stream], claims: &'c [MatClaim], point: impl Fn(&'c MatClaim, usize) -> (&'c [F128], bool)) -> Vec<Zeroizer> {
    let mut pts: Vec<&[F128]> = Vec::new();
    let mut dense: Vec<bool> = Vec::new();
    // The streams are the leading (committed) claims'.
    let n = streams.len();
    for (s, cl) in streams.iter_mut().zip_eq(&claims[..n]) {
        if let Stream::Tables { slot, eq, .. } = s {
            let (p, d) = point(cl, *slot);
            *eq = pts.iter().position(|x| *x == p).unwrap_or_else(|| {
                pts.push(p);
                dense.push(false);
                pts.len() - 1
            });
            dense[*eq] |= d;
        }
    }
    pts.iter().zip_eq(&dense).map(|(p, &d)| if d { Zeroizer::new(p) } else { Zeroizer::split(p) }).collect()
}

/// The round kernels cut into tasks are the serial loops: every sum and
/// fold [`morps_core::kernels::par_ranges`] / [`fold_top_par`] cut, on an eight-thread pool and
/// tables past the cut ([`morps_core::mle::par_cut`]), against the plain loop:
/// dense and split zeroizers, a live prefix over and under its half, a
/// sparse table, and an odd-length range at the end.
#[cfg(test)]
mod par_tests {
    use super::*;
    use crate::matrix::table::pair_dense;
    use morps_core::mle::PAR_CHUNK;
    use morps_core::testing::SplitMix;

    fn table(s: &mut SplitMix, n: usize) -> Vec<F128> {
        (0..n).map(|_| s.f128()).collect()
    }

    #[test]
    fn the_cut_kernels_are_the_serial_loops() {
        rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap().install(cut_kernels);
    }

    fn cut_kernels() {
        let mut s = SplitMix(0x9A2_F01D);
        let nu = 17;
        let (n, h) = (1usize << nu, 1usize << (nu - 1));
        let under = h / 2 + 3 * PAR_CHUNK + 5;
        assert!(morps_core::mle::par_cut(h) && morps_core::mle::par_cut(under), "the test must reach the tasks");
        let t = table(&mut s, n);
        let w = table(&mut s, n);
        let point: Vec<F128> = (0..nu - 1).map(|_| s.f128()).collect();
        let (dense, split) = (Zeroizer::dense(&point), Zeroizer::split(&point));
        let e = eq_table(&point);
        let serial = (0..h).fold(F128::ZERO, |f, j| f + e[j] * (t[j] + t[h + j]));
        assert_eq!(zeroized_scalar(&t, &dense), serial, "dense zeroizer");
        assert_eq!(zeroized_scalar(&t, &split), serial, "split zeroizer");

        // A live prefix: past the half, and under it at an odd length.
        for live in [h + 3 * PAR_CHUNK + 7, under] {
            let mut p = t.clone();
            p[live..].fill(F128::ZERO);
            let want = (0..h).fold(F128::ZERO, |f, j| f + e[j] * (p[j] + p[h + j]));
            let lt = LiveTable::from_prefix(nu, p[..live].to_vec());
            assert_eq!(lt.round_scalar(&dense), want, "live {live}, dense");
            assert_eq!(lt.round_scalar(&split), want, "live {live}, split");
            let want = (0..h).fold((F128::ZERO, F128::ZERO), |a, x| (a.0 + w[x] * p[x], a.1 + (w[x] + w[x + h]) * (p[x] + p[x + h])));
            assert_eq!(lt.pair(&w), want, "live {live}, pair");
            assert_eq!(pair_dense(&w, &p), want, "pair_dense {live}");
            let mut folded = lt.clone();
            folded.fold_top(e[1]);
            let mut dense_p = p.clone();
            fold_top(&mut dense_p, e[1]);
            let stored = folded.live().len();
            assert_eq!(folded.live(), &dense_p[..stored], "live {live}, fold");
            assert!(dense_p[stored..].iter().all(|x| x.is_zero()), "live {live}, fold tail");
        }

        // A sparse table: every third entry.
        let entries: Vec<(u64, F128)> = (0..n).step_by(3).map(|x| (x as u64, t[x])).collect();
        let sp = FoldTable::sparse(nu, entries);
        let mut d = vec![F128::ZERO; n];
        for x in (0..n).step_by(3) {
            d[x] = t[x];
        }
        assert_eq!(sp.round_scalar(&split), zeroized_scalar(&d, &dense), "sparse scalar");
        assert_eq!(sp.pair(&w), FoldTable::Dense(d.clone()).pair(&w), "sparse pair");

        // The fold.
        let mut a = t.clone();
        let mut b = t.clone();
        fold_top_par(&mut a, e[3]);
        fold_top(&mut b, e[3]);
        assert_eq!(a, b, "fold_top_par");
    }
}
