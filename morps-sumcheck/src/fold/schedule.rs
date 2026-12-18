//! Several folds on one round schedule.

use super::*;
use morps_field::ZipEq;

/// Several folds on one round schedule (`docs/recursion.md` §5, which has
/// the soundness argument): every fold keeps its own claims, streams, round
/// messages and terminals; only the challenge each round is shared. Round
/// `t` sends the messages of every fold live at `t`, in the folds' order,
/// then squeezes one challenge, which each binds as its own round's.
///
/// Streams whose claims share their points go as one
/// ([`Schedule::grouped`]), and a fold with such a stream ends with the
/// schedule: those folds bind joint coordinate `v` in one round,
/// `len − 1 − v`, and land on the longest's low coordinates. The other folds
/// are placed after them, longest first, each at the offset that adds the
/// fewest blocks ([`round_blocks`]), the latest such. The placement is a
/// function of the folds' shapes and groups, computed by both sides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// Each fold's place, in the folds' order.
    folds: Vec<Placed>,
    /// The schedule's rounds: the longest fold's.
    len: usize,
    /// The stream groups ([`Self::grouped`]).
    groups: Vec<StreamGroup>,
    /// The batch weights' squeezed coordinates, every fold's clear batch's
    /// and the groups' ([`tensor_weights`]).
    coords: usize,
}

/// Committed streams of a schedule sent as one ([`Schedule::grouped`]):
/// each a `(fold, stream)`.
pub type StreamGroup = Vec<(usize, usize)>;

/// One fold's place on a [`Schedule`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Placed {
    /// Its first round.
    start: usize,
    /// Its rounds.
    rounds: usize,
    /// The scalars it sends a round.
    scalars: usize,
}

impl Schedule {
    /// The schedule of `stmts`, placed as the type's header says.
    pub fn of(stmts: &[&FoldStatement]) -> Self {
        Self::grouped(stmts, Vec::new())
    }

    /// The schedule of `stmts` with each of `groups` sent as one stream
    /// (`docs/recursion.md` §5): a group is committed streams, each a
    /// `(fold, stream)`, whose claims agree on every joint coordinate
    /// ([`MatPoint::betas`]) the shorter has. Its folds end with the
    /// schedule and so bind coordinate `v` in one round, where its members
    /// share the zeroizer; the group sends one
    /// scalar a round, its members' under weights squeezed before the
    /// rounds, and lands on its members' terminals under them. Which
    /// streams agree is the caller's shape: the verifier's step reads one
    /// member's zeroizer for all.
    pub fn grouped(stmts: &[&FoldStatement], groups: Vec<StreamGroup>) -> Self {
        let len = stmts.iter().map(|s| s.nu_tot()).max().unwrap_or(0);
        let grouped = |j: usize| groups.iter().flatten().filter(|m| m.0 == j).count();
        let mut load = vec![0usize; len];
        (0..len).for_each(|t| load[t] = groups.iter().filter(|g| g.iter().any(|&(j, _)| t >= len - stmts[j].nu_tot())).count());
        let mut folds = vec![Placed::default(); stmts.len()];
        // The grouped folds end with the schedule; then the others, longest
        // first, the heavier of two as long (a stable sort, so the folds'
        // order breaks what is left), each at the offset that adds the
        // fewest blocks, the latest such.
        let mut order: Vec<usize> = (0..stmts.len()).collect();
        order.sort_by_key(|&j| std::cmp::Reverse((grouped(j) > 0, stmts[j].nu_tot(), stmts[j].scalars_per_round())));
        for j in order {
            let (n, s) = (stmts[j].nu_tot(), stmts[j].scalars_per_round() - grouped(j));
            let cost = |at: usize| (at..at + n).map(|t| round_blocks(load[t] + s) - round_blocks(load[t])).sum::<usize>();
            // `min_by_key` keeps the first of equals, and the offsets run
            // from the latest down.
            let at = if grouped(j) > 0 { len - n } else { (0..=len - n).rev().min_by_key(|&at| cost(at)).expect("an offset: no fold outruns the longest") };
            load[at..at + n].iter_mut().for_each(|x| *x += s);
            folds[j] = Placed { start: at, rounds: n, scalars: s };
        }
        let coords = stmts.iter().map(|s| log2_ceil(s.n_batched())).sum::<usize>() + log2_ceil(groups.iter().map(Vec::len).sum());
        Self { folds, len, groups, coords }
    }

    /// Its rounds.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it has no rounds.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Fold `j`'s first round.
    pub fn start(&self, j: usize) -> usize {
        self.folds[j].start
    }

    /// Fold `j`'s rounds, its own `ν_rows + ν_cols`.
    pub fn rounds(&self, j: usize) -> usize {
        self.folds[j].rounds
    }

    /// Whether fold `j` sends in round `t`.
    fn live(&self, j: usize, t: usize) -> bool {
        let f = self.folds[j];
        (f.start..f.start + f.rounds).contains(&t)
    }

    /// The scalars round `t` carries, every live fold's.
    pub fn round_scalars(&self, t: usize) -> usize {
        (0..self.folds.len()).filter(|&j| self.live(j, t)).map(|j| self.folds[j].scalars).sum::<usize>()
            + self.groups.iter().filter(|g| self.group_live(g, t)).count()
    }

    /// Whether a member of `g` sends in round `t`.
    fn group_live(&self, g: &[(usize, usize)], t: usize) -> bool {
        g.iter().any(|&(j, _)| self.live(j, t))
    }

    /// Fold `j`'s grouped streams.
    fn muted(&self, j: usize) -> Vec<usize> {
        self.groups.iter().flatten().filter(|m| m.0 == j).map(|m| m.1).collect()
    }

    /// The scalars on the wire, every fold's.
    pub fn scalars(&self) -> usize {
        (0..self.len).map(|t| self.round_scalars(t)).sum()
    }

    /// The transcript blocks its rounds absorb ([`round_blocks`]), and the
    /// squeeze blocks of its batch weights: after a round's challenge the
    /// first coordinate reads that digest's second half, and every two after
    /// it a block (`docs/hash-function.md` §5.1).
    pub fn blocks(&self) -> usize {
        (0..self.len).map(|t| round_blocks(self.round_scalars(t))).sum::<usize>() + self.coords / 2
    }

    /// Where fold `j`'s scalar `k` of its own round `i` sits on the wire:
    /// rounds in order, within a round the live folds in order, each its
    /// scalars in order.
    pub fn index(&self, j: usize, i: usize, k: usize) -> usize {
        let f = self.folds[j];
        assert!(i < f.rounds && k < f.scalars, "fold {j} has no scalar {k} in its round {i}");
        let t = f.start + i;
        let before: usize = (0..t).map(|u| self.round_scalars(u)).sum();
        let beside: usize = (0..j).filter(|&l| self.live(l, t)).map(|l| self.folds[l].scalars).sum();
        before + beside + k
    }

    /// The stream groups.
    pub fn groups(&self) -> &[StreamGroup] {
        &self.groups
    }

    /// The rounds group `g` sends in: from its longest member's first.
    pub fn group_rounds(&self, g: usize) -> std::ops::Range<usize> {
        self.groups[g].iter().map(|&(j, _)| self.start(j)).min().unwrap_or(self.len)..self.len
    }

    /// Where group `g`'s scalar of schedule round `t` sits on the wire: after
    /// the round's folds' own, the live groups in order.
    pub fn group_index(&self, g: usize, t: usize) -> usize {
        assert!(self.group_rounds(g).contains(&t), "group {g} sends nothing in round {t}");
        let before: usize = (0..t).map(|u| self.round_scalars(u)).sum();
        let own: usize = (0..self.folds.len()).filter(|&j| self.live(j, t)).map(|j| self.folds[j].scalars).sum();
        before + own + (0..g).filter(|&h| self.group_live(&self.groups[h], t)).count()
    }

    /// The rounds, prover side: every fold's batching weights, in the folds'
    /// order, then the rounds; each fold's state is built at its first round
    /// and finished at its last.
    #[must_use = "the folds' outgoing claims: hand them on"]
    fn prove<K: Sink>(&self, jobs: &[FoldJob<'_, '_>], sink: &mut K) -> Vec<FoldOutput> {
        let lams: Vec<Vec<F128>> = jobs.iter().map(|j| batch_weights(j.stmt.n_batched(), sink)).collect();
        // One point for every group's weights.
        let mut all = batch_weights(self.groups.iter().map(Vec::len).sum(), sink).into_iter();
        let gw: Vec<Vec<F128>> = self.groups.iter().map(|g| all.by_ref().take(g.len()).collect()).collect();
        let mut runs: Vec<Option<RoundsProver>> = jobs.iter().map(|_| None).collect();
        let mut outs: Vec<Option<FoldOutput>> = jobs.iter().map(|_| None).collect();
        let start = |j: usize, lam: &[F128]| {
            let mut run = RoundsProver::new(&jobs[j], lam);
            run.muted = self.muted(j);
            run
        };
        let land = |run: RoundsProver| {
            let (terminals, (rho_rows, rho_cols)) = run.finish();
            FoldOutput { rho_rows, rho_cols, terminals }
        };
        for t in 0..self.len {
            for j in (0..jobs.len()).filter(|&j| self.start(j) == t && self.folds[j].rounds > 0) {
                morps_core::probe::mark(FOLD_START[j.min(FOLD_START.len() - 1)]);
                runs[j] = Some(start(j, &lams[j]));
            }
            morps_core::probe::mark("fold.round");
            for j in (0..jobs.len()).filter(|&j| self.live(j, t)) {
                runs[j].as_mut().expect("a live fold has started").send(sink);
            }
            for (g, w) in self.groups.iter().zip_eq(&gw) {
                let live: Vec<(usize, usize, F128)> = g.iter().zip_eq(w).filter(|(m, _)| self.live(m.0, t)).map(|(&(j, k), &w)| (j, k, w)).collect();
                if live.is_empty() {
                    continue;
                }
                let f = live.iter().fold(F128::ZERO, |a, &(j, k, w)| a + w * runs[j].as_ref().expect("a live fold has started").scalar(k));
                sink.message(FoldScalar::new([f]));
            }
            let alpha = Challenge::new(sink.challenge());
            for j in (0..jobs.len()).filter(|&j| self.live(j, t)) {
                runs[j].as_mut().expect("a live fold has started").bind(&alpha);
                if t + 1 == self.start(j) + self.folds[j].rounds {
                    outs[j] = Some(land(runs[j].take().expect("a live fold has started")));
                }
            }
        }
        // A fold of no rounds lands where it starts.
        (0..jobs.len())
            .map(|j| match outs[j].take() {
                Some(o) => o,
                None => land(start(j, &lams[j])),
            })
            .collect()
    }

    /// The rounds, verifier side: [`Self::prove`]'s mirror, then each fold's
    /// terminals ([`land`]).
    fn check<S: Source>(&self, jobs: &[CheckJob<'_, S::Val>], src: &mut S) -> Result<Vec<FoldOutput<S::Val>>, VerifyError> {
        let weights: Vec<Vec<S::Val>> = jobs.iter().map(|j| check_weights(j.stmt, src)).collect();
        let members: usize = self.groups.iter().map(Vec::len).sum();
        let mut all = tensor_weights(&src.challenges(log2_ceil(members)), members).into_iter();
        let gw: Vec<Vec<S::Val>> = self.groups.iter().map(|g| all.by_ref().take(g.len()).collect()).collect();
        let mut runs: Vec<RoundsCheck<'_, S::Val>> = jobs.iter().zip_eq(weights).map(|(j, w)| RoundsCheck::new(j.stmt, j.claims, w)).collect();
        for (j, run) in runs.iter_mut().enumerate() {
            run.muted = self.muted(j);
        }
        // Each group's running value: a member's weighted claim joins at
        // its fold's first round.
        let mut gs: Vec<S::Val> = self.groups.iter().map(|_| S::Val::zero()).collect();
        for t in 0..self.len {
            for j in (0..jobs.len()).filter(|&j| self.live(j, t)) {
                runs[j].read(src)?;
            }
            let mut gm: Vec<Option<S::Val>> = Vec::with_capacity(self.groups.len());
            for (gi, g) in self.groups.iter().enumerate() {
                for (m, &(j, k)) in g.iter().enumerate() {
                    if self.start(j) == t {
                        gs[gi] = gs[gi].add(&gw[gi][m].mul(&jobs[j].claims[k].value));
                    }
                }
                gm.push(if self.group_live(g, t) { Some(src.scalar::<FoldScalar>()?) } else { None });
            }
            let alpha = src.challenge();
            for (gi, g) in self.groups.iter().enumerate() {
                let Some(f) = &gm[gi] else { continue };
                let &(j, k) = g.iter().find(|m| self.live(m.0, t)).expect("a live group has a live member");
                let beta = &jobs[j].claims[k].at.betas()[self.len - 1 - t];
                gs[gi] = rider_step(&gs[gi], &alpha, beta, f);
            }
            for j in (0..jobs.len()).filter(|&j| self.live(j, t)) {
                runs[j].bind(&alpha);
            }
        }
        let outs: Vec<FoldOutput<S::Val>> = runs
            .into_iter()
            .zip_eq(jobs)
            .map(|(run, job)| {
                let muted = run.muted.clone();
                land(src, job, run.finish(), &muted)
            })
            .collect::<Result<_, _>>()?;
        // Each group lands on its members' terminals under its weights.
        for ((g, w), sigma) in self.groups.iter().zip_eq(&gw).zip_eq(gs) {
            let mut want = S::Val::zero();
            for (&(j, k), w) in g.iter().zip_eq(w) {
                want = want.add(&w.mul(&outs[j].terminals[jobs[j].stmt.matrix_of[k]]));
            }
            src.emit(sigma.add(&want));
        }
        Ok(outs)
    }
}

/// The phase marks ([`morps_core::probe`]) a schedule's prover opens as it
/// starts fold `j`'s state, the last standing for every fold past it.
const FOLD_START: [&str; 8] = ["fold.start.0", "fold.start.1", "fold.start.2", "fold.start.3", "fold.start.4", "fold.start.5", "fold.start.6", "fold.start.7+"];

/// The transcript blocks a round of `k` single-element messages absorbs
/// before its challenge: `⌈k/6⌉`, one step a block's payload slots past
/// the accumulator's two ([`morps_hash::SLOTS`] less
/// [`morps_hash::CHAIN_SLOTS`], `docs/hash-function.md` §3–§4); the
/// run's close always fits the last (`docs/hash-function.md` §4, rule 4).
pub fn round_blocks(k: usize) -> usize {
    k.div_ceil(morps_hash::SLOTS - morps_hash::CHAIN_SLOTS)
}

/// One fold of a schedule, prover side, as [`prove`] takes it.
pub struct FoldJob<'a, 'm> {
    /// The fold's statement.
    pub stmt: &'a FoldStatement,
    /// Its matrices, one terminal each.
    pub matrices: &'a [&'m dyn FoldMatrixProver],
    /// Its claims, routed by the statement.
    pub claims: &'a [MatClaim],
}

/// One fold of a schedule, verifier side, as [`check`] takes it.
pub struct CheckJob<'a, V> {
    /// The fold's statement.
    pub stmt: &'a FoldStatement,
    /// Its claims, lifted into the domain.
    pub claims: &'a [MatClaim<V>],
    /// One leaf a matrix: its terminal.
    pub leaves: &'a [&'a dyn Leaf],
}

/// Whether a fold's claims, and its `n_matrices` matrices or leaves, are its
/// statement's: the one validation of a fold, run once by each side.
pub(super) fn shape<V>(stmt: &FoldStatement, n_matrices: usize, claims: &[MatClaim<V>]) -> Result<(), String> {
    if !stmt.well_formed()
        || (stmt.clear == PublicStream::Stripped && claims[stmt.n_committed..].iter().any(|c| !c.is_tensor()))
        || n_matrices != stmt.n_matrices
        || claims.len() != stmt.n_claims()
        || claims.iter().zip_eq(&stmt.matrix_of).any(|(c, &m)| m >= stmt.n_matrices || c.at.dims() != stmt.dims)
    {
        return Err("shape".into());
    }
    Ok(())
}

/// Whether `groups` are groups of `stmts`' folds: every member a
/// committed stream of a fold with rounds, in one group, and no group of
/// one.
fn groups_fit(stmts: &[&FoldStatement], groups: &[StreamGroup]) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    groups.iter().all(|g| g.len() > 1 && g.iter().all(|&(j, k)| stmts.get(j).is_some_and(|s| k < s.n_committed && s.nu_tot() > 0) && seen.insert((j, k))))
}

/// Folds on one round schedule, prover side ([`Schedule`]): one phase over
/// [`FOLD_SHAPE`]. Returns each fold's output in the folds' order. Absorbs
/// nothing beyond the wire.
#[must_use = "the folds' outgoing claims: hand them on"]
pub fn prove_scheduled<S: Sinks>(jobs: &[FoldJob<'_, '_>], ch: &mut Prover<S>) -> Vec<FoldOutput> {
    prove_grouped(jobs, Vec::new(), ch)
}

/// [`prove_scheduled`] with stream groups ([`Schedule::grouped`]).
#[must_use = "the folds' outgoing claims: hand them on"]
pub fn prove_grouped<S: Sinks>(jobs: &[FoldJob<'_, '_>], groups: Vec<StreamGroup>, ch: &mut Prover<S>) -> Vec<FoldOutput> {
    for (j, job) in jobs.iter().enumerate() {
        let (stmt, matrices) = (job.stmt, job.matrices);
        if let Err(e) = shape(stmt, matrices.len(), job.claims) {
            panic!("fold {j}: {e}");
        }
        assert!(
            matrices.iter().all(|m| (m.nu_rows(), m.nu_cols()) == stmt.dims),
            "one fold: all its matrices share its dims (folds of other dims share a `Schedule`)"
        );
    }
    let stmts: Vec<&FoldStatement> = jobs.iter().map(|j| j.stmt).collect();
    assert!(groups_fit(&stmts, &groups), "the folds' stream groups are committed streams of theirs, each in one group");
    for g in &groups {
        // The longest member's point holds every other's.
        let point = |&(j, k): &(usize, usize)| jobs[j].claims[k].at.betas();
        let lead = g.iter().map(point).max_by_key(|p| p.len()).expect("a group has members");
        assert!(g.iter().all(|m| lead[..point(m).len()] == *point(m)), "a stream group's claims share their points");
    }
    let sched = Schedule::grouped(&stmts, groups);
    ch.run_phase(FOLD_SHAPE, sched.scalars(), |k| sched.prove(jobs, k))
}

/// **Folds on one round schedule, in any domain**: [`prove_scheduled`]'s
/// verifier — each fold's claims' chains, its terminals as leaf outputs
/// and its relations emitted as [`check`] emits them, refused at `label`,
/// the caller's name for these folds. Returns each fold's output, in the
/// folds' order.
///
/// # Errors
///
/// If a fold's claims or leaves are not its statement's, the stream is
/// too short for the schedule, or the domain refuses.
pub fn check_scheduled<D: Domain>(label: &'static str, jobs: &[CheckJob<'_, D::Val>], v: &mut Verifier<D>) -> Result<Vec<FoldOutput<D::Val>>, VerifyError> {
    check_grouped(label, jobs, Vec::new(), v)
}

/// [`check_scheduled`] with stream groups ([`Schedule::grouped`]).
///
/// # Errors
///
/// As [`check_scheduled`].
pub fn check_grouped<D: Domain>(
    label: &'static str,
    jobs: &[CheckJob<'_, D::Val>],
    groups: Vec<StreamGroup>,
    v: &mut Verifier<D>,
) -> Result<Vec<FoldOutput<D::Val>>, VerifyError> {
    for (j, job) in jobs.iter().enumerate() {
        shape(job.stmt, job.leaves.len(), job.claims).map_err(|e| format!("fold {j}: {e}"))?;
    }
    if !groups_fit(&jobs.iter().map(|j| j.stmt).collect::<Vec<_>>(), &groups) {
        return Err("the folds' stream groups are not committed streams of theirs, each in one group".into());
    }
    run_checks(label, jobs, groups, v)
}

/// [`check_scheduled`] past its validation.
pub(super) fn run_checks<D: Domain>(
    label: &'static str,
    jobs: &[CheckJob<'_, D::Val>],
    groups: Vec<StreamGroup>,
    v: &mut Verifier<D>,
) -> Result<Vec<FoldOutput<D::Val>>, VerifyError> {
    let sched = Schedule::grouped(&jobs.iter().map(|j| j.stmt).collect::<Vec<_>>(), groups);
    v.run_phase(FOLD_SHAPE, sched.scalars(), |src| sched.check(jobs, src)).map_err(morps_core::error::at(label))
}

/// A fold's landing: its matrices' leaves at the landing point, and each
/// committed claim's `σ_k + t = 0` and the batch's one relation emitted.
fn land<S: Source>(src: &mut S, job: &CheckJob<'_, S::Val>, run: FoldRun<S::Val>, muted: &[usize]) -> Result<FoldOutput<S::Val>, VerifyError> {
    let (stmt, claims) = (job.stmt, job.claims);
    let nu_c = stmt.dims.1;
    let FoldRun { finals, weights, mut point } = run;
    // The terminals: each matrix's leaf at the landing point, rows
    // then columns (the joint point is columns then rows).
    let (cols, rows) = point.split_at(nu_c);
    let at: Vec<S::Val> = rows.iter().chain(cols).cloned().collect();
    let terminals: Vec<S::Val> = job.leaves.iter().map(|t| morps_core::sym::one_output(src.leaf(*t, &at)?, t.id())).collect::<Result<_, _>>()?;
    let n_c = stmt.n_streams();
    for (k, sigma) in finals[..n_c].iter().enumerate().filter(|(k, _)| !muted.contains(k)) {
        // σ_k + t vanishes (char 2): the merge — every stream's claim lands
        // on its matrix's one terminal.
        src.emit(sigma.add(&terminals[stmt.matrix_of[k]]));
    }
    if !weights.is_empty() {
        // One relation for the whole batch: the batched chain lands on
        // Σ_j eq(μ, j) · w̃_j(ρ) · terminal_j, w̃_j(ρ) the claim's weight
        // extension at the landing point, evaluated here (the closing check,
        // `docs/matrix-folding.md` §3).
        let mut want = S::Val::zero();
        // One eq table per table block, shared by every term reading it.
        let mut blocks: BTreeMap<(usize, usize), Vec<S::Val>> = BTreeMap::new();
        let mut origins: BTreeMap<(usize, usize), S::Val> = BTreeMap::new();
        for (j, l) in weights.iter().enumerate() {
            let cl = &claims[n_c + j];
            let (cols, rows) = point.split_at(nu_c);
            let (col_betas, row_betas) = cl.at.betas().split_at(nu_c);
            let row_eq = morps_core::mle::eq_points(row_betas, rows);
            let col_point = TermPoint::At(col_betas.to_vec());
            let mut w = term_extension(&col_point, cl.weight.table(), cols, &mut blocks, &mut origins);
            for t in &cl.extra {
                w = w.add(&t.scale.mul(&term_extension(&t.point, t.weight.table(), cols, &mut blocks, &mut origins)));
            }
            want = want.add(&l.mul(&row_eq).mul(&w).mul(&terminals[stmt.matrix_of[n_c + j]]));
        }
        src.emit(finals[n_c].add(&want));
    }
    // The joint point is columns then rows (`MatPoint::betas`).
    let rho_rows = point.split_off(nu_c);
    Ok(FoldOutput { rho_rows, rho_cols: point, terminals })
}

#[cfg(test)]
mod schedule_tests {
    use super::*;
    use crate::accumulate::MatrixMleLeaf;
    use crate::matrix::{BitColumn, DenseMatrix};
    use morps_core::sym::{Native, Plain};
    use morps_core::testing::SplitMix;
    use morps_core::wire::ProofReader;

    const LABEL: &[u8] = b"morps-fold-schedule";

    fn claim(s: &mut SplitMix, m: &DenseMatrix) -> MatClaim {
        let (row_point, col_point) = (s.point(m.nu_rows), s.point(m.nu_cols));
        let value = m.mle(&row_point, &col_point);
        MatClaim::tensor(MatPoint::new(&row_point, &col_point), value)
    }

    fn stmt(m: &DenseMatrix, n: usize, n_committed: usize) -> FoldStatement {
        FoldStatement::one_matrix((m.nu_rows, m.nu_cols), n_committed, n, PublicStream::Batched)
    }

    /// A statement of `rounds` rounds sending `per_round` scalars, for the
    /// placement alone.
    fn shape(rounds: usize, n_committed: usize, n: usize) -> FoldStatement {
        FoldStatement::one_matrix((rounds, 0), n_committed, n, PublicStream::Batched)
    }

    /// A one-column `F₂` table held as bits ([`BitColumn`]) folds as the same
    /// table held as `F128`: the same scalars, point and terminal, committed
    /// claims alone and beside a clear one.
    #[test]
    fn a_bit_column_folds_as_its_dense_table() {
        let mut s = SplitMix(0xB17C_0111);
        for nu in [3usize, 6, 9] {
            let mut words: Vec<u64> = (0..(1usize << nu).div_ceil(64)).map(|_| s.word()).collect();
            if nu < 6 {
                words[0] &= (1u64 << (1 << nu)) - 1;
            }
            let raw = morps_core::bits::Bits::from_words(words, 1 << nu);
            let entries = (0..1usize << nu).map(|r| if raw.get(r) { F128::ONE } else { F128::ZERO });
            let dense = DenseMatrix { nu_rows: nu, nu_cols: 0, entries: entries.collect() };
            let bits = BitColumn::new(raw);
            let claims: Vec<MatClaim> = (0..3).map(|_| claim(&mut s, &dense)).collect();
            for n_committed in [3, 2] {
                let st = stmt(&dense, 3, n_committed);
                let run = |m: &dyn FoldMatrixProver| {
                    let mats = [m];
                    let mut p = Prover::new(LABEL, Plain);
                    let outs = prove_scheduled(&[FoldJob { stmt: &st, matrices: &mats, claims: &claims }], &mut p);
                    (outs[0].rho_rows.clone(), outs[0].terminals.clone(), p.log().to_vec())
                };
                assert_eq!(run(&bits), run(&dense), "ν = {nu}, {n_committed} committed");
            }
        }
    }

    /// A matrix whose phase-one table is held whole: the dense path a
    /// [`LiveTable`]'s prefix is pinned against.
    struct Untrimmed<'m>(&'m dyn FoldMatrixProver);

    impl FoldMatrixProver for Untrimmed<'_> {
        fn nu_rows(&self) -> usize {
            self.0.nu_rows()
        }
        fn nu_cols(&self) -> usize {
            self.0.nu_cols()
        }
        fn apply(&self, w: &[F128]) -> Vec<F128> {
            self.0.apply(w)
        }
        fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
            self.0.apply_transpose(w)
        }
        fn apply_eq_live(&self, col: &[F128]) -> LiveTable {
            LiveTable::from_prefix(self.0.nu_rows(), self.0.apply_eq(col))
        }
    }

    /// A table's live prefix ([`LiveTable`]) folds as the whole table: a column
    /// of bits ([`BitColumn::apply_eq_live`]) and a matrix whose top rows are
    /// zero (the default trim), each against the same matrix held whole
    /// (scalars, point, terminals, transcript), committed claims alone and
    /// beside a clear batch. The prefix ends nowhere, at one entry, inside the
    /// first half, a word short of the half, at the half and one past it, one
    /// short of the end and at it, so every round meets each of its three folds
    /// (scaled, partial, whole); `ν = 14` holds the row zeroizer split
    /// ([`DENSE_ZEROIZER_MAX`](super::table::DENSE_ZEROIZER_MAX)).
    #[test]
    fn a_live_prefix_folds_as_its_dense_table() {
        let mut s = SplitMix(0x11FE_7AB1);
        for nu in [7usize, 14] {
            let n = 1usize << nu;
            for live in [0, 1, 37, n / 2 - 64, n / 2, n / 2 + 1, n - 1, n] {
                let random = morps_core::bits::Bits::from_words((0..n / 64).map(|_| s.word()).collect(), n);
                let mut raw = morps_core::bits::Bits::from_fn(n, |r| r < live && random.get(r));
                if live > 0 {
                    raw.set(live - 1);
                }
                let entries = (0..n).map(|r| if raw.get(r) { F128::ONE } else { F128::ZERO });
                let column = DenseMatrix { nu_rows: nu, nu_cols: 0, entries: entries.collect() };
                let bits = BitColumn::new(raw);
                assert_eq!(bits.apply_eq_live(&[]).live().len(), live, "the prefix ends at the last set bit");
                // Two columns, the rows from `live` on zero in both.
                let wide = DenseMatrix { nu_rows: nu, nu_cols: 1, entries: (0..2 * n).map(|i| if i >> 1 < live { s.f128() } else { F128::ZERO }).collect() };
                for (live_m, whole_m) in [(&bits as &dyn FoldMatrixProver, &column), (&wide, &wide)] {
                    let claims: Vec<MatClaim> = (0..3).map(|_| claim(&mut s, whole_m)).collect();
                    for n_committed in [3, 1] {
                        let st = stmt(whole_m, 3, n_committed);
                        let run = |m: &dyn FoldMatrixProver| {
                            let mats = [m];
                            let mut p = Prover::new(LABEL, Plain);
                            let outs = prove_scheduled(&[FoldJob { stmt: &st, matrices: &mats, claims: &claims }], &mut p);
                            (outs[0].rho_rows.clone(), outs[0].terminals.clone(), p.log().to_vec())
                        };
                        let whole = Untrimmed(whole_m);
                        assert_eq!(run(live_m), run(&whole), "ν = {nu}, live {live}, {n_committed} committed");
                    }
                }
            }
        }
    }

    /// Three folds of different dims (one with committed claims and a clear
    /// batch, two committed only; 5, 3 and 4 rounds) on one schedule of 5
    /// rounds, each landing on its own matrix at its own point drawn from the
    /// schedule's challenges. Every moved scalar, every dishonest prover's
    /// lie and a false claim in each fold are refused. One fold alone on a schedule is [`prove`], message for
    /// message.
    #[test]
    fn folds_of_different_dims_share_one_schedule() {
        let mut s = SplitMix(0x5C4E_D01E);
        let mats = [DenseMatrix::random(&mut s, 3, 2), DenseMatrix::random(&mut s, 2, 1), DenseMatrix::random(&mut s, 1, 3)];
        let claims: Vec<Vec<MatClaim>> =
            vec![(0..3).map(|_| claim(&mut s, &mats[0])).collect(), (0..2).map(|_| claim(&mut s, &mats[1])).collect(), vec![claim(&mut s, &mats[2])]];
        let stmts = [stmt(&mats[0], 3, 1), stmt(&mats[1], 2, 2), stmt(&mats[2], 1, 1)];
        let dyns: Vec<[&dyn FoldMatrixProver; 1]> = mats.iter().map(|m| [m as &dyn FoldMatrixProver]).collect();
        let prove_all = |claims: &[Vec<MatClaim>]| {
            let jobs: Vec<FoldJob> = (0..3).map(|j| FoldJob { stmt: &stmts[j], matrices: &dyns[j], claims: &claims[j] }).collect();
            let mut p = Prover::new(LABEL, Plain);
            let outs = prove_scheduled(&jobs, &mut p);
            (outs, p.log().to_vec())
        };
        let leaves: Vec<MatrixMleLeaf> = mats.iter().map(|m| MatrixMleLeaf { matrix: m, digest: [0; 32] }).collect();
        let leaf_refs: Vec<[&dyn Leaf; 1]> = leaves.iter().map(|l| [l as &dyn Leaf]).collect();
        let check_all = |bytes: &[u8], claims: &[Vec<MatClaim>]| {
            let lifted: Vec<Vec<MatClaim<Fixed<F128>>>> = claims.iter().map(|c| public_claims(c, &Native)).collect();
            let jobs: Vec<CheckJob<Fixed<F128>>> = (0..3).map(|j| CheckJob { stmt: &stmts[j], claims: &lifted[j], leaves: &leaf_refs[j] }).collect();
            let mut v = Verifier::new(LABEL, Native, ProofReader::new(bytes));
            let outs = check_scheduled("folds", &jobs, &mut v)?;
            v.finish()?;
            Ok::<_, morps_core::VerifyError>(outs)
        };

        let sched = Schedule::of(&stmts.iter().collect::<Vec<_>>());
        assert_eq!(sched.len(), 5, "as long as the longest fold");
        let (outs, log) = prove_all(&claims);
        assert_eq!(log.len(), 16 * (5 * 3 + 3 * 2 + 4), "every fold's own scalars, and no more");
        assert_eq!(16 * sched.scalars(), log.len());
        let checked: Vec<FoldOutput> = check_all(&log, &claims).expect("the honest schedule").iter().map(|c| c.map(|x| **x)).collect();
        for (j, (o, c)) in outs.iter().zip(&checked).enumerate() {
            assert_eq!(o.terminals, c.terminals, "fold {j}: both sides land at one place");
            assert_eq!((&o.rho_rows, &o.rho_cols), (&c.rho_rows, &c.rho_cols));
            assert_eq!(o.terminals[0], mats[j].mle(&o.rho_rows, &o.rho_cols), "fold {j} lands on its matrix");
        }
        // The shared challenges: the longest fold's point holds them all.
        let longest: Vec<F128> = outs[0].rho_cols.iter().chain(&outs[0].rho_rows).copied().collect();
        for o in &outs[1..] {
            assert!(o.rho_rows.iter().chain(&o.rho_cols).all(|x| longest.contains(x)), "a challenge of its own");
        }
        // Every scalar of the schedule moved, and a dishonest prover lying at
        // each ([`morps_core::testing::tamper`]).
        {
            use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
            let (log, rec) = record(|| prove_all(&claims).1);
            let check = |b: &[u8]| check_all(b, &claims).map(drop);
            sweep("scheduled folds wire", &log, &Cells::sent(&rec, 0), Plan::Full, check).assert_sound();
            lie_sweep("scheduled folds lies", Plan::Full, &[], || prove_all(&claims).1, |b: &Vec<u8>| check(b)).assert_sound();
        }
        for j in 0..stmts.len() {
            let mut lie = claims.clone();
            lie[j][0].value += F128::ONE;
            assert!(matches!(check_all(&log, &lie), Err(morps_core::VerifyError::Reject { at: "folds", .. })), "fold {j}: a claim moved");
        }
        // One fold alone: the schedule is its own rounds.
        let mut p = Prover::new(LABEL, Plain);
        let _ = prove(&stmts[0], &dyns[0], &claims[0], &mut p);
        let mut q = Prover::new(LABEL, Plain);
        let _ = prove_scheduled(&[FoldJob { stmt: &stmts[0], matrices: &dyns[0], claims: &claims[0] }], &mut q);
        assert_eq!(p.log(), q.log());
    }

    /// The placement at the fixed point's shapes
    /// (`docs/recursion.md` §5): `W`'s fold, 39 rounds of two
    /// committed streams; Encode's, 25 rounds of one committed stream and the
    /// clear batch; four contractions of 18, 17, 9 and 6 rounds, two committed
    /// streams each. Six scalars fit a round's step ([`round_blocks`]): the
    /// 253 scalars take 49 blocks over the 39 rounds, against 63
    /// suffix-aligned and 114 with the folds run apart.
    #[test]
    fn the_fixed_points_folds_are_placed_by_their_blocks() {
        let stmts = [shape(25, 1, 3), shape(39, 2, 2), shape(9, 2, 2), shape(6, 2, 2), shape(17, 2, 2), shape(18, 2, 2)];
        let sched = Schedule::of(&stmts.iter().collect::<Vec<_>>());
        assert_eq!(sched.len(), 39);
        assert_eq!(sched.scalars(), 25 * 3 + 39 * 2 + 2 * (9 + 6 + 17 + 18));
        assert_eq!(sched.blocks(), 49);
        assert_eq!(sched.start(1), 0, "the longest fold starts the schedule");
        assert_eq!(sched.start(0), 39 - 25, "Encode ends with it");
        let apart: usize = stmts.iter().map(|s| s.nu_tot() * round_blocks(s.scalars_per_round())).sum();
        assert_eq!(apart, 25 + 39 + 50, "the folds run apart");
        let mut suffix = [2usize; 39];
        for s in stmts.iter().filter(|s| s.nu_tot() < 39) {
            suffix[39 - s.nu_tot()..].iter_mut().for_each(|k| *k += s.scalars_per_round());
        }
        assert_eq!(suffix.iter().map(|&k| round_blocks(k)).sum::<usize>(), 63, "suffix-aligned");
        assert_eq!((round_blocks(0), round_blocks(6), round_blocks(7), round_blocks(12)), (0, 1, 2, 2));
    }

    /// Two folds of different dims whose first claims share a point, the
    /// shorter's the longer's low coordinates, sent as one stream
    /// ([`Schedule::grouped`]): 13 scalars against 16, each fold landing on
    /// its own matrix. Every moved scalar, every lie and a false claim in
    /// either fold, grouped or not, are refused; a group of claims at two
    /// points is refused by the prover.
    #[test]
    fn streams_at_one_point_go_as_one() {
        let mut s = SplitMix(0x6E0C_9ED5);
        let mats = [DenseMatrix::random(&mut s, 3, 2), DenseMatrix::random(&mut s, 2, 1)];
        let shared = s.point(5);
        let at = |m: &DenseMatrix| MatPoint::new(&shared[m.nu_cols..m.nu_cols + m.nu_rows], &shared[..m.nu_cols]);
        let on = |m: &DenseMatrix, p: MatPoint<F128>| MatClaim::tensor(p.clone(), m.mle(p.rows(), p.cols()));
        let claims: Vec<Vec<MatClaim>> = mats.iter().map(|m| vec![on(m, at(m)), claim(&mut s, m)]).collect();
        let stmts = [stmt(&mats[0], 2, 2), stmt(&mats[1], 2, 2)];
        let groups = || vec![vec![(0, 0), (1, 0)]];
        let dyns: Vec<[&dyn FoldMatrixProver; 1]> = mats.iter().map(|m| [m as &dyn FoldMatrixProver]).collect();
        let prove_all = |claims: &[Vec<MatClaim>]| {
            let jobs: Vec<FoldJob> = (0..2).map(|j| FoldJob { stmt: &stmts[j], matrices: &dyns[j], claims: &claims[j] }).collect();
            let mut p = Prover::new(LABEL, Plain);
            let outs = prove_grouped(&jobs, groups(), &mut p);
            (outs, p.log().to_vec())
        };
        let leaves: Vec<MatrixMleLeaf> = mats.iter().map(|m| MatrixMleLeaf { matrix: m, digest: [0; 32] }).collect();
        let leaf_refs: Vec<[&dyn Leaf; 1]> = leaves.iter().map(|l| [l as &dyn Leaf]).collect();
        let check_all = |bytes: &[u8], claims: &[Vec<MatClaim>]| {
            let lifted: Vec<Vec<MatClaim<Fixed<F128>>>> = claims.iter().map(|c| public_claims(c, &Native)).collect();
            let jobs: Vec<CheckJob<Fixed<F128>>> = (0..2).map(|j| CheckJob { stmt: &stmts[j], claims: &lifted[j], leaves: &leaf_refs[j] }).collect();
            let mut v = Verifier::new(LABEL, Native, ProofReader::new(bytes));
            let outs = check_grouped("folds", &jobs, groups(), &mut v)?;
            v.finish()?;
            Ok::<_, morps_core::VerifyError>(outs)
        };
        let (outs, log) = prove_all(&claims);
        assert_eq!(log.len(), 16 * (5 + 3 + 5), "each fold's own stream and the group's");
        let checked = check_all(&log, &claims).expect("the honest schedule");
        for (j, (o, c)) in outs.iter().zip(&checked).enumerate() {
            assert_eq!(o.terminals[0], *c.terminals[0], "fold {j}: both sides land at one place");
            assert_eq!(o.terminals[0], mats[j].mle(&o.rho_rows, &o.rho_cols), "fold {j} lands on its matrix");
        }
        {
            use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
            let (log, rec) = record(|| prove_all(&claims).1);
            let check = |b: &[u8]| check_all(b, &claims).map(drop);
            sweep("grouped folds wire", &log, &Cells::sent(&rec, 0), Plan::Full, check).assert_sound();
            lie_sweep("grouped folds lies", Plan::Full, &[], || prove_all(&claims).1, |b: &Vec<u8>| check(b)).assert_sound();
        }
        for (j, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut lie = claims.clone();
            lie[j][k].value += F128::ONE;
            assert!(matches!(check_all(&log, &lie), Err(morps_core::VerifyError::Reject { at: "folds", .. })), "fold {j}: claim {k} moved");
        }
        // A group of claims at two points: the prover refuses its shape.
        let mut apart = claims.clone();
        apart[1][0] = claim(&mut s, &mats[1]);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prove_all(&apart))).is_err(), "claims at two points grouped");
    }

    /// The placement at the fixed point's shapes
    /// (`docs/recursion.md` §5): `level.system`'s fold, 28 rounds of two
    /// committed streams, and two contractions of 17 and 16 rounds, two
    /// committed streams each. A
    /// child's accumulator claims, one a fold, go as one stream and its two
    /// contraction calls as another: 73 scalars against 122, a block a
    /// round either way ([`round_blocks`]), and the groups' five weights'
    /// three coordinates one squeeze block more.
    #[test]
    fn the_fixed_points_folds_end_together_and_group() {
        let stmts = [shape(28, 2, 2), shape(16, 2, 2), shape(17, 2, 2)];
        let refs: Vec<&FoldStatement> = stmts.iter().collect();
        let apart = Schedule::of(&refs);
        assert_eq!((apart.len(), apart.scalars()), (28, 2 * (28 + 16 + 17)));
        let sched = Schedule::grouped(&refs, vec![vec![(0, 0), (1, 1), (2, 1)], vec![(1, 0), (2, 0)]]);
        assert_eq!((sched.start(0), sched.start(1), sched.start(2)), (0, 12, 11), "a grouped fold ends with the schedule");
        assert_eq!(sched.scalars(), 28 + 28 + 17, "the system's own stream, the accumulator group, the contraction group");
        assert_eq!((sched.round_scalars(0), sched.round_scalars(11), sched.round_scalars(27)), (2, 3, 3));
        assert_eq!((apart.blocks(), sched.blocks()), (28, 29));
    }
}
