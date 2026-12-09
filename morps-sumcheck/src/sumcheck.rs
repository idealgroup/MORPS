//! The plain-sumcheck engine: a degree-2 product sumcheck
//! `S = Σ_b f(b)·g(b)` with no eq prefix, the level lincheck's stream
//! ([`crate::fold`] is the zerocheck-style sibling)
//! (docs/sumcheck-kernels.md §2).
//!
//! The prover side is [`PairSource`] ([`DensePair`]) driven by
//! [`product_rounds`] (or the testing `prove_rounds`) against a [`Sink`]; each round
//! sends `(c₀, c₂)` as a [`RoundPair`] and `c₁` is recovered from the
//! running claim ([`morps_core::round::sum_round`]). The verifier
//! `run_rounds` (testing) is generic over [`Source`] and returns the final claim
//! `σ_ν = f̃(ρ)·g̃(ρ)` unpublished, for the consumer to check in its own
//! domain.
//!
//! [`Sink`]: morps_core::channel::Sink
//! [`Source`]: morps_core::sym::Source

use morps_core::F128;
use morps_core::channel::{RoundPair, Sink};
use morps_core::kernels::{Summand, round_pass, round_sums};
use morps_core::mle::Bound;
#[cfg(any(test, feature = "testing"))]
use morps_core::{error::StreamError, sym::Source};
use morps_field::ZipEq;
use morps_field::kernels::Acc256;
use rayon::prelude::*;

// ----------------------------------------------------------- sources

/// The prover's view of one stream: a product sum `Σ_b f(b)·g(b)`.
/// [`DensePair`] is the backend the level driver runs;
/// [`crate::stream::StreamPair`] is the streamed backend.
pub trait PairSource {
    /// Variables left unbound: the tables have `2^nu` entries.
    fn nu(&self) -> usize;
    /// This round's `(c₀, c₂)`: with the current variable the table's
    /// top bit (the highest coordinate still unbound) and tables split
    /// lo‖hi, `c₀ = Σ f_lo·g_lo` and `c₂ = Σ (f_lo+f_hi)·(g_lo+g_hi)`.
    fn message(&self) -> [F128; 2];
    /// Bind the current (top) variable to `alpha`.
    fn fold(&mut self, alpha: F128);
    /// After all rounds: `(f̃(ρ), g̃(ρ))`.
    fn terminal(&self) -> (F128, F128);
    /// The second factor's table at the current binding: the witness
    /// side folded over the variables bound so far, one entry per
    /// assignment of the unbound ones.
    fn second(&self) -> &[F128];
}

/// Two dense tables (index bit `k` ↔ coordinate `k`). A fold computes the
/// next round's message in the same pass ([`round_pass`]) and holds it
/// for [`PairSource::message`].
pub struct DensePair {
    /// The first factor's table.
    pub f: Vec<F128>,
    /// The second factor's table.
    pub g: Vec<F128>,
    /// The current round's message, when the fold that opened the round
    /// computed it.
    next: Option<[F128; 2]>,
}

impl DensePair {
    /// Pair two tables of one power-of-two length (asserted).
    pub fn new(f: Vec<F128>, g: Vec<F128>) -> Self {
        assert_eq!(f.len(), g.len());
        assert!(f.len().is_power_of_two());
        Self { f, g, next: None }
    }
    /// The honest claimed sum.
    pub fn sum(&self) -> F128 {
        morps_field::dot(&self.f, &self.g)
    }
}

/// One degree-2 round's `[c₀, c₂]` over matching chunks of two tables
/// split lo‖hi: `c₀ = Σ f₀·g₀`, `c₂ = Σ (f₀+f₁)(g₀+g₁)`, accumulated
/// unreduced ([`Acc256`]) and reduced once. Chunk sums XOR to the serial
/// sum.
pub fn pair_sums(f0: &[F128], f1: &[F128], g0: &[F128], g1: &[F128]) -> [F128; 2] {
    let mut acc = [Acc256::zero(); 2];
    PairTerms.add(0, [f0, g0], [f1, g1], &mut acc);
    acc.map(Acc256::reduce)
}

/// [`pair_sums`]' terms, as a [`Summand`] over the tables `[f, g]`.
struct PairTerms;

impl Summand<2, 2> for PairTerms {
    #[inline]
    fn add(&self, _: usize, [f0, g0]: [&[F128]; 2], [f1, g1]: [&[F128]; 2], acc: &mut [Acc256; 2]) {
        for (((&a0, &a1), &b0), &b1) in f0.iter().zip_eq(f1).zip_eq(g0).zip_eq(g1) {
            acc[0].mac(a0, b0);
            acc[1].mac(a0 + a1, b0 + b1);
        }
    }
}

/// [`pair_sums`] cut into tasks of `PAR_CHUNK` pairs (`par_cut`);
/// equal to the serial sums.
pub fn pair_sums_par(f0: &[F128], f1: &[F128], g0: &[F128], g1: &[F128]) -> [F128; 2] {
    morps_core::kernels::par_ranges(f0.len(), |r| pair_sums(&f0[r.clone()], &f1[r.clone()], &g0[r.clone()], &g1[r]))
}

impl PairSource for DensePair {
    fn nu(&self) -> usize {
        self.f.len().trailing_zeros() as usize
    }
    fn message(&self) -> [F128; 2] {
        if let Some(m) = self.next {
            return m;
        }
        round_sums(self.f.len(), [&self.f, &self.g], &PairTerms)
    }
    fn fold(&mut self, alpha: F128) {
        let m = round_pass(self.f.len(), [&mut self.f, &mut self.g], alpha, &PairTerms);
        self.next = (self.f.len() > 1).then_some(m);
    }
    fn terminal(&self) -> (F128, F128) {
        debug_assert_eq!(self.f.len(), 1);
        (self.f[0], self.g[0])
    }
    fn second(&self) -> &[F128] {
        &self.g
    }
}

// ------------------------------------------------------------ cores

/// One round's `[c₀, c₂]` of many products summed into one message.
/// A message's work is weighted at half the pairs' entries (a fold's at
/// four thirds), so under a task's work ([`morps_field::par`]) the pairs run on
/// the calling thread.
pub fn pairs_message<P: PairSource + Sync>(pairs: &[P]) -> [F128; 2] {
    let per = morps_field::par::min_len(pairs.len(), entries(pairs) / 2);
    pairs.par_iter().with_min_len(per).map(|d| d.message()).reduce(|| [F128::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
}

/// Bind every pair's top variable to `r` ([`pairs_message`]'s tasks).
pub fn fold_pairs<P: PairSource + Send>(pairs: &mut [P], r: F128) {
    let per = morps_field::par::min_len(pairs.len(), 4 * entries(pairs) / 3);
    pairs.par_iter_mut().with_min_len(per).for_each(|d| d.fold(r))
}

fn entries<P: PairSource>(pairs: &[P]) -> usize {
    pairs.len() << pairs.first().map_or(0, |d| d.nu())
}

/// **The product walker**: `n` rounds of [`RoundPair`] on the shared
/// walker ([`Sink::sum_rounds`]) over `Σ_pairs Σ_b f·g`, every pair over
/// the `2^n` cube, folded by each round's challenge and once more after
/// the last, so the caller's terminal reads [`PairSource::terminal`]. A
/// round binds the top remaining variable; the sink decides the wire.
/// Returns the challenges in binding order and the final claim.
pub fn product_rounds<P: PairSource + Send + Sync, K: Sink>(ch: &mut K, label: &'static str, n: usize, sigma: F128, pairs: &mut [P]) -> (Bound<F128>, F128) {
    debug_assert!(pairs.iter().all(|d| d.nu() == n), "{label}: a round pair is not over the {n}-cube");
    let (rs, sigma) = ch.sum_rounds(label, n, sigma, |_, prev, _| {
        if let Some(r) = prev {
            fold_pairs(pairs, r);
        }
        (RoundPair::new(pairs_message(pairs)), None)
    });
    if let Some(&r) = rs.last() {
        fold_pairs(pairs, r);
    }
    (rs, sigma)
}

/// [`product_rounds`] over one pair, its terminal asserted honest (the
/// message prefixed by `label`). Returns the derived point, LSB-first:
/// round `i`'s challenge is `point[ν−1−i]`.
#[cfg(any(test, feature = "testing"))]
pub fn prove_rounds<P: PairSource + Send + Sync, K: Sink>(label: &'static str, stream: &mut P, sum: F128, sink: &mut K) -> Vec<F128> {
    let (bound, sigma) = product_rounds(sink, label, stream.nu(), sum, std::slice::from_mut(stream));
    let (ft, gt) = stream.terminal();
    morps_core::honest_assert_eq!(sigma, ft * gt, "{label}: dishonest sum or tables");
    bound.into_point_top_first()
}

/// What a run of rounds leaves, in the domain: the final claim and the
/// derived point. A consumer that needs a challenge as a field element
/// calls `public()` where it leaves the domain.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(any(test, feature = "testing"))]
pub struct Rounds<V> {
    /// The final claim `f̃(ρ)·g̃(ρ)`, unchecked: the consumer states the
    /// terminal check in its own domain.
    pub claim: V,
    /// The derived point: `point[ν−1−i]` is round `i`'s challenge, as
    /// in [`prove_rounds`].
    pub point: Vec<V>,
}

/// The verification core on the shared walker ([`Source::sum_rounds`]),
/// generic over the value domain (executable at `Native`,
/// recorded at `Trace`).
#[cfg(any(test, feature = "testing"))]
pub fn run_rounds<S: Source>(label: &'static str, src: &mut S, nu: usize, sum: S::Val) -> Result<Rounds<S::Val>, StreamError> {
    let (bound, claim) = src.sum_rounds::<RoundPair>(label, nu, sum)?;
    Ok(Rounds { claim, point: bound.into_point_top_first() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_core::channel::{Prover, SUM_SHAPE, Verifier};
    use morps_core::mle::eval_mle;
    use morps_core::mle::{PAR_CHUNK, par_cut};
    use morps_core::round::sum_round;
    use morps_core::sym::{Native, Plain, Sinks};
    use morps_core::testing::{SplitMix, bound};
    use morps_core::wire::ProofReader;

    /// One phase of [`SUM_SHAPE`] over `stream`, on a handle that bound the sum.
    fn prove_phase<S: Sinks>(stream: &mut DensePair, sum: F128, ch: &mut Prover<S>) -> Vec<F128> {
        let nu = stream.nu();
        ch.run_phase(SUM_SHAPE, nu, |k| prove_rounds("sumcheck", stream, sum, k))
    }

    /// The clear verifier: the rounds at `Native`, the final claim
    /// compared against `f̃(ρ)·g̃(ρ)`, the stream read to its end.
    fn verify(bytes: &[u8], nu: usize, sum: F128, f: &[F128], g: &[F128]) -> Result<Vec<F128>, morps_core::VerifyError> {
        let mut v = Verifier::over(bound(b"sum-test", &sum), Native, ProofReader::new(bytes));
        let sum = morps_core::sym::assume_fixed(sum);
        let Rounds { claim, point } = v.run_phase(SUM_SHAPE, nu, |src| run_rounds("sumcheck", src, nu, sum).map_err(morps_core::VerifyError::from))?;
        let point: Vec<F128> = point.iter().map(|x| **x).collect();
        if claim != eval_mle(f, &point) * eval_mle(g, &point) {
            return Err("terminal".into());
        }
        v.finish()?;
        Ok(point)
    }

    /// [`DensePair`]'s message and fold past the cut
    /// ([`morps_core::mle::par_cut`]), on an eight-thread pool, equal the serial
    /// loops.
    #[test]
    fn the_cut_dense_round_is_the_serial_loop() {
        let mut seed = SplitMix(0x5C_0B17);
        let n = 32 * PAR_CHUNK;
        let (f, g) = (seed.point(n), seed.point(n));
        let h = n / 2;
        let (mut c0, mut c2) = (F128::ZERO, F128::ZERO);
        for j in 0..h {
            c0 += f[j] * g[j];
            c2 += (f[j] + f[j + h]) * (g[j] + g[j + h]);
        }
        let r = seed.f128();
        let fold = |t: &[F128]| -> Vec<F128> { (0..h).map(|j| t[j] + r * (t[j] + t[j + h])).collect() };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        assert!(pool.install(|| par_cut(h)), "the test must reach the tasks");
        let mut p = DensePair::new(f.clone(), g.clone());
        assert_eq!(pool.install(|| p.message()), [c0, c2], "message");
        pool.install(|| p.fold(r));
        assert_eq!((p.f, p.g), (fold(&f), fold(&g)), "fold");
    }

    /// Through the typed channel: the clear verifier accepts, and the
    /// final claim equals the direct MLE product at the derived point.
    #[test]
    fn differential_against_direct_mle() {
        let mut seed = SplitMix(0xD1F2);
        let nu = 4;
        let (f, g) = (seed.point(1 << nu), seed.point(1 << nu));
        let mut p = DensePair::new(f.clone(), g.clone());
        let sum = p.sum();
        let mut tp = Prover::over(bound(b"sum-test", &sum), Plain);
        let r_p = prove_phase(&mut p, sum, &mut tp);
        let r = verify(tp.log(), nu, sum, &f, &g).expect("verifies");
        assert_eq!(r, r_p, "prover and verifier derive the same point");
    }

    /// A wrong claimed sum shifts the recovered claim; the terminal
    /// rejects it.
    #[test]
    fn false_sum_is_rejected() {
        let mut seed = SplitMix(0xFA15);
        let nu = 3;
        let (f, g) = (seed.point(1 << nu), seed.point(1 << nu));
        let mut p = DensePair::new(f.clone(), g.clone());
        let sum = p.sum();
        let mut tp = Prover::over(bound(b"sum-test", &sum), Plain);
        prove_phase(&mut p, sum, &mut tp);
        assert_eq!(verify(tp.log(), nu, sum + F128::ONE, &f, &g).err(), Some(morps_core::VerifyError::Setup("terminal".into())));
    }

    /// The tamper harness ([`morps_core::testing::tamper`]): every stream
    /// element moved, the stream cut and extended, and a dishonest prover
    /// lying at every round, are each refused, and every lie moves the
    /// next challenge.
    #[test]
    fn corruption_coverage() {
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let mut seed = SplitMix(0xC0DE);
        let nu = 3;
        let (f, g) = (seed.point(1 << nu), seed.point(1 << nu));
        let sum = DensePair::new(f.clone(), g.clone()).sum();
        let prove = || {
            let mut tp = Prover::over(bound(b"sum-test", &sum), Plain);
            prove_phase(&mut DensePair::new(f.clone(), g.clone()), sum, &mut tp);
            tp.log().to_vec()
        };
        let check = |bytes: &[u8]| verify(bytes, nu, sum, &f, &g).map(drop);
        let (log, rec) = record(prove);
        sweep("sumcheck wire", &log, &Cells::sent(&rec, 0), Plan::Full, check).assert_sound();
        lie_sweep("sumcheck lies", Plan::Full, &[], prove, |b: &Vec<u8>| check(b)).assert_sound();
    }

    /// The char-2 message-form pin: `(c₀, c₂)` with `c₁ = σ + c₂`
    /// reconstructs the exact round univariate.
    #[test]
    fn message_form_reconstructs_the_round_univariate() {
        let mut seed = SplitMix(0xC4A2);
        let nu = 3;
        let (f, g) = (seed.point(1 << nu), seed.point(1 << nu));
        let p = DensePair::new(f.clone(), g.clone());
        let sigma = p.sum();
        let [c0, c2] = p.message();
        let alpha = seed.f128();
        let (_c1, at_r) = sum_round(&sigma, &[c0, c2], &alpha);
        let h = f.len() / 2;
        let mut direct = F128::ZERO;
        for j in 0..h {
            let fa = f[j] + alpha * (f[j] + f[h + j]);
            let ga = g[j] + alpha * (g[j] + g[h + j]);
            direct += fa * ga;
        }
        assert_eq!(at_r, direct, "sum-recovery must match the interpolated univariate");
    }
}

// ------------------------------------------------- low-first kernels

/// One degree-2 round's `[c₀, c₂]` over two tables whose current variable
/// is the low bit (pairs `(2j, 2j+1)` adjacent, the lookup-encode family's
/// order): `c₀ = Σ f_{2j}·g_{2j}`, `c₂ = Σ (f_{2j}+f_{2j+1})(g_{2j}+g_{2j+1})`,
/// accumulated unreduced ([`Acc256`]) and reduced once.
pub fn pair_sums_low(f: &[F128], g: &[F128]) -> [F128; 2] {
    assert_eq!(f.len(), g.len());
    let (mut c0, mut c2) = (Acc256::zero(), Acc256::zero());
    for (a, b) in f.as_chunks::<2>().0.iter().zip_eq(g.as_chunks::<2>().0) {
        c0.mac(a[0], b[0]);
        c2.mac(a[0] + a[1], b[0] + b[1]);
    }
    [c0.reduce(), c2.reduce()]
}

/// Bind the low variable of both tables at `r`, in place
/// ([`morps_core::mle::fold_low_in_place`]), and return the next round's
/// [`pair_sums_low`] over the folded tables, in one pass: each group of
/// four entries folds to one pair, which is summed while in registers.
/// The tables must have at least four entries.
pub fn fold_low_and_pair_sums(f: &mut Vec<F128>, g: &mut Vec<F128>, r: F128) -> [F128; 2] {
    assert_eq!(f.len(), g.len());
    assert!(f.len() >= 4 && f.len().is_power_of_two(), "a fold and a round need four entries");
    let h = f.len() / 2;
    let (mut c0, mut c2) = (Acc256::zero(), Acc256::zero());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        use morps_field::neon::{MulBy, from_vec};
        use std::arch::aarch64::*;
        let m = MulBy::new(r);
        let (p, q) = (f.as_mut_ptr() as *mut u64, g.as_mut_ptr() as *mut u64);
        let fold = |t: *mut u64, j: usize| {
            let a = vld1q_u64(t.add(4 * j));
            let b = vld1q_u64(t.add(4 * j + 2));
            let v = veorq_u64(a, m.mul(veorq_u64(a, b)));
            vst1q_u64(t.add(2 * j), v);
            v
        };
        let el = |v: uint64x2_t| from_vec(vreinterpretq_u8_u64(v));
        for j in (0..h).step_by(2) {
            let (f0, f1) = (fold(p, j), fold(p, j + 1));
            let (g0, g1) = (fold(q, j), fold(q, j + 1));
            c0.mac(el(f0), el(g0));
            c2.mac(el(veorq_u64(f0, f1)), el(veorq_u64(g0, g1)));
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    for j in (0..h).step_by(2) {
        let fold = |t: &mut [F128], j: usize| {
            let (a, b) = (t[2 * j], t[2 * j + 1]);
            let v = a + r * (a + b);
            t[j] = v;
            v
        };
        let (f0, f1) = (fold(f, j), fold(f, j + 1));
        let (g0, g1) = (fold(g, j), fold(g, j + 1));
        c0.mac(f0, g0);
        c2.mac(f0 + f1, g0 + g1);
    }
    f.truncate(h);
    g.truncate(h);
    [c0.reduce(), c2.reduce()]
}

#[cfg(test)]
mod low_first_tests {
    use super::*;
    use morps_core::mle::fold_low;
    use morps_core::testing::SplitMix;

    fn naive(f: &[F128], g: &[F128]) -> [F128; 2] {
        let (mut c0, mut c2) = (F128::ZERO, F128::ZERO);
        for j in 0..f.len() / 2 {
            c0 += f[2 * j] * g[2 * j];
            c2 += (f[2 * j] + f[2 * j + 1]) * (g[2 * j] + g[2 * j + 1]);
        }
        [c0, c2]
    }

    #[test]
    fn pair_sums_low_is_the_naive_round() {
        let mut rng = SplitMix(0x5A1F);
        for n in [1usize, 2, 5, 8] {
            let f: Vec<F128> = (0..1usize << n).map(|_| rng.f128()).collect();
            let g: Vec<F128> = (0..1usize << n).map(|_| rng.f128()).collect();
            assert_eq!(pair_sums_low(&f, &g), naive(&f, &g), "n = {n}");
        }
    }

    #[test]
    fn fused_fold_and_sums_is_the_fold_then_the_round() {
        let mut rng = SplitMix(0x5A20);
        for n in [2usize, 3, 6, 9] {
            let f: Vec<F128> = (0..1usize << n).map(|_| rng.f128()).collect();
            let g: Vec<F128> = (0..1usize << n).map(|_| rng.f128()).collect();
            let r = rng.f128();
            let (wf, wg) = (fold_low(&f, r), fold_low(&g, r));
            let want = naive(&wf, &wg);
            let (mut tf, mut tg) = (f.clone(), g.clone());
            assert_eq!(fold_low_and_pair_sums(&mut tf, &mut tg, r), want, "n = {n}");
            assert_eq!((tf, tg), (wf, wg), "the tables are folded, n = {n}");
        }
    }
}
