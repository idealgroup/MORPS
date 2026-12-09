//! The streamed backend for the level lincheck's rounds, [`StreamPair`]:
//! the weight a lane at a time ([`Lanes`]) against the witness as packed
//! bits, behind the same [`PairSource`] seam as [`DensePair`] and with the
//! same wire. It holds no table over the witness cube; after `ℓ` rounds it
//! switches to [`DensePair`] (docs/sumcheck-kernels.md §5).
//!
//! The level driver's packed path (`morps_snark::WitnessIn::Packed`) runs
//! it through [`crate::linrows::prove_streamed_with_riders`]; the dense
//! path runs [`DensePair`] through `linrows::prove_with_riders`.
//!
//! [`PairSource`]: crate::sumcheck::PairSource
//! [`DensePair`]: crate::sumcheck::DensePair

use crate::matrix::{Lanes, Slots};
use crate::sumcheck::{DensePair, PairSource};
use morps_core::F128;
use morps_core::mle::{eq_table_bound_order, fold_bits, fold_block};
use morps_field::ZipEq;
use morps_field::kernels::Acc256;
use rayon::prelude::*;

/// The phase of a [`StreamPair`]: rounds over the lanes, or the tables
/// after the switch.
enum Phase {
    Lanes {
        /// Each term's slot weights, and its lane weights paired with
        /// every witness word under those slots.
        terms: Vec<(Slots, DensePair)>,
        /// The other lanes' bit weights, by lane, folded with the rounds.
        rest: Vec<(usize, Slots)>,
        /// The rounds' challenges.
        alphas: Vec<F128>,
    },
    Dense(DensePair),
}

/// The streamed [`PairSource`]: a lane weight × packed bits, the first
/// `ell` rounds over the lanes.
pub struct StreamPair<'a> {
    words: &'a [u64],
    nu: usize,
    ell: usize,
    phase: Phase,
}

/// The lanes of `rest` paired across the top lane variable, `half` lanes
/// a side: `(low index, the weights at 0, at 1)`, a missing side zero.
fn paired(rest: &[(usize, Slots)], half: usize) -> Vec<(usize, &Slots, &Slots)> {
    const ZERO: Slots = [F128::ZERO; 64];
    let (lo, hi) = rest.split_at(rest.partition_point(|e| e.0 < half));
    let (mut lo, mut hi) = (lo.iter().peekable(), hi.iter().peekable());
    let mut out = Vec::new();
    while let Some(q) = lo.peek().map(|e| e.0).into_iter().chain(hi.peek().map(|e| e.0 - half)).min() {
        let (w0, w1) = (lo.next_if(|e| e.0 == q), hi.next_if(|e| e.0 - half == q));
        out.push((q, w0.map_or(&ZERO, |e| &e.1), w1.map_or(&ZERO, |e| &e.1)));
    }
    out
}

impl<'a> StreamPair<'a> {
    /// Pair `weight` with the packed bits `words` over the `nu`-cube, the
    /// first `ell` rounds over the lanes (capped at the lane variables;
    /// `ell = 0` materializes at once and is the dense backend).
    pub fn new(mut weight: Lanes, words: &'a [u64], nu: usize, ell: usize) -> Self {
        assert!(ell <= nu);
        assert_eq!(words.len(), (1usize << nu).div_ceil(64), "the witness's words span the cube");
        weight.sort();
        let terms = weight
            .terms
            .into_iter()
            .map(|(slot, outer)| {
                let map = morps_field::f2map::F2Map::new(&slot);
                let under: Vec<F128> = words.par_iter().map(|&w| map.apply(u128::from(w))).collect();
                (slot, DensePair::new(outer, under))
            })
            .collect();
        let mut pair = Self { words, nu, ell: ell.min(nu.saturating_sub(6)), phase: Phase::Lanes { terms, rest: weight.rest, alphas: Vec::new() } };
        pair.switch_when_due();
        pair
    }

    /// The phase switch, once `ℓ` rounds are bound: the weight's terms
    /// spread over their slots and the other lanes added, the bits folded
    /// by the rounds' challenges ([`fold_bits`]), `2^(ν−ℓ)` entries a side.
    /// The lane tables are freed before these are built.
    fn switch_when_due(&mut self) {
        let Phase::Lanes { terms, rest, alphas } = &mut self.phase else { return };
        if alphas.len() < self.ell {
            return;
        }
        let terms: Vec<(Slots, Vec<F128>)> = terms.drain(..).map(|(slot, pair)| (slot, pair.f.to_vec())).collect();
        let tail = 1usize << (self.nu - alphas.len());
        let mut f = vec![F128::ZERO; tail.max(64)];
        f.par_chunks_mut(64).enumerate().for_each(|(lane, o)| {
            for (slot, outer) in terms.iter().filter(|t| !t.1[lane].is_zero()) {
                o.iter_mut().zip_eq(slot).for_each(|(o, &s)| *o += outer[lane] * s);
            }
        });
        for (lane, w) in rest.iter() {
            crate::matrix::add_into(&mut f[64 * lane..][..64], w);
        }
        f.truncate(tail);
        let g =
            if tail < 64 { (0..tail).map(|i| F128::from_u128(u128::from((self.words[0] >> i) & 1))).collect() } else { fold_bits(self.words, self.nu, alphas) };
        self.phase = Phase::Dense(DensePair::new(f, g));
    }

    /// The witness's slots at each of `lanes` (ascending) after the rounds
    /// `alphas`, 64 a lane: `Σ_p eq(α, p)·bit(p ‖ lane, z)`, a run of
    /// consecutive lanes one [`fold_block`].
    fn under(&self, alphas: &[F128], lanes: &[usize]) -> Vec<F128> {
        let luts = morps_field::f2map::byte_tables(&eq_table_bound_order(alphas));
        let slabs = 1usize << alphas.len();
        let mut out = vec![F128::ZERO; 64 * lanes.len()];
        let mut at = 0;
        for run in lanes.chunk_by(|a, b| a + 1 == *b) {
            fold_block(slabs, self.words.len() / slabs, run[0], &luts, self.words, &mut out[64 * at..][..64 * run.len()]);
            at += run.len();
        }
        out
    }
}

impl PairSource for StreamPair<'_> {
    fn nu(&self) -> usize {
        self.nu
    }
    fn message(&self) -> [F128; 2] {
        let (terms, rest, alphas) = match &self.phase {
            Phase::Dense(d) => return d.message(),
            Phase::Lanes { terms, rest, alphas } => (terms, rest, alphas),
        };
        let mut out = terms.iter().map(|t| t.1.message()).fold([F128::ZERO; 2], |a, m| [a[0] + m[0], a[1] + m[1]]);
        if rest.is_empty() {
            return out;
        }
        // The other lanes bit by bit, the bits contracted at the bound
        // prefix: a lane's partner across the round's variable has bits
        // whether or not it has a weight.
        let half = self.words.len() >> (alphas.len() + 1);
        let pairs = paired(rest, half);
        let at = |side: usize| pairs.iter().map(|p| p.0 + side).collect::<Vec<_>>();
        let (g0, g1) = (self.under(alphas, &at(0)), self.under(alphas, &at(half)));
        let mut acc = [Acc256::zero(); 2];
        for ((&(_, w0, w1), g0), g1) in pairs.iter().zip_eq(g0.chunks(64)).zip_eq(g1.chunks(64)) {
            for z in 0..64 {
                acc[0].mac(w0[z], g0[z]);
                acc[1].mac(w0[z] + w1[z], g0[z] + g1[z]);
            }
        }
        out[0] += acc[0].reduce();
        out[1] += acc[1].reduce();
        out
    }
    fn fold(&mut self, alpha: F128) {
        let (terms, rest, alphas) = match &mut self.phase {
            Phase::Dense(d) => return d.fold(alpha),
            Phase::Lanes { terms, rest, alphas } => (terms, rest, alphas),
        };
        terms.iter_mut().for_each(|t| t.1.fold(alpha));
        let half = self.words.len() >> (alphas.len() + 1);
        *rest = paired(rest, half).into_iter().map(|(q, w0, w1)| (q, std::array::from_fn(|z| w0[z] + alpha * (w0[z] + w1[z])))).collect();
        alphas.push(alpha);
        self.switch_when_due();
    }
    fn terminal(&self) -> (F128, F128) {
        match &self.phase {
            Phase::Dense(d) => d.terminal(),
            Phase::Lanes { .. } => panic!("terminal before all rounds folded"),
        }
    }
    /// The witness side's table once the phase has switched; a lane
    /// round holds none (switch at or before the depth a caller reads it).
    fn second(&self) -> &[F128] {
        match &self.phase {
            Phase::Dense(d) => &d.g,
            Phase::Lanes { .. } => panic!("a lane round holds no table"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sumcheck::{Rounds, prove_rounds, run_rounds};
    use morps_core::bits::Bits;
    use morps_core::channel::Prover;
    use morps_core::channel::SUM_SHAPE;
    use morps_core::mle::eval_bits;
    use morps_core::sym::Plain;
    use morps_core::testing::SplitMix;
    use morps_field::eq_table;

    /// One phase of [`SUM_SHAPE`] over `stream`, the sum bound first.
    fn prove_phase(stream: &mut (impl PairSource + Send + Sync), sum: F128) -> (Vec<F128>, Vec<u8>) {
        let mut ch = Prover::over(morps_core::testing::bound(b"stream-diff", &sum), Plain);
        let nu = stream.nu();
        let point = ch.run_phase(SUM_SHAPE, nu, |k| prove_rounds("sumcheck", stream, sum, k));
        (point, ch.log().to_vec())
    }

    /// A weight over the `nu`-cube: every lane bit by bit, or (`terms`,
    /// from six variables up) two lane terms, the second zero on most
    /// lanes, under a few lanes read bit by bit, alone and paired across
    /// the top variables.
    fn weight(nu: usize, terms: bool) -> Lanes {
        let mut seed = SplitMix(nu as u64);
        let n = (1usize << nu).div_ceil(64);
        let mut lanes = Lanes::new(n);
        let bits: Vec<usize> = if terms { [0, 1, n / 2, n / 2 + 1, n - 1, n / 4 + 3].into_iter().filter(|&l| l < n).collect() } else { (0..n).collect() };
        for l in bits {
            let w = seed.point(64.min(1 << nu));
            lanes.columns(64 * l, w.len(), |c, o| o.copy_from_slice(&w[c..c + o.len()]));
        }
        for t in 0..if terms { 2 } else { 0 } {
            let slot: Slots = seed.point(64).try_into().expect("64 slots");
            lanes.term(&slot).iter_mut().enumerate().filter(|(l, _)| t == 0 || l % 5 == 1).for_each(|(_, o)| *o = seed.f128());
        }
        lanes
    }

    /// The streamed backend against the dense reference at every
    /// phase-switch position: identical wire and terminals. The cubes
    /// cover one inside a word, one word, and many lanes; the weights
    /// every lane bit by bit, and lane terms with a few lanes beside them.
    #[test]
    fn stream_matches_dense_at_every_ell() {
        let mut seed = SplitMix(0x57E4);
        for (nu, terms) in [(4usize, false), (6, false), (6, true), (9, false), (9, true), (13, true)] {
            let mut weights = weight(nu, terms).table();
            weights.truncate(1 << nu);
            let bit_vals: Vec<F128> = (0..1usize << nu).map(|_| F128::from_u128((seed.word() & 1) as u128)).collect();
            let words = Bits::from_fn(1 << nu, |i| !bit_vals[i].is_zero()).into_words();

            let mut dense = DensePair::new(weights.clone(), bit_vals.clone());
            let sum = dense.sum();
            let (dr, dlog) = prove_phase(&mut dense, sum);

            for ell in 0..=nu {
                let mut sp = StreamPair::new(weight(nu, terms), &words, nu, ell);
                let (sr, slog) = prove_phase(&mut sp, sum);
                assert_eq!(slog, dlog, "identical wire (ν={nu}, ℓ={ell}, terms {terms})");
                assert_eq!(sr, dr, "identical challenges (ν={nu}, ℓ={ell})");
                assert_eq!(sp.terminal(), dense.terminal(), "identical terminals (ν={nu}, ℓ={ell})");
            }

            // The derived point names variables LSB-first: the terminals
            // are the tables' MLEs at `dr` by the dense eq table, and the
            // bit side by the packed-bit kernel (`fold_bits` in binding
            // order, then `fold_top`) — three engines, one point.
            let e = eq_table(&dr);
            let dot = |t: &[F128]| morps_field::dot(&e, t);
            assert_eq!(dense.terminal(), (dot(&weights), dot(&bit_vals)), "terminals are MLEs at the point");
            assert_eq!(eval_bits(&words, nu, &dr), dot(&bit_vals), "the packed kernel agrees");

            // And the wire verifies.
            let mut tv = morps_core::channel::Verifier::over(
                morps_core::testing::bound(b"stream-diff", &sum),
                morps_core::sym::Native,
                morps_core::wire::ProofReader::new(&dlog),
            );
            let sum = morps_core::sym::assume_fixed(sum);
            let Rounds { claim, point } =
                tv.run_phase(SUM_SHAPE, nu, |src| run_rounds("sumcheck", src, nu, sum).map_err(morps_core::VerifyError::from)).expect("verifies");
            tv.finish().expect("the stream is read to its end");
            let (f_t, g_t) = dense.terminal();
            let point: Vec<F128> = point.iter().map(|x| **x).collect();
            assert_eq!((*claim, point), (f_t * g_t, dr.clone()), "the verifier's final claim and point");
        }
    }
}
