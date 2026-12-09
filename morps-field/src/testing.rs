//! Deterministic generators for **tests, benches and examples only**, never
//! protocol code: they implement no rng trait a prover accepts, and a prover
//! draws its randomness from a `morps_hash::prg::ProverSeed` (a test that
//! proves takes `ProverSeed::pinned`; these make its test data).
//!
//! Every variant keeps its own name and word order, because
//! `wire_stability`, `trace_determinism` and the KAT fixtures pin proof
//! bytes derived from these streams. Do not merge them.
//!
//! - [`SplitMix`]: SplitMix64, read out by [`SplitMix::f128`] (two words,
//!   the first `lo`).
//! - [`Xorshift`]: xorshift64 (`13, 7, 17`), read out by [`Xorshift::f128`]
//!   (two words, the first `lo`); the state must be nonzero, which the
//!   seeded constructors guarantee with `seed | 1`.
//! - [`rand_point_lo_first`] / [`rand_point_hi_first`]: `n` elements from
//!   `Xorshift(seed | 1)`, the first word `lo` (PCS-side fixtures) or `hi`
//!   (keccak-side fixtures).

use crate::F128;

/// SplitMix64 over a public state word; construct with `SplitMix(seed)`.
#[derive(Clone, Debug)]
pub struct SplitMix(pub u64);

impl SplitMix {
    /// The next 64-bit output.
    #[inline]
    pub fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A field element from two words, the first `lo`.
    #[inline]
    pub fn f128(&mut self) -> F128 {
        let lo = self.word();
        let hi = self.word();
        F128::new(lo, hi)
    }

    /// `n` elements by [`Self::f128`].
    pub fn point(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.f128()).collect()
    }

    /// `n` elements in `{0, 1}`: the low bit of one word each.
    pub fn bits(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| F128::from_u128((self.word() & 1) as u128)).collect()
    }
}

/// xorshift64 (`13, 7, 17`) over a public state word; construct with
/// `Xorshift(seed)`. A zero state stays zero — seed with `seed | 1`
/// (what [`rand_point_lo_first`] and [`rand_point_hi_first`] do) unless a
/// pinned stream was seeded otherwise.
#[derive(Clone, Debug)]
pub struct Xorshift(pub u64);

impl Xorshift {
    /// `Xorshift(seed·0x9E37_79B9_7F4A_7C15 | 1)`: a nonzero state that
    /// spreads small seeds apart.
    pub fn seeded(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// The next 64-bit output.
    #[inline]
    pub fn word(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A field element from two words, the first `lo`.
    #[inline]
    pub fn f128(&mut self) -> F128 {
        let lo = self.word();
        let hi = self.word();
        F128::new(lo, hi)
    }

    /// `n` elements by [`Self::f128`].
    pub fn point(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.f128()).collect()
    }
}

/// `n` elements from `Xorshift(seed | 1)`, each element's first word
/// its `lo` half. The stream behind the PCS-side fixtures.
pub fn rand_point_lo_first(seed: u64, n: usize) -> Vec<F128> {
    Xorshift(seed | 1).point(n)
}

/// `n` elements from `Xorshift(seed | 1)`, each element's first word
/// its `hi` half — the two words accumulated as `(v << 64) | w`. The
/// stream behind the keccak-side fixtures and their pinned traces.
pub fn rand_point_hi_first(seed: u64, n: usize) -> Vec<F128> {
    let mut r = Xorshift(seed | 1);
    (0..n)
        .map(|_| {
            let hi = r.word();
            let lo = r.word();
            F128::new(lo, hi)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two seeded readouts are the same stream in opposite word
    /// order — the fact the two families of fixtures rely on.
    #[test]
    fn the_seeded_readouts_are_word_swaps() {
        let (a, b) = (rand_point_lo_first(0x5EED, 5), rand_point_hi_first(0x5EED, 5));
        for (x, y) in a.iter().zip(&b) {
            assert_eq!((x.lo, x.hi), (y.hi, y.lo));
        }
    }
}
