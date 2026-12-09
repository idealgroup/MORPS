// Copyright 2025 The Binius Developers
// Copyright 2025 Irreducible, Inc.
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// The aarch64 `Mul` (`crate::neon::mul`) is a port of `mul_clmul` from
// binius64
// (https://github.com/binius-zk/binius64, `crates/field/src/arch/shared/ghash.rs`).

//! GF(2^128) in GHASH form: irreducible polynomial x^128 + x^7 + x^2 + x + 1.
//!
//! Layout: `lo` holds coefficients x^0..x^63, `hi` holds x^64..x^127.
//!
//! **Kernel selection.** `Mul`, [`F128::mul_unreduced`] and
//! [`F128::square`] dispatch at compile time on the target feature:
//!
//! - aarch64 with `aes` (PMULL, one 64×64 carry-less multiply per
//!   instruction): [`crate::neon`], whose `mul` is a 4-PMULL schoolbook
//!   plus a 2-stage recursive reduction (2 more PMULL).
//! - x86_64 with `pclmulqdq`: module `x86_64`; the default `Mul` is
//!   `x86_64::ghash_mul_karatsuba_barrett` (3-CLMUL Karatsuba plus a
//!   2-CLMUL Barrett reduction).
//! - wasm32 with `simd128`: module `wasm`, the multiplies with holes two
//!   a vector instruction; [`F128::square`] is [`software`]'s.
//! - anything else: [`software`], a `clmul64` from integer multiplies
//!   with holes — slower than the hardware kernels, portable, and on
//!   every target the reference the other variants are checked against.
//!
//! Every variant reduces through the shared [`ghash_reduce`], and the
//! per-architecture tests pin that all of them agree.

use core::ops::{Add, AddAssign, BitXor, BitXorAssign, Mul, MulAssign};

/// An element of GF(2^128): a polynomial over F_2 of degree below 128,
/// modulo x^128 + x^7 + x^2 + x + 1, stored as its coefficients in two
/// little-endian words (`#[repr(C, align(16))]`: a 16-byte vector load
/// is the element). The words are public; any 128 bits are an element.
/// Addition is XOR; multiplication dispatches per architecture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C, align(16))]
pub struct F128 {
    /// Coefficients of x^0..x^63: bit `i` is the coefficient of x^i.
    pub lo: u64,
    /// Coefficients of x^64..x^127: bit `i` is the coefficient of x^(64+i).
    pub hi: u64,
}

impl F128 {
    /// The zero polynomial — the additive identity.
    pub const ZERO: Self = Self { lo: 0, hi: 0 };
    /// The constant polynomial 1 — the multiplicative identity.
    pub const ONE: Self = Self { lo: 1, hi: 0 };

    /// From its two words, `lo` the coefficients of x^0..x^63.
    #[inline]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    /// The elements of a word string, two words an element (`lo` first),
    /// a trailing odd word dropped.
    pub fn from_words(words: &[u64]) -> impl Iterator<Item = Self> + '_ {
        words.as_chunks::<2>().0.iter().map(|&[lo, hi]| Self::new(lo, hi))
    }

    /// Coefficient of `x^j`, `j < 128` (bits `0..64` in `lo`, `64..128` in
    /// `hi`): the `j`-th of a packed cell's 128 witness bits.
    #[inline]
    pub const fn bit(self, j: usize) -> bool {
        if j < 64 { (self.lo >> j) & 1 == 1 } else { (self.hi >> (j - 64)) & 1 == 1 }
    }

    /// The generator γ, the element `x` (see [`mul_by_x`]).
    #[inline]
    #[cfg(any(test, feature = "testing"))]
    pub const fn generator() -> Self {
        Self { lo: 2, hi: 0 }
    }

    /// Whether this is the zero polynomial.
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.lo == 0 && self.hi == 0
    }

    /// `self²`: the two diagonal carry-less products (`lo·lo`, `hi·hi`)
    /// and one reduction, since squaring over GF(2) has no cross terms.
    #[inline]
    pub fn square(self) -> Self {
        ghash_square(self)
    }

    /// The 256-bit unreduced product `self · rhs`, to XOR-accumulate in an
    /// [`F256Unreduced`] and reduce once.
    #[inline]
    pub fn mul_unreduced(self, rhs: Self) -> F256Unreduced {
        ghash_mul_unreduced(self, rhs)
    }

    /// Multiplicative inverse by Fermat, `x^{2^128 − 2}` (zero maps to
    /// zero), on Itoh–Tsujii's chain: 12 multiplies and 127 squarings.
    pub fn inv(self) -> Self {
        // `a` is x^{2^k − 1}; from it x^{2^{2k} − 1} = a^{2^k}·a and
        // x^{2^{k+1} − 1} = a²·x, along k = 1, 3, 7, …, 127.
        let pow = |mut a: Self, k: u32| {
            (0..k).for_each(|_| a = a.square());
            a
        };
        let (mut a, mut k) = (self, 1);
        while k < 127 {
            a = pow(a, k) * a;
            a = a.square() * self;
            k = 2 * k + 1;
        }
        a.square()
    }
}

/// The order of [`F128::to_u128`]: `hi`, then `lo`. A total order for
/// sorting and keys; the field has none.
impl Ord for F128 {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.to_u128().cmp(&other.to_u128())
    }
}

impl PartialOrd for F128 {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Add for F128 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self { lo: self.lo ^ rhs.lo, hi: self.hi ^ rhs.hi }
    }
}

impl AddAssign for F128 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.lo ^= rhs.lo;
        self.hi ^= rhs.hi;
    }
}

impl Mul for F128 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            use crate::neon::{from_vec, mul, to_vec};
            // SAFETY: aes target feature is enabled at compile time.
            unsafe { from_vec(mul(to_vec(self), to_vec(rhs))) }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            // SAFETY: pclmulqdq target feature is enabled at compile time.
            unsafe { x86_64::ghash_mul_karatsuba_barrett(self, rhs) }
        }
        #[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),)))]
        {
            ghash_mul_unreduced(self, rhs).reduce()
        }
    }
}

impl MulAssign for F128 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// Multiply by x (the generator): one shift and a conditional XOR with
/// 0x87, no carry-less multiply.
#[inline]
pub const fn mul_by_x(z: F128) -> F128 {
    let carry = z.hi >> 63;
    let mask = 0u64.wrapping_sub(carry); // 0 or all-ones
    F128 { lo: (z.lo << 1) ^ (0x87 & mask), hi: (z.hi << 1) | (z.lo >> 63) }
}

// ---------------------------------------------------------------------------
// Deferred reduction: 256-bit unreduced products that can be XOR-accumulated.
// ---------------------------------------------------------------------------

/// A 256-bit carry-less product, not yet reduced: the coefficients of
/// x^0..x^255 in four little-endian words. XOR-accumulate many
/// ([`BitXor`], [`BitXorAssign`]) and [`reduce`](Self::reduce) once —
/// reduction commutes with XOR, so the sum of unreduced products reduces
/// to the sum of the products.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F256Unreduced {
    /// Coefficients of x^0..x^63.
    pub r0: u64,
    /// Coefficients of x^64..x^127.
    pub r1: u64,
    /// Coefficients of x^128..x^191.
    pub r2: u64,
    /// Coefficients of x^192..x^255.
    pub r3: u64,
}

impl F256Unreduced {
    /// The empty sum.
    pub const ZERO: Self = Self { r0: 0, r1: 0, r2: 0, r3: 0 };

    /// Reduce modulo x^128 + x^7 + x^2 + x + 1 ([`ghash_reduce`]).
    #[inline]
    pub fn reduce(self) -> F128 {
        ghash_reduce(self.r0, self.r1, self.r2, self.r3)
    }
}

impl BitXor for F256Unreduced {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self { r0: self.r0 ^ rhs.r0, r1: self.r1 ^ rhs.r1, r2: self.r2 ^ rhs.r2, r3: self.r3 ^ rhs.r3 }
    }
}

impl BitXorAssign for F256Unreduced {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.r0 ^= rhs.r0;
        self.r1 ^= rhs.r1;
        self.r2 ^= rhs.r2;
        self.r3 ^= rhs.r3;
    }
}

// ---------------------------------------------------------------------------
// Reduction mod p = x^128 + x^7 + x^2 + x + 1. Works on any target.
// ---------------------------------------------------------------------------

/// Fold the upper 128 bits (r2:r3) into the lower 128 bits (r0:r1) mod p.
/// x^128 ≡ x^7 + x^2 + x + 1, so U·x^128 ≡ U ^ (U<<1) ^ (U<<2) ^ (U<<7).
#[inline]
pub fn ghash_reduce(r0: u64, r1: u64, r2: u64, r3: u64) -> F128 {
    let s1_lo = r2 << 1;
    let s1_hi = (r3 << 1) | (r2 >> 63);
    let s2_lo = r2 << 2;
    let s2_hi = (r3 << 2) | (r2 >> 62);
    let s7_lo = r2 << 7;
    let s7_hi = (r3 << 7) | (r2 >> 57);

    let t_lo = r2 ^ s1_lo ^ s2_lo ^ s7_lo;
    let t_hi = r3 ^ s1_hi ^ s2_hi ^ s7_hi;

    // Bits of r3 that shifted past position 127 (top 7 bits, in 3 shifts).
    let ov = (r3 >> 63) ^ (r3 >> 62) ^ (r3 >> 57);
    let corr = ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);

    F128 { lo: r0 ^ t_lo ^ corr, hi: r1 ^ t_hi }
}

// ---------------------------------------------------------------------------
// x86_64 + PCLMULQDQ: carry-less-multiply-based multiplication.
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
pub mod x86_64;

// ---------------------------------------------------------------------------
// Software fallback: clmul64 from integer multiplies with holes, and the
// reference the hardware variants are checked against.
// ---------------------------------------------------------------------------

#[path = "gf2_128/portable.rs"]
pub mod software;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[inline]
fn ghash_mul_unreduced(a: F128, b: F128) -> F256Unreduced {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        use crate::neon::{from_vec, schoolbook, to_vec};
        // SAFETY: aes target feature is enabled at compile time.
        let (h, l) = unsafe {
            let (h, l) = schoolbook(to_vec(a), to_vec(b));
            (from_vec(h), from_vec(l))
        };
        F256Unreduced { r0: l.lo, r1: l.hi, r2: h.lo, r3: h.hi }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        // SAFETY: pclmulqdq target feature is enabled at compile time.
        unsafe { x86_64::ghash_mul_unreduced_x86(a, b) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::mul_unreduced(a, b)
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        software::ghash_mul_unreduced(a, b)
    }
}

#[inline]
fn ghash_square(a: F128) -> F128 {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        // SAFETY: aes target feature is enabled at compile time.
        unsafe { crate::neon::square(a) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        // SAFETY: pclmulqdq target feature is enabled at compile time.
        unsafe { x86_64::ghash_square_x86(a) }
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),)))]
    {
        software::ghash_square(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::SplitMix;

    #[test]
    fn add_identities() {
        let mut rng = SplitMix(1);
        for _ in 0..64 {
            let a = rng.f128();
            assert_eq!(a + F128::ZERO, a);
            assert_eq!(a + a, F128::ZERO);
        }
    }

    #[test]
    fn mul_identities() {
        let mut rng = SplitMix(2);
        for _ in 0..64 {
            let a = rng.f128();
            assert_eq!(a * F128::ZERO, F128::ZERO);
            assert_eq!(a * F128::ONE, a);
        }
    }

    #[test]
    fn mul_by_x_matches_mul_by_gen() {
        let mut rng = SplitMix(3);
        for _ in 0..256 {
            let a = rng.f128();
            assert_eq!(mul_by_x(a), a * F128::generator());
        }
    }

    #[test]
    fn deferred_reduction_matches_direct() {
        let mut rng = SplitMix(4);
        for _ in 0..64 {
            let a = rng.f128();
            let b = rng.f128();
            let direct = a * b;
            let deferred = a.mul_unreduced(b).reduce();
            assert_eq!(direct, deferred);
        }
    }

    #[test]
    fn deferred_xor_commutes_with_reduction() {
        // Σ aᵢ·bᵢ in F128 must equal reduce(XOR-sum of unreduced products).
        let mut rng = SplitMix(5);
        let n = 16;
        let pairs: Vec<(F128, F128)> = (0..n).map(|_| (rng.f128(), rng.f128())).collect();

        let direct: F128 = pairs.iter().fold(F128::ZERO, |acc, (a, b)| acc + *a * *b);

        let mut acc = F256Unreduced::ZERO;
        for (a, b) in &pairs {
            acc ^= a.mul_unreduced(*b);
        }
        assert_eq!(direct, acc.reduce());
    }

    #[test]
    fn inverse_roundtrip() {
        let mut rng = SplitMix(6);
        for _ in 0..16 {
            let a = rng.f128();
            if a.is_zero() {
                continue;
            }
            assert_eq!(a * a.inv(), F128::ONE);
        }
    }

    #[test]
    fn associativity_random() {
        let mut rng = SplitMix(7);
        for _ in 0..64 {
            let a = rng.f128();
            let b = rng.f128();
            let c = rng.f128();
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
        }
    }

    #[test]
    fn mul_commutativity() {
        let mut rng = SplitMix(91);
        for _ in 0..256 {
            let a = rng.f128();
            let b = rng.f128();
            assert_eq!(a * b, b * a);
        }
    }

    #[test]
    fn ghash_reduction_smoking_gun() {
        // The defining identity of the GHASH polynomial:
        //   x · x^127 = x^128 = x^7 + x^2 + x + 1 = 0x87.
        // If the reduction constant 0x87 is wrong (e.g. 0x86, 0x07, byte-swapped),
        // this test fails immediately and pinpoints the bug.
        let x = F128::generator();
        let x_127 = F128 { lo: 0, hi: 1u64 << 63 };
        assert_eq!(x * x_127, F128 { lo: 0x87, hi: 0 }, "x · x^127");

        // x · x^63 = x^64 — crosses the lo/hi word boundary with no reduction.
        // Catches lo/hi swaps and off-by-one in the 64-bit word split.
        let x_63 = F128 { lo: 1u64 << 63, hi: 0 };
        assert_eq!(x * x_63, F128 { lo: 0, hi: 1 }, "x · x^63 = x^64");

        // x^64 · x^64 = x^128 = 0x87 — reaches the reduction through a different
        // multiplication path (high·high product).
        let x_64 = F128 { lo: 0, hi: 1 };
        assert_eq!(x_64 * x_64, F128 { lo: 0x87, hi: 0 }, "x^64 · x^64");

        // x · x = x^2 (no reduction).
        assert_eq!(x * x, F128 { lo: 4, hi: 0 }, "x^2");
    }

    #[test]
    fn high_bit_inputs_reduce_correctly() {
        // Verify mul still satisfies a^{-1} · a = 1 when both inputs have the
        // top bit (x^127) set — exercising the most overflow-prone code path
        // of `ghash_reduce`. The inverse test naturally lands here for random
        // inputs only by luck; this makes it deterministic.
        let high = F128 { lo: 0, hi: 1u64 << 63 };
        assert_eq!(high * high.inv(), F128::ONE);
        let almost_max = F128 { lo: u64::MAX, hi: u64::MAX };
        assert_eq!(almost_max * almost_max.inv(), F128::ONE);
        let just_top = F128 { lo: 0, hi: u64::MAX };
        assert_eq!(just_top * just_top.inv(), F128::ONE);
    }

    /// The PMULL kernels ([`crate::neon`]) and the wasm ones against the
    /// portable ones: random pairs, every pair of words at the 32- and
    /// 64-bit lane edges, and every pair of single bits. The simd128 kernels
    /// run only under a wasm32 test runner (CONTRIBUTING.md, step 6).
    #[cfg(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "wasm32", target_feature = "simd128")))]
    #[test]
    fn all_vector_variants_agree() {
        let agree = |a: F128, b: F128| {
            assert_eq!(a * b, software::ghash_mul(a, b), "mul at {a:?} · {b:?}");
            assert_eq!(a.mul_unreduced(b), software::ghash_mul_unreduced(a, b), "unreduced at {a:?} · {b:?}");
            assert_eq!(a.square(), software::ghash_square(a), "square at {a:?}");
        };
        let mut rng = SplitMix(8);
        for _ in 0..4096 {
            agree(rng.f128(), rng.f128());
        }
        let words = [0, 1, 1 << 31, 1 << 32, 1 << 63, 0xFFFF_FFFF, u64::MAX, 0x5555_5555_5555_5555, 0x8888_8888_8888_8888, 0x1111_1111_1111_1111];
        let edges: Vec<F128> = words.iter().flat_map(|&lo| words.iter().map(move |&hi| F128::new(lo, hi))).collect();
        let bits: Vec<F128> = (0..128).map(|i| if i < 64 { F128::new(1 << i, 0) } else { F128::new(0, 1 << (i - 64)) }).collect();
        for set in [&edges, &bits] {
            for &a in set {
                for &b in set {
                    agree(a, b);
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    #[test]
    fn all_x86_variants_agree() {
        let mut rng = SplitMix(8);
        for _ in 0..128 {
            let a = rng.f128();
            let b = rng.f128();
            let sw = software::ghash_mul(a, b);
            let kb = unsafe { x86_64::ghash_mul_karatsuba_barrett(a, b) };
            // Unreduced + deferred reduce must match the direct software product.
            let un = unsafe { x86_64::ghash_mul_unreduced_x86(a, b) }.reduce();
            assert_eq!(sw, kb, "karatsuba_barrett");
            assert_eq!(sw, un, "unreduced");
        }
    }

    /// The 4-lane VPCLMULQDQ multiply must agree, lane for lane, with the
    /// canonical scalar `F128::mul` — the clmul `0x87` reduction reaches the
    /// same field element by a different route, so verify, don't assume.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    #[test]
    fn ghash_mul_x4_matches_scalar() {
        use core::arch::x86_64::*;
        let mut rng = SplitMix(0x4A4_C0DE);
        for _ in 0..256 {
            let xs = [rng.f128(), rng.f128(), rng.f128(), rng.f128()];
            let ys = [rng.f128(), rng.f128(), rng.f128(), rng.f128()];
            // SAFETY: vpclmulqdq+avx512f enabled at compile time (cfg gate).
            let got: [F128; 4] = unsafe {
                let x = _mm512_loadu_si512(xs.as_ptr() as *const __m512i);
                let y = _mm512_loadu_si512(ys.as_ptr() as *const __m512i);
                let r = x86_64::ghash_mul_x4(x, y);
                let mut out = [F128::ZERO; 4];
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, r);
                out
            };
            for lane in 0..4 {
                assert_eq!(got[lane], xs[lane] * ys[lane], "lane {lane}: x4 != scalar mul");
            }
        }
    }

    #[test]
    fn square_matches_self_mul() {
        let mut rng = SplitMix(0x5147);
        for _ in 0..1000 {
            let a = rng.f128();
            assert_eq!(a.square(), a * a);
        }
        assert_eq!(F128::ZERO.square(), F128::ZERO);
        assert_eq!(F128::ONE.square(), F128::ONE);
    }
}
