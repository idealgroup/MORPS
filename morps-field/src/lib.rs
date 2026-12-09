//! The MORPS field: F_{2^128} as polynomials over F_2 modulo
//! `x^128 + x^7 + x^2 + x + 1` ("GHASH form": plain polynomial basis, no
//! bit reflection), elements stored as `{lo, hi}` with bit `i` of
//! `(lo, hi)` the coefficient of `x^i` (`#[repr(C, align(16))]`, so a
//! 16-byte little-endian vector load is the element).
//!
//! One type serves the keccak GKR chain, the transcript, the NTT and the
//! PCS, so no claim crosses a basis conversion.
//!
//! [`gf2_128`] is binius64's GHASH kernel by way of flock's `flock-core`
//! (Apache-2.0 OR MIT, upstream rev `e636760`); its header lists which
//! multiply variant `Mul` selects per architecture.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "unit tests may zip unequal lengths; library code may not (clippy.toml)"))]

pub mod cmul;
pub mod f2map;
pub mod gf2_128;
pub mod hex;
pub mod kernels;
pub mod par;
pub mod split_eq;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod zip;

/// The bits one committed cell packs, 128: an `F128`'s bits, one per slot (`docs/packing-field.md` §2).
pub const PACKING: usize = 1 << LOG_PACKING;
/// `log₂` of [`PACKING`]: the in-cell coordinates of a point over the bit cube.
pub const LOG_PACKING: usize = 7;
/// Bytes of one element in every byte form, the wire, the transcript slot
/// and the Merkle leaf: its `u128` little-endian, `lo` first
/// ([`F128::to_le_bytes`]). On a 16-byte boundary it covers two whole
/// Keccak lanes (`docs/hash-function.md` §4).
pub const ELEM_BYTES: usize = 16;

pub use f2map::F2Map;
pub use gf2_128::{F128, F256Unreduced, ghash_reduce, mul_by_x};
pub use zip::{ZipEq, zip_eq, zip_eq_lazy};

/// The inner product `Σ_i a[i]·b[i]` of two slices of one length,
/// reduced per term (the reference form, not a hot-loop kernel).
///
/// # Panics
///
/// If the lengths differ. A product meant over a prefix slices the longer
/// side at its call (`&w[..n]`).
pub fn dot(a: &[F128], b: &[F128]) -> F128 {
    a.iter().zip_eq(b).fold(F128::ZERO, |acc, (&x, &y)| acc + x * y)
}

/// Entries above which an eq-table pass is split across cores. The split
/// changes no value; under it the fan-out costs more than the products
/// (verifier tables are all small, the engines' are `2^22` and up).
pub const EQ_PAR_MIN: usize = 1 << 14;

/// Whether an eq-table pass of `len` entries is split ([`EQ_PAR_MIN`]): past
/// it, and when its products, about 2 ns each, are worth cutting
/// ([`par::worth`]).
pub fn eq_par(len: usize) -> bool {
    len >= EQ_PAR_MIN && par::worth(2 * len)
}

/// The eq table of a point: `tab[j] = Π_k (j_k ? a[k] : 1 + a[k])`, `j_k`
/// bit `k` of `j`. One multiply per output entry, built in place.
pub fn eq_table(a: &[F128]) -> Vec<F128> {
    eq_table_scaled(a, F128::ONE)
}

/// [`eq_table`] scaled by `s`: `tab[j] = s·Π_k (j_k ? a[k] : 1 + a[k])`,
/// seeded at `t[0] = s`, so the scale costs nothing per entry (one
/// multiply an entry, as the table alone).
pub fn eq_table_scaled(a: &[F128], s: F128) -> Vec<F128> {
    use rayon::prelude::*;
    // Doubled in place: step `k` reads entries `j < 2^k` and writes `j` and
    // `j + 2^k`, so nothing it reads is overwritten first.
    let mut t = vec![F128::ZERO; 1usize << a.len()];
    t[0] = s;
    for (k, &ai) in a.iter().enumerate() {
        let len = 1usize << k;
        let (lo, hi) = t.split_at_mut(len);
        let hi = &mut hi[..len];
        // The step is `len` independent products; past [`eq_par`]
        // they are worth splitting, and the entries they write are the
        // same either way.
        if eq_par(len) {
            lo.par_chunks_mut(EQ_PAR_MIN / 4).zip_eq(hi.par_chunks_mut(EQ_PAR_MIN / 4)).for_each(|(lo, hi)| kernels::eq_double(ai, lo, hi));
        } else {
            kernels::eq_double(ai, lo, hi);
        }
    }
    t
}

impl F128 {
    /// The element as a `u128` bit pattern: `lo | hi << 64`.
    #[inline]
    pub const fn to_u128(self) -> u128 {
        (self.lo as u128) | ((self.hi as u128) << 64)
    }

    /// Element from a `u128` bit pattern (inverse of [`Self::to_u128`]).
    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self { lo: v as u64, hi: (v >> 64) as u64 }
    }

    /// The element's [`ELEM_BYTES`] bytes: its `u128`, little-endian.
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; ELEM_BYTES] {
        self.to_u128().to_le_bytes()
    }

    /// The element sixteen bytes hold (inverse of [`Self::to_le_bytes`]);
    /// every sixteen bytes are one.
    #[inline]
    pub const fn from_le_bytes(b: [u8; ELEM_BYTES]) -> Self {
        Self::from_u128(u128::from_le_bytes(b))
    }

    /// A run of elements as their [`Self::to_le_bytes`] images, zero-copy.
    /// Little-endian targets only: there the layout is that image.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn as_bytes(v: &[Self]) -> &[u8] {
        // SAFETY: `F128` is `repr(C, align(16))` with two `u64` fields, `lo`
        // first: exactly `ELEM_BYTES` initialized bytes an element, no padding.
        unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), core::mem::size_of_val(v)) }
    }

    /// Multiplicative inverse, `None` for zero.
    #[inline]
    pub fn invert(self) -> Option<Self> {
        if self.is_zero() { None } else { Some(self.inv()) }
    }

    /// The Frobenius power `x^(2^k)`, `k` taken mod 128; for `k > 64`
    /// computed as `128 − k` square roots ([`Self::sqrt`]).
    pub fn frobenius(self, k: u32) -> Self {
        if self.is_zero() || self == Self::ONE {
            return self;
        }
        let k = k % 128;
        let mut x = self;
        if k > 64 {
            for _ in k..128 {
                x = x.sqrt();
            }
            return x;
        }
        for _ in 0..k {
            x = x.square();
        }
        x
    }

    /// The square root, `x^(2^127)`: with `a = E(x²) + x·O(x²)` (`E`, `O`
    /// the even- and odd-indexed coefficients) the root is `E(x) + √x·O(x)`.
    pub fn sqrt(self) -> Self {
        // Bit `2i` of `w` to bit `i`.
        fn evens(w: u64) -> u64 {
            let mut x = w & 0x5555_5555_5555_5555;
            x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
            x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
            x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
            x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
            (x | (x >> 16)) & 0x0000_0000_ffff_ffff
        }
        static ROOT_X: std::sync::OnceLock<F128> = std::sync::OnceLock::new();
        let root_x = *ROOT_X.get_or_init(|| (0..127).fold(F128::new(2, 0), |s, _| s.square()));
        let e = F128::new(evens(self.lo) | evens(self.hi) << 32, 0);
        let o = F128::new(evens(self.lo >> 1) | evens(self.hi >> 1) << 32, 0);
        e + o * root_x
    }
}

#[cfg(test)]
mod frobenius_tests {
    use super::*;

    /// The Frobenius by square roots past half a turn is the Frobenius by
    /// squarings: every power, at random elements and at the fixed ones.
    #[test]
    fn frobenius_by_roots_is_frobenius_by_squares() {
        let mut r = crate::testing::SplitMix(0x5047);
        let squares = |mut x: F128, m: u32| {
            for _ in 0..m {
                x = x.square();
            }
            x
        };
        for x in [F128::ZERO, F128::ONE, F128::new(2, 0)].into_iter().chain((0..8).map(|_| r.f128())) {
            assert_eq!(x.sqrt().square(), x);
            for m in 0..260 {
                assert_eq!(x.frobenius(m), squares(x, m), "x^(2^{m})");
            }
        }
    }
}

/// Register-level kernels on elements held in NEON vectors (16-byte LE
/// `(lo, hi)`, the `F128` layout).
///
/// # Safety
///
/// The functions are `unsafe` only because the NEON/PMULL intrinsics are;
/// the module is gated on `target_feature = "aes"`, so callers have no
/// precondition. `F128` ↔ `uint8x16_t` transmutes reinterpret two 16-byte
/// types of identical layout.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub mod neon {
    use super::{F128, ghash_reduce};
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn pmull(a: u64, b: u64) -> uint64x2_t {
        // SAFETY: callers are compiled with the `aes` target feature.
        unsafe { core::mem::transmute::<u128, uint64x2_t>(vmull_p64(a, b)) }
    }

    /// Reduced product of two elements held as vectors (4 product PMULLs,
    /// 2 reduction PMULLs).
    /// # Safety
    /// None for callers ([module docs](self)).
    #[inline(always)]
    pub unsafe fn mul(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe {
            let a = vreinterpretq_u64_u8(a);
            let b = vreinterpretq_u64_u8(b);
            let (alo, ahi) = (vgetq_lane_u64::<0>(a), vgetq_lane_u64::<1>(a));
            let (blo, bhi) = (vgetq_lane_u64::<0>(b), vgetq_lane_u64::<1>(b));
            let zero = vdupq_n_u64(0);
            let t0 = pmull(alo, blo);
            let t1 = veorq_u64(pmull(alo, bhi), pmull(ahi, blo));
            let t2 = pmull(ahi, bhi);
            // t1 += x^64 · t2 (mod p)
            let t1 = veorq_u64(t1, vextq_u64::<1>(zero, t2));
            let t1 = veorq_u64(t1, pmull(vgetq_lane_u64::<1>(t2), 0x87));
            // t0 += x^64 · t1 (mod p)
            let t0 = veorq_u64(t0, vextq_u64::<1>(zero, t1));
            let t0 = veorq_u64(t0, pmull(vgetq_lane_u64::<1>(t1), 0x87));
            vreinterpretq_u8_u64(t0)
        }
    }

    /// Unreduced 256-bit product as two vectors `(h, l)`: `l = (r0, r1)`,
    /// `h = (r2, r3)`, cross terms folded in. XOR-accumulate many, then
    /// [`reduce`] once.
    /// # Safety
    /// None for callers ([module docs](self)).
    #[inline(always)]
    pub unsafe fn schoolbook(a: uint8x16_t, b: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
        unsafe {
            let a = vreinterpretq_u64_u8(a);
            let b = vreinterpretq_u64_u8(b);
            let (alo, ahi) = (vgetq_lane_u64::<0>(a), vgetq_lane_u64::<1>(a));
            let (blo, bhi) = (vgetq_lane_u64::<0>(b), vgetq_lane_u64::<1>(b));
            let zero = vdupq_n_u64(0);
            let ll = pmull(alo, blo);
            let hh = pmull(ahi, bhi);
            let cross = veorq_u64(pmull(alo, bhi), pmull(ahi, blo));
            // l = ll ^ (0, cross.lo); h = hh ^ (cross.hi, 0)
            let l = veorq_u64(ll, vextq_u64::<1>(zero, cross));
            let h = veorq_u64(hh, vextq_u64::<1>(cross, zero));
            (vreinterpretq_u8_u64(h), vreinterpretq_u8_u64(l))
        }
    }

    /// `a²`: the two diagonal PMULLs and one reduction (no cross terms over
    /// GF(2)).
    /// # Safety
    /// None for callers ([module docs](self)).
    #[inline(always)]
    pub(crate) unsafe fn square(a: F128) -> F128 {
        unsafe {
            let (l, h) = (pmull(a.lo, a.lo), pmull(a.hi, a.hi));
            reduce(vreinterpretq_u8_u64(h), vreinterpretq_u8_u64(l))
        }
    }

    /// Reduce an accumulated `(h, l)` pair to an element.
    /// # Safety
    /// None for callers ([module docs](self)).
    #[inline(always)]
    pub unsafe fn reduce(h: uint8x16_t, l: uint8x16_t) -> F128 {
        unsafe {
            let h = vreinterpretq_u64_u8(h);
            let l = vreinterpretq_u64_u8(l);
            ghash_reduce(vgetq_lane_u64::<0>(l), vgetq_lane_u64::<1>(l), vgetq_lane_u64::<0>(h), vgetq_lane_u64::<1>(h))
        }
    }

    /// [`reduce`], returned as a vector.
    /// # Safety
    /// None for callers ([module docs](self)).
    #[inline(always)]
    pub unsafe fn reduce_vec(h: uint8x16_t, l: uint8x16_t) -> uint8x16_t {
        unsafe { to_vec(reduce(h, l)) }
    }

    /// Element to vector (same 16-byte layout).
    /// # Safety
    /// None for callers ([module docs](self)).
    #[inline(always)]
    pub unsafe fn to_vec(x: F128) -> uint8x16_t {
        unsafe { core::mem::transmute::<F128, uint8x16_t>(x) }
    }

    /// Vector to element (same 16-byte layout).
    /// # Safety
    /// None for callers ([module docs](self)).
    #[inline(always)]
    pub unsafe fn from_vec(v: uint8x16_t) -> F128 {
        unsafe { core::mem::transmute::<uint8x16_t, F128>(v) }
    }

    /// **Products by a fixed element** `t`: with `s = t·x^64 mod p`
    /// precomputed, `v·t = v.lo·t + v.hi·s` is four independent PMULLs into
    /// a 192-bit sum and one reduction PMULL of its top word (`r_3·x^128 ≡
    /// r_3·(x^7 + x^2 + x + 1)`, at most 71 bits, inside 128) — against the
    /// general product's four and two dependent reductions. The operands
    /// are kept lane-arranged so every PMULL reads its words in place
    /// (`pmull` takes lane 0 of both, `pmull2` lane 1): `t`, `t` swapped,
    /// `s`, `s` swapped. Building one costs one PMULL.
    #[derive(Clone, Copy)]
    pub struct MulBy {
        t: uint64x2_t,
        t_sw: uint64x2_t,
        s: uint64x2_t,
        s_sw: uint64x2_t,
    }

    impl MulBy {
        /// The operands of `t`.
        /// # Safety
        /// None for callers ([module docs](self)).
        #[inline(always)]
        pub unsafe fn new(t: F128) -> Self {
            unsafe {
                // s = t·x^64: (t.hi·x^128 → t.hi·0x87) + t.lo·x^64.
                let h = vreinterpretq_u64_p128(vmull_p64(t.hi, 0x87));
                let s = veorq_u64(h, vcombine_u64(vdup_n_u64(0), vcreate_u64(t.lo)));
                let t = vreinterpretq_u64_u8(to_vec(t));
                Self { t, t_sw: vextq_u64::<1>(t, t), s, s_sw: vextq_u64::<1>(s, s) }
            }
        }

        /// `t·v`, element in a vector.
        /// # Safety
        /// None for callers ([module docs](self)).
        #[inline(always)]
        pub unsafe fn mul(&self, v: uint64x2_t) -> uint64x2_t {
            unsafe {
                let p = |a: uint64x2_t| vreinterpretq_p64_u64(a);
                let lo = |a: uint64x2_t, b: uint64x2_t| vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b)));
                let hi = |a: uint64x2_t, b: uint64x2_t| vreinterpretq_u64_p128(vmull_high_p64(p(a), p(b)));
                // Words 0-1 and words 1-2 of the 192-bit sum.
                let low = veorq_u64(lo(v, self.t), hi(v, self.s_sw));
                let mid = veorq_u64(lo(v, self.t_sw), hi(v, self.s));
                let r = veorq_u64(low, vextq_u64::<1>(vdupq_n_u64(0), mid));
                veorq_u64(r, hi(mid, vdupq_n_u64(0x87)))
            }
        }

        /// `t·v` on elements.
        /// # Safety
        /// None for callers ([module docs](self)).
        #[inline(always)]
        #[cfg(any(test, feature = "testing"))]
        pub unsafe fn mul_f128(&self, v: F128) -> F128 {
            unsafe { from_vec(vreinterpretq_u8_u64(self.mul(vreinterpretq_u64_u8(to_vec(v))))) }
        }
    }

    /// [`MulBy`] for a half-width constant (`t.hi == 0`): `v·t = v.lo·t +
    /// v.hi·t·x^64`, two PMULLs into words 0-1 and 1-2 and the one
    /// reduction PMULL.
    #[derive(Clone, Copy)]
    pub struct MulByHalf {
        t: uint64x2_t,
    }

    impl MulByHalf {
        /// The operand of `t`, which must have `t.hi == 0`.
        /// # Safety
        /// None for callers ([module docs](self)).
        #[inline(always)]
        pub unsafe fn new(t: F128) -> Self {
            debug_assert_eq!(t.hi, 0, "MulByHalf takes a half-width constant");
            unsafe { Self { t: vdupq_n_u64(t.lo) } }
        }

        /// `t·v`, element in a vector.
        /// # Safety
        /// None for callers ([module docs](self)).
        #[inline(always)]
        pub unsafe fn mul(&self, v: uint64x2_t) -> uint64x2_t {
            unsafe {
                let low = vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64::<0>(v), vgetq_lane_u64::<0>(self.t)));
                let mid = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(v), vreinterpretq_p64_u64(self.t)));
                let r = veorq_u64(low, vextq_u64::<1>(vdupq_n_u64(0), mid));
                let k = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
                veorq_u64(r, vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(mid), k)))
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        use crate::testing::Xorshift;

        #[test]
        fn vector_kernels_match_scalar() {
            let mut s = Xorshift(0x5eed_1234);
            for _ in 0..1000 {
                let (a, b, c, d) = (s.f128(), s.f128(), s.f128(), s.f128());
                unsafe {
                    let av = to_vec(a);
                    let bv = to_vec(b);
                    assert_eq!(from_vec(mul(av, bv)), a * b);
                    // MAC: a*b + c*d, reduced once.
                    let (h1, l1) = schoolbook(av, bv);
                    let (h2, l2) = schoolbook(to_vec(c), to_vec(d));
                    let r = reduce(veorq_u8(h1, h2), veorq_u8(l1, l2));
                    assert_eq!(r, a * b + c * d);
                    assert_eq!(from_vec(reduce_vec(h1, l1)), a * b);
                    assert_eq!(MulBy::new(a).mul_f128(b), a * b);
                    let half = F128::new(a.lo, 0);
                    let got = from_vec(vreinterpretq_u8_u64(MulByHalf::new(half).mul(vreinterpretq_u64_u8(bv))));
                    assert_eq!(got, half * b);
                }
                // The constants whose images wrap the modulus.
                let edge = [F128::ONE, F128::new(1 << 63, 0), F128::new(0, 1 << 63), F128::new(u64::MAX, u64::MAX)];
                for &a in &edge {
                    for &b in &edge {
                        assert_eq!(unsafe { MulBy::new(a).mul_f128(b) }, a * b);
                    }
                }
            }
        }
    }
}
