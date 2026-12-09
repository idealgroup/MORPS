//! The software fallback — a 64×64 carry-less multiply from ordinary
//! integer multiplies, and the kernels built on it. The parent module
//! selects this file (as `software`) when neither PMULL nor PCLMULQDQ is
//! available at compile time, and on every target it is the reference
//! the hardware variants are checked against.

use super::{F128, F256Unreduced, ghash_reduce};

/// 64×64 carry-less product into 128 bits (lo, hi): integer multiplies
/// "with holes" (BearSSL's `bmul`) and one Karatsuba step. Inlined: a
/// field product is three of these, and a call each across the crate
/// boundary was measurable.
#[inline]
pub fn clmul64(a: u64, b: u64) -> (u64, u64) {
    // 32×32: operands masked to every fourth bit, so carries land in the holes.
    #[inline(always)]
    fn bmul(x: u32, y: u32) -> u64 {
        const M: [u64; 4] = [0x1111_1111_1111_1111, 0x2222_2222_2222_2222, 0x4444_4444_4444_4444, 0x8888_8888_8888_8888];
        let (x, y) = (x as u64, y as u64);
        let (x, y) = (M.map(|m| x & m), M.map(|m| y & m));
        (0..4).fold(0, |r, k| r | (0..4).fold(0, |z, i| z ^ x[i].wrapping_mul(y[(k + 4 - i) % 4])) & M[k])
    }
    let (a0, a1) = (a as u32, (a >> 32) as u32);
    let (b0, b1) = (b as u32, (b >> 32) as u32);
    let (lo, hi) = (bmul(a0, b0), bmul(a1, b1));
    let mid = bmul(a0 ^ a1, b0 ^ b1) ^ lo ^ hi;
    (lo ^ (mid << 32), hi ^ (mid >> 32))
}

/// Full 256-bit carry-less product `a · b`, no reduction: one Karatsuba
/// step, three [`clmul64`] where the schoolbook form takes four.
#[inline]
pub fn ghash_mul_unreduced(a: F128, b: F128) -> F256Unreduced {
    let (ll_lo, ll_hi) = clmul64(a.lo, b.lo);
    let (hh_lo, hh_hi) = clmul64(a.hi, b.hi);
    let (m_lo, m_hi) = clmul64(a.lo ^ a.hi, b.lo ^ b.hi);
    let (m_lo, m_hi) = (m_lo ^ ll_lo ^ hh_lo, m_hi ^ ll_hi ^ hh_hi);
    F256Unreduced { r0: ll_lo, r1: ll_hi ^ m_lo, r2: hh_lo ^ m_hi, r3: hh_hi }
}

/// Reduced product `a · b` modulo x^128 + x^7 + x^2 + x + 1.
#[inline]
pub fn ghash_mul(a: F128, b: F128) -> F128 {
    let u = ghash_mul_unreduced(a, b);
    ghash_reduce(u.r0, u.r1, u.r2, u.r3)
}

/// Dedicated square: over GF(2) squaring spreads the bits (bit `i` to bit
/// `2i`), so no multiply at all, then one reduction.
#[inline]
pub fn ghash_square(a: F128) -> F128 {
    ghash_reduce(spread(a.lo as u32), spread((a.lo >> 32) as u32), spread(a.hi as u32), spread((a.hi >> 32) as u32))
}

/// Bit `i` of `x` to bit `2i`, zeros between: the square of `x` as a
/// polynomial over GF(2).
#[inline(always)]
fn spread(x: u32) -> u64 {
    let mut x = x as u64;
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}
