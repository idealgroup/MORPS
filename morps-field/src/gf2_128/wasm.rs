//! The wasm kernel — the software product's integer multiplies with holes
//! ([`super::software`]) taken two an instruction
//! (`i64x2.extmul_{low,high}_i32x4_u`), since wasm has no carry-less
//! multiply. The parent module selects this file on `wasm32` with
//! `simd128`. Constant-time, as the software product is, and 72 vector
//! multiplies where the portable 32-bit fallback takes 144 scalar ones
//! (96 on AArch64 with hardware bit-reverse).

use super::{F128, F256Unreduced};
use core::arch::wasm32::*;

/// Class `k` of a 32-bit limb: every fourth bit from bit `k`, so the
/// integer product of two classes carries into the holes between.
const M: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x4444_4444, 0x8888_8888];

/// The carry-less products from their four classes of integer products:
/// class `k`'s bits of `class(k)`, in each 64-bit lane. Three selects: two
/// classes a pair by the pair's even bits, then the pairs by their two low
/// bits of four.
#[inline(always)]
fn holes(class: impl Fn(usize) -> v128) -> v128 {
    let pair = |a, b| v128_bitselect(class(a), class(b), u32x4_splat(M[0] | M[2]));
    v128_bitselect(pair(0, 1), pair(2, 3), u32x4_splat(M[0] | M[1]))
}

/// The four carry-less products `x_i·y_i` of the operands' 32-bit lanes,
/// 64 bits each: lanes 0 and 1, then lanes 2 and 3.
#[inline(always)]
fn quad(x: v128, y: v128) -> (v128, v128) {
    let (xm, ym) = (M.map(|m| v128_and(x, u32x4_splat(m))), M.map(|m| v128_and(y, u32x4_splat(m))));
    let half = |mul: fn(v128, v128) -> v128| holes(|k| (0..4).fold(u64x2_splat(0), |z, i| v128_xor(z, mul(xm[i], ym[(k + 4 - i) % 4]))));
    (half(|a, b| u64x2_extmul_low_u32x4(a, b)), half(|a, b| u64x2_extmul_high_u32x4(a, b)))
}

/// One carry-less product of two 32-bit values, each held in every lane:
/// the XOR of the result's two lanes.
#[inline(always)]
fn single(x: v128, y: v128) -> v128 {
    let xm = v128_and(x, u32x4(M[0], M[1], M[2], M[3]));
    holes(|k| {
        let yk = v128_and(y, u32x4(M[k], M[(k + 3) % 4], M[(k + 2) % 4], M[(k + 1) % 4]));
        v128_xor(u64x2_extmul_low_u32x4(xm, yk), u64x2_extmul_high_u32x4(xm, yk))
    })
}

/// Full 256-bit carry-less product `a · b`, no reduction: Karatsuba twice
/// over 32-bit limbs, its nine limb products two [`quad`]s and a
/// [`single`].
#[inline(always)]
pub fn mul_unreduced(a: F128, b: F128) -> F256Unreduced {
    let z = u64x2_splat(0);
    // A 64-bit lane placed at bit 32 of the 128.
    let at32_0 = |v| i8x16_shuffle::<16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 16, 16, 16, 16>(v, z);
    let at32_1 = |v| i8x16_shuffle::<16, 16, 16, 16, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 16, 16>(v, z);
    // Limbs `[v0, v1, v2, v3]` to `[v0 + v1, v2 + v3, c0, c1]`, `c = lo + hi`.
    let sums = |v| v128_xor(i32x4_shuffle::<0, 2, 0, 1>(v, v), i32x4_shuffle::<1, 3, 2, 3>(v, v));
    // `c0 + c1` in lane 2, then in every lane.
    let top = |v| {
        let s = v128_xor(v, i32x4_shuffle::<1, 0, 3, 2>(v, v));
        i32x4_shuffle::<2, 2, 2, 2>(s, s)
    };
    // Opaque operands: an operand's masks hoisted out of a loop that holds
    // it fixed cost V8 the vector gain.
    let (a, b) = (core::hint::black_box(a), core::hint::black_box(b));
    let (a, b) = (u64x2(a.lo, a.hi), u64x2(b.lo, b.hi));
    let (a2, b2) = (sums(a), sums(b));
    // The outer products of `lo·lo` and `hi·hi`, then their middles' and
    // `c·d`'s outer products.
    let (l1, h1) = quad(a, b);
    let (l2, h2) = quad(a2, b2);
    let mid = v128_xor(l2, v128_xor(i64x2_shuffle::<0, 2>(l1, h1), i64x2_shuffle::<1, 3>(l1, h1)));
    let (ll, hh) = (v128_xor(l1, at32_0(mid)), v128_xor(h1, at32_1(mid)));
    let t = v128_xor(single(top(a2), top(b2)), h2);
    let m = v128_xor(v128_xor(h2, v128_xor(at32_0(t), at32_1(t))), v128_xor(ll, hh));
    let (lo, hi) = (v128_xor(ll, i64x2_shuffle::<2, 0>(m, z)), v128_xor(hh, i64x2_shuffle::<1, 2>(m, z)));
    F256Unreduced { r0: u64x2_extract_lane::<0>(lo), r1: u64x2_extract_lane::<1>(lo), r2: u64x2_extract_lane::<0>(hi), r3: u64x2_extract_lane::<1>(hi) }
}
