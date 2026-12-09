//! The aarch64 + PMULL butterflies. Elements stay in NEON registers from
//! load to store, and each run sharing a twiddle multiplies through a
//! product by that fixed element ([`MulBy`], or [`MulByHalf`] when the
//! twiddle is half-width): four product PMULLs and one reduction PMULL
//! (two and one half-width), against the general product's six with two
//! dependent reductions and a round trip through general registers.
//! Measured on M1 Max: 0.9 ns a butterfly against 2.6-2.9 ns.

use core::arch::aarch64::*;

use morps_field::neon::{MulBy, MulByHalf};
use morps_field::{F128, ZipEq};

#[inline(always)]
unsafe fn ld(p: *const F128) -> uint64x2_t {
    // SAFETY: `F128` is 16 bytes, 16-aligned; callers pass in-bounds pointers.
    unsafe { vld1q_u64(p as *const u64) }
}

#[inline(always)]
unsafe fn st(p: *mut F128, x: uint64x2_t) {
    // SAFETY: as `ld`.
    unsafe { vst1q_u64(p as *mut u64, x) }
}

/// `u += t·v; v += u` over two equal runs, `mul` the product by `t`; four
/// butterflies an iteration so their PMULL chains overlap.
#[inline(always)]
unsafe fn halves_with(top: &mut [F128], bot: &mut [F128], mul: impl Fn(uint64x2_t) -> uint64x2_t) {
    debug_assert_eq!(top.len(), bot.len());
    let n = top.len();
    let (tp, bp) = (top.as_mut_ptr(), bot.as_mut_ptr());
    // SAFETY: every index is below `n`, the length of both runs, which
    // are distinct `&mut` slices.
    unsafe {
        let one = |i: usize| {
            let v = ld(bp.add(i));
            let u = veorq_u64(ld(tp.add(i)), mul(v));
            st(tp.add(i), u);
            st(bp.add(i), veorq_u64(v, u));
        };
        let mut i = 0;
        while i + 4 <= n {
            for k in 0..4 {
                one(i + k);
            }
            i += 4;
        }
        while i < n {
            one(i);
            i += 1;
        }
    }
}

/// The forward butterfly over two runs sharing `twiddle`: an addition at a
/// zero twiddle, the half-width product at `twiddle.hi == 0`.
#[inline]
pub(super) fn butterfly_halves(top: &mut [F128], bot: &mut [F128], twiddle: F128) {
    // SAFETY: the module is compiled only with the `aes` target feature.
    unsafe {
        if twiddle == F128::ZERO {
            for (u, v) in top.iter().zip_eq(bot.iter_mut()) {
                *v += *u;
            }
        } else if twiddle.hi == 0 {
            let m = MulByHalf::new(twiddle);
            halves_with(top, bot, |v| m.mul(v));
        } else {
            let m = MulBy::new(twiddle);
            halves_with(top, bot, |v| m.mul(v));
        }
    }
}

/// Two fused layers over four equal runs: layer `L` butterflies `(a, c)`
/// and `(b, d)` by `t_outer`, layer `L + 1` then `(a, b)` by `t_inner_a`
/// and `(c, d)` by `t_inner_b`.
pub(super) fn butterfly_fused_2layer(a: &mut [F128], b: &mut [F128], c: &mut [F128], d: &mut [F128], t_outer: F128, t_inner_a: F128, t_inner_b: F128) {
    let n = a.len();
    debug_assert!(b.len() == n && c.len() == n && d.len() == n);
    let (pa, pb, pc, pd) = (a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr());
    // SAFETY: `aes` is compiled in; every index is below `n`, the length of
    // the four distinct runs.
    unsafe {
        let (mo, ma, mb) = (MulBy::new(t_outer), MulBy::new(t_inner_a), MulBy::new(t_inner_b));
        let one = |i: usize| {
            let (xa, xb, xc, xd) = (ld(pa.add(i)), ld(pb.add(i)), ld(pc.add(i)), ld(pd.add(i)));
            let xa = veorq_u64(xa, mo.mul(xc));
            let xc = veorq_u64(xc, xa);
            let xb = veorq_u64(xb, mo.mul(xd));
            let xd = veorq_u64(xd, xb);
            let xa = veorq_u64(xa, ma.mul(xb));
            let xb = veorq_u64(xb, xa);
            let xc = veorq_u64(xc, mb.mul(xd));
            let xd = veorq_u64(xd, xc);
            st(pa.add(i), xa);
            st(pb.add(i), xb);
            st(pc.add(i), xc);
            st(pd.add(i), xd);
        };
        let mut i = 0;
        while i + 2 <= n {
            one(i);
            one(i + 1);
            i += 2;
        }
        if i < n {
            one(i);
        }
    }
}
