//! Runs of products by one fixed element, which the commitment's and the
//! matrix file's closed forms and the eq table share: [`fold_halves`],
//! [`axpy`], [`eq_double`]. The element stays in registers
//! ([`crate::neon::MulBy`]) where the field has a carry-less multiply;
//! elsewhere the run takes its product from
//! [`by_constant!`](crate::by_constant), tables when it is long enough.
//! [`Acc256`] is the deferred-reduction dot product the eq tables
//! ([`crate::split_eq`]) and the provers' sums share.

use crate::F128;
#[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
use crate::ZipEq;

/// Runs `step` at every index below `n`, four an iteration so the PMULL
/// chains of consecutive indices overlap (each step a product by a fixed
/// element, [`crate::neon::MulBy`]).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
pub fn unroll4(n: usize, step: impl Fn(usize)) {
    let mut j = 0;
    while j + 4 <= n {
        for k in 0..4 {
            step(j + k);
        }
        j += 4;
    }
    while j < n {
        step(j);
        j += 1;
    }
}

/// Deferred-reduction accumulator for `Σ a_i · b_i`: products are
/// XOR-accumulated as unreduced 256-bit values, reduced once.
#[derive(Clone, Copy)]
pub struct Acc256 {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    hi: std::arch::aarch64::uint8x16_t,
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    lo: std::arch::aarch64::uint8x16_t,
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    v: crate::F256Unreduced,
}

impl Acc256 {
    /// The empty sum.
    #[inline(always)]
    pub fn zero() -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        unsafe {
            use std::arch::aarch64::*;
            Acc256 { hi: vdupq_n_u8(0), lo: vdupq_n_u8(0) }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
        {
            Acc256 { v: crate::F256Unreduced::ZERO }
        }
    }

    /// `acc += a * b`, unreduced.
    #[inline(always)]
    pub fn mac(&mut self, a: F128, b: F128) {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        unsafe {
            use std::arch::aarch64::*;
            let (h, l) = crate::neon::schoolbook(crate::neon::to_vec(a), crate::neon::to_vec(b));
            self.hi = veorq_u8(self.hi, h);
            self.lo = veorq_u8(self.lo, l);
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
        {
            self.v ^= a.mul_unreduced(b);
        }
    }

    /// One reduction of the whole sum.
    #[inline(always)]
    pub fn reduce(self) -> F128 {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        unsafe {
            crate::neon::reduce(self.hi, self.lo)
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
        {
            self.v.reduce()
        }
    }
}

/// `lo[j] ← lo[j] + r·(lo[j] + hi[j])`: one MLE fold step's loop
/// on one pair of matching chunks of the two halves, so a caller can run
/// it chunk by chunk in parallel.
pub fn fold_halves(lo: &mut [F128], hi: &[F128], r: F128) {
    assert_eq!(lo.len(), hi.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        use std::arch::aarch64::*;
        let p = lo.as_mut_ptr() as *mut u64;
        let q = hi.as_ptr() as *const u64;
        let m = crate::neon::MulBy::new(r);
        unroll4(lo.len(), |j| {
            let a = vld1q_u64(p.add(2 * j));
            let b = vld1q_u64(q.add(2 * j));
            vst1q_u64(p.add(2 * j), veorq_u64(a, m.mul(veorq_u64(a, b))));
        });
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    crate::by_constant!(r, lo.len(), |mul| for (a, &b) in lo.iter_mut().zip_eq(hi) {
        *a += mul(*a + b);
    });
}

/// `out[i] += c·src[i]`: a scaled add with the element kept in registers
/// (the reduced multiply inline, where `F128`'s `*` is a call), so a
/// streamed weight's per-index multiply costs the multiply alone.
pub fn axpy(out: &mut [F128], c: F128, src: &[F128]) {
    assert_eq!(out.len(), src.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        use std::arch::aarch64::*;
        let p = out.as_mut_ptr() as *mut u64;
        let q = src.as_ptr() as *const u64;
        let m = crate::neon::MulBy::new(c);
        unroll4(out.len(), |j| {
            let a = vld1q_u64(p.add(2 * j));
            vst1q_u64(p.add(2 * j), veorq_u64(a, m.mul(vld1q_u64(q.add(2 * j)))));
        });
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    crate::by_constant!(c, out.len(), |mul| for (o, &v) in out.iter_mut().zip_eq(src) {
        *o += mul(v);
    });
}

/// `hi[j] ← a·lo[j]; lo[j] ← lo[j] + hi[j]`: one doubling step of an eq
/// table over a run (`lo` becomes `(1 + a)·lo`).
pub fn eq_double(a: F128, lo: &mut [F128], hi: &mut [F128]) {
    assert_eq!(lo.len(), hi.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        use std::arch::aarch64::*;
        let p = lo.as_mut_ptr() as *mut u64;
        let q = hi.as_mut_ptr() as *mut u64;
        let m = crate::neon::MulBy::new(a);
        unroll4(lo.len(), |j| {
            let x = vld1q_u64(p.add(2 * j));
            let y = m.mul(x);
            vst1q_u64(q.add(2 * j), y);
            vst1q_u64(p.add(2 * j), veorq_u64(x, y));
        });
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    crate::by_constant!(a, lo.len(), |mul| for (l, h) in lo.iter_mut().zip_eq(hi.iter_mut()) {
        let high = mul(*l);
        *h = high;
        *l += high;
    });
}

/// Every element of `v` inverted in place, by prefix products: one
/// inversion and three products an element. `None`, and `v` untouched,
/// when an element is zero.
pub fn invert_all(v: &mut [F128]) -> Option<()> {
    let mut prefix = Vec::with_capacity(v.len());
    let mut acc = F128::ONE;
    for &x in v.iter() {
        prefix.push(acc);
        acc *= x;
    }
    let mut inv = acc.invert()?;
    for k in (0..v.len()).rev() {
        let xk = inv * prefix[k];
        inv *= v[k];
        v[k] = xk;
    }
    Some(())
}
