//! **Products by a fixed element, by table**, for targets without a
//! carry-less multiply (wasm among them).
//!
//! `v ↦ c·v` is F₂-linear, so it is fixed by the images `c·x^i` of the
//! basis: [`MulBy`] holds the subset sums of each nibble's four images and
//! applies as one lookup a nibble. The build pays only over a run of at
//! least [`MIN_RUN`] products by one constant (an NTT twiddle over its block,
//! an `eq` step over its half, a fold challenge over its table).
//! [`MulByBytes`] is the same by the byte, half the lookups from larger
//! tables, for a run of at least [`MIN_RUN_BYTES`]; [`by_constant!`](crate::by_constant)
//! picks between them and the plain product by the run's length.
//!
//! **Not constant-time in `v`**: the lookup index is the variable operand,
//! so where `v` is secret the access pattern depends on it; the software
//! product they replace is constant-time. Where [`SOFTWARE`] is false no
//! caller takes the tables.

use crate::{F128, mul_by_x};

/// Whether the field's products are integer multiplies with holes (no
/// PMULL or PCLMULQDQ at compile time; wasm's vector kernel included): the
/// only case where the tables pay.
pub const SOFTWARE: bool = !cfg!(any(all(target_arch = "aarch64", target_feature = "aes"), all(target_arch = "x86_64", target_feature = "pclmulqdq"),));

/// The fewest products by one `F128` constant worth a [`MulBy`], chosen
/// above the run where the tables break even with the software product.
pub const MIN_RUN: usize = 32;

/// The fewest products by one constant worth a [`MulByBytes`]: its build
/// costs more than a [`MulBy`]'s and each product less, and this is above
/// the run where the two break even.
pub const MIN_RUN_BYTES: usize = 1024;

/// The tables of `c` over windows of `log2 E` bits, `N` of them covering
/// the 128: its basis images by doubling, then each window's subset sums.
#[inline]
fn fill<const E: usize, const N: usize>(t: &mut [[F128; E]; N], c: F128) {
    let mut img = c;
    for tk in t.iter_mut() {
        for bit in 0..E.trailing_zeros() {
            let h = 1 << bit;
            for e in 0..h {
                tk[h + e] = tk[e] + img;
            }
            img = mul_by_x(img);
        }
    }
}

/// `c·v` off [`fill`]'s tables: one lookup a window, the low word's
/// windows in the first half of the tables.
#[inline(always)]
fn apply<const E: usize, const N: usize>(t: &[[F128; E]; N], v: F128) -> F128 {
    let (w, half) = (E.trailing_zeros() as usize, N / 2);
    let mut acc = F128::ZERO;
    for k in 0..half {
        acc += t[k][(v.lo >> (w * k)) as usize & (E - 1)];
        acc += t[half + k][(v.hi >> (w * k)) as usize & (E - 1)];
    }
    acc
}

/// `c·v` for a fixed `c ∈ F128`: 32 nibble tables of 16 entries (8 KiB).
pub struct MulBy {
    t: [[F128; 16]; 32],
}

impl MulBy {
    /// The tables of `c`.
    #[inline]
    pub fn new(c: F128) -> Self {
        let mut t = [[F128::ZERO; 16]; 32];
        fill(&mut t, c);
        Self { t }
    }

    /// `c·v`.
    #[inline(always)]
    pub fn mul(&self, v: F128) -> F128 {
        apply(&self.t, v)
    }
}

/// `c·v` for a fixed `c ∈ F128`: 16 byte tables of 256 entries (64 KiB,
/// on the heap).
pub struct MulByBytes {
    t: Box<[[F128; 256]; 16]>,
}

impl MulByBytes {
    /// The tables of `c`.
    pub fn new(c: F128) -> Self {
        let mut t: Box<[[F128; 256]; 16]> = vec![[F128::ZERO; 256]; 16].try_into().expect("sixteen tables");
        fill(&mut t, c);
        Self { t }
    }

    /// `c·v`.
    #[inline(always)]
    pub fn mul(&self, v: F128) -> F128 {
        apply(&self.t, v)
    }
}

/// `$body` with `$mul` the product by `$c`, chosen for a run of `$n`
/// products by it: [`MulByBytes`] from [`MIN_RUN_BYTES`], [`MulBy`] from
/// [`MIN_RUN`], the plain product below them and wherever the field has a
/// carry-less multiply.
#[macro_export]
macro_rules! by_constant {
    ($c:expr, $n:expr, |$mul:ident| $body:expr) => {{
        let (c, n): ($crate::F128, usize) = ($c, $n);
        if $crate::cmul::SOFTWARE && n >= $crate::cmul::MIN_RUN_BYTES {
            let t = $crate::cmul::MulByBytes::new(c);
            let $mul = |v: $crate::F128| t.mul(v);
            $body
        } else if $crate::cmul::SOFTWARE && n >= $crate::cmul::MIN_RUN {
            let t = $crate::cmul::MulBy::new(c);
            let $mul = |v: $crate::F128| t.mul(v);
            $body
        } else {
            let $mul = |v: $crate::F128| c * v;
            $body
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SplitMix;

    /// A table product is the field product, at random elements and at the
    /// ones whose images wrap the modulus.
    #[test]
    fn a_table_product_is_the_product() {
        let mut r = SplitMix(0xC0);
        let edge = [F128::ZERO, F128::ONE, F128::new(0, 1 << 63), F128::new(u64::MAX, u64::MAX)];
        for i in 0..200 {
            let (a, b) = if i < 16 { (edge[i / 4], edge[i % 4]) } else { (r.f128(), r.f128()) };
            assert_eq!(MulBy::new(a).mul(b), a * b);
            assert_eq!(MulByBytes::new(a).mul(b), a * b);
            for n in [1, MIN_RUN, MIN_RUN_BYTES] {
                assert_eq!(crate::by_constant!(a, n, |mul| mul(b)), a * b);
            }
        }
    }
}
