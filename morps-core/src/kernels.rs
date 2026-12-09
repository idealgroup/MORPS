//! Sumcheck round kernels over [`morps_field::F128`] (the 0x87
//! representation), built on [`morps_field::kernels`] and
//! `morps_field::neon` (`docs/sumcheck-kernels.md` §1–§3): [`round_sums`]
//! and [`round_pass`], one round's sums over tables split lo‖hi, a
//! [`Summand`] naming the terms; `round_pass` also binds the top variable in
//! the same pass. Tables are stored to a prefix, zero past it.
//!
//! Off aarch64+aes the products are the scalar field ops, and a run of at
//! least `morps_field::cmul::MIN_RUN` uses `morps_field::cmul::MulBy` where
//! the multiply is software (`morps_field::cmul::SOFTWARE`).

use crate::F128;
use crate::mle::{PAR_CHUNK, par_cut};
use rayon::prelude::*;

use morps_field::kernels::{Acc256, fold_halves};

/// One sumcheck round's terms over `T` tables, as [`round_sums`] and
/// [`round_pass`] read them: `D` sums accumulated unreduced, nothing for a
/// pair of zero entries. `()` adds nothing: its pass only binds.
pub trait Summand<const T: usize, const D: usize>: Sync {
    /// `acc[d] +=` sum `d`'s terms at the current variable's pairs
    /// `start .. start + len`: `lo[k][i]` and `hi[k][i]` are table `k`'s
    /// entries at `start + i` in its low and high half (`len` the slices'
    /// common length).
    fn add(&self, start: usize, lo: [&[F128]; T], hi: [&[F128]; T], acc: &mut [Acc256; D]);
}

impl<const T: usize> Summand<T, 0> for () {
    fn add(&self, _: usize, _: [&[F128]; T], _: [&[F128]; T], _: &mut [Acc256; 0]) {}
}

/// Pairs a fused round ([`round_pass`]) binds before it sums them, so the
/// sum reads the folded entries from L1.
const FUSE_BLOCK: usize = 256;

/// The high entries of the pairs past a table's stored entries
/// ([`round_sums`]), handed out a piece at a time.
pub static ZEROS: [F128; FUSE_BLOCK] = [F128::ZERO; FUSE_BLOCK];

/// The pairs `x..y` of a round over tables stored to `len` entries of an
/// index space split at `h`, cut where the high entry `h + j` passes `len`:
/// `f(start, count, stored)`, `stored` whether the high entries are, the
/// rest in pieces of at most [`ZEROS`]' length.
fn pieces(x: usize, y: usize, h: usize, len: usize, mut f: impl FnMut(usize, usize, bool)) {
    let m = len.saturating_sub(h).clamp(x, y.max(x));
    if m > x {
        f(x, m - x, true);
    }
    let mut b = m;
    while b < y {
        let e = (b + FUSE_BLOCK).min(y);
        f(b, e - b, false);
        b = e;
    }
}

/// `Σ_c f(range_c)` over `0..n` in tasks of [`PAR_CHUNK`] when
/// [`par_cut`], one call otherwise. Sums are XOR, so the cut cannot change
/// them.
pub fn par_ranges<const D: usize>(n: usize, f: impl Fn(std::ops::Range<usize>) -> [F128; D] + Sync) -> [F128; D] {
    if !par_cut(n) {
        return f(0..n);
    }
    (0..n.div_ceil(PAR_CHUNK))
        .into_par_iter()
        .map(|c| f(c * PAR_CHUNK..((c + 1) * PAR_CHUNK).min(n)))
        .reduce(|| [F128::ZERO; D], |a, b| std::array::from_fn(|d| a[d] + b[d]))
}

/// The round's sums over `T` tables on an index space of `n` entries (a
/// power of two), the current variable the top bit (split lo‖hi), the
/// terms `s`'s. Each table is stored to its first `len ≤ n` entries, one
/// `len` for all, and is zero past it (AGENTS.md §7, the box is an index
/// space): a pair's high entry past `len` reads zero, and the pairs past
/// `len` are skipped. Zero sums at `n = 1` (no round left).
///
/// # Panics
///
/// If `n` is not a power of two, or the tables differ in length or pass `n`.
pub fn round_sums<const T: usize, const D: usize, S: Summand<T, D>>(n: usize, tables: [&[F128]; T], s: &S) -> [F128; D] {
    let len = tables[0].len();
    assert!(n.is_power_of_two() && len <= n && tables.iter().all(|t| t.len() == len), "round tables of one length within the index space");
    let h = n / 2;
    if h == 0 {
        return [F128::ZERO; D];
    }
    par_ranges(len.min(h), |r| {
        let mut acc = [Acc256::zero(); D];
        pieces(r.start, r.end, h, len, |b, k, stored| {
            let hi = if stored { tables.map(|t| &t[h + b..h + b + k]) } else { [&ZEROS[..k]; T] };
            s.add(b, tables.map(|t| &t[b..b + k]), hi, &mut acc);
        });
        acc.map(Acc256::reduce)
    })
}

/// A table's base pointer, handed to the tasks of [`round_pass`], each of
/// which touches its own disjoint ranges.
#[derive(Clone, Copy)]
struct TablePtr(*mut F128);
// SAFETY: `round_pass` writes through it only at ranges no other task
// reads or writes.
unsafe impl Send for TablePtr {}
unsafe impl Sync for TablePtr {}

impl TablePtr {
    /// Bind the top variable at `r` in entries `x..y` of a table stored to
    /// `len` over an index space split at `h`, `t[h + j]` zero past `len`.
    ///
    /// # Safety
    ///
    /// `y ≤ len`, the table holds `len` entries, and no other task touches
    /// `x..y` or reads `h + x..h + y` while this one writes.
    unsafe fn fold(self, x: usize, y: usize, h: usize, len: usize, r: F128) {
        pieces(x, y, h, len, |b, k, stored| unsafe {
            let lo = std::slice::from_raw_parts_mut(self.0.add(b), k);
            let hi = if stored { std::slice::from_raw_parts(self.0.add(h + b) as *const F128, k) } else { &ZEROS[..k] };
            fold_halves(lo, hi, r);
        });
    }
}

/// Bind the top variable of every table at `r` ([`crate::mle::fold_top`]),
/// then the next round's sums over the halved tables ([`round_sums`]), in
/// one pass: each block of the new halves is folded and then summed while
/// in cache. The tables are stored to a prefix as in [`round_sums`], and
/// left on `n / 2` entries stored to `min(len, n / 2)`. Zero sums when the
/// tables are left on one entry.
///
/// # Panics
///
/// As [`round_sums`], or if no variable is left to bind.
pub fn round_pass<const T: usize, const D: usize, S: Summand<T, D>>(n: usize, mut tables: [&mut Vec<F128>; T], r: F128, s: &S) -> [F128; D] {
    let len = tables[0].len();
    assert!(
        n >= 2 && n.is_power_of_two() && len <= n && tables.iter().all(|t| t.len() == len),
        "round tables of one length within the index space, a variable to bind"
    );
    let h = n / 2;
    let kept = len.min(h);
    let ptrs: [TablePtr; T] = std::array::from_fn(|k| TablePtr(tables[k].as_mut_ptr()));
    if h == 1 {
        // SAFETY: one task, `kept ≤ len`.
        for p in ptrs {
            unsafe { p.fold(0, kept, h, len, r) };
        }
        tables.iter_mut().for_each(|t| t.truncate(kept));
        return [F128::ZERO; D];
    }
    // The folded table's halves are `[0, q)` and `[q, h)`, folded from
    // `[0, q) ‖ [h, h + q)` and `[q, h) ‖ [h + q, n)`, stored below `kept`.
    let q = h / 2;
    let out = par_ranges(kept.min(q), |range| {
        let mut acc = [Acc256::zero(); D];
        let mut b = range.start;
        while b < range.end {
            let e = (b + FUSE_BLOCK).min(range.end);
            let hi_end = (q + e).min(kept).max(q + b);
            // SAFETY: this task alone writes `[b, e)` and `[q + b, hi_end)`
            // of each table, and reads `[h + b, h + e)` and
            // `[h + q + b, h + hi_end)` below `len`, which no task writes;
            // `e ≤ kept` and `hi_end ≤ kept`, inside the `len` entries.
            unsafe {
                for p in ptrs {
                    p.fold(b, e, h, len, r);
                    p.fold(q + b, hi_end, h, len, r);
                }
                let at = |x: usize, k: usize| ptrs.map(|p| std::slice::from_raw_parts(p.0.add(x) as *const F128, k));
                pieces(b, e, q, kept, |c, k, stored| s.add(c, at(c, k), if stored { at(q + c, k) } else { [&ZEROS[..k]; T] }, &mut acc));
            }
            b = e;
        }
        acc.map(Acc256::reduce)
    });
    for t in tables.iter_mut() {
        t.truncate(kept);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SplitMix;
    use morps_field::kernels::axpy;

    #[test]
    fn fold_top_is_the_affine_fold() {
        let mut t: Vec<F128> = (0..64u128).map(|i| F128::from_u128(i * 0x9e37_79b9 + 1)).collect();
        let u = t.clone();
        let r = F128::from_u128(0xabcdef);
        crate::mle::fold_top(&mut t, r);
        let want: Vec<F128> = (0..32).map(|j| u[j] + r * (u[j] + u[32 + j])).collect();
        assert_eq!(t, want);
    }

    #[test]
    fn deferred_equals_reduced() {
        let mut s = SplitMix(0x9e37_79b9_7f4a_7c15);
        for len in [1usize, 2, 7, 64, 1000] {
            let a: Vec<F128> = (0..len).map(|_| s.f128()).collect();
            let b: Vec<F128> = (0..len).map(|_| s.f128()).collect();
            let want = morps_field::dot(&a, &b);
            let mut acc = Acc256::zero();
            for (&x, &y) in a.iter().zip(&b) {
                acc.mac(x, y);
            }
            assert_eq!(acc.reduce(), want, "len {len}");
        }
    }

    #[test]
    fn axpy_matches_scalar() {
        let mut s = SplitMix(0xA7_9F11);
        for len in [0usize, 1, 5, 64] {
            let src: Vec<F128> = (0..len).map(|_| s.f128()).collect();
            let mut out: Vec<F128> = (0..len).map(|_| s.f128()).collect();
            let c = s.f128();
            let want: Vec<F128> = out.iter().zip(&src).map(|(&o, &v)| o + c * v).collect();
            axpy(&mut out, c, &src);
            assert_eq!(out, want, "len {len}");
        }
    }

    /// The degree-2 pair `(Σ f₀·g₀, Σ (f₀+f₁)·(g₀+g₁))`, as a [`Summand`].
    struct Pair;
    impl Summand<2, 2> for Pair {
        fn add(&self, _: usize, [f0, g0]: [&[F128]; 2], [f1, g1]: [&[F128]; 2], acc: &mut [Acc256; 2]) {
            for (((&a0, &a1), &b0), &b1) in f0.iter().zip(f1).zip(g0).zip(g1) {
                acc[0].mac(a0, b0);
                acc[1].mac(a0 + a1, b0 + b1);
            }
        }
    }

    /// **A prefix table is its dense table** ([`round_sums`],
    /// [`round_pass`]): tables stored to `len` entries against the plain
    /// loops over the same tables written out with their zero tails, every
    /// round's sums and bound tables down to the landing, serial and on an
    /// eight-thread pool across the fused block and task edges, at
    /// `len = n`, just past `n / 2`, below it, below `n / 4`, and one entry.
    #[test]
    fn a_prefix_table_is_its_dense_table() {
        let mut s = SplitMix(0x9F3E_F1C5);
        let pools = [1, 8].map(|t| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap());
        assert!(pools[1].install(|| par_cut(1 << 15)), "the test must reach the tasks");
        let plain = |f: &[F128], g: &[F128]| {
            let h = f.len() / 2;
            (0..h).fold([F128::ZERO; 2], |c, j| [c[0] + f[j] * g[j], c[1] + (f[j] + f[h + j]) * (g[j] + g[h + j])])
        };
        let dense = |t: &[F128], m: usize| [t, &vec![F128::ZERO; m - t.len()]].concat();
        for nu in [1usize, 2, 3, 10, 17] {
            let n = 1usize << nu;
            for len in [n, n / 2 + 3, n / 2 - 5 * n / 64, 3 * n / 16 + 1, 1].into_iter().filter(|&l| (1..=n).contains(&l)) {
                for pool in &pools {
                    let mut f: Vec<F128> = (0..len).map(|_| s.f128()).collect();
                    let mut g: Vec<F128> = (0..len).map(|_| s.f128()).collect();
                    let (mut fd, mut gd) = (dense(&f, n), dense(&g, n));
                    assert_eq!(pool.install(|| round_sums(n, [&f, &g], &Pair)), plain(&fd, &gd), "sums, nu {nu}, len {len}");
                    let mut m = n;
                    while m > 1 {
                        let r = s.f128();
                        let got = pool.install(|| round_pass(m, [&mut f, &mut g], r, &Pair));
                        crate::mle::fold_top(&mut fd, r);
                        crate::mle::fold_top(&mut gd, r);
                        m /= 2;
                        let want = if m > 1 { plain(&fd, &gd) } else { [F128::ZERO; 2] };
                        assert_eq!(got, want, "pass sums, nu {nu}, len {len}, now {m}");
                        assert_eq!(f.len(), len.min(m), "the stored prefix");
                        assert_eq!((dense(&f, m), dense(&g, m)), (fd.clone(), gd.clone()), "bound tables, nu {nu}, len {len}, now {m}");
                        assert_eq!(pool.install(|| round_sums(m, [&f, &g], &Pair)), want, "unfused sums");
                    }
                }
            }
        }
    }
}
