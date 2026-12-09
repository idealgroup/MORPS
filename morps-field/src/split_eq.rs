//! `eq(p, ·)` held as two half-width tables ([`SplitEq`]), the form
//! `morps-cart`'s nodes and the provers' sparse sums read an eq table in,
//! and [`sum_top`], an eq table's top coordinate summed out.

use crate::{F128, ZipEq, eq_table};

/// `eq(p, ·)` over `2^n` indices as two tables, the low `n/2` coordinates
/// and the rest: `eq(p, x) = lo[x mod 2^h]·hi[x >> h]`, an entry one
/// product, two tables of `2^(n/2)` held instead of one of `2^n`. A walk
/// over consecutive indices reads it a run at a time ([`Self::runs`]: a
/// high entry's indices, their low slice and the high factor), and a
/// sparse sum takes the high factor once a run ([`Self::dot_sorted`]).
#[derive(Clone, Debug)]
pub struct SplitEq {
    lo: Vec<F128>,
    hi: Vec<F128>,
    lo_bits: u32,
}

impl SplitEq {
    /// Over all of `p`, split at its middle.
    pub fn new(p: &[F128]) -> Self {
        let (l, h) = p.split_at(p.len() / 2);
        Self { lo: eq_table(l), hi: eq_table(h), lo_bits: l.len() as u32 }
    }

    /// `eq(p, x)`.
    #[inline]
    pub fn at(&self, x: usize) -> F128 {
        self.lo[x & (self.lo.len() - 1)] * self.hi[x >> self.lo_bits]
    }

    /// Split at coordinate `k`, at most the low half's:
    /// `eq(p, x) = low[x mod 2^k]·rest.at(x >> k)`, each table the low
    /// table summed over the other's coordinates (an `eq` table sums to one).
    pub fn split_low(&self, k: usize) -> (Vec<F128>, Self) {
        assert!(k <= self.lo_bits as usize, "a split eq cut past its low half");
        let mut low = vec![F128::ZERO; 1 << k];
        let lo = self
            .lo
            .chunks(1 << k)
            .map(|c| {
                low.iter_mut().zip_eq(c).for_each(|(l, &x)| *l += x);
                c.iter().fold(F128::ZERO, |a, &x| a + x)
            })
            .collect();
        (low, Self { lo, hi: self.hi.clone(), lo_bits: self.lo_bits - k as u32 })
    }

    /// The indices it spans.
    #[inline]
    pub fn len(&self) -> usize {
        self.lo.len() * self.hi.len()
    }

    /// Never: `eq` over no coordinates spans one index.
    #[inline]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The table entries it holds, both halves.
    pub fn held(&self) -> usize {
        self.lo.len() + self.hi.len()
    }

    /// `idx` cut at the high half's boundaries: per run, its indices, the
    /// low table's slice under them and the high factor.
    #[inline]
    pub fn runs(&self, idx: std::ops::Range<usize>) -> Runs<'_> {
        debug_assert!(idx.end <= self.len(), "a split eq run past its indices");
        Runs { eq: self, at: idx.start, end: idx.end }
    }

    /// `Σ v·eq(p, x)` over `(x, v)` with `x` ascending (grouped by high
    /// half is enough): the low products summed a run, the high factor
    /// once a run.
    #[inline]
    pub fn dot_sorted(&self, it: impl IntoIterator<Item = (usize, F128)>) -> F128 {
        let (mask, sh) = (self.lo.len() - 1, self.lo_bits);
        let mut it = it.into_iter().peekable();
        let mut acc = crate::kernels::Acc256::zero();
        while let Some(&(x, _)) = it.peek() {
            let k = x >> sh;
            let mut g = crate::kernels::Acc256::zero();
            while let Some((x, v)) = it.next_if(|e| e.0 >> sh == k) {
                g.mac(v, self.lo[x & mask]);
            }
            acc.mac(g.reduce(), self.hi[k]);
        }
        acc.reduce()
    }

    /// Sum out the top coordinate (`eq(β, 0) + eq(β, 1) = 1`): of the high
    /// table while it has one, then of the low.
    pub fn sum_top(&mut self) {
        if self.hi.len() > 1 {
            sum_top(&mut self.hi);
        } else {
            self.lo_bits -= 1;
            sum_top(&mut self.lo);
        }
    }
}

/// An eq table's top coordinate summed out: `t[j] ← t[j] + t[j + h]`, the
/// table halved.
pub fn sum_top(t: &mut Vec<F128>) {
    let h = t.len() / 2;
    let (lo, hi) = t.split_at_mut(h);
    for (a, b) in lo.iter_mut().zip_eq(hi.iter()) {
        *a += *b;
    }
    t.truncate(h);
}

/// [`SplitEq::runs`]' runs.
pub struct Runs<'a> {
    eq: &'a SplitEq,
    at: usize,
    end: usize,
}

impl<'a> Iterator for Runs<'a> {
    type Item = (std::ops::Range<usize>, &'a [F128], F128);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.at >= self.end {
            return None;
        }
        let (x, mask) = (self.at, self.eq.lo.len() - 1);
        let stop = ((x | mask) + 1).min(self.end);
        let off = x & mask;
        self.at = stop;
        Some((x..stop, &self.eq.lo[off..off + (stop - x)], self.eq.hi[x >> self.eq.lo_bits]))
    }
}
