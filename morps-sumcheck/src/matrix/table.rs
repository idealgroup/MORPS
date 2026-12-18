//! The fold's tables (docs/matrix-folding.md §3): phase-one and phase-two tables, zeroizers.

use crate::sumcheck::pair_sums_par;
use morps_core::F128;
use morps_core::kernels::par_ranges;
use morps_core::mle::fold_top_par;
#[cfg(debug_assertions)]
use morps_field::dot;
use morps_field::kernels::Acc256;
use morps_field::{ZipEq, eq_table};

/// `f = Σ_low z(low)·(T_lo + T_hi)(low)`: the one scalar of a degree-1
/// zerocheck round, the current variable the table's top bit, against the
/// zeroizer `z = eq(β_low, ·)` over the block's still-unbound coordinates
/// (`beta_block[..m−1]` for a block of `m` remaining variables), held
/// either way.
pub(crate) fn zeroized_scalar(table: &[F128], z: &Zeroizer) -> F128 {
    debug_assert_eq!(z.len(), table.len() / 2);
    morps_core::kernels::round_sums(table.len(), [table], z)[0]
}

/// [`zeroized_scalar`] over a table's two halves held as prefixes
/// ([`LiveTable`]), `t1` no longer than `t0` and both zero past their
/// ends: `Σ_j z(j)·(t0[j] + t1[j])` over `t0`'s prefix alone.
pub(crate) fn halves_scalar(t0: &[F128], t1: &[F128], z: &Zeroizer) -> F128 {
    debug_assert!(t1.len() <= t0.len() && t0.len() <= z.len());
    par_ranges(t0.len(), |r| {
        let mut acc = Acc256::zero();
        // `t1` may end before the range starts: no pairs then.
        z.mac_run(r.start, &t0[r.clone()], t1.get(r.start..t1.len().clamp(r.start, r.end)).unwrap_or(&[]), &mut acc);
        [acc.reduce()]
    })[0]
}

/// `Σ_low z(low)·T_lo(low)`: the running value a committed claim's chain
/// must be at, less its current zeroizer's share.
#[cfg(debug_assertions)]
pub(crate) fn low_dot(table: &[F128], z: &Zeroizer) -> F128 {
    (0..table.len() / 2).fold(F128::ZERO, |u, j| u + z.at(j) * table[j])
}

/// A fold's phase-two table over a `2^log_len` column cube
/// ([`FoldMatrixProver::transpose_eq_table`](super::FoldMatrixProver::transpose_eq_table)): every entry, or only the
/// nonzero ones. Binding the top variable is linear in the table (an entry
/// at `x` moves to `x mod h`, scaled by `1 + α` from the low half and by `α`
/// from the high), as are the round scalars, so both forms give the same
/// scalars.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FoldTable {
    /// Every entry.
    Dense(Vec<F128>),
    /// The nonzero entries, `(index, value)`, sorted by index, over
    /// `2^log_len` indices.
    Sparse {
        /// The cube's variables still unbound.
        log_len: usize,
        /// The nonzero entries, sorted by index, each index once.
        entries: Vec<(u64, F128)>,
    },
}

impl FoldTable {
    /// A sparse table from entries in any order, repeats summed and zeros
    /// dropped, built in `entries`' own buffer (unstable sort, then a merging
    /// dedup).
    pub fn sparse(log_len: usize, mut entries: Vec<(u64, F128)>) -> Self {
        entries.sort_unstable_by_key(|e| e.0);
        entries.dedup_by(|x, kept| {
            let same = x.0 == kept.0;
            if same {
                kept.1 += x.1;
            }
            same
        });
        entries.retain(|e| !e.1.is_zero());
        FoldTable::Sparse { log_len, entries }
    }

    /// The indices the table spans: `2^log_len`.
    pub(crate) fn len(&self) -> usize {
        match self {
            FoldTable::Dense(t) => t.len(),
            FoldTable::Sparse { log_len, .. } => 1usize << log_len,
        }
    }

    /// Bind the top variable at `alpha` ([`fold_top`]).
    pub(crate) fn fold_top(&mut self, alpha: F128) {
        match self {
            FoldTable::Dense(t) => fold_top_par(t, alpha),
            FoldTable::Sparse { log_len, entries } => {
                let h = 1u64 << (*log_len - 1);
                // One product an output entry, all by `alpha`.
                let out = morps_field::by_constant!(alpha, entries.len(), |mul| merge_halves(entries, h, |lo, hi| lo + mul(lo + hi)));
                *entries = out;
                *log_len -= 1;
            }
        }
    }

    /// The table's one entry once every variable is bound.
    pub(crate) fn terminal(&self) -> F128 {
        debug_assert_eq!(self.len(), 1, "a terminal is a fully folded table");
        match self {
            FoldTable::Dense(t) => t[0],
            FoldTable::Sparse { entries, .. } => entries.first().map_or(F128::ZERO, |e| e.1),
        }
    }

    /// [`zeroized_scalar`]: `Σ_low z(low)·(T_lo + T_hi)(low)`.
    pub(crate) fn round_scalar(&self, z: &Zeroizer) -> F128 {
        match self {
            FoldTable::Dense(t) => zeroized_scalar(t, z),
            FoldTable::Sparse { log_len, entries } => sparse_scalars(entries, 1u64 << (*log_len - 1), z).1,
        }
    }

    /// [`low_dot`], over the entries.
    #[cfg(debug_assertions)]
    pub(crate) fn low_dot(&self, z: &Zeroizer) -> F128 {
        let h = self.len() / 2;
        match self {
            FoldTable::Dense(t) => low_dot(t, z),
            FoldTable::Sparse { entries, .. } => entries.iter().filter(|e| (e.0 as usize) < h).fold(F128::ZERO, |u, &(x, v)| u + v * z.at(x as usize)),
        }
    }

    /// [`pair_dense`], over the entries: both sums are linear in the
    /// table, so an entry at `x` adds its share at `x mod h`.
    pub(crate) fn pair(&self, w: &[F128]) -> (F128, F128) {
        debug_assert_eq!(w.len(), self.len(), "weight and table fold in step");
        let h = w.len() / 2;
        match self {
            FoldTable::Dense(t) => pair_dense(w, t),
            FoldTable::Sparse { entries, .. } => {
                let pair = |es: &[(u64, F128)]| {
                    let (mut a, mut b) = (Acc256::zero(), Acc256::zero());
                    for &(x, v) in es {
                        let lo = x as usize % h;
                        if (x as usize) < h {
                            a.mac(w[lo], v);
                        }
                        b.mac(w[lo] + w[lo + h], v);
                    }
                    [a.reduce(), b.reduce()]
                };
                let [a, b] = par_ranges(entries.len(), |r| pair(&entries[r]));
                (a, b)
            }
        }
    }

    /// `⟨w, T⟩`.
    #[cfg(debug_assertions)]
    pub(crate) fn dot(&self, w: &[F128]) -> F128 {
        match self {
            FoldTable::Dense(t) => dot(w, t),
            FoldTable::Sparse { entries, .. } => entries.iter().fold(F128::ZERO, |a, &(x, v)| a + w[x as usize] * v),
        }
    }
}

/// A fold's phase-one table held as its live prefix
/// ([`FoldMatrixProver::apply_eq_live`](super::FoldMatrixProver::apply_eq_live)): `2^log_len` entries, those past
/// `live.len()` zero and not stored.
///
/// The zero tail sits in the top coordinates, which the fold binds first:
/// an entry past the prefix pairs a zero with a zero, one inside it pairs
/// with a zero (`t[j] ← (1 + α)·t[j]`), so the prefix stays as it is until
/// the table is no longer than it. The rounds walk the prefix, not the
/// cube; the round scalars are the same field elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveTable {
    /// The table's variables still unbound.
    log_len: usize,
    /// Its entries up to the last nonzero one; at most `2^log_len`.
    live: Vec<F128>,
}

impl LiveTable {
    /// A dense table, its zero tail dropped, and its buffer given back when
    /// the tail was at least an eighth of it.
    pub fn trimmed(mut t: Vec<F128>) -> Self {
        assert!(t.len().is_power_of_two(), "a fold table spans a cube");
        let log_len = t.len().trailing_zeros() as usize;
        let n = t.iter().rposition(|x| !x.is_zero()).map_or(0, |j| j + 1);
        let shrink = n <= t.len() - t.len() / 8;
        t.truncate(n);
        if shrink {
            t.shrink_to_fit();
        }
        LiveTable { log_len, live: t }
    }

    /// The table from its prefix: `live` its first entries, the rest of the
    /// `2^log_len` zero.
    pub fn from_prefix(log_len: usize, live: Vec<F128>) -> Self {
        assert!(live.len() <= 1usize << log_len, "a prefix no longer than its table");
        LiveTable { log_len, live }
    }

    /// The same prefix over a cube of `log_len` variables, at least its
    /// own: the rows a low-corner lift adds are zero.
    pub(crate) fn lifted(self, log_len: usize) -> Self {
        assert!(log_len >= self.log_len, "a lift cannot shrink");
        LiveTable { log_len, live: self.live }
    }

    /// The table times `s`, entry by entry (the prefix kept).
    pub(crate) fn scaled(mut self, s: F128) -> Self {
        if s != F128::ONE {
            for x in self.live.iter_mut() {
                *x *= s;
            }
        }
        self
    }

    /// The indices the table spans: `2^log_len`.
    fn len(&self) -> usize {
        1usize << self.log_len
    }

    /// The stored prefix.
    pub fn live(&self) -> &[F128] {
        &self.live
    }

    /// The two halves the top variable splits it into, as stored: the low
    /// half's prefix and the high half's, never longer than the low's.
    fn halves(&self) -> (&[F128], &[F128]) {
        let h = self.len() / 2;
        if self.live.len() > h { self.live.split_at(h) } else { (&self.live[..], &[]) }
    }

    /// Bind the top variable at `alpha` ([`fold_top`]); a prefix no
    /// longer than the half only scales.
    pub(crate) fn fold_top(&mut self, alpha: F128) {
        let h = self.len() / 2;
        let n = self.live.len();
        if self.whole() {
            fold_top_par(&mut self.live, alpha);
        } else if n > h {
            let (lo, hi) = self.live.split_at_mut(h);
            morps_field::kernels::fold_halves(&mut lo[..n - h], hi, alpha);
            for a in lo[n - h..].iter_mut() {
                *a += alpha * *a;
            }
            self.live.truncate(h);
        } else {
            for a in self.live.iter_mut() {
                *a += alpha * *a;
            }
        }
        self.log_len -= 1;
    }

    /// The table's one entry once every variable is bound.
    pub(crate) fn terminal(&self) -> F128 {
        debug_assert_eq!(self.len(), 1, "a terminal is a fully folded table");
        self.live.first().copied().unwrap_or(F128::ZERO)
    }

    /// Whether every entry is stored.
    fn whole(&self) -> bool {
        self.live.len() == self.len()
    }

    /// [`zeroized_scalar`] over the prefix.
    pub(crate) fn round_scalar(&self, z: &Zeroizer) -> F128 {
        debug_assert_eq!(z.len(), self.len() / 2);
        if self.whole() {
            return zeroized_scalar(&self.live, z);
        }
        let (lo, hi) = self.halves();
        halves_scalar(lo, hi, z)
    }

    /// [`low_dot`] over the prefix.
    #[cfg(debug_assertions)]
    pub(crate) fn low_dot(&self, z: &Zeroizer) -> F128 {
        let (lo, _) = self.halves();
        lo.iter().enumerate().fold(F128::ZERO, |u, (j, &x)| u + z.at(j) * x)
    }

    /// [`pair_dense`] over the prefix (an entry past it adds nothing).
    pub(crate) fn pair(&self, w: &[F128]) -> (F128, F128) {
        debug_assert_eq!(w.len(), self.len(), "weight and table fold in step");
        let h = w.len() / 2;
        let (lo, hi) = self.halves();
        let m = hi.len();
        let [c0, c2] = pair_sums_par(&w[..m], &w[h..h + m], &lo[..m], hi);
        // Past the high half's prefix only the low entry is stored.
        let [t0, t2] = par_ranges(lo.len() - m, |r| {
            let (mut a, mut b) = (Acc256::zero(), Acc256::zero());
            for x in r.start + m..r.end + m {
                a.mac(w[x], lo[x]);
                b.mac(w[x] + w[x + h], lo[x]);
            }
            [a.reduce(), b.reduce()]
        });
        (c0 + t0, c2 + t2)
    }

    /// `⟨w, T⟩`.
    #[cfg(debug_assertions)]
    pub(crate) fn dot(&self, w: &[F128]) -> F128 {
        dot(&w[..self.live.len()], &self.live)
    }
}

/// A committed claim's zeroizer over its current phase's unbound
/// coordinates: `eq(β_low, ·)` as one table, or as two (the low `lo_bits`
/// coordinates and the rest) whose product is the same value. Each round
/// sums out the top coordinate (`eq(β, 0) + eq(β, 1) = 1`), of `hi` while
/// it has one. The split form is used beside a sparse table
/// ([`FoldTable::Sparse`]) and for a point of more than
/// [`DENSE_ZEROIZER_MAX`] coordinates ([`Zeroizer::new`]): a
/// [`SplitEq`](morps_field::split_eq::SplitEq), read a run at a time, one
/// multiplication an entry and one a run ([`Zeroizer::mac_run`]).
pub(crate) enum Zeroizer {
    Dense(Vec<F128>),
    Split(morps_field::split_eq::SplitEq),
}

/// The most coordinates a zeroizer is held dense at ([`Zeroizer::new`]):
/// `2^12` elements, 64 KiB.
pub(crate) const DENSE_ZEROIZER_MAX: usize = 12;

impl Zeroizer {
    /// Over all of `point`: one table up to [`DENSE_ZEROIZER_MAX`]
    /// coordinates, split past them.
    pub(crate) fn new(point: &[F128]) -> Self {
        if point.len() <= DENSE_ZEROIZER_MAX { Self::dense(point) } else { Self::split(point) }
    }

    /// Over all of `point`, one table.
    pub(crate) fn dense(point: &[F128]) -> Self {
        Zeroizer::Dense(eq_table(point))
    }

    /// Over all of `point`, split at its middle.
    pub(crate) fn split(point: &[F128]) -> Self {
        Zeroizer::Split(morps_field::split_eq::SplitEq::new(point))
    }

    /// The indices it spans.
    pub(crate) fn len(&self) -> usize {
        match self {
            Zeroizer::Dense(e) => e.len(),
            Zeroizer::Split(z) => z.len(),
        }
    }

    /// Sum out the top coordinate.
    pub(crate) fn sum_top(&mut self) {
        match self {
            Zeroizer::Dense(e) => morps_field::split_eq::sum_top(e),
            Zeroizer::Split(z) => z.sum_top(),
        }
    }

    /// `eq(β_low, x)`.
    #[inline]
    pub(crate) fn at(&self, x: usize) -> F128 {
        match self {
            Zeroizer::Dense(e) => e[x],
            Zeroizer::Split(z) => z.at(x),
        }
    }

    /// `acc += Σ_i eq(β_low, start + i)·(a[i] + b[i])`, `b` read as zero
    /// past its end. Split, each run ([`SplitEq::runs`](morps_field::split_eq::SplitEq::runs))
    /// is summed against its low slice and scaled once by its high factor.
    #[inline]
    pub(crate) fn mac_run(&self, start: usize, a: &[F128], b: &[F128], acc: &mut Acc256) {
        debug_assert!(b.len() <= a.len());
        // `Σ e[i]·(a[i] + b[i])` over one run, `e` the run's slice of a table.
        let run = |e: &[F128], a: &[F128], b: &[F128], acc: &mut Acc256| {
            let m = b.len();
            for ((&e, &x), &y) in e[..m].iter().zip_eq(&a[..m]).zip_eq(b) {
                acc.mac(e, x + y);
            }
            for (&e, &x) in e[m..].iter().zip_eq(&a[m..]) {
                acc.mac(e, x);
            }
        };
        match self {
            Zeroizer::Dense(e) => run(&e[start..start + a.len()], a, b, acc),
            Zeroizer::Split(z) => {
                for (r, lo, hi) in z.runs(start..start + a.len()) {
                    let (i, j) = (r.start - start, r.end - start);
                    let mut g = Acc256::zero();
                    run(lo, &a[i..j], b.get(i..j.min(b.len())).unwrap_or(&[]), &mut g);
                    acc.mac(g.reduce(), hi);
                }
            }
        }
    }
}

/// [`zeroized_scalar`]'s terms: the zeroizer against the table's two halves.
impl morps_core::kernels::Summand<1, 1> for Zeroizer {
    #[inline]
    fn add(&self, start: usize, [lo]: [&[F128]; 1], [hi]: [&[F128]; 1], acc: &mut [Acc256; 1]) {
        self.mac_run(start, lo, hi, &mut acc[0]);
    }
}

/// `Σ v·eq(β_low, x mod h)` over sorted sparse entries `(x, v)`, a split
/// zeroizer's by [`SplitEq::dot_sorted`](morps_field::split_eq::SplitEq::dot_sorted).
/// Cut into tasks past [`PAR_CHUNK`](morps_core::mle::PAR_CHUNK) entries.
fn sparse_dot(entries: &[(u64, F128)], h: u64, z: &Zeroizer) -> F128 {
    let dot = |es: &[(u64, F128)]| -> F128 {
        let at = |x: u64| (x & (h - 1)) as usize;
        match z {
            Zeroizer::Dense(e) => {
                let mut acc = Acc256::zero();
                for &(x, v) in es {
                    acc.mac(v, e[at(x)]);
                }
                acc.reduce()
            }
            Zeroizer::Split(z) => z.dot_sorted(es.iter().map(|&(x, v)| (at(x), v))),
        }
    };
    par_ranges(entries.len(), |r| [dot(&entries[r])])[0]
}

/// A sorted sparse table over `2h` indices with its top variable bound:
/// each output entry `rule(lo, hi)`, the entries at `x` and `x + h` (zero
/// where absent), zeros dropped. The halves are each sorted (the high one
/// less `h`): one merge, no sort.
pub(crate) fn merge_halves(entries: &[(u64, F128)], h: u64, rule: impl Fn(F128, F128) -> F128) -> Vec<(u64, F128)> {
    let split = entries.partition_point(|e| e.0 < h);
    let (lo, hi) = entries.split_at(split);
    // The merge's length, counted first, so the buffer is exact.
    let (mut i, mut j, mut len) = (0, 0, 0);
    while i < lo.len() && j < hi.len() {
        let (a, b) = (lo[i].0, hi[j].0 - h);
        i += usize::from(a <= b);
        j += usize::from(b <= a);
        len += 1;
    }
    len += (lo.len() - i) + (hi.len() - j);
    let mut out: Vec<(u64, F128)> = Vec::with_capacity(len);
    let (mut i, mut j) = (0, 0);
    while i < lo.len() || j < hi.len() {
        let (x, v) = match (lo.get(i), hi.get(j)) {
            (Some(&(a, va)), Some(&(b, vb))) if a == b - h => {
                i += 1;
                j += 1;
                (a, rule(va, vb))
            }
            (Some(&(a, va)), Some(&(b, _))) if a < b - h => {
                i += 1;
                (a, rule(va, F128::ZERO))
            }
            (Some(&(a, va)), None) => {
                i += 1;
                (a, rule(va, F128::ZERO))
            }
            (_, Some(&(b, vb))) => {
                j += 1;
                (b - h, rule(F128::ZERO, vb))
            }
            (None, None) => unreachable!("the loop's guard"),
        };
        if !v.is_zero() {
            out.push((x, v));
        }
    }
    out
}

/// A sparse table's round over sorted entries spanning `2h` indices:
/// `(u, f)`, `u = Σ_{x < h} v·z(x)` (the low half alone) and
/// `f = Σ v·z(x mod h)`.
pub(crate) fn sparse_scalars(entries: &[(u64, F128)], h: u64, z: &Zeroizer) -> (F128, F128) {
    let split = entries.partition_point(|e| e.0 < h);
    let u = sparse_dot(&entries[..split], h, z);
    (u, u + sparse_dot(&entries[split..], h, z))
}

/// The clear batch's pair for one group, weight `w` against table `t`:
/// `(Σ w_lo·t_lo, Σ (w_lo + w_hi)·(t_lo + t_hi))` ([`pair_sums_par`]).
pub(crate) fn pair_dense(w: &[F128], t: &[F128]) -> (F128, F128) {
    debug_assert_eq!(w.len(), t.len(), "weight and table fold in step");
    let h = t.len() / 2;
    let [c0, c2] = pair_sums_par(&w[..h], &w[h..], &t[..h], &t[h..]);
    (c0, c2)
}
