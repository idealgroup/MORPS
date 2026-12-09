//! Packed-bit MLE toolkit: eq tables, the four-Russians bit-table folds,
//! the 64x64 bit transpose they gather through, and direct MLE evaluation.
//!
//! **Bit order.** Coordinate `k` of a point is the variable of bit `k` of
//! the table index, bit 0 the low bit (adjacent entries):
//! `eq_table(p)[j] = Π_k (j_k ? p[k] : 1 + p[k])`. Packed words are
//! LSB-first: bit `i` of a table is in word `i/64` at position `i%64`. The
//! engines fold the top variable first ([`fold_top`]), so a round schedule
//! binds variables `n−1, n−2, …, 0` and round `i`'s challenge is coordinate
//! `n−1−i` of its point; `fold_bits` takes its challenges in that binding
//! order.
//!
//! **Binding order is a type.** The walkers (`Source::{eq_rounds,
//! sum_rounds}` and the `Sink` mirrors) return a run of round challenges
//! as a [`Bound`], a schedule; the protocol converts it to a point once,
//! with [`Bound::into_point_top_first`] (the engines here, the Keccak
//! chain) or [`Bound::into_point_low_first`] (the lookup-encode family).

use crate::F128;
use crate::bytetab::reduce_word;
use crate::kernels;
use morps_field::ZipEq;
use morps_field::{EQ_PAR_MIN, eq_par};
use rayon::prelude::*;

/// Round challenges in the order they were bound: a schedule, not a
/// point. Entry `i` is round `i`'s challenge; which coordinate that round
/// bound is the protocol's convention. Schedule kernels ([`fold_bits`],
/// `eq_table_bound_order`, the Keccak layout's `coords_from_bound`) take
/// [`Bound::as_bound`]; a consumer that wants a point says which end the
/// schedule started from.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Bound<V>(Vec<V>);

impl<V> Bound<V> {
    /// An empty schedule, to [`Self::push`] into.
    pub fn with_capacity(n: usize) -> Self {
        Self(Vec::with_capacity(n))
    }

    /// Record the next round's challenge.
    pub fn push(&mut self, r: V) {
        self.0.push(r);
    }

    /// The schedule, in binding order.
    pub fn as_bound(&self) -> &[V] {
        &self.0
    }

    /// Rounds bound.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// No rounds bound.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The last challenge bound, if any.
    pub fn last(&self) -> Option<&V> {
        self.0.last()
    }

    /// The point of a protocol that binds the top variable first
    /// ([`fold_top`]: round `i` of `n` binds coordinate `n−1−i`): the schedule
    /// reversed. The core engines (`crate::{sumcheck, fold, linrows}`), the
    /// Ligero row sumcheck (`morps_pcs::ligero::protocol`) and the Keccak
    /// chain.
    pub fn into_point_top_first(self) -> Vec<V> {
        let mut p = self.0;
        p.reverse();
        p
    }

    /// The point of a protocol that binds the low variable first
    /// ([`fold_low`]: round `i` binds coordinate `i`): the schedule itself.
    /// The lookup-encode family.
    pub fn into_point_low_first(self) -> Vec<V> {
        self.0
    }
}

impl<V> From<Vec<V>> for Bound<V> {
    fn from(rs: Vec<V>) -> Self {
        Self(rs)
    }
}

/// Four-Russians chunk width in bits: masks are consumed byte-at-a-time.
pub const CHUNK_BITS: usize = 8;

use morps_field::{eq_table, eq_table_scaled};

/// A point's support: the index its exactly-`0`/`1` coordinates fix
/// (`base`), and the positions and values of the rest. `eq(p, i)` vanishes
/// unless `i` agrees with `p` on every Boolean coordinate, so a sum against
/// `eq(p, ·)` runs over `2^free` indices.
fn eq_support(point: &[F128]) -> (usize, Vec<usize>, Vec<F128>) {
    let (mut base, mut pos, mut vals) = (0usize, Vec::new(), Vec::new());
    for (l, &p) in point.iter().enumerate() {
        if p == F128::ONE {
            base |= 1 << l;
        } else if p != F128::ZERO {
            pos.push(l);
            vals.push(p);
        }
    }
    (base, pos, vals)
}

/// The full index of entry `t` of the free coordinates' table.
#[inline]
fn deposit(base: usize, pos: &[usize], t: usize) -> usize {
    let mut i = base;
    for (b, &l) in pos.iter().enumerate() {
        i |= ((t >> b) & 1) << l;
    }
    i
}

/// `acc[i] += scale · eq(point, i)` for every index, over the point's
/// support only (a dense point is [`eq_table`] scaled and added).
pub fn eq_scatter(point: &[F128], scale: F128, acc: &mut [F128]) {
    debug_assert_eq!(acc.len(), 1usize << point.len());
    let (base, pos, vals) = eq_support(point);
    let t = eq_table(&vals);
    if pos.iter().enumerate().all(|(b, &l)| b == l) {
        // The free coordinates are the low ones: a contiguous run — one
        // independent update per entry, split as the table's own passes
        // are ([`eq_par`]).
        let dst = &mut acc[base..base + t.len()];
        // A weight of one (every default
        // `morps_sumcheck::fold::FoldMatrixProver::apply_eq`, every single-term
        // `morps_sumcheck::eqmat::EqSum`) skips the product.
        let one = scale == F128::ONE;
        if eq_par(t.len()) {
            if one {
                dst.par_iter_mut().zip_eq(t.par_iter()).for_each(|(a, &e)| *a += e);
            } else {
                dst.par_chunks_mut(EQ_PAR_MIN / 4).zip_eq(t.par_chunks(EQ_PAR_MIN / 4)).for_each(|(a, e)| morps_field::kernels::axpy(a, scale, e));
            }
        } else if one {
            for (a, &e) in dst.iter_mut().zip_eq(&t) {
                *a += e;
            }
        } else {
            morps_field::kernels::axpy(dst, scale, &t);
        }
    } else {
        for (k, &e) in t.iter().enumerate() {
            acc[deposit(base, &pos, k)] += scale * e;
        }
    }
}

/// `Σ_i eq(point, i) · v[i]` over the point's support only: `v`'s
/// extension at `point` without a `2^n` eq table.
pub fn eq_dot(point: &[F128], v: &[F128]) -> F128 {
    debug_assert_eq!(v.len(), 1usize << point.len());
    let (base, pos, vals) = eq_support(point);
    let t = eq_table(&vals);
    if pos.iter().enumerate().all(|(b, &l)| b == l) {
        return morps_field::dot(&v[base..base + t.len()], &t);
    }
    t.iter().enumerate().fold(F128::ZERO, |a, (k, &e)| a + v[deposit(base, &pos, k)] * e)
}

/// [`eq_table`] in a value domain: the same table and bit convention over
/// any [`Arith`](crate::sym::Arith), [`eq_table_scaled_in`] at one.
pub fn eq_table_in<R: crate::sym::Arith>(point: &[R]) -> Vec<R> {
    eq_table_scaled_in(&crate::sym::ArithOps, point, R::one())
}

/// [`eq_table`] times `scale`, seeded in, over any arithmetic `o`: the one
/// doubling every domain and the padded extraction run. One multiplication
/// per output entry (`(1 + r)·v = v + r·v`), so a traced run pays `n` gates
/// where `n` independent per-index products would pay `n·log n`. Use it for
/// any tensor in a generic domain. Doubled in place, as [`eq_table_scaled`].
pub fn eq_table_scaled_in<R: Clone, O: morps_cart::affine::Ops<R>>(o: &O, point: &[R], scale: R) -> Vec<R> {
    let mut t = vec![o.zero(); 1usize << point.len()];
    t[0] = scale;
    for (k, r) in point.iter().enumerate() {
        let (lo, hi) = t.split_at_mut(1usize << k);
        for (v, h) in lo.iter_mut().zip_eq(&mut hi[..1usize << k]) {
            let high = o.mul(r, v);
            *v = o.add(v, &high);
            *h = high;
        }
    }
    t
}

/// **`Σ_{j<n} Π_b f_b(j_b)`**, the prefix sum of a product of per-coordinate
/// pairs `f_b = [f_b(0), f_b(1)]`, LSB-first, with `below[b] = Π_{b'<b}
/// (f_{b'}(0) + f_{b'}(1))` (all ones for one point's `eq`, where the pair
/// sums to one). A walk down `n`'s bits that stops at its lowest set bit;
/// `n ≥ 2^ν` is `below[ν]`.
pub fn prefix_sum<R: crate::sym::Arith>(f: &[[R; 2]], below: &[R], n: u64) -> R {
    let nu = f.len();
    if nu < 64 && n >> nu != 0 {
        return below[nu].clone();
    }
    if n == 0 {
        return R::zero();
    }
    let (mut acc, mut prod) = (R::zero(), R::one());
    for b in (0..nu).rev() {
        if (n >> b) & 1 == 1 {
            acc = acc.add(&prod.mul(&f[b][0]).mul(&below[b]));
            if n & ((1u64 << b) - 1) == 0 {
                break;
            }
            prod = prod.mul(&f[b][1]);
        } else {
            prod = prod.mul(&f[b][0]);
        }
    }
    acc
}

/// `eq(point, idx)` at one Boolean index, in any ring: entry `idx` of
/// [`eq_table_in`]`(point)`. `|point| − 1` products: for a handful of
/// entries, not a table.
pub fn eq_at<R: crate::sym::Arith>(point: &[R], idx: u64) -> R {
    product(point.iter().enumerate().map(|(l, x)| if (idx >> l) & 1 == 1 { x.clone() } else { R::one().add(x) }))
}

/// The Boolean point of index `x` over `n` coordinates, LSB-first: slot
/// `b` is bit `b` of `x`, in any ring.
pub fn index_point<R: crate::sym::Arith>(x: usize, n: usize) -> Vec<R> {
    (0..n).map(|b| if (x >> b) & 1 == 1 { R::one() } else { R::zero() }).collect()
}

/// `eq(a, b) = Π_i (1 + a_i + b_i)` (characteristic 2) of two points of one
/// length, in any ring. `|a| − 1` products.
pub fn eq_points<R: crate::sym::Arith>(a: &[R], b: &[R]) -> R {
    assert_eq!(a.len(), b.len(), "eq of two points of one length");
    product(a.iter().zip_eq(b).map(|(x, y)| R::one().add(x).add(y)))
}

/// The product of `factors`, seeded from the first rather than from one,
/// so no `1·x` product appears (a gate in a traced run). One for none.
pub fn product<R: crate::sym::Arith>(factors: impl Iterator<Item = R>) -> R {
    let mut it = factors;
    match it.next() {
        Some(first) => it.fold(first, |acc, f| acc.mul(&f)),
        None => R::one(),
    }
}

/// The packing point of a packed-point claim (`docs/recursion.md` §1.1):
/// `β_0 .. β_{lg−1}` with `β_k = γ^{2^k}` and
/// `γ = x/(1+x)`, the Frobenius orbit at which the equality indicator is a
/// scaled monomial: `eq(packing_point(lg), u) = packing_scale(lg) · x^u`
/// for `u < 2^lg`, so a claim carrying this on a bit field's low `lg`
/// coordinates reads that field's packed value, scaled.
pub fn packing_point(lg: usize) -> Vec<F128> {
    let x = F128::from_u128(2);
    let gamma = x * (F128::ONE + x).invert().expect("1 + x is not zero");
    let mut out = Vec::with_capacity(lg);
    let mut b = gamma;
    for _ in 0..lg {
        out.push(b);
        b = b * b;
    }
    out
}

/// The packing point's scale `D = Π_k (1 + β_k) = (1 + x)^{−(2^lg − 1)}`:
/// `w(β, ·) = D · packed`.
pub fn packing_scale(lg: usize) -> F128 {
    eq_at(&packing_point(lg), 0)
}

/// The batching weights of `n` members at the point `mu`, `ℓ = ⌈log₂ n⌉`
/// coordinates ([`log2_ceil`], asserted): `weight_j = eq(μ, bits(j))`.
/// Every batching RLC in a level takes these, `μ` squeezed as `ℓ`
/// independent challenges after the members are bound
/// (`docs/hash-function.md` §5.1). A member costs `ℓ` factors, and a parent
/// can contract the batch index as an `eq` at `μ`.
///
/// **Soundness.** `Σ_j eq(μ, j)·e_j` is multilinear in `μ` and, `{eq(·, j)}`
/// being a basis, nonzero when any `e_j` is: error `ℓ/|F|`
/// (Schwartz–Zippel). The opening's batch passes Frobenius conjugates of
/// one challenge instead (`morps_pcs::ligero::protocol::batch_coefficients`).
///
/// `n ≤ 1` takes no coordinate; `n = 1` is `[1]`. Cost: [`eq_table_in`]'s
/// one multiplication an entry.
pub fn tensor_weights<R: crate::sym::Arith>(mu: &[R], n: usize) -> Vec<R> {
    assert_eq!(mu.len(), log2_ceil(n), "a batch of {n} takes ⌈log₂ n⌉ coordinates");
    let mut t = eq_table_in(mu);
    t.truncate(n);
    t
}

/// **The Frobenius chain** `(x, x², x⁴, …)`, `n` entries: `n − 1`
/// squarings, each of the entry before.
pub fn frobenius_chain<R: crate::sym::Arith>(x: &R, n: usize) -> Vec<R> {
    let mut out: Vec<R> = Vec::with_capacity(n);
    for i in 0..n {
        out.push(if i == 0 { x.clone() } else { out[i - 1].square() });
    }
    out
}

/// [`eq_table`] over challenges in binding order (top variable first):
/// `rs[i]` bound variable `k−1−i` of the `k`-variable prefix cube, so this
/// is `eq_table` of `rs` reversed. It is the slab table of the kernels that
/// split an index as `slab ‖ suffix` ([`fold_bits`], `morps_sumcheck::stream`) and
/// the PCS's row-fold coefficients.
pub fn eq_table_bound_order(rs: &[F128]) -> Vec<F128> {
    let rev: Vec<F128> = rs.iter().rev().copied().collect();
    eq_table(&rev)
}

/// Bind variable 0 (the low bit) of a dense table to `c`: pairs
/// `(2j, 2j+1)` collapse to `v0 + c·(v0 + v1)`. A family that folds low
/// binds coordinate `i` at round `i`.
pub fn fold_low(v: &[F128], c: F128) -> Vec<F128> {
    v.as_chunks::<2>().0.iter().map(|p| p[0] + c * (p[0] + p[1])).collect()
}

/// Evaluate a dense table's MLE at `point` by [`fold_low`] one coordinate
/// at a time (`v.len() = 2^point.len()`, asserted): [`eval_mle_in`] over
/// `F128`. The reference evaluator for tests.
pub fn eval_mle(v: &[F128], point: &[F128]) -> F128 {
    assert_eq!(v.len(), 1 << point.len(), "table of 2^n entries for an n-coordinate point");
    eval_mle_in(v, point)
}

/// [`eval_mle`] in a value domain: [`fold_low`]'s pairs `p₀ + c·(p₀ + p₁)`
/// over any [`Arith`](crate::sym::Arith), one coordinate at a time in one
/// buffer, for tables small enough that the arithmetic beats a leaf.
pub fn eval_mle_in<R: crate::sym::Arith>(v: &[R], point: &[R]) -> R {
    let mut cur = v.to_vec();
    for c in point {
        // Entry `j` is written after entries `2j` and `2j + 1` are read.
        for j in 0..cur.len() / 2 {
            cur[j] = cur[2 * j].add(&c.mul(&cur[2 * j].add(&cur[2 * j + 1])));
        }
        cur.truncate(cur.len() / 2);
    }
    cur[0].clone()
}

/// `⌈log₂ n⌉` — the variables a table of `n` entries needs — with
/// `log2_ceil(0) = log2_ceil(1) = 0`.
pub const fn log2_ceil(n: usize) -> usize {
    if n <= 1 { 0 } else { (n - 1).ilog2() as usize + 1 }
}

/// 64x64 bit-matrix transpose in LSB-first column numbering: bit j of
/// `a[i]` moves to bit i of `a[j]` (Hacker's Delight's shifts, swapped
/// for LSB columns). Stages j >= 2 process two independent (k, k|j) pairs
/// per 128-bit op (valid because k+1 < k|j); the j = 1 stage swaps lanes
/// in-register. Checked against [`transpose64_scalar`].
#[cfg(target_arch = "aarch64")]
pub fn transpose64(a: &mut [u64; 64]) {
    use std::arch::aarch64::*;
    unsafe {
        let p = a.as_mut_ptr();
        let mut j = 32usize;
        let mut m: u64 = 0x0000_0000_ffff_ffff;
        while j >= 2 {
            let mv = vdupq_n_u64(m);
            let sr = vdupq_n_s64(-(j as i64));
            let sl = vdupq_n_s64(j as i64);
            let mut k = 0usize;
            while k < 64 {
                let x = vld1q_u64(p.add(k));
                let y = vld1q_u64(p.add(k + j));
                let t = vandq_u64(veorq_u64(vshlq_u64(x, sr), y), mv);
                vst1q_u64(p.add(k), veorq_u64(x, vshlq_u64(t, sl)));
                vst1q_u64(p.add(k + j), veorq_u64(y, t));
                k += 2;
                if k & j != 0 {
                    k += j;
                }
            }
            j >>= 1;
            m ^= m << j;
        }
        // j = 1: pairs live in one vector v = [a[2i], a[2i+1]].
        // t = ((v0 >> 1) ^ v1) & m;  v0 ^= t << 1;  v1 ^= t.
        let mv = vdupq_n_u64(0x5555_5555_5555_5555);
        let shl_10 = vcombine_s64(vdup_n_s64(1), vdup_n_s64(0));
        for i in 0..32 {
            let v = vld1q_u64(p.add(2 * i));
            let sw = vextq_u64(v, v, 1); // [v1, v0]
            let t_full = vandq_u64(veorq_u64(vshlq_u64(v, vdupq_n_s64(-1)), sw), mv);
            let t = vdupq_laneq_u64(t_full, 0);
            let upd = vshlq_u64(t, shl_10); // [t << 1, t]
            vst1q_u64(p.add(2 * i), veorq_u64(v, upd));
        }
    }
}

/// [`transpose64`] in portable scalar code: the reference the NEON
/// version is checked against, and the implementation off aarch64.
#[cfg_attr(target_arch = "aarch64", allow(dead_code, reason = "the NEON transpose replaces it here; tests check against it"))]
pub fn transpose64_scalar(a: &mut [u64; 64]) {
    let mut j = 32;
    let mut m: u64 = 0x0000_0000_ffff_ffff;
    while j != 0 {
        let mut k = 0;
        while k < 64 {
            let t = ((a[k] >> j) ^ a[k | j]) & m;
            a[k] ^= t << j;
            a[k | j] ^= t;
            k = ((k | j) + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub use transpose64_scalar as transpose64;
/// Bind the top `rs.len()` variables of a packed bit table to challenges
/// in binding order (`rs[0]` binds variable `n−1`; `rs` reversed is the
/// top `k` coordinates of the point). Each output entry is the subset sum
/// of the prefix eq values over set bits: a strided bit transpose, then
/// one four-Russians lookup per mask byte. `rs` may be empty (a plain
/// lift). Needs `n − rs.len() >= 6` (a whole-word suffix). Returns the
/// table over variables `0..n−k`, in index order.
pub fn fold_bits(bits: &[u64], n: usize, rs: &[F128]) -> Vec<F128> {
    fold_staged(n, rs, F128::ONE, bits)
}

/// [`fold_bits`] for a table given as a function of its index,
/// `word(global_word_index)`, called from rayon's workers (hence `Sync`),
/// with every output multiplied by `scale`, applied to the `2^k` prefix-eq
/// values rather than the `2^{n−k}` entries.
pub fn fold_words(n: usize, rs: &[F128], scale: F128, word: impl Fn(usize) -> u64 + Sync) -> Vec<F128> {
    fold_staged(n, rs, scale, &ByIndex(word))
}

/// A packed bit table as [`fold_block`] stages it: a slice, copied a line
/// at a time, or a function of the word index (`ByIndex`).
pub trait Words: Sync {
    /// Words `base..base + dst.len()` of the table into `dst`.
    fn stage(&self, base: usize, dst: &mut [u64]);
}

impl Words for [u64] {
    #[inline]
    fn stage(&self, base: usize, dst: &mut [u64]) {
        dst.copy_from_slice(&self[base..base + dst.len()]);
    }
}

/// A table given as `word(global_word_index)`.
struct ByIndex<F>(F);

impl<F: Fn(usize) -> u64 + Sync> Words for ByIndex<F> {
    #[inline]
    fn stage(&self, base: usize, dst: &mut [u64]) {
        for (k, d) in dst.iter_mut().enumerate() {
            *d = (self.0)(base + k);
        }
    }
}

/// The fold of `words`, cut into tasks by [`FoldPlan::of`].
fn fold_staged<W: Words + ?Sized>(n: usize, rs: &[F128], scale: F128, words: &W) -> Vec<F128> {
    let suffix_words = ((1usize << n) >> rs.len()) / 64;
    let plan = FoldPlan::of(suffix_words, rayon::current_num_threads());
    fold_words_planned(n, rs, scale, words, plan)
}

/// The staged line: [`fold_block`] copies `LINE` consecutive words a
/// slab — one cache line — and consumes `LINE` suffix words from it.
const LINE: usize = 8;

/// How a fold is cut into tasks: suffix words a task, a pure function of
/// the fold's shape and the pool's width; the output never depends on it.
/// A task writes its own output slice and stages one pair of mask groups
/// at a time ([`fold_block`]), so its scratch is a few KiB and the tasks
/// need no reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FoldPlan {
    /// Suffix words a task.
    words: usize,
}

impl FoldPlan {
    /// One task at one thread. Otherwise about four tasks a thread of whole
    /// staged lines, or, with fewer lines than threads, part-lines.
    fn of(suffix_words: usize, threads: usize) -> Self {
        if threads <= 1 {
            return Self { words: suffix_words };
        }
        let lines = suffix_words.div_ceil(LINE);
        let words =
            if lines >= threads { (suffix_words / (4 * threads)).next_multiple_of(LINE).max(LINE) } else { 1usize << (suffix_words / threads).max(1).ilog2() };
        Self { words: words.min(suffix_words) }
    }
}

/// [`fold_staged`] on an explicit [`FoldPlan`]; the tests run it
/// against the one-task plan.
fn fold_words_planned<W: Words + ?Sized>(n: usize, rs: &[F128], scale: F128, words: &W, plan: FoldPlan) -> Vec<F128> {
    let k = rs.len();
    let slabs = 1usize << k;
    let out_len = (1usize << n) >> k;
    assert!(out_len >= 64, "suffix must fill whole words");
    // Slab `s` is the high `k` bits of the index; `rs[0]` bound the
    // highest, so the slab table is the eq table in binding order
    // ([`eq_table_bound_order`]), scaled.
    let rev: Vec<F128> = rs.iter().rev().copied().collect();
    let eqr = eq_table_scaled(&rev, scale);

    let nb = slabs.div_ceil(CHUNK_BITS);
    let mut luts = vec![[F128::ZERO; 1 << CHUNK_BITS]; nb];
    luts.par_iter_mut().with_min_len(64).zip_eq(eqr.par_chunks(CHUNK_BITS)).for_each(|(lut, images)| morps_field::f2map::fill_byte_table(lut, images));

    let mut out = vec![F128::ZERO; out_len];
    out.par_chunks_mut(plan.words * 64).enumerate().for_each(|(c, o)| fold_block(slabs, out_len / 64, c * plan.words, &luts, words, o));
    out
}

/// One task of the fold: every slab over the suffix words from `xw0`,
/// `out.len() / 64` of them, added into `out`.
///
/// The slab stride is a power of two, so a one-word-per-slab gather puts
/// all `2^k` loads in one L1 set. Instead each slab's `LINE` consecutive
/// words (one cache line) are staged and consumed together, a pair of mask
/// groups (128 slabs) at a time: an 8 KiB stage, and the pass's sixteen
/// LUTs (64 KiB) stay in L1 across the line, whatever `k`.
pub fn fold_block<W: Words + ?Sized>(slabs: usize, suffix_words: usize, xw0: usize, luts: &[[F128; 1 << CHUNK_BITS]], table: &W, out: &mut [F128]) {
    const PASS: usize = 2;
    let ngw = slabs.div_ceil(64);
    let mut stage = [[0u64; LINE]; 64 * PASS];
    let words = out.len() / 64;
    let mut done = 0;
    while done < words {
        let xw = xw0 + done;
        let run = LINE.min(words - done);
        for g0 in (0..ngw).step_by(PASS) {
            let gs = PASS.min(ngw - g0);
            let lo = g0 * 64;
            let width = (lo + gs * 64).min(slabs) - lo;
            let stage = &mut stage[..width];
            for (s, st) in stage.iter_mut().enumerate() {
                table.stage((lo + s) * suffix_words + xw, &mut st[..run]);
            }
            // This pass's LUTs: eight a mask group, from its first slab's.
            let luts = &luts[lo / CHUNK_BITS..(lo + width).div_ceil(CHUNK_BITS)];
            for k in 0..run {
                // A suffix word zero in every slab of the pass adds nothing to `out`:
                // no transpose, no lookups (a padded table's dead instances and ghost
                // lanes).
                if stage.iter().all(|st| st[k] == 0) {
                    continue;
                }
                let mut masks = [[0u64; 64]; PASS];
                for (g, mask) in masks.iter_mut().enumerate().take(gs) {
                    for s in 0..64.min(width - g * 64) {
                        mask[s] = stage[g * 64 + s][k];
                    }
                    transpose64(mask);
                }
                let ow = done + k;
                let outw = &mut out[ow * 64..ow * 64 + 64];
                // Lookup reduce with the mask-word/LUT association resolved
                // per 64-slab group (8 LUTs per mask word), so the inner
                // loop has constant trip counts and no division.
                match (gs, luts.len()) {
                    // Two mask words, 16 LUTs -- every pass of k >= 7.
                    (2, 16) => {
                        let (m0, m1) = (&masks[0], &masks[1]);
                        for (o, (&w0, &w1)) in outw.iter_mut().zip_eq(m0.iter().zip_eq(m1)) {
                            *o += reduce_word(w0, luts, 0) + reduce_word(w1, luts, 8);
                        }
                    }
                    // One mask word, 8 LUTs: k = 6.
                    (1, 8) => {
                        for (o, &w0) in outw.iter_mut().zip_eq(&masks[0]) {
                            *o += reduce_word(w0, luts, 0);
                        }
                    }
                    // Under a mask group: k < 6.
                    _ => {
                        for t in 0..64 {
                            let mut v = F128::ZERO;
                            for (g, mask) in masks.iter().enumerate().take(gs) {
                                let word = mask[t];
                                let lg = &luts[g * 8..(g * 8 + 8).min(luts.len())];
                                for (c, lut) in lg.iter().enumerate() {
                                    v += lut[((word >> (8 * c)) & 0xff) as usize];
                                }
                            }
                            outw[t] += v;
                        }
                    }
                }
            }
        }
        done += run;
    }
}

/// Bind the top variable (the highest index bit, coordinate `len−1`) of a
/// dense table at `r`, in place: `t[j] ← t[j] + r·(t[j] + t[h + j])`,
/// halving it. The engines' per-round fold.
pub fn fold_top(t: &mut Vec<F128>, r: F128) {
    let h = t.len() / 2;
    let (lo, hi) = t.split_at_mut(h);
    morps_field::kernels::fold_halves(lo, hi, r);
    t.truncate(h);
}

/// Pairs a task takes in the dense kernels' parallel folds and sums
/// ([`fold_top_par`], `morps_sumcheck::sumcheck::pair_sums_par`).
pub const PAR_CHUNK: usize = 1 << 12;

/// Nanoseconds a pair of the dense kernels costs on one thread, about: a
/// fold measured 0.9, a round's sums over a few tables 1–4.
const PAIR_NS: usize = 2;

/// Whether `h` pairs are cut into tasks of [`PAR_CHUNK`]: at least two
/// tasks' worth, and enough work to pay for the cut ([`morps_field::par::worth`]);
/// otherwise the serial loop.
pub fn par_cut(h: usize) -> bool {
    h >= 2 * PAR_CHUNK && morps_field::par::worth(h * PAIR_NS)
}

/// [`fold_top`] cut into tasks (`par_cut`): [`kernels::round_pass`] with
/// no terms.
pub fn fold_top_par(t: &mut Vec<F128>, r: F128) {
    kernels::round_pass(t.len(), [t], r, &());
}

/// [`fold_top`] on each `m`-entry row of `t`, into a new table of the
/// rows' folded halves.
pub fn fold_rows(t: &[F128], m: usize, r: F128) -> Vec<F128> {
    let h = m / 2;
    let mut out = Vec::with_capacity(t.len() / 2);
    for row in t.chunks_exact(m) {
        let (lo, hi) = row.split_at(h);
        out.extend_from_slice(lo);
        let at = out.len() - h;
        morps_field::kernels::fold_halves(&mut out[at..], hi, r);
    }
    out
}

/// Evaluate a packed bit table's MLE at a point (`point[k]` ↔ bit `k`):
/// the top variables through [`fold_bits`], the rest through [`fold_top`].
pub fn eval_bits(bits: &[u64], n: usize, point: &[F128]) -> F128 {
    assert_eq!(point.len(), n);
    if n < 6 {
        // Under one word there is no whole-word suffix for
        // [`fold_bits`] to keep: lift the `2^n` bits and fold them all.
        let bits = crate::bits::Bits::view(bits, 1 << n);
        let mut t: Vec<F128> = (0..bits.len()).map(|i| if bits.get(i) { F128::ONE } else { F128::ZERO }).collect();
        for &r in point.iter().rev() {
            fold_top(&mut t, r);
        }
        return t[0];
    }
    let k = (n - 6).min(6);
    let top: Vec<F128> = point[n - k..].iter().rev().copied().collect();
    let mut t = fold_bits(bits, n, &top);
    for &r in point[..n - k].iter().rev() {
        fold_top(&mut t, r);
    }
    t[0]
}

#[cfg(test)]
mod tests {
    /// **`eq_at` is an entry of the table**, at every index of small
    /// points.
    #[test]
    fn eq_at_is_an_entry_of_the_table() {
        let mut rng = crate::testing::SplitMix(0xE0A7);
        for n in 0..6usize {
            let p: Vec<crate::F128> = (0..n).map(|_| rng.f128()).collect();
            let tab = super::eq_table(&p);
            for (idx, &want) in tab.iter().enumerate() {
                assert_eq!(super::eq_at(&p, idx as u64), want, "n = {n}, idx = {idx}");
            }
        }
    }

    /// **`eq_points` is the table read at the other point**: `eq(a, b)` for a
    /// Boolean `b` is entry `b` of `eq_table(a)`, and it is symmetric.
    #[test]
    fn eq_points_is_eq_at_a_boolean_point() {
        let mut rng = crate::testing::SplitMix(0xE0A8);
        for n in 0..6usize {
            let a: Vec<crate::F128> = (0..n).map(|_| rng.f128()).collect();
            let b: Vec<crate::F128> = (0..n).map(|_| rng.f128()).collect();
            assert_eq!(super::eq_points(&a, &b), super::eq_points(&b, &a), "n = {n}");
            for idx in 0..1u64 << n {
                assert_eq!(super::eq_points(&a, &super::index_point(idx as usize, n)), super::eq_at(&a, idx), "n = {n}, idx = {idx}");
            }
        }
    }

    use super::*;
    use crate::testing::{SplitMix, Xorshift};

    fn rand_words(s: &mut SplitMix, n: usize) -> Vec<u64> {
        (0..(1usize << n) / 64).map(|_| s.word()).collect()
    }
    fn bit(words: &[u64], j: usize) -> F128 {
        F128::from_u128(((words[j / 64] >> (j % 64)) & 1) as u128)
    }

    /// The convention pinned independently of every kernel: at a Boolean
    /// point `p` the MLE is the entry at `j = Σ_k p_k 2^k`, for `eq_table` and
    /// `eval_bits`.
    #[test]
    fn coordinate_k_is_index_bit_k() {
        let mut s = SplitMix(0xB17);
        let n = 8;
        let words = rand_words(&mut s, n);
        for j in [0usize, 1, 2, 5, 128, 129, 200, 255] {
            let p: Vec<F128> = (0..n).map(|k| F128::from_u128(((j >> k) & 1) as u128)).collect();
            let e = eq_table(&p);
            assert_eq!(e[j], F128::ONE);
            assert_eq!(e.iter().filter(|&&v| v == F128::ONE).count(), 1);
            assert_eq!(eval_bits(&words, n, &p), bit(&words, j), "index {j}");
        }
    }

    /// The four kernels agree with the dense eq-table sum at a random
    /// point: `eval_bits`, `fold_bits` (binding order, then `fold_top`
    /// top-down), `fold_words`, and the scaled staged fold.
    #[test]
    fn kernels_agree_with_the_dense_eq_table() {
        let mut s = SplitMix(0xF01D);
        let n = 10;
        let words = rand_words(&mut s, n);
        let point: Vec<F128> = (0..n).map(|_| s.f128()).collect();
        let e = eq_table(&point);
        let dense = (0..1usize << n).map(|j| e[j] * bit(&words, j)).fold(F128::ZERO, |a, b| a + b);
        assert_eq!(eval_bits(&words, n, &point), dense, "eval_bits");
        // Under a word — a four-variable table, as a bit-granular tile
        // of a small shape is — the same dense sum.
        for m in 0..6 {
            let p = &point[..m];
            let e = eq_table(p);
            let want = (0..1usize << m).map(|j| e[j] * bit(&words, j)).fold(F128::ZERO, |a, b| a + b);
            assert_eq!(eval_bits(&words, m, p), want, "eval_bits at {m} variables");
        }

        for k in [0usize, 1, 3, 4] {
            let top: Vec<F128> = point[n - k..].iter().rev().copied().collect();
            let scale = s.f128();
            let a = fold_bits(&words, n, &top);
            let b = fold_words(n, &top, F128::ONE, |wi| words[wi]);
            let c = fold_staged(n, &top, scale, &words[..]);
            assert_eq!(a, b, "fold_words = fold_bits (k={k})");
            assert_eq!(c, a.iter().map(|&v| scale * v).collect::<Vec<_>>(), "scaled (k={k})");
            // What remains is the table over variables 0..n−k: fold it
            // top-down, or dot it with the low eq table — same value.
            let mut t = a.clone();
            for &r in point[..n - k].iter().rev() {
                fold_top(&mut t, r);
            }
            assert_eq!(t[0], dense, "fold_bits then fold_top (k={k})");
            let low = eq_table(&point[..n - k]);
            let dot = a.iter().zip(&low).map(|(&x, &y)| x * y).fold(F128::ZERO, |p, q| p + q);
            assert_eq!(dot, dense, "fold_bits output is the low table (k={k})");
        }
    }

    /// A zero suffix word is skipped and the fold is the dense one:
    /// [`fold_bits`] and [`fold_words`] against the eq-table sum, over tables
    /// with all-slab zero suffix words at the first word, the last, both sides
    /// of a line boundary and at random, a word zero in every slab but one
    /// (not skipped), no zero word, and all zeros. `k = 7` is the production
    /// shape (two mask words), `k = 6` one, `k = 3` the general lookup.
    #[test]
    fn a_zero_suffix_word_folds_to_zero() {
        let mut s = SplitMix(0x2E80_5C1F);
        for k in [0usize, 3, 6, 7] {
            let n = k + 10;
            let suffix = (1usize << (n - k)) / 64;
            let top: Vec<F128> = (0..k).map(|_| s.f128()).collect();
            // `top` binds the top variable first: the slab's eq is over the
            // point `top` reversed.
            let point: Vec<F128> = top.iter().rev().copied().collect();
            let e = eq_table(&point);
            let dense = |words: &[u64]| -> Vec<F128> {
                (0..1usize << (n - k)).map(|x| (0..1usize << k).fold(F128::ZERO, |a, sl| a + e[sl] * bit(words, (sl << (n - k)) | x))).collect()
            };
            let zero_at = |words: &mut [u64], w: usize| {
                for sl in 0..1usize << k {
                    words[sl * suffix + w] = 0;
                }
            };
            let full = rand_words(&mut s, n);
            let mut gaps = full.clone();
            for w in [0, 7, 8, suffix - 1, 3, 11] {
                zero_at(&mut gaps, w);
            }
            // Zero in every slab but the last: not a zero word.
            zero_at(&mut gaps, 5);
            gaps[((1usize << k) - 1) * suffix + 5] = 1 << 17;
            for (what, words) in [("no zero word", full), ("gaps", gaps), ("all zero", vec![0u64; (1usize << n) / 64])] {
                let want = dense(&words);
                assert_eq!(fold_bits(&words, n, &top), want, "fold_bits, {what}, k = {k}");
                assert_eq!(fold_words(n, &top, F128::ONE, |wi| words[wi]), want, "fold_words, {what}, k = {k}");
            }
        }
    }

    /// The fold cut into tasks is the serial fold, bit for bit: every
    /// [`FoldPlan`] (a task a word, a part-line, a line, and [`FoldPlan::of`]
    /// at several widths) against the one-task plan, over tables with zero
    /// suffix words, at shapes under a mask group, of one, of one pass, of an
    /// odd number of passes and of many.
    #[test]
    fn a_planned_fold_is_the_serial_fold() {
        let mut s = SplitMix(0x9A7_F01D);
        for (k, n) in [(3usize, 12usize), (6, 13), (7, 14), (8, 15), (9, 16), (13, 19)] {
            let suffix = (1usize << (n - k)) / 64;
            let top: Vec<F128> = (0..k).map(|_| s.f128()).collect();
            let scale = s.f128();
            let mut words = rand_words(&mut s, n);
            for w in [0, suffix / 2, suffix - 1] {
                for sl in 0..1usize << k {
                    words[sl * suffix + w] = 0;
                }
            }
            // Zero in the first pass's slabs only: a pass skips, the next
            // does not.
            for sl in 0..(1usize << k).min(128) {
                words[sl * suffix + 1] = 0;
            }
            let one = FoldPlan { words: suffix };
            let want = fold_words_planned(n, &top, scale, &words[..], one);
            let point: Vec<F128> = top.iter().rev().copied().collect();
            let e = eq_table(&point);
            let dense: Vec<F128> =
                (0..suffix * 64).map(|x| (0..1usize << k).fold(F128::ZERO, |a, sl| a + scale * e[sl] * bit(&words, (sl << (n - k)) | x))).collect();
            assert_eq!(want, dense, "the serial fold is the dense one, k = {k}");
            let mut plans = vec![FoldPlan { words: 1 }, FoldPlan { words: 4.min(suffix) }, FoldPlan { words: LINE.min(suffix) }];
            plans.extend([2, 3, 10, 64].map(|t| FoldPlan::of(suffix, t)));
            for plan in plans {
                let got = fold_words_planned(n, &top, scale, &words[..], plan);
                assert_eq!(got, want, "a slice, k = {k}, {plan:?}");
                let got = fold_words_planned(n, &top, scale, &ByIndex(|wi| words[wi]), plan);
                assert_eq!(got, want, "by word, k = {k}, {plan:?}");
            }
            assert_eq!(FoldPlan::of(suffix, 1), one, "one thread is one task, k = {k}");
        }
    }

    #[test]
    fn transpose_matches() {
        let mut s = Xorshift(0x9e37_79b9_7f4a_7c15);
        for _ in 0..200 {
            let mut a = [0u64; 64];
            for v in a.iter_mut() {
                *v = s.word();
            }
            let mut b = a;
            super::transpose64(&mut a);
            super::transpose64_scalar(&mut b);
            assert_eq!(a, b);
            // involution: transposing twice returns the input
            super::transpose64(&mut a);
            super::transpose64_scalar(&mut b);
            assert_eq!(a, b);
        }
    }
}

// ------------------------------------------------- low-first kernels

/// [`fold_low`] in place: pair `(2j, 2j+1)` becomes entry `j`,
/// `t[2j] + r·(t[2j] + t[2j+1])`, and the table halves. No allocation, and
/// the multiply is by the fixed `r` kept in registers (as
/// [`morps_field::kernels::fold_halves`]). Entry `j` is written after entries `2j` and
/// `2j+1` are read, so the pass runs forward over one buffer.
pub fn fold_low_in_place(t: &mut Vec<F128>, r: F128) {
    let h = t.len() / 2;
    fold_low_run(&mut t[..2 * h], r);
    t.truncate(h);
}

/// [`fold_low_in_place`]'s loop on a run of `2h` entries, into its first
/// `h`.
#[inline]
fn fold_low_run(t: &mut [F128], r: F128) {
    let h = t.len() / 2;
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    unsafe {
        use std::arch::aarch64::*;
        let p = t.as_mut_ptr() as *mut u64;
        let m = morps_field::neon::MulBy::new(r);
        for j in 0..h {
            let a = vld1q_u64(p.add(4 * j));
            let b = vld1q_u64(p.add(4 * j + 2));
            vst1q_u64(p.add(2 * j), veorq_u64(a, m.mul(veorq_u64(a, b))));
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    for j in 0..h {
        let (a, b) = (t[2 * j], t[2 * j + 1]);
        t[j] = a + r * (a + b);
    }
}

/// The eq table of a point's suffix, advanced one coordinate at a time:
/// [`Self::table`] is `eq_table(point[i..])` after `i` calls of
/// [`Self::advance`]. Since `eq(β₀, 0) + eq(β₀, 1) = 1`, dropping the low
/// coordinate is the pair sum `t[j] ← t[2j] + t[2j+1]`, in place: the
/// per-round tables of an eq-stripped zerocheck cost one `eq_table` and
/// additions, not a table's products each round.
pub struct EqSuffix {
    t: Vec<F128>,
}

impl EqSuffix {
    /// The table of the whole point.
    pub fn new(point: &[F128]) -> Self {
        Self { t: eq_table(point) }
    }

    /// The current suffix's table.
    pub fn table(&self) -> &[F128] {
        &self.t
    }

    /// Drop the current suffix's low coordinate. A table of one entry
    /// (the empty suffix, `[1]`) stays as it is.
    pub fn advance(&mut self) {
        let h = self.t.len() / 2;
        for j in 0..h {
            self.t[j] = self.t[2 * j] + self.t[2 * j + 1];
        }
        self.t.truncate(h.max(1));
    }
}

#[cfg(test)]
mod low_first_tests {
    use super::*;
    use crate::testing::SplitMix;

    /// [`SplitEq`](morps_field::split_eq::SplitEq) is [`eq_table`]: entry by entry, its runs over ranges
    /// that straddle the high half's boundaries, a sparse sum, and after
    /// each top coordinate summed out, down to one index.
    #[test]
    fn the_split_eq_is_the_table() {
        let mut rng = SplitMix(0x5B1E);
        for n in [0usize, 1, 2, 5, 8] {
            let p = rng.point(n);
            let mut z = morps_field::split_eq::SplitEq::new(&p);
            let t = eq_table(&p);
            assert_eq!((0..z.len()).map(|x| z.at(x)).collect::<Vec<_>>(), t, "n = {n}");
            let len = t.len();
            for (a, b) in [(0, len), (len / 3, len - 1), (1, len.min(2))] {
                let mut got = Vec::new();
                let mut next = a;
                for (r, lo, hi) in z.runs(a..b) {
                    assert_eq!(r.start, next, "n = {n}: the runs tile the range");
                    next = r.end;
                    got.extend(lo.iter().map(|&l| l * hi));
                }
                assert_eq!(got, t[a..b.max(a)], "n = {n}, {a}..{b}");
            }
            let sparse: Vec<(usize, F128)> = (0..len).filter(|x| x % 3 != 1).map(|x| (x, rng.f128())).collect();
            let want = sparse.iter().fold(F128::ZERO, |a, &(x, v)| a + v * t[x]);
            assert_eq!(z.dot_sorted(sparse.iter().copied()), want, "n = {n}: dot_sorted");
            for k in (0..n).rev() {
                z.sum_top();
                let t = eq_table(&p[..k]);
                assert_eq!((0..z.len()).map(|x| z.at(x)).collect::<Vec<_>>(), t, "n = {n}, {k} left");
            }
        }
    }

    #[test]
    fn fold_low_in_place_is_fold_low() {
        let mut rng = SplitMix(0x10F0);
        for n in [1usize, 2, 3, 6, 9] {
            let v: Vec<F128> = (0..1usize << n).map(|_| rng.f128()).collect();
            let r = rng.f128();
            let mut t = v.clone();
            fold_low_in_place(&mut t, r);
            assert_eq!(t, fold_low(&v, r), "n = {n}");
        }
    }

    #[test]
    fn eq_suffix_is_the_suffix_table() {
        let mut rng = SplitMix(0xE05F);
        for n in 0..7usize {
            let p: Vec<F128> = (0..n).map(|_| rng.f128()).collect();
            let mut s = EqSuffix::new(&p);
            for i in 0..=n {
                assert_eq!(s.table(), eq_table(&p[i..]).as_slice(), "n = {n}, i = {i}");
                s.advance();
            }
            assert_eq!(s.table(), &[F128::ONE], "the empty suffix stays [1]");
        }
    }

    #[test]
    fn eq_table_scaled_is_the_scaled_table() {
        let mut rng = SplitMix(0xE05C);
        for n in [0usize, 1, 4, 15] {
            let p: Vec<F128> = (0..n).map(|_| rng.f128()).collect();
            let s = rng.f128();
            let want: Vec<F128> = eq_table(&p).into_iter().map(|e| s * e).collect();
            assert_eq!(eq_table_scaled(&p, s), want, "n = {n}");
        }
    }
}
