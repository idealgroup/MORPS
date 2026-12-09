//! Selected regions of a bit-indexed table: the [`Accessor`] that names a
//! region by local [`Field`]s, and the closed form of its weight's
//! multilinear extension, for any constant stride (docs/hash-layout.md
//! §7.2). [`Accessor::eval`] is the closed form (generic over [`Arith`],
//! the walk of `morps_cart::affine` run through [`ArithOps`]),
//! [`Accessor::table`] the prover's dense side, and [`Accessor::eval_pair`]
//! the 0/1 matrix of two accessors sharing a box.
//!
//! Submodules: [`layout`] (where each tile lives), [`tables`] (the witness
//! tables and region claims), [`select`] (the batching sumcheck),
//! [`shift`], [`split`] (docs/hash-layout.md §7.3), [`fixed`] (the
//! fixed-bytes claims), [`bind`] (the claims-off-the-wire convention),
//! [`pipeline`] (docs/selector-level.md §3's phases), [`opening`] (an
//! opening stated by hand), `fixtures` (feature `testing`). The consumers,
//! the level statement, the owed claims and the honest child are
//! `morps_snark::recursion`'s `consumer`, `selector`, `owed` and `honest`.

/// The tests of the two closed forms against brute force.
mod walk;

/// The prover's contraction behind [`select`] (`p_table`, `contract`),
/// reached as `region::select::{p_table, contract}`.
mod contract;

pub mod bind;
pub mod fixed;
#[cfg(any(test, feature = "testing"))]
pub mod fixtures;
pub mod layout;
pub mod opening;
pub mod pipeline;
pub mod select;
pub mod shift;
pub mod split;
pub mod tables;

use morps_field::{ZipEq, eq_table};
use std::ops::Range;

use morps_cart::affine::{self, Affine, AffineMap, Field};
use morps_core::F128;
use morps_core::bits::Bits;
use morps_core::sym::{Arith, ArithOps};

/// The `eq` mass of one axis's range, `Σ_{x ∈ [lo, extent)} eq(ρ, x)`, in
/// closed form (used by [`Accessor::mass`]); [`Field::is_full`] is the
/// case it answers with `1` and no arithmetic. The range is a difference
/// (in characteristic 2, a sum) of prefixes,
///
/// ```text
/// Σ_{x < b} eq(ρ, x) = Σ_{k : b_k = 1} eq(ρ_k, 0) · Π_{j > k} eq(ρ_j, b_j)
/// ```
///
/// accumulated in one downward pass: at most `2·lg − 1` multiplications,
/// `lg` for a one-ended range, none for a full axis.
pub fn range_mass<R: Arith>(field: &Field, rho: &[R]) -> R {
    assert_eq!(rho.len(), field.lg, "range_mass: one coordinate per axis bit");
    let hi = prefix_mass(rho, field.extent);
    if field.lo == 0 { hi } else { hi.add(&prefix_mass(rho, field.lo)) }
}

/// `Σ_{x < b} eq(ρ, x)` over the `rho.len()`-bit axis, one pass from the
/// top bit down; `b` at or above the axis's width has mass one.
fn prefix_mass<R: Arith>(rho: &[R], b: usize) -> R {
    let f: Vec<[R; 2]> = rho.iter().map(|r| [R::one().add(r), r.clone()]).collect();
    morps_core::mle::prefix_sum(&f, &vec![R::one(); rho.len() + 1], b as u64)
}

/// The multilinear extension of a bit vector, `Σ_{l : bits_l = 1}
/// Π_k eq(ρ_k, bit_k(l))` over an `lg`-bit index, from the set bits:
/// `popcount · (lg − 1)` multiplications, generic over [`Arith`] — for bits
/// that are a constant of the shape. [`morps_core::mle::eval_bits`] is the
/// same value by a fold over the table.
///
/// `bits` holds the `2^lg` entries, `lg = rho.len()`.
pub fn bits_mle_in<R: Arith, W: AsRef<[u64]>>(bits: &Bits<W>, rho: &[R]) -> R {
    let lg = rho.len();
    assert_eq!(bits.len(), 1 << lg, "bits_mle_in: one coordinate per index bit");
    bits.ones().fold(R::zero(), |acc, l| acc.add(&morps_core::mle::eq_at(rho, l as u64)))
}

/// A selected region of a `2^bits`-entry table: the fields addressing it
/// and the constant its flat indices start from. [`Accessor::new`] checks
/// that `x ↦ offset + Σ stride_f x_f` is injective on the ranges (so
/// [`Accessor::cells`] is a bijection onto the region) and lands inside
/// `bits` bits (so [`Accessor::eval`]'s walk ends with no carry pending).
///
/// The map itself (`bits`, `offset`, `fields`) is `morps-cart`'s
/// [`AffineMap`], which the accessor dereferences to: its evaluation is the
/// format's `Affine` node's walk, run here through [`ArithOps`].
#[derive(Clone)]
pub struct Accessor {
    /// The map: flat width, offset and fields.
    map: AffineMap,
    /// The map as an expanded evaluation's node, its walk's table built
    /// once however many evaluations read it.
    node: morps_core::expanded::Node,
}

impl PartialEq for Accessor {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl Eq for Accessor {}

impl std::hash::Hash for Accessor {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.map.hash(h)
    }
}

impl std::ops::Deref for Accessor {
    type Target = AffineMap;

    fn deref(&self) -> &AffineMap {
        &self.map
    }
}

impl From<AffineMap> for Accessor {
    /// The accessor over a map [`AffineMap::new`] checked.
    fn from(map: AffineMap) -> Self {
        Self { node: morps_core::expanded::Node::new(morps_cart::affine::Affine::Map(map.clone())), map }
    }
}

impl std::fmt::Debug for Accessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.map.fmt(f)
    }
}

impl Accessor {
    /// Its map as an expanded evaluation's node, shared.
    pub fn node(&self) -> morps_core::expanded::Node {
        self.node.clone()
    }

    /// A checked accessor, or why the description is not one.
    ///
    /// Rejects a zero stride, an empty or inverted range, an extent past its
    /// padded width, a flat index that does not fit `bits`, and a map that is
    /// not injective on the ranges. Injectivity is decided by the nesting test
    /// (sorted by stride, each stride exceeds the span of all smaller ones)
    /// and, when that fails, by enumerating the region, refused beyond `2^22`
    /// cells.
    pub fn new(bits: usize, offset: usize, fields: Vec<Field>) -> Result<Self, String> {
        AffineMap::new(bits, offset, fields).map(Self::from)
    }

    /// Cut the flat index at bit `at` into the accessor on the low `at` bits
    /// and the accessor on the rest, so that
    ///
    /// ```text
    /// w̃(ρ, r) = low.eval(ρ[..low.local_bits()], r[..at])
    ///         · high.eval(ρ[low.local_bits()..], r[at..])
    /// ```
    ///
    /// The low accessor takes `bits = at`, `offset mod 2^at` and the fields
    /// whose stride is below `2^at`; the high one takes `bits − at`,
    /// `offset >> at` and the rest, each stride divided by `2^at`. The low
    /// half's fit check is the no-carry guarantee.
    ///
    /// # Errors
    ///
    /// * the low strides are not a prefix of the field list (the error names
    ///   the offending field);
    /// * a high field's stride is not a multiple of `2^at`;
    /// * either half fails [`Accessor::new`] (for the low half, a carry
    ///   across the cut).
    pub fn split(&self, at: usize) -> Result<(Self, Self), String> {
        if at > self.bits {
            return Err(format!("split at {at}: past the index's {} bits", self.bits));
        }
        let unit = 1usize << at;
        let n_low = self.fields.iter().take_while(|f| f.stride < unit).count();
        let mut low_fields = self.fields[..n_low].to_vec();
        let mut high_fields = Vec::with_capacity(self.fields.len() - n_low);
        for (i, f) in self.fields.iter().enumerate().skip(n_low) {
            if f.stride < unit {
                return Err(format!(
                    "split at {at}: field {i}'s stride {} is below 2^{at}, but field {} above \
                     it is not — the low strides must be a prefix of the field list",
                    f.stride, n_low
                ));
            }
            if !f.stride.is_multiple_of(unit) {
                return Err(format!("split at {at}: field {i}'s stride {} is not a multiple of 2^{at}", f.stride));
            }
            high_fields.push(Field { stride: f.stride >> at, ..f.clone() });
        }
        low_fields.shrink_to_fit();
        let low = Self::new(at, self.offset & (unit - 1), low_fields).map_err(|e| format!("split at {at}: the low half carries out of it: {e}"))?;
        let high = Self::new(self.bits - at, self.offset >> at, high_fields).map_err(|e| format!("split at {at}: the high half is not an accessor: {e}"))?;
        Ok((low, high))
    }

    /// Every in-range local coordinate vector with the flat index it lands at,
    /// `(local, idx(local))`: [`AffineMap::cells`].
    pub fn cells(&self) -> impl Iterator<Item = (usize, usize)> {
        self.map.cells()
    }

    /// The same cells as [`Accessor::cells`], as runs, when field `0` has
    /// stride one: fixing the higher fields to one tuple then leaves
    /// `extent_0 − lo_0` consecutive local indices at consecutive flat cells.
    ///
    /// Returns the run `lo_0 .. extent_0` and one `(base_local, base_flat)`
    /// per tuple, in [`cells`]' order over the higher fields; cell `l` of a
    /// tuple's run is local `base_local | l` at flat index `base_flat + l`.
    /// `None` when field `0`'s stride is not one (the caller falls back to
    /// [`cells`]).
    ///
    /// ```
    /// use morps_cart::affine::Field;
    /// use morps_iop::keccak::region::Accessor;
    ///
    /// // Two digests of 8 bits at stride 1, 4,096 cells apart.
    /// let a = Accessor::new(
    ///     16,
    ///     100,
    ///     vec![Field::range(4, 2, 10, 1), Field::new(2, 3, 4096)],
    /// )
    /// .unwrap();
    /// let (run, tuples) = a.rows().unwrap();
    /// let flat: Vec<(usize, usize)> = tuples
    ///     .flat_map(|(base_local, base_flat)| {
    ///         run.clone().map(move |l| (base_local | l, base_flat + l))
    ///     })
    ///     .collect();
    /// assert_eq!(flat, a.cells().collect::<Vec<_>>());
    ///
    /// // A field 0 that is not the unit-stride axis has no runs.
    /// let b = Accessor::new(16, 0, vec![Field::new(4, 10, 2)]).unwrap();
    /// assert!(b.rows().is_none());
    /// ```
    ///
    /// [`cells`]: Accessor::cells
    pub fn rows(&self) -> Option<(Range<usize>, impl Iterator<Item = (usize, usize)> + '_)> {
        let cut = &self.fields[0];
        if cut.stride != 1 {
            return None;
        }
        let (cut_lg, offset, higher) = (cut.lg, self.offset, &self.fields[1..]);
        let total: usize = higher.iter().map(Field::count).product();
        let tuples = (0..total).map(move |i| {
            let (mut rest, mut local, mut flat, mut shift) = (i, 0usize, offset, cut_lg);
            for f in higher {
                let x = f.lo + rest % f.count();
                rest /= f.count();
                local |= x << shift;
                shift += f.lg;
                flat += f.stride * x;
            }
            (local, flat)
        });
        Some((cut.lo..cut.extent, tuples))
    }

    /// The dense weight over the flat index: `2^bits` entries, the region's
    /// cells carrying `eq(ρ, x)`, the rest zero. Its MLE is [`Accessor::eval`].
    pub fn table(&self, rho: &[F128]) -> Vec<F128> {
        assert_eq!(rho.len(), self.local_bits(), "table: one coordinate per local bit");
        let eqt = eq_table(rho);
        let mut out = vec![F128::ZERO; 1usize << self.bits];
        // By runs where there are any ([`Accessor::rows`]): the mixed-radix
        // division once a run, not once a cell. A field-less accessor is
        // its one cell.
        match self.fields.first().and_then(|_| self.rows()) {
            Some((run, tuples)) => {
                for (base_local, base_flat) in tuples {
                    for l in run.clone() {
                        out[base_flat + l] += eqt[base_local | l];
                    }
                }
            }
            None => {
                for (local, flat) in self.cells() {
                    out[flat] += eqt[local];
                }
            }
        }
        out
    }

    /// `w̃(ρ, r)` in closed form, generic over the value domain. `rho` carries
    /// [`AffineMap::local_bits`] coordinates (a block per field, LSB-first
    /// inside a block) and `r` carries `bits`.
    pub fn eval<R: Arith>(&self, rho: &[R], r: &[R]) -> R {
        assert_eq!(rho.len(), self.local_bits(), "eval: one coordinate per local bit");
        assert_eq!(r.len(), self.bits, "eval: one coordinate per index bit");
        affine::eval(&ArithOps, &Affine::Map(self.map.clone()), r, rho)
    }

    /// The box's `eq` mass at a point over the local coordinates,
    /// `Σ_{x ∈ box} eq(ρ, x) = Π_f`[`range_mass`]. Independent of the offset
    /// and strides; a full-axis field contributes `1` at no cost. A claim
    /// about a constant region is the constant's extension times this
    /// ([`super::region::fixed`]).
    pub fn mass<R: Arith>(&self, rho: &[R]) -> R {
        assert_eq!(rho.len(), self.local_bits(), "mass: one coordinate per local bit");
        let (mut acc, mut got, mut at) = (R::one(), false, 0usize);
        for f in &self.fields {
            let block = &rho[at..at + f.lg];
            at += f.lg;
            if f.is_full() {
                continue;
            }
            let m = range_mass(f, block);
            acc = if got { acc.mul(&m) } else { m };
            got = true;
        }
        acc
    }

    /// `Σ_x eq(r_self, idx_self(x)) · eq(r_other, idx_other(x))` over the
    /// shared box: the extension at `(r_self, r_other)` of the 0/1 matrix
    /// `M[idx_self(x)][idx_other(x)] = 1`.
    ///
    /// The two accessors share a box (same field count; equal `lg`, `lo` and
    /// `extent` field by field); strides, offset and `bits` are each side's
    /// own, and each point is its side's `bits` long. Equal offsets are
    /// allowed (the diagonal).
    ///
    /// # Panics
    ///
    /// If the two accessors do not share a box, or if a point's length is not
    /// its side's `bits`.
    pub fn eval_pair<R: Arith>(&self, other: &Accessor, r_self: &[R], r_other: &[R]) -> R {
        self.assert_shared_box(other);
        affine::eval(&ArithOps, &Affine::Pair(self.map.clone(), other.map.clone()), r_self, r_other)
    }

    /// [`Accessor::eval_pair`]'s contract on the two sides: one box.
    fn assert_shared_box(&self, other: &Accessor) {
        assert_eq!(
            self.fields.len(),
            other.fields.len(),
            "eval_pair: the two accessors must share a box — the same number of fields, with \
             equal lg, lo and extent (stride, offset and bits may differ)"
        );
        for (i, (a, b)) in self.fields.iter().zip_eq(&other.fields).enumerate() {
            assert!(
                (a.lg, a.lo, a.extent) == (b.lg, b.lo, b.extent),
                "eval_pair: the two accessors must share a box — the same number of fields, with \
                 equal lg, lo and extent (stride, offset and bits may differ); field {i} is \
                 [{}, {}) of 2^{} against [{}, {}) of 2^{}",
                a.lo,
                a.extent,
                a.lg,
                b.lo,
                b.extent,
                b.lg
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_core::mle::{eval_bits, eval_mle};
    use morps_core::testing::SplitMix;
    use std::collections::HashSet;

    /// The closed form against the dense weight's MLE, at a pseudorandom
    /// `(ρ, r)`. The one assertion every case below makes.
    fn agrees(acc: &Accessor, seed: u64) {
        let mut rng = SplitMix(seed);
        let rho = rng.point(acc.local_bits());
        let r = rng.point(acc.bits);
        let want = eval_mle(&acc.table(&rho), &r);
        assert_eq!(acc.eval(&rho, &r), want, "{acc:?}");
    }

    /// [`Field::new`] under the name the cases below read best with.
    pub(super) fn field(lg: usize, extent: usize, stride: usize) -> Field {
        Field::new(lg, extent, stride)
    }

    /// Case 1: the identity on three bits inside a six-bit index.
    #[test]
    fn single_dyadic_run() {
        let acc = Accessor::new(6, 0, vec![field(3, 8, 1)]).unwrap();
        assert_eq!(acc.cells().count(), 8);
        agrees(&acc, 1);
    }

    /// Case 2: `docs/hash-layout.md` §7.2's window with a gap, the offset not a
    /// multiple of the run's total span (a carry state).
    #[test]
    fn aligned_window_with_gap() {
        let acc = Accessor::new(8, 64, vec![field(2, 4, 1), field(3, 8, 16)]).unwrap();
        assert_eq!(acc.cells().count(), 32);
        agrees(&acc, 2);
    }

    /// Case 3: the same window with both extents ragged.
    #[test]
    fn ragged_extents() {
        let acc = Accessor::new(8, 64, vec![field(2, 3, 1), field(3, 5, 16)]).unwrap();
        assert_eq!(acc.cells().count(), 15);
        agrees(&acc, 3);
    }

    /// Case 4, the point of the module: `idx = 9q + d` with `d < 9` and
    /// `q < 45` — 405 cells of 512, a stride with no dyadic form at all.
    #[test]
    fn non_dyadic_stride() {
        let acc = Accessor::new(9, 0, vec![field(4, 9, 1), field(6, 45, 9)]).unwrap();
        let cells: Vec<(usize, usize)> = acc.cells().collect();
        assert_eq!(cells.len(), 405);
        let flat: HashSet<usize> = cells.iter().map(|&(_, f)| f).collect();
        assert_eq!(flat.len(), 405, "the flat indices are distinct");
        for (local, f) in &cells {
            assert_eq!(*f, 9 * (local >> 4) + (local & 15));
        }
        agrees(&acc, 4);
    }

    /// Case 5: the same, started at a constant that is a multiple of
    /// nothing.
    #[test]
    fn non_dyadic_stride_with_offset() {
        let acc = Accessor::new(10, 37, vec![field(4, 9, 1), field(6, 45, 9)]).unwrap();
        assert_eq!(acc.cells().count(), 405);
        agrees(&acc, 5);
    }

    /// Case 6: a digest pair over a packed slot, across a ragged instance
    /// axis — §7.2's `{c0, c1}` chunk factor as an accessor.
    #[test]
    fn chunk_pattern_region() {
        let acc = Accessor::new(15, 0, vec![field(7, 128, 1), field(1, 2, 128), field(3, 5, 4096)]).unwrap();
        assert_eq!(acc.cells().count(), 128 * 2 * 5);
        agrees(&acc, 6);
    }

    /// Case 7: multi-block dense packing — 45 hashes a block, eight
    /// blocks, no gap between them.
    #[test]
    fn dense_multi_block_packing() {
        let acc = Accessor::new(9, 0, vec![field(6, 45, 1), field(3, 8, 45)]).unwrap();
        assert_eq!(acc.cells().count(), 360);
        agrees(&acc, 7);
    }

    /// A field padded wider than the index: its top bits cannot be set
    /// inside the extent, so no position reads them and they contribute
    /// `eq(ρ, 0)` as the walk's emissions.
    #[test]
    fn bits_past_the_index_are_forced_to_zero() {
        let acc = Accessor::new(4, 0, vec![field(6, 9, 1)]).unwrap();
        assert_eq!(acc.local_bits(), 6);
        assert_eq!(acc.cells().count(), 9);
        agrees(&acc, 8);
    }

    /// A field that starts above zero — one piece of a region whose
    /// local-to-flat map is affine only in stretches. The lower bound is
    /// the same comparator as the extent, accepted the other way round.
    #[test]
    fn lower_bounded_field() {
        let acc = Accessor::new(8, 0, vec![Field::range(5, 9, 25, 1)]).unwrap();
        let cells: Vec<(usize, usize)> = acc.cells().collect();
        assert_eq!(cells.len(), 16);
        assert!(cells.iter().all(|&(l, f)| l == f && (9..25).contains(&f)));
        agrees(&acc, 20);
        // A lower bound on a padded axis, above a second field.
        let two = Accessor::new(9, 3, vec![Field::range(4, 5, 16, 1), field(3, 6, 17)]).unwrap();
        assert_eq!(two.cells().count(), 11 * 6);
        agrees(&two, 21);
    }

    /// A full axis cut in two at an arbitrary point is the axis: the sum
    /// of the two pieces' weights is the whole region's, which is the
    /// property [`super::layout`] builds every region out of.
    #[test]
    fn two_pieces_sum_to_the_whole() {
        let mut rng = SplitMix(0x9E11);
        let whole = Accessor::new(7, 5, vec![field(4, 13, 1), field(2, 3, 16)]).unwrap();
        let lo = Accessor::new(7, 5, vec![Field::range(4, 0, 6, 1), field(2, 3, 16)]).unwrap();
        let hi = Accessor::new(7, 5, vec![Field::range(4, 6, 13, 1), field(2, 3, 16)]).unwrap();
        let rho = rng.point(whole.local_bits());
        let r = rng.point(whole.bits);
        assert_eq!(lo.eval(&rho, &r) + hi.eval(&rho, &r), whole.eval(&rho, &r));
        let union: HashSet<(usize, usize)> = lo.cells().chain(hi.cells()).collect();
        assert_eq!(union, whole.cells().collect::<HashSet<_>>());
    }

    /// The closed form against brute force over a sweep of shapes — full
    /// axes and both ends cut, dyadic and odd strides, aligned and
    /// arbitrary offsets — rather than only the cases above.
    #[test]
    fn a_sweep_of_shapes_agrees_with_brute_force() {
        let mut rng = SplitMix(0x5EED);
        let (mut built, mut tried, mut bounded) = (0usize, 0usize, 0usize);
        while tried < 600 && built < 160 {
            tried += 1;
            let bits = 6 + (rng.word() % 5) as usize;
            let nf = 1 + (rng.word() % 3) as usize;
            let fields: Vec<Field> = (0..nf)
                .map(|_| {
                    let lg = 1 + (rng.word() % 4) as usize;
                    let extent = 1 + (rng.word() % (1 << lg)) as usize;
                    let lo = (rng.word() % extent as u64) as usize;
                    let stride = 1 + (rng.word() % 40) as usize;
                    Field::range(lg, lo, extent, stride)
                })
                .collect();
            let offset = (rng.word() % (1 << bits)) as usize;
            bounded += fields.iter().filter(|f| f.lo > 0).count().min(1);
            let Ok(acc) = Accessor::new(bits, offset, fields) else { continue };
            built += 1;
            agrees(&acc, rng.word());
        }
        assert!(built > 40, "the sweep built only {built} accessors");
        assert!(bounded > 40, "the sweep tried only {bounded} lower-bounded shapes");
    }

    /// [`Accessor::rows`] is [`Accessor::cells`] regrouped, in the same order,
    /// and `Some` exactly when field 0 has stride one — over the shape sweep,
    /// field 0's stride forced to one on every other draw.
    #[test]
    fn rows_are_cells_in_runs() {
        let mut rng = SplitMix(0x120B5);
        let (mut runs, mut none) = (0usize, 0usize);
        for t in 0..600 {
            let bits = 6 + (rng.word() % 5) as usize;
            let nf = 1 + (rng.word() % 3) as usize;
            let mut fields: Vec<Field> = (0..nf)
                .map(|_| {
                    let lg = 1 + (rng.word() % 4) as usize;
                    let extent = 1 + (rng.word() % (1 << lg)) as usize;
                    let lo = (rng.word() % extent as u64) as usize;
                    let stride = 1 + (rng.word() % 40) as usize;
                    Field::range(lg, lo, extent, stride)
                })
                .collect();
            if t % 2 == 0 {
                fields[0].stride = 1;
            }
            let offset = (rng.word() % (1 << bits)) as usize;
            let Ok(acc) = Accessor::new(bits, offset, fields) else { continue };
            let want: Vec<(usize, usize)> = acc.cells().collect();
            match acc.rows() {
                Some((run, tuples)) => {
                    assert_eq!(acc.fields[0].stride, 1, "{acc:?}");
                    assert_eq!(run, acc.fields[0].lo..acc.fields[0].extent, "{acc:?}");
                    let got: Vec<(usize, usize)> =
                        tuples.flat_map(|(base_local, base_flat)| run.clone().map(move |l| (base_local | l, base_flat + l))).collect();
                    assert_eq!(got, want, "{acc:?}");
                    runs += 1;
                }
                None => {
                    assert_ne!(acc.fields[0].stride, 1, "{acc:?}");
                    none += 1;
                }
            }
        }
        assert!(runs > 40, "the sweep built only {runs} run-shaped accessors");
        assert!(none > 40, "the sweep built only {none} accessors without runs");
    }

    /// [`Accessor::split`]'s contract: the weight factors across the cut.
    fn factors(acc: &Accessor, at: usize, seed: u64) {
        let (low, high) = acc.split(at).unwrap_or_else(|e| panic!("{acc:?}: {e}"));
        assert_eq!(low.bits, at);
        assert_eq!(high.bits, acc.bits - at);
        assert_eq!(low.local_bits() + high.local_bits(), acc.local_bits());
        let mut rng = SplitMix(seed);
        let rho = rng.point(acc.local_bits());
        let r = rng.point(acc.bits);
        let k = low.local_bits();
        assert_eq!(acc.eval(&rho, &r), low.eval(&rho[..k], &r[..at]) * high.eval(&rho[k..], &r[at..]), "{acc:?} at {at}");
        // And the cut really is the index's: the low fields are a prefix,
        // so they are the fast-varying group of `cells`, and every flat
        // index is its two halves concatenated.
        let hi: Vec<usize> = high.cells().map(|(_, f)| f).collect();
        let lo: Vec<usize> = low.cells().map(|(_, f)| f).collect();
        for (i, (_, flat)) in acc.cells().enumerate() {
            assert_eq!(flat, (hi[i / lo.len()] << at) | lo[i % lo.len()]);
        }
    }

    /// The cut, on shapes that have one: a dyadic window, a region whose
    /// low axis is ragged and offset, and a two-field high half.
    #[test]
    fn split_factors_the_weight() {
        factors(&Accessor::new(10, 0, vec![field(4, 9, 1), field(6, 45, 16)]).unwrap(), 4, 30);
        factors(&Accessor::new(10, 37, vec![Field::range(5, 7, 25, 1), field(3, 6, 32)]).unwrap(), 5, 31);
        factors(&Accessor::new(12, 5 << 6, vec![field(3, 5, 1), field(2, 3, 64), field(2, 4, 256)]).unwrap(), 6, 32);
        // A cut with nothing below it, and one with nothing above.
        factors(&Accessor::new(8, 3 << 4, vec![field(4, 9, 16)]).unwrap(), 4, 33);
        factors(&Accessor::new(6, 5, vec![field(3, 6, 1)]).unwrap(), 6, 34);
    }

    /// The three refusals: a low stride that is not a prefix, a high
    /// stride straddling the cut, and a low half that carries out of it.
    #[test]
    fn split_rejects() {
        let interleaved = Accessor::new(9, 0, vec![field(2, 4, 16), field(2, 4, 1), field(2, 4, 64)]).unwrap();
        let err = interleaved.split(4).unwrap_err();
        assert!(err.contains("field 1's stride 1 is below 2^4"), "{err}");
        let straddles = Accessor::new(9, 0, vec![field(2, 4, 1), field(3, 8, 24)]).unwrap();
        let err = straddles.split(4).unwrap_err();
        assert!(err.contains("not a multiple of 2^4"), "{err}");
        // The low half runs off the end of its own window: offset 12 plus
        // the axis's 7 lands at 19, which is a carry into bit 4.
        let carries = Accessor::new(9, 12, vec![field(3, 8, 1), field(3, 8, 32)]).unwrap();
        let err = carries.split(4).unwrap_err();
        assert!(err.contains("the low half carries out of it"), "{err}");
        assert!(carries.split(10).unwrap_err().contains("past the index's 9 bits"));
    }

    /// The same over the sweep's shapes: wherever a split exists, the
    /// weight factors through it.
    #[test]
    fn a_sweep_of_splits_factors() {
        let mut rng = SplitMix(0x5911);
        let (mut built, mut split) = (0usize, 0usize);
        while built < 200 && split < 60 {
            built += 1;
            let bits = 6 + (rng.word() % 5) as usize;
            let nf = 1 + (rng.word() % 3) as usize;
            let fields: Vec<Field> = (0..nf)
                .map(|_| {
                    let lg = 1 + (rng.word() % 4) as usize;
                    let extent = 1 + (rng.word() % (1 << lg)) as usize;
                    let lo = (rng.word() % extent as u64) as usize;
                    let stride = 1usize << (rng.word() % 6);
                    Field::range(lg, lo, extent, stride)
                })
                .collect();
            let offset = (rng.word() % (1 << bits)) as usize;
            let Ok(acc) = Accessor::new(bits, offset, fields) else { continue };
            let at = 1 + (rng.word() as usize % (acc.bits - 1));
            if acc.split(at).is_err() {
                continue;
            }
            split += 1;
            factors(&acc, at, rng.word());
        }
        assert!(split > 20, "the sweep found only {split} splittable shapes");
    }

    /// Case 8: the constructor's two refusals.
    #[test]
    fn constructor_rejects() {
        let refused = |bits, fields, why: &str| matches!(Accessor::new(bits, 0, fields), Err(e) if e.contains(why));
        assert!(refused(6, vec![field(2, 4, 1), field(2, 4, 1)], "not injective"), "two fields at stride 1 are not injective");
        assert!(refused(2, vec![field(3, 8, 1)], "flat index 7 does not fit 2 bits"), "index 7 does not fit 2 bits");
        assert!(refused(6, vec![field(2, 5, 1)], "extent 5 exceeds 2^2"), "extent past the width");
        assert!(refused(6, vec![field(2, 4, 0)], "stride must be at least 1"), "a zero stride");
        assert!(refused(6, vec![Field::range(3, 5, 5, 1)], "the range [5, 5) is empty"), "an empty range");
        assert!(refused(6, vec![Field::range(3, 6, 4, 1)], "the range [6, 4) is empty"), "an inverted range");
    }

    // ------------------------------------------ the mass and the constant

    /// [`range_mass`] against the brute-force sum of the `eq` table over
    /// the range, on a sweep of widths and both ends cut.
    #[test]
    fn range_mass_is_the_brute_force_sum() {
        let mut rng = SplitMix(0x2A55);
        let mut cut = 0usize;
        for lg in 0..=6usize {
            let n = 1usize << lg;
            for extent in 1..=n {
                for lo in 0..extent {
                    let f = Field::range(lg, lo, extent, 1);
                    let rho = rng.point(lg);
                    let eqt = eq_table(&rho);
                    let want = (lo..extent).fold(F128::ZERO, |a, x| a + eqt[x]);
                    assert_eq!(range_mass(&f, &rho), want, "{f:?}");
                    cut += usize::from(!f.is_full());
                }
            }
        }
        assert!(cut > 100, "the sweep tried only {cut} cut ranges");
        // A full axis is mass one, with no arithmetic at all.
        let full = Field::new(5, 32, 1);
        assert_eq!(range_mass(&full, &rng.point(5)), F128::ONE);
    }

    /// [`Accessor::mass`] against the sum of `eq(ρ, ·)` over the
    /// accessor's own cells — the box it enumerates.
    #[test]
    fn mass_is_the_boxs_eq_sum() {
        let mut rng = SplitMix(0x2A56);
        for acc in [
            Accessor::new(9, 0, vec![field(4, 9, 1), field(5, 20, 16)]).unwrap(),
            Accessor::new(9, 3, vec![Field::range(4, 5, 13, 1), Field::range(3, 1, 7, 16)]).unwrap(),
            Accessor::new(6, 0, vec![field(3, 8, 1), Field::range(0, 0, 1, 8)]).unwrap(),
            Accessor::new(8, 0, vec![field(4, 16, 1), field(4, 16, 16)]).unwrap(),
        ] {
            let rho = rng.point(acc.local_bits());
            let eqt = eq_table(&rho);
            let want = acc.cells().fold(F128::ZERO, |a, (local, _)| a + eqt[local]);
            assert_eq!(acc.mass(&rho), want, "{acc:?}");
        }
    }

    /// [`bits_mle_in`] against [`morps_core::mle::eval_bits`], over
    /// widths that do and do not fill a word.
    #[test]
    fn bits_mle_in_is_eval_bits() {
        let mut rng = SplitMix(0x2A57);
        for lg in 1..=10usize {
            let total = 1usize << lg;
            let mut bits = vec![0u64; total.div_ceil(64).max(1)];
            for w in bits.iter_mut() {
                *w = rng.word();
            }
            if total < 64 {
                bits[0] &= (1u64 << total) - 1;
            }
            let rho = rng.point(lg);
            // `eval_bits` folds whole words, so it wants six bits at
            // least; below that the brute-force sum is the oracle.
            let want = if lg >= 6 {
                eval_bits(&bits, lg, &rho)
            } else {
                let eqt = eq_table(&rho);
                (0..total).filter(|l| (bits[0] >> l) & 1 == 1).fold(F128::ZERO, |a, l| a + eqt[l])
            };
            assert_eq!(bits_mle_in(&Bits::view(&bits, total), &rho), want, "lg = {lg}");
        }
        // An all-zero constant is zero at every point, and a width of
        // zero is the single bit itself.
        assert_eq!(bits_mle_in(&Bits::view(&[0u64], 64), &rng.point(6)), F128::ZERO);
        assert_eq!(bits_mle_in::<F128, _>(&Bits::view(&[1u64], 1), &[]), F128::ONE);
        assert_eq!(bits_mle_in::<F128, _>(&Bits::view(&[0u64], 1), &[]), F128::ZERO);
    }
}
