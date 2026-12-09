//! Factored vectors (§5.0): the object operation 3 consumes and produces.
//!
//! A factored vector over a block group is a list of factors, each over a
//! contiguous sub-range of the group's blocks, the ranges partitioning the
//! group; the vector is the Kronecker product of the factors, low blocks
//! first. `eq(r)` in the finest form is one [`Factor::Eq`] per block, which
//! costs nothing until a node reads it: a block a node does not touch passes
//! through unmaterialized.
//!
//! `eq_points` is this crate's own copy of `morps_core::mle`'s, at `F128`:
//! `morps-cart` depends on the field and the NTT alone (`Cargo.toml`), and
//! a matrix format has no business linking a prover. The eq table and
//! [`SplitEq`](morps_field::split_eq::SplitEq) are the field's.

use morps_field::{F128, ZipEq, eq_table};

/// `eq(x, y)` at two points of one width: `Π (1 + x_k + y_k)`.
pub(crate) fn eq_points(x: &[F128], y: &[F128]) -> F128 {
    x.iter().zip_eq(y).fold(F128::ONE, |acc, (&a, &b)| acc * (F128::ONE + a + b))
}

/// One factor of a [`Factored`] vector, over the next `blocks` blocks of its
/// group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Factor {
    /// `eq(point, ·)`, not materialized.
    Eq {
        /// Blocks covered (a width-0 block is covered too).
        blocks: usize,
        /// One coordinate per bit of the blocks.
        point: Vec<F128>,
    },
    /// A table over the blocks' bits.
    Table {
        /// Blocks covered.
        blocks: usize,
        /// `2^bits` entries.
        table: Vec<F128>,
    },
}

impl Factor {
    /// How many blocks of the group this factor covers.
    pub fn blocks(&self) -> usize {
        match self {
            Factor::Eq { blocks, .. } | Factor::Table { blocks, .. } => *blocks,
        }
    }

    /// The factor's width in bits.
    pub fn bits(&self) -> usize {
        match self {
            Factor::Eq { point, .. } => point.len(),
            Factor::Table { table, .. } => table.len().trailing_zeros() as usize,
        }
    }

    /// The factor as a table.
    pub fn table(&self) -> std::borrow::Cow<'_, [F128]> {
        match self {
            Factor::Eq { point, .. } => eq_table(point).into(),
            Factor::Table { table, .. } => table.as_slice().into(),
        }
    }
}

/// A factored vector (§5.0). The inner list is what a matrix's
/// [`crate::Matrix::apply_transpose_factored`] reads and writes.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Factored(pub Vec<Factor>);

impl Factored {
    /// `eq(point, ·)` in the finest form: one [`Factor::Eq`] per block of
    /// `widths`, `point[k]` carrying bit `k` of the group's index.
    ///
    /// # Panics
    ///
    /// If the point's length is not the blocks' total width.
    pub fn eq(point: &[F128], widths: &[u32]) -> Self {
        let mut rest = point;
        let out = widths
            .iter()
            .map(|&w| {
                let (now, later) = rest.split_at(w as usize);
                rest = later;
                Factor::Eq { blocks: 1, point: now.to_vec() }
            })
            .collect();
        assert!(rest.is_empty(), "a point is one coordinate per bit of the group");
        Self(out)
    }

    /// One dense factor over the whole group of `blocks` blocks.
    pub fn dense(blocks: usize, table: Vec<F128>) -> Self {
        Self(vec![Factor::Table { blocks, table }])
    }

    /// The vector as one table over the whole group.
    pub fn to_dense(&self) -> Vec<F128> {
        merge(&self.0)
    }

    /// `⟨self, eq(y)⟩`, the product of per-factor dots. `y` is one coordinate
    /// per bit of the group.
    ///
    /// # Panics
    ///
    /// If `y` is not as wide as the factors.
    pub fn dot_eq(&self, y: &[F128]) -> F128 {
        dot_eq(&self.0, y)
    }
}

/// The tensor of `factors`, low factor in the low bits, as one table. All
/// [`Factor::Eq`] is one doubling.
pub(crate) fn merge(factors: &[Factor]) -> Vec<F128> {
    if factors.iter().all(|f| matches!(f, Factor::Eq { .. })) {
        let point: Vec<F128> = factors
            .iter()
            .flat_map(|f| match f {
                Factor::Eq { point, .. } => point.iter().copied(),
                Factor::Table { .. } => unreachable!("matched above"),
            })
            .collect();
        return eq_table(&point);
    }
    let mut acc = vec![F128::ONE];
    for f in factors {
        let t = f.table();
        let mut next = Vec::with_capacity(acc.len() * t.len());
        for &h in t.iter() {
            next.extend(acc.iter().map(|&a| a * h));
        }
        acc = next;
    }
    acc
}

/// [`Factored::dot_eq`] over a slice of factors.
pub(crate) fn dot_eq(factors: &[Factor], y: &[F128]) -> F128 {
    let mut rest = y;
    let mut acc = F128::ONE;
    for f in factors {
        let (now, later) = rest.split_at(f.bits());
        rest = later;
        acc *= match f {
            Factor::Eq { point, .. } => eq_points(point, now),
            Factor::Table { table, .. } => table.iter().zip_eq(eq_table(now)).fold(F128::ZERO, |a, (&t, e)| a + t * e),
        };
    }
    assert!(rest.is_empty(), "a point is one coordinate per bit of the group");
    acc
}

/// `factors` cut after `k` blocks: `None` when a factor straddles the cut.
pub(crate) fn split_at_block(factors: &[Factor], k: usize) -> Option<(&[Factor], &[Factor])> {
    let (mut seen, mut i) = (0, 0);
    while seen < k {
        seen += factors.get(i)?.blocks();
        i += 1;
    }
    (seen == k).then(|| factors.split_at(i))
}

/// One entry of the tensor of `factors`, by reading each factor's digit of
/// `i`: the materialized tables and their shifts, built once per node.
pub(crate) struct Lookup {
    tables: Vec<(u32, usize, Vec<F128>)>,
}

impl Lookup {
    /// A lookup over `factors`, low factor in the low bits.
    pub(crate) fn new(factors: &[Factor]) -> Self {
        let mut shift = 0u32;
        let tables = factors
            .iter()
            .map(|f| {
                let t = f.table().into_owned();
                let entry = (shift, t.len() - 1, t);
                shift += f.bits() as u32;
                entry
            })
            .collect();
        Self { tables }
    }

    /// Entry `i`.
    pub(crate) fn at(&self, i: u64) -> F128 {
        let mut acc = F128::ONE;
        for (shift, mask, t) in &self.tables {
            acc *= t[(i >> shift) as usize & mask];
        }
        acc
    }
}

/// `Σ_{i < n} eq(x, i)`: the prefix form of eq over a cube (§5.2 `Outer`),
/// `O(bits)` products. A set bit `k` of `n` contributes the indices sharing
/// `n`'s bits above `k` with bit `k` clear; the low bits sum out to one.
pub(crate) fn eq_prefix(x: &[F128], n: u64) -> F128 {
    if n == 1u64 << x.len() {
        return F128::ONE;
    }
    let (mut acc, mut prod) = (F128::ZERO, F128::ONE);
    for k in (0..x.len()).rev() {
        if (n >> k) & 1 == 1 {
            acc += prod * (F128::ONE + x[k]);
            prod *= x[k];
        } else {
            prod *= F128::ONE + x[k];
        }
    }
    acc
}

/// `Σ_{i ∈ ranges} eq(x, i)` over half-open ranges.
pub(crate) fn eq_ranges(x: &[F128], ranges: &[u32]) -> F128 {
    ranges.as_chunks::<2>().0.iter().fold(F128::ZERO, |a, r| a + eq_prefix(x, r[0] as u64) + eq_prefix(x, r[1] as u64))
}

/// `Σ_{i ∈ ranges} v(i)` for `v` the tensor of `factors`, without merging
/// them: a prefix sum per factor, built once, and per boundary one digit of
/// each factor.
pub(crate) fn sum_ranges(factors: &[Factor], ranges: &[u32]) -> F128 {
    let tables: Vec<_> = factors.iter().map(Factor::table).collect();
    let prefixes: Vec<Vec<F128>> = tables
        .iter()
        .map(|t| {
            let mut p = Vec::with_capacity(t.len() + 1);
            p.push(F128::ZERO);
            for &v in t.iter() {
                p.push(*p.last().expect("seeded") + v);
            }
            p
        })
        .collect();
    let totals: Vec<F128> = prefixes.iter().map(|p| *p.last().expect("seeded")).collect();
    // lower[k] = the product of the totals of the factors below `k`.
    let mut lower = vec![F128::ONE; factors.len() + 1];
    for k in 0..factors.len() {
        lower[k + 1] = lower[k] * totals[k];
    }
    let bits: usize = factors.iter().map(Factor::bits).sum();
    let prefix = |n: u64| -> F128 {
        if n >> bits != 0 {
            return lower[factors.len()];
        }
        // Digit by digit from the top factor: the indices below `n` that
        // share its higher digits and are smaller in this one.
        let mut shift = bits;
        let (mut acc, mut scale) = (F128::ZERO, F128::ONE);
        for k in (0..factors.len()).rev() {
            shift -= factors[k].bits();
            let d = (n >> shift) as usize & (tables[k].len() - 1);
            acc += scale * prefixes[k][d] * lower[k];
            scale *= tables[k][d];
        }
        acc
    };
    ranges.as_chunks::<2>().0.iter().fold(F128::ZERO, |a, r| a + prefix(r[0] as u64) + prefix(r[1] as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_field::testing::Xorshift;

    fn pt(seed: u64, n: usize) -> Vec<F128> {
        Xorshift::seeded(seed).point(n)
    }

    #[test]
    fn a_tensor_merges_low_factor_low() {
        let (a, b) = (pt(1, 2), pt(2, 3));
        let f = Factored(vec![Factor::Eq { blocks: 1, point: a.clone() }, Factor::Table { blocks: 1, table: eq_table(&b) }]);
        let joined: Vec<F128> = a.iter().chain(&b).copied().collect();
        assert_eq!(f.to_dense(), eq_table(&joined));
        let y = pt(3, 5);
        let want = eq_table(&joined).iter().zip_eq(eq_table(&y)).fold(F128::ZERO, |s, (&u, v)| s + u * v);
        assert_eq!(f.dot_eq(&y), want);
    }

    #[test]
    fn the_prefix_and_range_forms_are_the_sums() {
        let x = pt(4, 6);
        let t = eq_table(&x);
        for n in [0u64, 1, 2, 7, 13, 63, 64] {
            let want = t[..n as usize].iter().fold(F128::ZERO, |a, &b| a + b);
            assert_eq!(eq_prefix(&x, n), want, "prefix {n}");
        }
        let ranges = [1u32, 5, 9, 9 + 7, 40, 64];
        let want = ranges.chunks(2).flat_map(|r| &t[r[0] as usize..r[1] as usize]).fold(F128::ZERO, |a, &b| a + b);
        assert_eq!(eq_ranges(&x, &ranges), want);

        let f = [Factor::Eq { blocks: 1, point: x[..2].to_vec() }, Factor::Table { blocks: 1, table: eq_table(&x[2..]) }];
        assert_eq!(sum_ranges(&f, &ranges), want);
    }

    #[test]
    fn a_cut_lands_on_a_factor_boundary_or_nowhere() {
        let two = Factor::Table { blocks: 2, table: vec![F128::ONE; 4] };
        let one = Factor::Eq { blocks: 1, point: vec![F128::ONE] };
        let f = [one.clone(), two];
        assert_eq!(split_at_block(&f, 1).map(|(l, _)| l.len()), Some(1));
        assert_eq!(split_at_block(&f, 2), None);
        assert_eq!(split_at_block(&f, 3).map(|(l, _)| l.len()), Some(2));
        assert_eq!(split_at_block(&f, 0).map(|(l, _)| l.len()), Some(0));
    }
}
