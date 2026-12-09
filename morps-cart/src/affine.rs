//! **Affine maps over a box** and the walk that evaluates their
//! multilinear extensions: the `Affine` node's own data (§5.2).
//!
//! A map is addressed by local coordinates, an ordered list of [`Field`]s,
//! each with a padded width `lg`, a range `[lo, L)` inside `2^lg` and a
//! constant stride `c ≥ 1`, landing at `idx(x) = offset + Σ_f stride_f · x_f`
//! in a `bits`-bit flat index. A consumer's local point carries `lg_f`
//! coordinates per field, blocks in field order and LSB-first inside a block.
//!
//! The walk ([`eval`], `docs/affine-walk.md`) is generic over the values it
//! computes with through a dictionary ([`Ops`]): [`Native`] over the field
//! here, and a consumer's own dictionary for any other value domain
//! (`morps-iop` supplies one for `morps_core::sym::Arith`, so a traced
//! verifier records the same arithmetic). It is the one affine evaluator in
//! the workspace; [`check`] is the reader's bound on it.

mod walk;

pub use walk::{Held, Over, Scratch, Table, check, eval, live};

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use morps_field::{F128, ZipEq};

/// **The arithmetic the walk runs in**, as a dictionary: a value type
/// `R` and the four operations on it. A zero-size implementor costs nothing
/// at run time — every call is monomorphised and inlined.
pub trait Ops<R> {
    /// The additive identity.
    fn zero(&self) -> R;
    /// The multiplicative identity.
    fn one(&self) -> R;
    /// `a + b`.
    fn add(&self, a: &R, b: &R) -> R;
    /// `a · b`.
    fn mul(&self, a: &R, b: &R) -> R;
    /// `a²`, the Frobenius: F₂-linear, so a domain that records gates
    /// records it as none.
    fn square(&self, a: &R) -> R {
        self.mul(a, a)
    }
    /// `node`'s `M̃(x, y)` in these values: its walk off its table
    /// ([`Table::run`]), every operation in the walk's order, what a
    /// dictionary that records the operations needs.
    fn affine(&self, node: &AffineNode, x: &[R], y: &[R]) -> R
    where
        R: Clone,
    {
        node.table().run(self, x, y)
    }
}

/// [`Ops`] over the field itself: the native evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Native;

impl Ops<F128> for Native {
    #[inline]
    fn zero(&self) -> F128 {
        F128::ZERO
    }
    #[inline]
    fn one(&self) -> F128 {
        F128::ONE
    }
    #[inline]
    fn add(&self, a: &F128, b: &F128) -> F128 {
        *a + *b
    }
    #[inline]
    fn mul(&self, a: &F128, b: &F128) -> F128 {
        *a * *b
    }
    /// The node's transition table, held: the walk's sum regrouped.
    fn affine(&self, node: &AffineNode, x: &[F128], y: &[F128]) -> F128 {
        node.table().eval(x, y)
    }
}

/// One local coordinate of a region: a padded axis of `lg` bits whose
/// values `lo ..= extent − 1` are inside the region, entering the flat
/// index with the constant coefficient `stride`.
///
/// `stride` is any positive integer and `lo < extent ≤ 2^lg`. Each end
/// that is not free costs the walk a comparator: `extent < 2^lg` is the
/// ragged case, and `lo > 0` is a piece of a region built as a sum of accessors
/// (a piecewise-affine local-to-flat map).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Field {
    /// The axis's padded width in bits — how many coordinates of the
    /// consumer's point belong to it.
    pub lg: usize,
    /// The axis's lower bound: values `x < lo` are outside the region.
    pub lo: usize,
    /// The axis's real extent `L`: values `x ≥ L` are outside the region.
    pub extent: usize,
    /// The constant coefficient this axis enters the flat index with.
    pub stride: usize,
}

impl Field {
    /// An axis running `[0, extent)`, the common case.
    pub fn new(lg: usize, extent: usize, stride: usize) -> Self {
        Self { lg, lo: 0, extent, stride }
    }

    /// An axis running `[lo, extent)` — one piece of a region whose map
    /// is affine only in stretches.
    pub fn range(lg: usize, lo: usize, extent: usize, stride: usize) -> Self {
        Self { lg, lo, extent, stride }
    }

    /// Values inside the region on this axis: `extent − lo`.
    pub fn count(&self) -> usize {
        self.extent - self.lo
    }

    /// Whether the range is the whole padded axis — the case a range's
    /// `eq` mass answers with `1` and no arithmetic.
    pub fn is_full(&self) -> bool {
        self.lo == 0 && self.extent == 1usize << self.lg
    }
}

/// **An injective affine map** from a box of local coordinates into a
/// `2^bits`-entry flat index: `x ↦ offset + Σ stride_f x_f` over
/// `Π_f [lo_f, extent_f)`. [`AffineMap::new`] checks that it is injective on
/// the ranges (so [`AffineMap::cells`] is a bijection onto its image) and
/// lands inside `bits` bits (so the walk ends with no carry pending).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AffineMap {
    /// The flat index's width — the table has `2^bits` entries.
    pub bits: usize,
    /// The constant term of the flat index.
    pub offset: usize,
    /// The local coordinates, in the order their blocks appear in a
    /// consumer's point.
    pub fields: Vec<Field>,
}

/// The most cells [`AffineMap::new`] enumerates to decide injectivity when
/// the strides do not nest; a map past it is refused.
pub const MAX_INJECTIVITY_CELLS: usize = 1 << 22;

impl AffineMap {
    /// A checked map, or why the description is not one.
    ///
    /// Rejects a zero stride, an empty or inverted range, an extent past its
    /// padded width, a flat index that does not fit `bits`, and a map that is
    /// not injective on the ranges. Injectivity is decided by the nesting test
    /// (sorted by stride, each stride exceeds the span of all smaller ones)
    /// and, when that fails, by enumerating the region, refused beyond
    /// [`MAX_INJECTIVITY_CELLS`] cells.
    ///
    /// # Errors
    ///
    /// The rule the description breaks.
    pub fn new(bits: usize, offset: usize, fields: Vec<Field>) -> Result<Self, String> {
        if bits >= usize::BITS as usize {
            return Err(format!("bits = {bits}: the flat index must fit a usize"));
        }
        let mut local = 0usize;
        for (i, f) in fields.iter().enumerate() {
            if f.stride == 0 {
                return Err(format!("field {i}: stride must be at least 1"));
            }
            if f.lg >= usize::BITS as usize {
                return Err(format!("field {i}: lg = {} must fit a usize shift", f.lg));
            }
            if f.lo >= f.extent {
                return Err(format!("field {i}: the range [{}, {}) is empty", f.lo, f.extent));
            }
            if f.extent > 1usize << f.lg {
                return Err(format!("field {i}: extent {} exceeds 2^{}", f.extent, f.lg));
            }
            local += f.lg;
            if local >= usize::BITS as usize {
                return Err(format!("{local} local bits: the local index must fit a usize"));
            }
        }
        // The flat index is monotone in every coordinate, so the extents'
        // top corner is the largest one.
        let mut max = offset;
        for (i, f) in fields.iter().enumerate() {
            let span = f.stride.checked_mul(f.extent - 1).ok_or_else(|| format!("field {i}: stride times extent overflows"))?;
            max = max.checked_add(span).ok_or_else(|| "the flat index overflows a usize".to_string())?;
        }
        if max >> bits != 0 {
            return Err(format!("flat index {max} does not fit {bits} bits"));
        }
        let acc = Self { bits, offset, fields };
        acc.check_injective()?;
        Ok(acc)
    }

    /// `Σ_f lg_f` — the coordinates a consumer's point carries.
    pub fn local_bits(&self) -> usize {
        self.fields.iter().map(|f| f.lg).sum()
    }

    /// Every in-range local coordinate vector with the flat index it lands at,
    /// `(local, idx(local))`, the local index packed with field `0` in the low
    /// `lg_0` bits and each next field above it. Mixed-radix order over the
    /// ranges, field `0` fastest; a bijection onto the region.
    pub fn cells(&self) -> impl Iterator<Item = (usize, usize)> {
        let total: usize = self.fields.iter().map(Field::count).product();
        (0..total).map(move |i| {
            let mut rest = i;
            let (mut local, mut flat, mut shift) = (0usize, self.offset, 0usize);
            for f in &self.fields {
                let x = f.lo + rest % f.count();
                rest /= f.count();
                local |= x << shift;
                shift += f.lg;
                flat += f.stride * x;
            }
            (local, flat)
        })
    }

    /// Injectivity of `x ↦ idx(x)` on the ranges. See [`AffineMap::new`]
    /// for the two tests and why the second one is bounded.
    fn check_injective(&self) -> Result<(), String> {
        let mut sorted: Vec<&Field> = self.fields.iter().collect();
        sorted.sort_by_key(|f| f.stride);
        let mut span = 0usize;
        let mut nested = true;
        for f in &sorted {
            nested &= f.stride > span;
            span += f.stride * (f.count() - 1);
        }
        if nested {
            return Ok(());
        }
        let mut total = 1usize;
        for f in &self.fields {
            total = total.checked_mul(f.count()).ok_or_else(|| "the region's cell count overflows a usize".to_string())?;
        }
        if total > MAX_INJECTIVITY_CELLS {
            return Err(format!("the fields do not nest and {total} cells is too many to check for injectivity"));
        }
        let mut seen = HashSet::with_capacity(total);
        for (_, flat) in self.cells() {
            if !seen.insert(flat) {
                return Err(format!("the map is not injective: flat index {flat} is hit twice"));
            }
        }
        Ok(())
    }

    /// Whether the two maps share a box: the same number of fields, with
    /// equal `lg`, `lo` and `extent` field by field (strides, offset and
    /// `bits` may differ).
    pub fn shares_box(&self, other: &AffineMap) -> bool {
        self.fields.len() == other.fields.len() && self.fields.iter().zip_eq(&other.fields).all(|(a, b)| (a.lg, a.lo, a.extent) == (b.lg, b.lo, b.extent))
    }

    /// The map as a leaf's `param` spells it: `[bits, offset, n_fields]`,
    /// then `[lo, extent, lg, stride]` per field.
    pub fn to_param(&self) -> Vec<F128> {
        let head = [self.bits, self.offset, self.fields.len()];
        let fields = self.fields.iter().flat_map(|f| [f.lo, f.extent, f.lg, f.stride]);
        head.into_iter().chain(fields).map(|x| F128::from_u128(x as u128)).collect()
    }

    /// The map at the front of `param`, which advances past it: the
    /// inverse of [`AffineMap::to_param`], checked by [`AffineMap::new`].
    ///
    /// # Errors
    ///
    /// A `param` that ends early, a word past a `usize`, or a map
    /// [`AffineMap::new`] refuses.
    pub fn read_param(param: &mut &[F128]) -> Result<Self, String> {
        let (bits, offset, n) = (param_word(param, "bits")?, param_word(param, "offset")?, param_word(param, "a field count")?);
        let fields = (0..n)
            .map(|_| {
                let (lo, extent) = (param_word(param, "lo")?, param_word(param, "extent")?);
                Ok(Field::range(param_word(param, "lg")?, lo, extent, param_word(param, "stride")?))
            })
            .collect::<Result<_, String>>()?;
        Self::new(bits, offset, fields)
    }
}

/// **A contraction's boxes as its leaf's param** (`keccak.fixed_contract`):
/// `[cut_lg, n_pieces]`, then each piece and the high box, each
/// [`AffineMap::to_param`].
pub fn contraction_param<'a>(cut_lg: usize, pieces: impl ExactSizeIterator<Item = &'a AffineMap>, high: &'a AffineMap) -> Vec<F128> {
    let head = [cut_lg, pieces.len()].map(|x| F128::from_u128(x as u128));
    head.into_iter().chain(pieces.chain(std::iter::once(high)).flat_map(AffineMap::to_param)).collect()
}

/// The inverse of [`contraction_param`]: the cut width, the pieces and the
/// high box.
///
/// # Errors
///
/// A `param` that ends early, a word past a `usize`, a box
/// [`AffineMap::new`] refuses, or entries after the high box.
pub fn read_contraction_param(param: &[F128]) -> Result<(usize, Vec<AffineMap>, AffineMap), String> {
    let mut rest = param;
    let cut_lg = param_word(&mut rest, "the cut width")?;
    let n_pieces = param_word(&mut rest, "the piece count")?;
    let pieces = (0..n_pieces).map(|_| AffineMap::read_param(&mut rest)).collect::<Result<_, _>>()?;
    let high = AffineMap::read_param(&mut rest)?;
    if !rest.is_empty() {
        return Err("trailing entries".into());
    }
    Ok((cut_lg, pieces, high))
}

/// The word at the front of a leaf's `param`, as a `usize`; `param`
/// advances past it.
///
/// # Errors
///
/// A `param` that ends before `what`, or a word past a `usize`.
fn param_word(param: &mut &[F128], what: &str) -> Result<usize, String> {
    let (w, rest) = param.split_first().ok_or_else(|| format!("the param ends before {what}"))?;
    *param = rest;
    usize::try_from(w.to_u128()).map_err(|_| format!("{what} does not fit a usize"))
}

// ------------------------------------------------------------ the node

/// A `Map` node's words (`offset, (lg, lo, extent, stride)*`), unchecked,
/// on a row group of `bits`.
pub(crate) fn decode_map(words: &[u32], bits: usize) -> AffineMap {
    let fields = words[1..].as_chunks::<4>().0.iter().map(|w| Field::range(w[0] as usize, w[1] as usize, w[2] as usize, w[3] as usize)).collect();
    AffineMap { bits, offset: words[0] as usize, fields }
}

/// A `Pair` node's words (`offset_row, offset_col, (lg, lo, extent,
/// stride_row, stride_col)*`), unchecked, on groups of `rows` and `cols`.
pub(crate) fn decode_pair(words: &[u32], rows: usize, cols: usize) -> (AffineMap, AffineMap) {
    let side = |bits: usize, offset: u32, s: usize| AffineMap {
        bits,
        offset: offset as usize,
        fields: words[2..].as_chunks::<5>().0.iter().map(|w| Field::range(w[0] as usize, w[1] as usize, w[2] as usize, w[s] as usize)).collect(),
    };
    (side(rows, words[0], 3), side(cols, words[1], 4))
}

/// **The `Affine` node's map** (`docs/cart-format.md` §5.2): a 0/1 partial
/// injection over the node's row group (the flat index, `r` bits) and
/// column group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Affine {
    /// `M[idx(x)][x] = 1`: rows the map's flat index, columns the local
    /// index of its box (`c = Σ lg`).
    Map(AffineMap),
    /// `M[a(x)][b(x)] = 1` over one box: rows `a`'s flat index, columns
    /// `b`'s.
    Pair(AffineMap, AffineMap),
}

impl Affine {
    /// Every stored entry, `(row, col)`, in the box's cell order: a `Pair`'s
    /// sides walk one box (`decode_pair`), so its columns keep step.
    pub fn entries(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let (rows, mut cols) = match self {
            Affine::Map(m) => (m, None),
            Affine::Pair(a, b) => (a, Some(b.cells())),
        };
        rows.cells().map(move |(l, x)| (x as u64, cols.as_mut().map_or(l, |c| c.next().expect("a pair's sides walk one box").1) as u64))
    }

    /// One entry: `Map` decodes the column into the box and compares its
    /// image (`O(fields)`); `Pair` walks the box (`O(N)`).
    pub fn entry(&self, i: u64, j: u64) -> F128 {
        let hit = match self {
            Affine::Map(m) => {
                let (mut rest, mut flat) = (j, m.offset as u64);
                let mut inside = true;
                for f in &m.fields {
                    let x = rest & ((1u64 << f.lg) - 1);
                    rest >>= f.lg;
                    inside &= (f.lo as u64..f.extent as u64).contains(&x);
                    flat += f.stride as u64 * x;
                }
                inside && rest == 0 && flat == i
            }
            Affine::Pair(..) => self.entries().any(|e| e == (i, j)),
        };
        if hit { F128::ONE } else { F128::ZERO }
    }
}

/// **An [`Affine`] node with its walk's transition [`Table`]**, built once,
/// when a holder asks for it or on the first evaluation at the field, and
/// shared by the node's clones (a matrix's [`crate::matrix::AffineMle`], a
/// stack's blocks).
#[derive(Clone, Debug)]
pub struct AffineNode {
    /// The node.
    pub map: Affine,
    table: Arc<OnceLock<Table>>,
}

impl AffineNode {
    /// `map`, its table not yet built.
    pub fn new(map: Affine) -> Self {
        Self { map, table: Arc::default() }
    }

    /// `M̃(x, y)` in the values `o` computes with, `x` over the rows, `y`
    /// over the columns ([`Ops::affine`]).
    pub fn mle_in<R: Clone, O: Ops<R> + ?Sized>(&self, o: &O, x: &[R], y: &[R]) -> R {
        o.affine(self, x, y)
    }

    /// The node's transition table ([`Table::new`]), built on the first
    /// call.
    ///
    /// # Panics
    ///
    /// If the node is past the reader's bounds ([`check`]): a validated
    /// file's node never is.
    pub fn table(&self) -> &Table {
        self.table.get_or_init(|| Table::new(&self.map).unwrap_or_else(|over| panic!("{}", over.what())))
    }
}
