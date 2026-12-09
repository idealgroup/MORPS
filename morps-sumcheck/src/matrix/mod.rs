//! The matrices the engines read: the fold's prover face
//! ([`FoldMatrixProver`], [`ClosedMle`]), the lincheck's column face
//! ([`ColumnWeight`], [`Lanes`]), and the backends that
//! implement them.

use crate::eqmat::EqSum;
use morps_core::F128;
use morps_core::claim::Placement;
use morps_field::split_eq::SplitEq;
use morps_field::{LOG_PACKING, PACKING, ZipEq};

mod cart;
mod dense;
mod frobenius;
mod lift;
mod sparse;
mod stack;
pub(crate) mod table;

pub use cart::CartFold;
pub use dense::{BitColumn, DenseMatrix};
pub use frobenius::{ColWeights, add_shifted, cell_runs};
pub use frobenius::{FrobeniusExpanded, frobenius_encode, power_weight, power_weights};
pub use lift::{LinLift, OffsetLifted};
pub use sparse::{Coefs, Interner, ReadColumns, RowsBuilder, WeightedRows, sum_runs};
pub use stack::Stacked;
pub use table::{FoldTable, LiveTable};

/// A bit form's row contracted in power form
/// ([`FoldMatrixProver::rider_row_fixed`]): `M̃(row, (u, c)) = Σ_k
/// Φ[k, u]·W(k, c)`, `W` the entries `(128·c + k, value)` sorted by index,
/// each once (`c` over `nu_cols − 7` variables, `u` and `k` over the seven
/// below). Shared by every claim riding at one row.
#[derive(Clone, Debug)]
pub struct PowerTable {
    /// The column variables, the seven bit ones included.
    pub nu_cols: usize,
    /// `W`'s nonzeros, `(128·c + k, value)`, sorted by index.
    pub entries: std::sync::Arc<Vec<(u64, F128)>>,
    /// Entries of `M̃(row, ·)` written directly over the bit-form columns,
    /// `(128·c + u, value)`, sorted, added to the expansion of `W`
    /// (`morps_snark::wiring::padded::Views::raw`). Empty without one.
    pub raw: std::sync::Arc<Vec<(u64, F128)>>,
}

/// Which way a host binds a bit form's columns ([`Rider::power`](crate::fold::Rider::power)), read
/// off the rider's own variable order (its zeroizers', LSB-first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerFrame {
    /// The seven bit variables low, the cells above: bound top first, every
    /// cell variable, then the bits (the lincheck's column rounds).
    BitsLow,
    /// The cells low, the seven bit variables above: the bits bound first,
    /// then the cells (the SC consumer's short sumcheck,
    /// `morps_snark::recursion::sc::short_order`).
    BitsHigh,
}

/// A closed-form rider's evaluator: its table's multilinear extension at a
/// point in the rider's own variable order, LSB-first. It may keep what it
/// computed at its last point ([`morps_cart::LocalSum`]).
pub type RiderEval = Box<dyn FnMut(&[F128]) -> F128 + Send + Sync>;

/// A point over a cube of `n` variables, from one that may be shorter or
/// longer: coordinates a shorter point does not name are zero, and ones a
/// longer point names past the cube are dropped (debug: must be zero).
/// That is what the dense forms compute (a table truncated to its low `2^n`
/// entries is the extension at the high coordinates' zero), so a closed
/// form built on this agrees with them entry for entry.
pub fn cube_point(point: &[F128], n: usize) -> Vec<F128> {
    debug_assert!(point[n.min(point.len())..].iter().all(|x| x.is_zero()), "a point past its cube must be zero there");
    let mut p = point[..n.min(point.len())].to_vec();
    p.resize(n, F128::ZERO);
    p
}

/// A matrix whose extension is a formula: `M̃(row, col)` at a pair of
/// points over the matrix's own two cubes, LSB-first, with no table. A
/// structured matrix (a gather, a placement, a replication) has one; an
/// explicit sparse list does not.
pub trait ClosedMle: Send + Sync {
    /// `M̃(row, col)`.
    fn mle(&self, row: &[F128], col: &[F128]) -> F128;

    /// `M̃(row, ·)`, the row fixed: what a claim's column half riding a host
    /// evaluates twice a round at one `row`. The default closes over
    /// [`Self::mle`]; a matrix whose evaluation is dominated by the row half
    /// contracts it once here. Only the prover's cost changes.
    fn at_row(self: Box<Self>, row: Vec<F128>) -> RiderEval
    where
        Self: 'static,
    {
        Box::new(move |col: &[F128]| self.mle(&row, col))
    }

    /// `M̃(·, col)`, the column fixed: [`Self::at_row`]'s mirror.
    fn at_col(self: Box<Self>, col: Vec<F128>) -> RiderEval
    where
        Self: 'static,
    {
        Box::new(move |row: &[F128]| self.mle(row, &col))
    }
}

/// The prover's view of one matrix: two applies, the performance seam.
///
/// [`Self::closed_mle`] and the other fast paths change nothing the
/// verifier does: the matrices here are deferred, named by CART content
/// hash and checked by a decider reading the file, so a fast path that
/// disagrees with the matrix costs the prover its proof (a terminal,
/// published value or rider landing stops matching), not the verifier its
/// guarantee.
pub trait FoldMatrixProver: Sync {
    /// Row-cube variables: the matrix has `2^nu_rows` rows.
    fn nu_rows(&self) -> usize;
    /// Column-cube variables: the matrix has `2^nu_cols` columns.
    fn nu_cols(&self) -> usize;
    /// `v = M·w`: `w` over the column cube, output over the row cube.
    fn apply(&self, w: &[F128]) -> Vec<F128>;
    /// `u = Mᵀ·w`: `w` over the row cube, output over the column cube.
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128>;

    /// `Mᵀ·w` for a row weight held as eq terms ([`crate::eqmat::EqSum`]): the
    /// lincheck's weight side, one call per matrix. The default builds the
    /// weight over every row; a wrapper whose matrix is smaller than its dims
    /// (a lift, an expansion) works at the inner matrix's size.
    fn transpose_eq(&self, w: &crate::eqmat::EqSum) -> Vec<F128> {
        self.apply_transpose(&w.table(self.nu_rows()))
    }

    /// `M·eq(col)` over the row cube: the fold's phase-one table for a claim at
    /// column point `col`. The default builds `eq(col)` over the point's
    /// support and applies.
    fn apply_eq(&self, col: &[F128]) -> Vec<F128> {
        let mut e = vec![F128::ZERO; 1usize << col.len()];
        morps_core::mle::eq_scatter(col, F128::ONE, &mut e);
        self.apply(&e)
    }

    /// [`Self::apply_eq`] as its live prefix ([`LiveTable`]), what phase one
    /// holds. The default trims the dense table; a matrix that knows where its
    /// rows end builds the prefix alone ([`BitColumn`]).
    fn apply_eq_live(&self, col: &[F128]) -> LiveTable {
        LiveTable::trimmed(self.apply_eq(col))
    }

    /// The matrix's extension as a formula, when it has one ([`ClosedMle`]);
    /// `None` means only the applies reach a value. Built per call: a caller
    /// that wants one holds onto it.
    fn closed_mle(&self) -> Option<Box<dyn ClosedMle>> {
        None
    }

    /// `Mᵀ·w` as a fold's phase-two table ([`FoldTable`]): dense (the
    /// default, [`Self::transpose_eq`]) or, for a few nonzeros over a large
    /// column cube, the nonzero entries alone. Same scalars either way.
    fn transpose_eq_table(&self, w: &crate::eqmat::EqSum) -> FoldTable {
        FoldTable::Dense(self.transpose_eq(w))
    }

    /// `M·eq(col)` as its nonzero rows, `(row, value)` sorted by row, each
    /// once, those past `2^n_rows` possibly left out: a claim's row half as a
    /// table a [`Rider`](crate::fold::Rider) folds over its host's low
    /// `n_rows` variables ([`Rider::sparse`](crate::fold::Rider::sparse)).
    /// `None` when the matrix has nothing cheaper than [`Self::apply_eq`].
    fn rider_col_fixed(&self, _col: &[F128], _n_rows: usize) -> Option<Vec<(u64, F128)>> {
        None
    }

    /// `M̃(row, ·)` in power form ([`PowerTable`]): for a bit form `V·(I⊗Φ)`
    /// ([`FrobeniusExpanded`]), the row contracted against the inner matrix's
    /// `(cell, power)` columns, which a claim's column half folds
    /// ([`Rider::power`](crate::fold::Rider::power)). `None` for a matrix that is no bit form.
    fn rider_row_fixed(&self, _row: &[F128]) -> Option<PowerTable> {
        None
    }

    /// Where this matrix sits over the one its digest names ([`Placement`]):
    /// its own cubes (the default), or a smaller matrix placed in these. A
    /// deferred evaluation declares it ([`crate::accumulate::MatrixMleLeaf`]) so a
    /// decider evaluates the object the level holds. A placing wrapper must
    /// override it; one that does not declares its own cubes, which a decider
    /// holding the smaller file refuses.
    fn placement(&self) -> Placement {
        Placement::Own
    }

    /// The coordinate pairs this matrix is block-diagonal in ([`Stacked`]):
    /// `(row coordinate, column coordinate)` pairs over which it is
    /// `eq(x_row, y_col)` times the matrix at the point with both coordinates
    /// zero (the object its digest names). Empty for a matrix that is no
    /// stack. A verifier evaluates a stacked matrix as one deferred call at the
    /// point with its row coordinates zero and the row's `eq` factors in its
    /// own arithmetic (`docs/recursion.md` §10.2).
    fn diagonal(&self) -> Vec<(usize, usize)> {
        Vec::new()
    }

    /// `M̃(p, col)` for each row point `p`: the lincheck's published side. One
    /// evaluation per point with a closed form; otherwise [`Self::apply_eq`]
    /// once and a dot per point over its support.
    fn mle_rows(&self, rows: &[&[F128]], col: &[F128]) -> Vec<F128> {
        if let Some(c) = self.closed_mle() {
            let col = cube_point(col, self.nu_cols());
            let nu_r = self.nu_rows();
            return rows.iter().map(|p| c.mle(&cube_point(p, nu_r), &col)).collect();
        }
        let applied = self.apply_eq(col);
        rows.iter().map(|p| morps_core::mle::eq_dot(p, &applied)).collect()
    }
}

/// `M̃(row, col) = eq(row)ᵀ · M · eq(col)` through [`FoldMatrixProver::apply_transpose`]:
/// a claim's honest value, for tests and fixtures, whatever the matrix's
/// fast paths.
pub fn dense_mle(m: &dyn FoldMatrixProver, row: &[F128], col: &[F128]) -> F128 {
    morps_field::dot(&m.apply_transpose(&morps_field::eq_table(row)), &morps_field::eq_table(col))
}

/// Per-matrix column access for the streamed lincheck, the column-side
/// analogue of [`FoldMatrixProver::apply_transpose`]: the batched weight of
/// witness column `c` under the row weight `rows`, computed on demand.
///
/// **Contract:** an implementation reads [`RowWeight::at`] only at row
/// indices below `2^self.nu_rows()`. That lets a lift forward the master
/// weight to its inner matrix untouched.
pub trait ColumnWeight: FoldMatrixProver + Sync {
    /// `Σ_r rows.at(r) · M(r, c)` — column `c` of `Mᵀ · rows`.
    fn column_weight(&self, rows: &RowWeight<'_>, c: usize) -> F128;

    /// `out[i] += scale · column_weight(rows, c0 + i)` over consecutive
    /// columns. The default is per-column; a matrix whose block shares
    /// structure overrides it.
    fn column_weight_block(&self, rows: &RowWeight<'_>, c0: usize, scale: F128, out: &mut [F128]) {
        for (i, o) in out.iter_mut().enumerate() {
            *o += scale * self.column_weight(rows, c0 + i);
        }
    }

    /// Every column under `rows` added into `out`, the matrix's column 0
    /// at cube column `c0` ([`Lanes`]). The default is column by column; a
    /// matrix whose columns factor a lane at a time adds terms, and a
    /// wrapper places its inner matrix's.
    fn lanes(&self, rows: &RowWeight<'_>, c0: usize, out: &mut Lanes) {
        out.columns(c0, 1 << self.nu_cols(), |c, w| self.column_weight_block(rows, c, F128::ONE, w));
    }
}

/// A lane's slot weights: one per bit of a witness word.
pub type Slots = [F128; 64];

/// **A lincheck weight over the witness cube, a lane at a time**
/// (`docs/sumcheck-kernels.md` §5), a lane the 64 columns of one witness
/// word: a sum of terms `outer[lane]·slot[z]` at column `64·lane + z`,
/// and the lanes whose weights have no such form, bit by bit.
pub struct Lanes {
    /// `(slot, outer)` per term, one per distinct `slot`.
    pub terms: Vec<(Slots, Vec<F128>)>,
    /// `(lane, its weights)`, ascending and each lane once after
    /// [`Self::sort`].
    pub rest: Vec<(usize, Slots)>,
    n: usize,
}

impl Lanes {
    /// The zero weight over `n` lanes.
    pub fn new(n: usize) -> Self {
        Self { terms: Vec::new(), rest: Vec::new(), n }
    }

    /// The outer table of the term with these slot weights, zero when new.
    pub fn term(&mut self, slot: &Slots) -> &mut [F128] {
        let at = self.terms.iter().position(|t| &t.0 == slot).unwrap_or_else(|| {
            self.terms.push((*slot, vec![F128::ZERO; self.n]));
            self.terms.len() - 1
        });
        &mut self.terms[at].1
    }

    /// A power form's columns ([`PowerTable`]) once for each `(c0, scale)`
    /// of `at`: `scale` times them, its cell 0 at cube column `c0`. A cell
    /// is two lanes: its entry at power `0` is one weight `w` with bit
    /// weights `w·x^u`, a term with slots `x^z` whose second lane carries
    /// `w·x^64`; a cell read at another power keeps its bit weights, `Φ`'s
    /// row `k` times the entry, made once for every copy.
    pub fn power(&mut self, t: &PowerTable, at: &[(usize, F128)]) {
        use rayon::prelude::*;
        assert!(t.raw.is_empty() && at.iter().all(|(c0, _)| c0.is_multiple_of(128)), "a power form of whole cells, with no bit-form entries");
        let phi = &frobenius_encode().entries;
        let slot: Slots = std::array::from_fn(|z| phi[z]);
        let power = |e: &(u64, F128)| e.0 as usize & (PACKING - 1);
        let cells: Vec<&[(u64, F128)]> = t.entries.chunk_by(|a, b| a.0 >> LOG_PACKING == b.0 >> LOG_PACKING).collect();
        for &(c0, scale) in at {
            let outer = &mut self.term(&slot)[c0 / 64..];
            for e in cells.iter().map(|c| c[0]).filter(|e| power(e) == 0) {
                let (lane, w) = (2 * (e.0 >> LOG_PACKING) as usize, scale * e.1);
                outer[lane] += w;
                outer[lane + 1] += w * phi[64];
            }
        }
        // A cell's slots in parallel too: one cell may hold most of the entries.
        let rest: Vec<(usize, Vec<F128>)> = cells
            .par_iter()
            .filter(|c| power(&c[c.len() - 1]) != 0)
            .map(|c| {
                let high = || c.iter().filter(|e| power(e) != 0);
                let w = |u| high().fold(morps_field::kernels::Acc256::zero(), |mut a, e| (a.mac(e.1, phi[(power(e) << LOG_PACKING) | u]), a).1).reduce();
                if !morps_field::cmul::SOFTWARE {
                    return ((c[0].0 >> LOG_PACKING) as usize, (0..PACKING).into_par_iter().map(w).collect());
                }
                // Off a carry-less multiply an entry's 128 products are by one
                // value: its tables, then a lookup a slot; the entries cut
                // into tasks, about 1.3 µs each.
                let add = |mut ws: Vec<F128>, e: &(u64, F128)| {
                    let (t, row) = (morps_field::cmul::MulBy::new(e.1), &phi[power(e) << LOG_PACKING..][..PACKING]);
                    ws.iter_mut().zip_eq(row).for_each(|(w, &p)| *w += t.mul(p));
                    ws
                };
                let zero = || vec![F128::ZERO; PACKING];
                let ws = c
                    .par_iter()
                    .with_min_len(morps_field::par::min_len(c.len(), 1_300 * c.len()))
                    .filter(|e| power(e) != 0)
                    .fold(zero, add)
                    .reduce(zero, |mut a, b| (a.iter_mut().zip_eq(&b).for_each(|(a, &b)| *a += b), a).1);
                ((c[0].0 >> LOG_PACKING) as usize, ws)
            })
            .collect();
        for &(c0, scale) in at {
            for (cell, w) in &rest {
                self.columns(c0 + PACKING * cell, PACKING, |c, o| {
                    let n = o.len();
                    o.iter_mut().zip_eq(&w[c..c + n]).for_each(|(o, w)| *o = scale * *w)
                });
            }
        }
    }

    /// Columns `c0..c0 + n` bit by bit: `f(c, w)` adds the weights of the
    /// matrix's columns `c..c + w.len()` into `w`. A lane left zero is not
    /// kept.
    pub fn columns(&mut self, c0: usize, n: usize, mut f: impl FnMut(usize, &mut [F128])) {
        let mut c = 0;
        while c < n {
            let (lane, z) = ((c0 + c) / 64, (c0 + c) % 64);
            let len = (64 - z).min(n - c);
            let mut w = [F128::ZERO; 64];
            f(c, &mut w[z..z + len]);
            if w.iter().any(|x| !x.is_zero()) {
                self.rest.push((lane, w));
            }
            c += len;
        }
    }

    /// The weight as a table over the lanes' columns (the differential
    /// against a matrix's per-column face).
    #[cfg(any(test, feature = "testing"))]
    pub fn table(&self) -> Vec<F128> {
        let mut t = vec![F128::ZERO; 64 * self.n];
        for (lane, o) in t.chunks_mut(64).enumerate() {
            for (slot, outer) in &self.terms {
                o.iter_mut().zip_eq(slot).for_each(|(o, &s)| *o += outer[lane] * s);
            }
        }
        for (lane, w) in &self.rest {
            add_into(&mut t[64 * lane..][..64], w);
        }
        t
    }

    /// Order [`Self::rest`] by lane, a lane added twice summed.
    pub fn sort(&mut self) {
        self.rest.sort_unstable_by_key(|e| e.0);
        self.rest.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                add_into(&mut a.1, &b.1);
            }
            same
        });
    }
}

/// Add `b` into `a`.
pub(crate) fn add_into(a: &mut [F128], b: &[F128]) {
    for (x, y) in a.iter_mut().zip_eq(b) {
        *x += *y;
    }
}

/// The row weight a matrix's columns are read against: the batched weight
/// over one matrix's rows, `Σ_i λ_i·eq(p_i, ·)`, as [`ColumnWeight`] sees
/// it. The streamed backend never builds it as a table (at the deployed
/// gather's row count it would outweigh the witness); each term is a
/// tensor of two half tables, `eq(p_lo) ⊗ eq(p_hi)`, one multiply a row
/// per term, equal to the table entry for entry ([`SplitRows::table`]).
/// A small row space stays [`RowWeight::Dense`].
pub enum RowWeight<'a> {
    /// A materialized table over `2^n` rows, index = row.
    Dense(&'a [F128]),
    /// The √-split: `Σ_i s_i · eq(p_i, ·)`, each a [`SplitEq`].
    Split {
        /// The terms, already λ-scaled.
        terms: &'a [SplitTerm],
    },
    /// Another weight read `by` rows on: row `r` here is row `r + by` there
    /// (one child's rows of a stacked matrix's weight,
    /// [`crate::matrix::Stacked`]).
    Offset {
        /// The weight over the stack's rows.
        base: &'a RowWeight<'a>,
        /// The child's first row.
        by: usize,
    },
}

/// One term of a [`RowWeight::Split`]: `scale · eq(p, ·)`.
pub struct SplitTerm {
    /// The term's scale (the row's λ, times any lift factor).
    pub scale: F128,
    /// `eq(p, ·)` over the rows, split.
    pub eq: SplitEq,
}

impl RowWeight<'_> {
    /// The weight of row `r`.
    #[inline]
    pub fn at(&self, r: usize) -> F128 {
        match self {
            RowWeight::Dense(t) => t[r],
            RowWeight::Split { terms } => terms.iter().fold(F128::ZERO, |acc, t| acc + t.scale * t.eq.at(r)),
            RowWeight::Offset { base, by } => base.at(r + by),
        }
    }

    /// `out[i] += scale · at(r0 + i)` over consecutive rows (a column block
    /// whose rows are consecutive, a strip of a selection matrix). The split
    /// form walks the block a run of constant high half at a time
    /// ([`SplitEq::runs`]), one multiply per index per term.
    pub fn add_range(&self, r0: usize, scale: F128, out: &mut [F128]) {
        match self {
            RowWeight::Dense(t) => {
                let n = out.len();
                morps_field::kernels::axpy(out, scale, &t[r0..r0 + n]);
            }
            RowWeight::Split { terms } => {
                for t in terms.iter() {
                    let s = scale * t.scale;
                    for (r, lo, hi) in t.eq.runs(r0..r0 + out.len()) {
                        morps_field::kernels::axpy(&mut out[r.start - r0..r.end - r0], s * hi, lo);
                    }
                }
            }
            RowWeight::Offset { base, by } => base.add_range(r0 + by, scale, out),
        }
    }

    /// Whether the weight is identically zero (no rows name this matrix).
    pub fn is_empty(&self) -> bool {
        match self {
            RowWeight::Dense(t) => t.is_empty(),
            RowWeight::Split { terms, .. } => terms.is_empty(),
            RowWeight::Offset { base, .. } => base.is_empty(),
        }
    }
}

/// Below this many row variables a row weight is kept dense (a table of at
/// most 64 KiB).
pub const SPLIT_ROWS_MIN: usize = 12;

/// An owned row weight in the form [`RowWeight`] wants, built once per
/// matrix by the streamed backend.
pub struct SplitRows {
    /// Row variables the weight spans.
    pub n: usize,
    /// The weight, in the form the row space calls for.
    pub form: RowForm,
}

/// The form of a [`SplitRows`] weight.
pub enum RowForm {
    /// No rows name the matrix.
    Empty,
    /// The dense table: the row space is small enough to keep one.
    Dense(Vec<F128>),
    /// The √-split terms ([`RowWeight::Split`]), already λ-scaled.
    Split(Vec<SplitTerm>),
}

impl SplitRows {
    /// The batched row weight of one matrix, from the `(λ, point)` terms the
    /// dense backend hands [`crate::eqmat::transpose_into`].
    pub fn of(w: &EqSum, n: usize) -> Self {
        if w.is_empty() {
            return Self { n, form: RowForm::Empty };
        }
        if n < SPLIT_ROWS_MIN {
            return Self { n, form: RowForm::Dense(w.table(n)) };
        }
        let terms = w
            .terms
            .iter()
            .map(|(s, p)| {
                assert_eq!(p.len(), n, "linrows: a row term's point spans the rows");
                SplitTerm { scale: *s, eq: SplitEq::new(p) }
            })
            .collect();
        Self { n, form: RowForm::Split(terms) }
    }

    /// The borrowed view a [`ColumnWeight`] reads.
    pub fn view(&self) -> RowWeight<'_> {
        match &self.form {
            RowForm::Empty => RowWeight::Split { terms: &[] },
            RowForm::Dense(t) => RowWeight::Dense(t),
            RowForm::Split(terms) => RowWeight::Split { terms },
        }
    }

    /// Whether nothing names this matrix.
    pub fn is_empty(&self) -> bool {
        matches!(self.form, RowForm::Empty)
    }

    /// The weight as the dense backend builds it (the √-split's differential
    /// against [`EqSum::table`](crate::eqmat::EqSum::table)).
    pub fn table(&self) -> Vec<F128> {
        let v = self.view();
        (0..1usize << self.n).map(|r| v.at(r)).collect()
    }
}
