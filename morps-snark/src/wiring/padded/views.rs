use super::*;
use morps_field::ZipEq;
use morps_sumcheck::matrix::{ColWeights, ReadColumns, WeightedRows, cell_runs, sum_runs};

// ------------------------------------------------------------ the views

/// `V`: the `Aux` block of `A`, `B`, `C` and `T`, stacked, over
/// `(power, cell)`.
///
/// A parent commits `Aux` as bits, 128 a cell, and states each view's `Aux`
/// share as a claim on that bit witness. An entry `coef·x^(2^k)` is
/// `coef·β_u^(2^k)` on bit `u`, so `V` keeps the power as a column
/// coordinate: its bit form is `V · (I_cells ⊗ Φ)`
/// ([`morps_sumcheck::matrix::FrobeniusExpanded`], [`morps_sumcheck::matrix::frobenius_encode`]),
/// never held. The other blocks of each view live in other tiles of the
/// parent.
///
/// **Rows**: view `v` ([`View`] order: `A`, `B`, `C`, `T`) at the two high
/// row bits, its row `i` below them (row `v·2^ν_view + i`, `ν_view` the
/// longest view's variables). **Columns**: cell `c`'s power `k` at
/// `128·c + k`. One entry a `(row, cell, k)` term; rows past a view's
/// length are zero.
///
/// The entries are a [`WeightedRows`], every row held: its applies are
/// this matrix's, and a pass over the entries reads a per-column value
/// ([`Self::conjugates`], a claim's column weight) with one load. What else
/// depends on the entries alone is built on first use and held here beside
/// them, so a cache cannot outlive or cross its matrix: the column-major
/// copy ([`morps_sumcheck::matrix::ColumnWeight`]), the nonempty rows, in
/// row order and in a host's binding order
/// ([`ViewsBits::rows_in_host_order`], kept with the order it was built
/// for), and the bit-form entries' index (`RawIndex`).
#[derive(Clone, Debug)]
pub struct Views {
    /// Row variables of one view.
    pub nu_view: usize,
    /// Cell variables of the `Aux` block.
    pub nu_cells: usize,
    /// The entries, column `128·c + k`; shared with the closed forms.
    m: std::sync::Arc<WeightedRows>,
    /// The column-major copy, on first use.
    by_cell: std::sync::OnceLock<ByCell>,
    /// The nonempty rows in one host's order, on first use.
    host_rows: std::sync::OnceLock<HostRows>,
    /// The rows with an entry in either form, increasing, on first use.
    nonempty: std::sync::OnceLock<Vec<u32>>,
    /// [`Self::raw`]'s rows and read columns, on first use.
    raw_index: std::sync::OnceLock<RawIndex>,
    /// Entries written directly in bit form, `(row, 128·c + u, coefficient)`,
    /// sorted, each `(row, column)` once: an application's rows
    /// (`docs/business-logic.md` §3.3), less any whole element a builder
    /// put in field form ([`Self::with_raw_folded`]). The matrix's bit form
    /// is `V·(I⊗Φ)` plus these. Empty without an application. Shared: an
    /// application's rows run to a million entries, and every closed form
    /// of this matrix reads them.
    raw: Entries,
}

/// Two stacked views are the same matrix when their entries are: the
/// column-major copy and the other derived tables are caches.
impl PartialEq for Views {
    fn eq(&self, other: &Self) -> bool {
        (self.nu_view, self.nu_cells) == (other.nu_view, other.nu_cells) && self.m == other.m && self.raw == other.raw
    }
}

impl Eq for Views {}

/// A cells vector's conjugates at the columns a views matrix reads:
/// `x_c^(2^k)`, one a distinct `(c, k)` ([`Views::conjugates`]), what
/// [`Views::add_on_conjugates`] sums: one value a slot of the matrix's read
/// columns.
pub struct Conjugates<'v> {
    read: &'v ReadColumns,
    vals: Vec<F128>,
}

impl<'v> Conjugates<'v> {
    /// `Σ_i w_i·x_i` column by column: several cells vectors' conjugates on
    /// one matrix, weighted. A share is linear in the conjugates
    /// ([`Views::add_on_conjugates`]), so the sum's shares are the shares
    /// weighted, from one pass over the entries rather than one a term.
    ///
    /// # Panics
    ///
    /// With no terms, or with terms of different matrices.
    pub fn weighted(terms: &[(F128, &Conjugates<'v>)]) -> Self {
        let read = terms.first().expect("a weighted sum of conjugates has terms").1.read;
        assert!(terms.iter().all(|(_, x)| std::ptr::eq(x.read, read)), "padded wiring: conjugates of different views matrices");
        let vals = (0..read.len()).map(|i| terms.iter().fold(F128::ZERO, |a, (w, x)| a + *w * x.vals[i])).collect();
        Self { read, vals }
    }
}

/// **A views matrix's nonempty rows in a host's binding order**
/// ([`morps_core::claim::coords_in_host_order`]'s permutation of the row index,
/// `order`): the `i`-th nonempty row, row-major, lands at `place[i]` in the
/// host's sorted order, and `index[p]` is the host index at place `p`,
/// increasing. Built for the order a [`Views`] is first ridden in and kept
/// with it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HostRows {
    order: Vec<usize>,
    place: Vec<u32>,
    index: Vec<u32>,
}

impl HostRows {
    fn of(views: &Views, order: &[usize]) -> Self {
        let n = order.len();
        assert!(n <= 32, "a views matrix's rows index in 32 bits");
        let host = |r: usize| (0..n).fold(0u32, |y, b| y | ((((r >> order[n - 1 - b]) & 1) as u32) << b));
        let mut by_host: Vec<(u32, u32)> = views.nonempty_rows().iter().enumerate().map(|(i, &r)| (host(r as usize), i as u32)).collect();
        by_host.sort_unstable_by_key(|e| e.0);
        let mut place = vec![0u32; by_host.len()];
        for (p, &(_, i)) in by_host.iter().enumerate() {
            place[i as usize] = p as u32;
        }
        let index = by_host.into_iter().map(|e| e.0).collect();
        Self { order: order.to_vec(), place, index }
    }
}

/// **The bit-form entries' index**: the rows they fill, increasing, each
/// row's run `starts[i]..starts[i + 1]` of [`Views::raw`], and each entry's
/// column as a slot of the distinct columns they read. A pass reads a
/// per-column value once a column and a per-row value once a row, never a
/// search or a product an entry for either.
#[derive(Clone, Debug)]
struct RawIndex {
    rows: Vec<u32>,
    starts: Vec<u32>,
    read: ReadColumns,
}

impl RawIndex {
    fn of(raw: &[(u32, u32, F128)]) -> Self {
        let (mut rows, mut starts) = (Vec::new(), Vec::new());
        for (i, e) in raw.iter().enumerate() {
            if rows.last() != Some(&e.0) {
                rows.push(e.0);
                starts.push(i as u32);
            }
        }
        starts.push(raw.len() as u32);
        let cols: Vec<u32> = raw.iter().map(|e| e.1).collect();
        Self { rows, starts, read: ReadColumns::of(&cols) }
    }

    /// Run `i`'s range in [`Views::raw`] and in `read`'s slots.
    fn run(&self, i: usize) -> std::ops::Range<usize> {
        self.starts[i] as usize..self.starts[i + 1] as usize
    }
}

/// **`V` column-major over cells**: `starts[c]..starts[c + 1]` into the
/// three arrays, each entry's power, row and coefficient (its slot in the
/// matrix's coefficient table).
#[derive(Clone, Debug)]
struct ByCell {
    starts: Vec<u32>,
    pows: Vec<u8>,
    rows: Vec<u32>,
    coefs: Vec<u32>,
}

impl Views {
    /// **The matrix whose entries are `entries`**, `(row, column,
    /// coefficient)` row-major, column `128·c + k` ([`Self::entries`]'s
    /// shape; [`WeightedRows::from_walk`]).
    ///
    /// # Errors
    ///
    /// An entry past `2^(2 + nu_view)` rows or `2^nu_cells` cells, entries
    /// not row-major, or a column repeated within a row. A row's columns
    /// stay in the order given.
    pub fn from_entries(nu_view: usize, nu_cells: usize, entries: impl IntoIterator<Item = (u64, u64, F128)>) -> Result<Self, String> {
        Self::from_walk(nu_view, nu_cells, |f| entries.into_iter().for_each(|(r, c, v)| f(r, c, v)))
    }

    /// [`Self::from_entries`] over a walk that hands each entry to its
    /// argument once, as `morps_cart::Matrix::walk_local` does.
    ///
    /// # Errors
    ///
    /// As [`Self::from_entries`].
    pub fn from_walk(nu_view: usize, nu_cells: usize, walk: impl FnOnce(&mut dyn FnMut(u64, u64, F128))) -> Result<Self, String> {
        let m = WeightedRows::from_walk(2 + nu_view, 7 + nu_cells, walk);
        Ok(Self::assemble(nu_view, nu_cells, m.map_err(|e| format!("padded wiring: {e}"))?))
    }

    /// **The matrix its CART file's `Csr` body stores** (`docs/cart-format.md`
    /// §5.2): what a reader of the file builds, read in place
    /// ([`WeightedRows::from_csr`]).
    ///
    /// # Errors
    ///
    /// As [`WeightedRows::from_csr`].
    pub fn from_csr(nu_view: usize, nu_cells: usize, csr: &morps_cart::Csr<'_>) -> Result<Self, String> {
        let m = WeightedRows::from_csr(2 + nu_view, 7 + nu_cells, csr).map_err(|e| format!("padded wiring: {e}"))?;
        Ok(Self::assemble(nu_view, nu_cells, m))
    }

    /// The views over these entries.
    pub(super) fn assemble(nu_view: usize, nu_cells: usize, m: WeightedRows) -> Self {
        Self {
            nu_view,
            nu_cells,
            m: std::sync::Arc::new(m),
            by_cell: std::sync::OnceLock::new(),
            host_rows: std::sync::OnceLock::new(),
            nonempty: std::sync::OnceLock::new(),
            raw_index: std::sync::OnceLock::new(),
            raw: Entries::default(),
        }
    }

    /// **This matrix with entries in bit form beside it** (the field
    /// [`Self::raw`]): `(row, 128·c + u, coefficient)` in any order, summed
    /// where they repeat. A reader's: the entries are held as given.
    ///
    /// # Errors
    ///
    /// An entry past the matrix's rows or columns.
    pub fn with_raw(mut self, mut raw: Vec<(u32, u32, F128)>) -> Result<Self, String> {
        if raw.iter().any(|&(r, c, _)| (r as u64) >> self.nu_rows_() != 0 || (c as u64) >> (7 + self.nu_cells) != 0) {
            return Err("padded wiring: a bit-form entry past its matrix".into());
        }
        raw.sort_unstable_by_key(|e| (e.0, e.1));
        // Summed in place, so a reader holds one copy of the entries.
        raw.dedup_by(|e, kept| {
            let same = (e.0, e.1) == (kept.0, kept.1);
            if same {
                kept.2 += e.2;
            }
            same
        });
        raw.retain(|e| !e.2.is_zero());
        raw.shrink_to_fit();
        self.raw = std::sync::Arc::new(raw);
        // What was built off the old bit-form part, if anything was.
        (self.host_rows, self.nonempty, self.raw_index) = Default::default();
        Ok(self)
    }

    /// **[`Self::with_raw`], each whole element in field form**: a builder's.
    /// A row's entries on all 128 bits of one element, `v·β_u` on bit `u`
    /// (`β_u` the packing basis, `Φ`'s row zero), are the element itself at
    /// power zero times `v`: they are held so, one field-form entry, and the
    /// bit form is the same matrix (`docs/business-logic.md` §3.3).
    ///
    /// # Errors
    ///
    /// As [`Self::with_raw`].
    pub fn with_raw_folded(self, raw: Vec<(u32, u32, F128)>) -> Result<Self, String> {
        let v = self.with_raw(raw)?;
        let mut whole: Vec<((u64, u64), F128)> = Vec::new();
        let mut kept: Vec<(u32, u32, F128)> = Vec::with_capacity(v.raw.len());
        for run in v.raw.chunk_by(|a, b| (a.0, a.1 >> 7) == (b.0, b.1 >> 7)) {
            let x = run[0].2;
            if run.len() == 128 && run.iter().all(|&(_, c, y)| y == x * morps_cart::builtin::packing_basis((c & 127) as usize)) {
                whole.push(((u64::from(run[0].0), u64::from(run[0].1)), x));
            } else {
                kept.extend_from_slice(run);
            }
        }
        if whole.is_empty() {
            return Ok(v);
        }
        let mut all: Vec<((u64, u64), F128)> = v.entries().map(|(r, c, x)| ((r as u64, c as u64), x)).chain(whole).collect();
        all.sort_unstable_by_key(|e| e.0);
        let mut field = Vec::with_capacity(all.len());
        sum_runs(all, &mut field);
        let mut folded = Self::from_entries(v.nu_view, v.nu_cells, field.into_iter().filter(|e| !e.1.is_zero()).map(|((r, c), x)| (r, c, x)))?;
        kept.shrink_to_fit();
        folded.raw = std::sync::Arc::new(kept);
        Ok(folded)
    }

    fn nu_rows_(&self) -> usize {
        2 + self.nu_view
    }

    /// The entries in bit form ([`Self::with_raw`]), row-major.
    pub fn raw(&self) -> &[(u32, u32, F128)] {
        &self.raw
    }

    /// [`Self::raw`]'s index, built on first use.
    /// The tables a level's walk reads, built: a setup that walks no level
    /// builds them here (`docs/setup-phase.md` §3.6).
    pub(crate) fn warmed(self) -> Self {
        let _ = (self.raw_index(), self.nonempty_rows());
        self
    }

    fn raw_index(&self) -> &RawIndex {
        self.raw_index.get_or_init(|| RawIndex::of(&self.raw))
    }

    /// **The bit-form entries' shares** of a vector whose bit-form column
    /// `c` is `value(c)`: `Σ coef·value(c)` a row with an entry, `(row,
    /// share)` by increasing row, zero shares left out. `value` is read once
    /// a distinct column; a zero value costs nothing and a one no product (a
    /// tile's bit is either).
    pub fn raw_shares(&self, value: impl Fn(usize) -> F128 + Sync) -> Vec<(u32, F128)> {
        use rayon::prelude::*;
        let ix = self.raw_index();
        let vals: Vec<F128> = ix.read.cols.par_iter().map(|&c| value(c as usize)).collect();
        (0..ix.rows.len())
            .into_par_iter()
            .with_min_len(1 << 8)
            .map(|i| {
                let at = ix.run(i);
                let share = self.raw[at.clone()].iter().zip_eq(&ix.read.of_entry[at]).fold(F128::ZERO, |a, (e, &s)| {
                    let x = vals[s as usize];
                    if x.is_zero() {
                        a
                    } else if x == F128::ONE {
                        a + e.2
                    } else {
                        a + e.2 * x
                    }
                });
                (ix.rows[i], share)
            })
            .filter(|e| !e.1.is_zero())
            .collect()
    }

    /// One past the last row of any view with an entry, in either form: a
    /// view's rows from it up are empty.
    pub fn rows_end(&self) -> usize {
        self.nonempty_rows().iter().map(|&r| (r as usize & ((1 << self.nu_view) - 1)) + 1).max().unwrap_or(0)
    }

    /// The rows with an entry, in either form, increasing: built once, a
    /// merge of the two forms' rows (each increasing).
    fn nonempty_rows(&self) -> &[u32] {
        self.nonempty.get_or_init(|| {
            let field: Vec<u32> = self.m.nonempty().map(|r| r as u32).collect();
            let raw = &self.raw_index().rows;
            let mut rows = Vec::with_capacity(field.len() + raw.len());
            let (mut i, mut j) = (0, 0);
            while i < field.len() || j < raw.len() {
                let next = match (field.get(i), raw.get(j)) {
                    (Some(&a), Some(&b)) => a.min(b),
                    (Some(&a), None) => a,
                    (None, Some(&b)) => b,
                    (None, None) => unreachable!("the loop's condition"),
                };
                i += usize::from(field.get(i) == Some(&next));
                j += usize::from(raw.get(j) == Some(&next));
                rows.push(next);
            }
            rows
        })
    }

    /// The column-major copy, built on first use.
    fn by_cell(&self) -> &ByCell {
        self.by_cell.get_or_init(|| {
            let mut starts = vec![0u32; (1usize << self.nu_cells) + 1];
            for e in 0..self.nnz() {
                starts[(self.m.read.col(e) >> 7) as usize + 1] += 1;
            }
            for c in 0..1usize << self.nu_cells {
                starts[c + 1] += starts[c];
            }
            let mut at = starts.clone();
            let n = self.nnz();
            let (mut pows, mut rows, mut coefs) = (vec![0u8; n], vec![0u32; n], vec![0u32; n]);
            for r in 0..self.m.rows_held() {
                for e in self.m.span(r) {
                    let c = self.m.read.col(e);
                    let slot = &mut at[(c >> 7) as usize];
                    let i = *slot as usize;
                    (pows[i], rows[i], coefs[i]) = ((c & 127) as u8, r as u32, self.m.coefs.of_entry[e]);
                    *slot += 1;
                }
            }
            ByCell { starts, pows, rows, coefs }
        })
    }

    /// Entries: one a `(row, cell, power)` term.
    pub fn nnz(&self) -> usize {
        self.m.nnz()
    }

    /// Every entry, row-major: `(row, column, coefficient)`, column
    /// `128·c + k`.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, F128)> + '_ {
        self.m.entries()
    }

    /// Each stacked row's `Aux` share in the field: `Σ coef·x_c^(2^k)` over the
    /// row's entries, `x_c` cell `c` of `cells` (what `V`'s bit form reads off
    /// `cells`' bits). A claim on the bit form is this share at the claim's row
    /// point.
    #[cfg(any(test, feature = "testing"))]
    pub fn on_cells(&self, cells: &[F128]) -> Vec<F128> {
        let mut out = vec![F128::ZERO; 1 << self.nu_rows_()];
        self.add_on_conjugates(&self.conjugates(cells), 0, &mut out);
        out
    }

    /// `cells`' conjugates at the columns the entries read: each cell's powers
    /// in increasing order, one squaring a step, over the read columns the
    /// matrix holds (built once). One set serves every view's share
    /// ([`Self::add_on_conjugates`]).
    pub fn conjugates(&self, cells: &[F128]) -> Conjugates<'_> {
        let read = &self.m.read;
        let mut vals = Vec::with_capacity(read.len());
        let (mut cell, mut k, mut x) = (usize::MAX, 0, F128::ZERO);
        for &col in &read.cols {
            let (c, t) = ((col >> 7) as usize, col & 127);
            if c != cell {
                (cell, k, x) = (c, 0, cells[c]);
            }
            while k < t {
                x = x.square();
                k += 1;
            }
            vals.push(x);
        }
        Conjugates { read, vals }
    }

    /// Conjugates of this matrix: over its read columns, or an equal table
    /// (a clone's).
    fn owns(&self, x: &Conjugates<'_>) -> bool {
        std::ptr::eq(x.read, &self.m.read) || *x.read == self.m.read
    }

    /// `Self::add_on_cells` off `cells`' [`Self::conjugates`], which
    /// must be this matrix's: the nonempty rows alone are read (most rows
    /// of the stacked views are empty).
    pub fn add_on_conjugates(&self, x: &Conjugates<'_>, start: usize, out: &mut [F128]) {
        use rayon::prelude::*;
        debug_assert!(self.owns(x), "padded wiring: conjugates of another views matrix");
        let rows = self.nonempty_rows();
        let at = |i: usize| rows.partition_point(|&r| (r as usize) < i);
        let rows = &rows[at(start)..at(start + out.len())];
        let shares: Vec<F128> = rows.par_iter().with_min_len(1 << 10).map(|&r| self.share(x, r as usize)).collect();
        for (&r, s) in rows.iter().zip_eq(shares) {
            out[r as usize - start] += s;
        }
    }

    /// `Σ_i eq(point, i)·share(start + i)` over `i < 2^|point|`, the shares
    /// [`Self::add_on_conjugates`] writes, at a point: one pass over the
    /// rows' entries, `eq` a [`SplitEq`](morps_field::split_eq::SplitEq) (the high
    /// half's factor once a run of rows), never a table over the rows or of
    /// the shares.
    pub fn eq_dot_on_conjugates(&self, x: &Conjugates<'_>, start: usize, point: &[F128]) -> F128 {
        use rayon::prelude::*;
        debug_assert!(self.owns(x), "padded wiring: conjugates of another views matrix");
        let eq = morps_field::split_eq::SplitEq::new(point);
        let runs: Vec<_> = eq.runs(0..eq.len()).collect();
        runs.into_par_iter()
            .map(|(r, lo, e)| {
                let base = start + r.start;
                let acc =
                    lo.iter().enumerate().fold(F128::ZERO, |a, (l, &el)| if self.m.span(base + l).is_empty() { a } else { a + el * self.share(x, base + l) });
                acc * e
            })
            .reduce(|| F128::ZERO, |a, b| a + b)
    }

    /// Row `r`'s share off conjugates of this matrix: `Σ coef·x(col)`.
    fn share(&self, x: &Conjugates<'_>, r: usize) -> F128 {
        self.m.row_on_read(r, &x.vals)
    }

    /// Cell `c`'s entries, `(power, row, coefficient)`.
    fn cell(&self, c: usize) -> impl Iterator<Item = (u8, u32, F128)> + '_ {
        let b = self.by_cell();
        let at = match b.starts.get(c + 1) {
            Some(&end) => b.starts[c] as usize..end as usize,
            None => 0..0,
        };
        let table = &self.m.coefs.table;
        b.pows[at.clone()].iter().zip_eq(&b.rows[at.clone()]).zip_eq(&b.coefs[at]).map(move |((&k, &r), &v)| (k, r, table[v as usize]))
    }
}

/// A stacked views matrix's bit form `V·(I⊗Φ)`, with a closed form
/// ([`morps_sumcheck::matrix::FoldMatrixProver::closed_mle`]) the generic
/// [`morps_sumcheck::matrix::FrobeniusExpanded`] cannot have: a claim's row or column
/// half riding a host evaluates it rather than folding a table over the
/// whole cube (the column half's is the level's witness cube).
pub struct ViewsBits<'a> {
    views: &'a Views,
    bits: morps_sumcheck::matrix::FrobeniusExpanded<'a>,
    /// The last row contraction handed out
    /// ([`FoldMatrixProver::rider_row_fixed`](morps_sumcheck::matrix::FoldMatrixProver::rider_row_fixed)),
    /// held weakly: claims riding at one row share it while any lives.
    at_row: std::sync::Mutex<Option<RowCache>>,
}

/// A views matrix's bit-form entries, `(row, column, coefficient)`, shared.
type Entries = std::sync::Arc<Vec<(u32, u32, F128)>>;

/// A row point and the contraction at it, held weakly
/// ([`FoldMatrixProver::rider_row_fixed`](morps_sumcheck::matrix::FoldMatrixProver::rider_row_fixed)).
type RowCache = (Vec<F128>, std::sync::Weak<Vec<(u64, F128)>>, std::sync::Weak<Vec<(u64, F128)>>);

impl<'a> ViewsBits<'a> {
    /// `views`' bit form.
    pub fn new(views: &'a Views) -> Self {
        Self { views, bits: morps_sumcheck::matrix::FrobeniusExpanded::new(views), at_row: std::sync::Mutex::new(None) }
    }

    /// **Several claims' row halves at once, in a host's order**: for each
    /// column point in `cols`, the bit form's rows at it
    /// ([`FoldMatrixProver::rider_col_fixed`](morps_sumcheck::matrix::FoldMatrixProver::rider_col_fixed)),
    /// indexed and sorted in the host's binding order `order` over all the
    /// matrix's rows — what [`Rider::sparse`](morps_sumcheck::fold::Rider::sparse)
    /// makes of a column-fixed list, ready for
    /// [`Rider::sparse_presorted`](morps_sumcheck::fold::Rider::sparse_presorted).
    ///
    /// One pass over the entries serves every point: each point's weight is
    /// taken once a distinct column read (its power's `Φ·eq` weight times its
    /// cell's `eq`), an entry is one product a point, and a row's sums land at
    /// the row's place in the host's order, which the matrix holds for the
    /// order it was first ridden in (another order is placed afresh).
    pub fn rows_in_host_order(&self, cols: &[&[F128]], order: &[usize]) -> Vec<Vec<(u64, F128)>> {
        let v = self.views;
        assert_eq!(order.len(), morps_sumcheck::matrix::FoldMatrixProver::nu_rows(v), "a host order over every row of the views");
        if cols.is_empty() {
            return Vec::new();
        }
        let read = &v.m.read;
        let weights: Vec<Vec<F128>> = cols
            .iter()
            .map(|col| {
                let w = ColWeights::new(col, v.nu_cells);
                read.cols.iter().map(|&c| w.at(c as usize)).collect()
            })
            .collect();
        let fresh;
        let host = match v.host_rows.get_or_init(|| HostRows::of(v, order)) {
            h if h.order == order => h,
            _ => {
                fresh = HostRows::of(v, order);
                &fresh
            }
        };
        // The bit-form entries' weights the same way: each point's `eq` once
        // a distinct column they read, their rows walked beside the rows'.
        let ix = v.raw_index();
        let raw_weights: Vec<Vec<F128>> = cols
            .iter()
            .map(|col| {
                let eq = morps_field::split_eq::SplitEq::new(col);
                ix.read.cols.iter().map(|&c| eq.at(c as usize)).collect()
            })
            .collect();
        let mut out: Vec<Vec<(u64, F128)>> = cols.iter().map(|_| vec![(0, F128::ZERO); host.place.len()]).collect();
        let mut acc = vec![F128::ZERO; cols.len()];
        let mut run = 0;
        for (&r, &p) in v.nonempty_rows().iter().zip_eq_lazy(&host.place) {
            let r = r as usize;
            acc.fill(F128::ZERO);
            let at = v.m.span(r);
            // A coefficient of one (most of `R`'s) adds its weight.
            for (&s, &c) in read.of_entry[at.clone()].iter().zip_eq(&v.m.coefs.of_entry[at]) {
                let coef = (c != 0).then(|| v.m.coefs.table[c as usize]);
                add_weighted(&mut acc, &weights, s as usize, coef);
            }
            if ix.rows.get(run).is_some_and(|&x| x as usize == r) {
                let at = ix.run(run);
                for (e, &s) in v.raw[at.clone()].iter().zip_eq(&ix.read.of_entry[at]) {
                    add_weighted(&mut acc, &raw_weights, s as usize, (e.2 != F128::ONE).then_some(e.2));
                }
                run += 1;
            }
            let (p, x) = (p as usize, u64::from(host.index[p as usize]));
            for (o, &a) in out.iter_mut().zip_eq(&acc) {
                o[p] = (x, a);
            }
        }
        for o in &mut out {
            o.retain(|e| !e.1.is_zero());
        }
        out
    }
}

/// `Ṽ_bits(row, (s, c)) = Σ_entries coef·eq(row, r)·Φ̃(k, s)·eq(c, cell)`:
/// three small eq tables (the row cube's, the cells', `Φ·eq(s)` over the
/// powers) and one pass over the entries.
struct ViewsBitsMle {
    m: std::sync::Arc<WeightedRows>,
    nu_cells: usize,
    /// The matrix's bit-form entries ([`Views::raw`]).
    raw: Entries,
}

impl morps_sumcheck::matrix::ClosedMle for ViewsBitsMle {
    /// Each row's entries summed against the column weights, then the row's
    /// `eq` once ([`SplitEq::dot_sorted`](morps_field::split_eq::SplitEq::dot_sorted)):
    /// no table over the rows' cube.
    fn mle(&self, row: &[F128], col: &[F128]) -> F128 {
        debug_assert_eq!(row.len(), self.m.nu_rows);
        let (x, bit) = (at_read(&self.m, self.nu_cells, col), morps_field::split_eq::SplitEq::new(col));
        let raw =
            self.raw.chunk_by(|a, b| a.0 == b.0).map(|run| (run[0].0 as usize, run.iter().fold(F128::ZERO, |a, &(_, c, coef)| a + coef * bit.at(c as usize))));
        let eq = morps_field::split_eq::SplitEq::new(row);
        eq.dot_sorted(self.m.nonempty().map(|r| (r, self.m.row_on_read(r, &x)))) + eq.dot_sorted(raw)
    }

    /// The column fixed: the entries contracted once against the column's
    /// power and cell weights into one value a nonzero row, in row order. An
    /// evaluation is that sparse vector against `eq(row, ·)` split in halves
    /// ([`sparse_eq_dot`]), never the `2^ν_rows` table
    /// [`ClosedMle::mle`](morps_sumcheck::matrix::ClosedMle::mle) builds.
    fn at_col(self: Box<Self>, col: Vec<F128>) -> morps_sumcheck::matrix::RiderEval {
        let (x, bit) = (at_read(&self.m, self.nu_cells, &col), morps_field::split_eq::SplitEq::new(&col));
        let mut at: Vec<(u32, F128)> = self.m.nonempty().map(|r| (r as u32, self.m.row_on_read(r, &x))).collect();
        at.extend(self.raw.iter().map(|&(r, c, coef)| (r, coef * bit.at(c as usize))));
        at.sort_by_key(|e| e.0);
        let (mut idx, mut val): (Vec<u32>, Vec<F128>) = (Vec::new(), Vec::new());
        for (r, v) in at {
            match idx.last() {
                Some(&last) if last == r => *val.last_mut().expect("paired") += v,
                _ => {
                    idx.push(r);
                    val.push(v);
                }
            }
        }
        let nu_rows = self.m.nu_rows;
        drop(self);
        Box::new(move |row: &[F128]| {
            debug_assert_eq!(row.len(), nu_rows);
            sparse_eq_dot(&idx, &val, row)
        })
    }

    /// The row fixed: the entries contracted once against `eq(row, ·)` into one
    /// value a `(cell, power)` column, sorted by column. An evaluation weighs
    /// the powers by `Φ·eq(s)` and the cells by a split `eq` table
    /// ([`sparse_eq_dot`]).
    fn at_row(self: Box<Self>, row: Vec<F128>) -> morps_sumcheck::matrix::RiderEval {
        debug_assert_eq!(row.len(), self.m.nu_rows);
        // `eq(row, r)` once a row's run of entries.
        let eq = morps_field::split_eq::SplitEq::new(&row);
        let merged = self.m.transpose_on_read(self.m.nonempty().map(|r| (r, eq.at(r))));
        let mut present = [false; 128];
        for &(c, _) in &merged {
            present[(c & 127) as usize] = true;
        }
        let ks: Vec<usize> = (0..128).filter(|&k| present[k]).collect();
        let nu_cells = self.nu_cells;
        let raw: Vec<(u32, F128)> = {
            let mut at: Vec<(u32, F128)> = self.raw.iter().map(|&(r, c, coef)| (c, coef * eq.at(r as usize))).collect();
            at.sort_by_key(|e| e.0);
            let mut out = Vec::with_capacity(at.len());
            sum_runs(at, &mut out);
            out
        };
        drop(self);
        // The powers' weights at the last point's bit coordinates: a rider
        // binds the bits in its last seven rounds, so they are made again
        // only then.
        let mut at_bits: Option<(Vec<F128>, [F128; 128])> = None;
        Box::new(move |col: &[F128]| {
            debug_assert_eq!(col.len(), 7 + nu_cells);
            let extra = morps_field::split_eq::SplitEq::new(col).dot_sorted(raw.iter().map(|&(c, v)| (c as usize, v)));
            if at_bits.as_ref().is_none_or(|(b, _)| b[..] != col[..7]) {
                let mut powers = [F128::ZERO; 128];
                for &k in &ks {
                    powers[k] = morps_sumcheck::matrix::power_weight(&col[..7], k);
                }
                at_bits = Some((col[..7].to_vec(), powers));
            }
            let powers = &at_bits.as_ref().expect("made above").1;
            let cells = morps_field::split_eq::SplitEq::new(&col[7..]);
            extra + cells.dot_sorted(merged.iter().map(|&(c, v)| ((c >> 7) as usize, v * powers[(c & 127) as usize])))
        })
    }
}

/// A bit-form column point `s ‖ c` as the weight of each column `m`
/// reads ([`ColWeights`]): a pass over the entries reads it with one load.
fn at_read(m: &WeightedRows, nu_cells: usize, col: &[F128]) -> Vec<F128> {
    let w = ColWeights::new(col, nu_cells);
    m.read.cols.iter().map(|&c| w.at(c as usize)).collect()
}

/// `Σ_i val[i]·eq(point, idx[i])` over a sparse vector with ascending
/// indices ([`SplitEq::dot_sorted`](morps_field::split_eq::SplitEq::dot_sorted)).
fn sparse_eq_dot(idx: &[u32], val: &[F128], point: &[F128]) -> F128 {
    morps_field::split_eq::SplitEq::new(point).dot_sorted(idx.iter().zip_eq(val).map(|(&i, &v)| (i as usize, v)))
}

impl morps_sumcheck::matrix::FoldMatrixProver for ViewsBits<'_> {
    fn nu_rows(&self) -> usize {
        self.bits.nu_rows()
    }
    fn nu_cols(&self) -> usize {
        self.bits.nu_cols()
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        let mut out = self.bits.apply(w);
        for &(r, c, v) in self.views.raw.iter() {
            out[r as usize] += v * w[c as usize];
        }
        out
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        let mut out = self.bits.apply_transpose(w);
        for &(r, c, v) in self.views.raw.iter() {
            out[c as usize] += v * w[r as usize];
        }
        out
    }
    fn transpose_eq(&self, w: &morps_sumcheck::eqmat::EqSum) -> Vec<F128> {
        let mut out = self.bits.transpose_eq(w);
        if !self.views.raw.is_empty() {
            let t = w.table(self.nu_rows());
            for &(r, c, v) in self.views.raw.iter() {
                out[c as usize] += v * t[r as usize];
            }
        }
        out
    }
    fn apply_eq(&self, col: &[F128]) -> Vec<F128> {
        let mut out = self.bits.apply_eq(col);
        if !self.views.raw.is_empty() {
            let eq = morps_field::split_eq::SplitEq::new(col);
            for &(r, c, v) in self.views.raw.iter() {
                out[r as usize] += v * eq.at(c as usize);
            }
        }
        out
    }
    /// The views' entries, shared: no copy.
    fn closed_mle(&self) -> Option<Box<dyn morps_sumcheck::matrix::ClosedMle>> {
        Some(Box::new(ViewsBitsMle { m: self.views.m.clone(), nu_cells: self.views.nu_cells, raw: self.views.raw.clone() }))
    }
    /// The closed form's value at each row point
    /// ([`ClosedMle::mle`](morps_sumcheck::matrix::ClosedMle::mle)), the entries walked in
    /// place: each read column's power and cell weight multiplied once, a
    /// row's eq table a point, and a row's entries summed before its eq
    /// weight multiplies them, so an entry costs one product. The rows are
    /// cut into blocks, a task a block, when the entries are worth it
    /// ([`morps_field::par`]; about 6 ns an entry, the empty rows' bounds read
    /// included).
    fn mle_rows(&self, rows: &[&[F128]], col: &[F128]) -> Vec<F128> {
        use rayon::prelude::*;
        let v = self.views;
        // Each distinct read column `128·c + k`'s weight at the column point.
        let at_col = at_read(&v.m, v.nu_cells, col);
        let n = v.m.rows_held();
        let per = morps_field::par::min_len(n, 6 * v.nnz());
        // The bit-form entries' column weight once a distinct column.
        let ix = v.raw_index();
        let bit = morps_field::split_eq::SplitEq::new(col);
        let raw_col: Vec<F128> = ix.read.cols.iter().map(|&c| bit.at(c as usize)).collect();
        rows.iter()
            .map(|p| {
                debug_assert_eq!(p.len(), v.nu_rows());
                let er = morps_field::split_eq::SplitEq::new(p);
                // Rows `rs`' share, an empty row skipped on its bounds alone
                // (most rows of the stacked views are empty).
                let block = |rs: std::ops::Range<usize>| {
                    let mut a = F128::ZERO;
                    for r in rs {
                        if !v.m.span(r).is_empty() {
                            a += er.at(r) * v.m.row_on_read(r, &at_col);
                        }
                    }
                    a
                };
                let field = (0..n.div_ceil(per)).into_par_iter().map(|k| block(k * per..((k + 1) * per).min(n))).reduce(|| F128::ZERO, |a, b| a + b);
                field
                    + er.dot_sorted((0..ix.rows.len()).map(|i| {
                        let at = ix.run(i);
                        let s = v.raw[at.clone()].iter().zip_eq(&ix.read.of_entry[at]).fold(F128::ZERO, |a, (e, &s)| a + e.2 * raw_col[s as usize]);
                        (ix.rows[i] as usize, s)
                    }))
            })
            .collect()
    }
    /// One value a nonzero row: each entry against the column's power
    /// and cell weights, the entries walked in place.
    fn rider_col_fixed(&self, col: &[F128], _n_rows: usize) -> Option<Vec<(u64, F128)>> {
        let (m, x) = (&self.views.m, at_read(&self.views.m, self.views.nu_cells, col));
        // One entry a nonempty row: sized so, not by doubling.
        let mut out: Vec<(u64, F128)> = Vec::with_capacity(m.nonempty().count());
        out.extend(m.nonempty().map(|r| (r as u64, m.row_on_read(r, &x))));
        if !self.views.raw.is_empty() {
            let bit = morps_field::split_eq::SplitEq::new(col);
            out.extend(self.views.raw.iter().map(|&(r, c, v)| (u64::from(r), v * bit.at(c as usize))));
            out.sort_by_key(|e| e.0);
            let mut merged = Vec::with_capacity(out.len());
            sum_runs(out, &mut merged);
            out = merged;
        }
        out.retain(|e| !e.1.is_zero());
        Some(out)
    }
    /// `W(k, c) = Σ_r eq(row, r)·V[r, (c, k)]`, sorted by `128·c + k`;
    /// the same row twice in a row is one contraction. One pass over the
    /// entries, each summed into its read column's slot: the slots are the
    /// columns in order, so the list is sorted as it is read off, no sort.
    fn rider_row_fixed(&self, row: &[F128]) -> Option<morps_sumcheck::matrix::PowerTable> {
        debug_assert_eq!(row.len(), self.views.nu_rows());
        let nu_cols = 7 + self.views.nu_cells;
        let mut cache = self.at_row.lock().expect("the row cache");
        if let Some((entries, raw)) = cache.as_ref().filter(|(at, ..)| at[..] == row[..]).and_then(|(_, e, r)| Some((e.upgrade()?, r.upgrade()?))) {
            return Some(morps_sumcheck::matrix::PowerTable { nu_cols, entries, raw });
        }
        // `eq(row, r)` at each nonempty row, split, never a table over the
        // rows' cube.
        let eq = morps_field::split_eq::SplitEq::new(row);
        let v = self.views;
        let rows = v.nonempty_rows().iter().map(|&r| r as usize).filter(|&r| !v.m.span(r).is_empty());
        let entries = std::sync::Arc::new(v.m.transpose_on_read(rows.map(|r| (r, eq.at(r)))));
        // The bit-form entries the same way, over the columns they read.
        let ix = v.raw_index();
        let mut acc = vec![F128::ZERO; ix.read.len()];
        for (i, &r) in ix.rows.iter().enumerate() {
            let er = eq.at(r as usize);
            let at = ix.run(i);
            for (e, &s) in v.raw[at.clone()].iter().zip_eq(&ix.read.of_entry[at]) {
                acc[s as usize] += if e.2 == F128::ONE { er } else { e.2 * er };
            }
        }
        let raw = std::sync::Arc::new(ix.read.cols.iter().zip_eq(&acc).filter(|e| !e.1.is_zero()).map(|(&c, &x)| (u64::from(c), x)).collect::<Vec<_>>());
        *cache = Some((row.to_vec(), std::sync::Arc::downgrade(&entries), std::sync::Arc::downgrade(&raw)));
        Some(morps_sumcheck::matrix::PowerTable { nu_cols, entries, raw })
    }
}

impl morps_sumcheck::matrix::ColumnWeight for ViewsBits<'_> {
    fn column_weight(&self, rows: &morps_sumcheck::matrix::RowWeight<'_>, c: usize) -> F128 {
        let raw = self.views.raw.iter().filter(|e| e.1 as usize == c).fold(F128::ZERO, |a, &(r, _, v)| a + v * rows.at(r as usize));
        self.bits.column_weight(rows, c) + raw
    }
}

impl morps_sumcheck::matrix::FoldMatrixProver for Views {
    fn nu_rows(&self) -> usize {
        2 + self.nu_view
    }
    fn nu_cols(&self) -> usize {
        7 + self.nu_cells
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        self.m.apply(w)
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        self.m.apply_transpose(w)
    }
    fn apply_eq(&self, col: &[F128]) -> Vec<F128> {
        self.m.apply_eq(col)
    }
}

impl morps_sumcheck::matrix::ColumnWeight for Views {
    fn column_weight(&self, rows: &morps_sumcheck::matrix::RowWeight<'_>, c: usize) -> F128 {
        let k = (c & 127) as u8;
        self.cell(c >> 7).filter(|e| e.0 == k).fold(F128::ZERO, |a, (_, r, v)| a + v * rows.at(r as usize))
    }
    fn column_weight_block(&self, rows: &morps_sumcheck::matrix::RowWeight<'_>, c0: usize, scale: F128, out: &mut [F128]) {
        for (cell, slots, dst) in cell_runs(c0, out) {
            for (k, r, v) in self.cell(cell).filter(|e| slots.contains(&(e.0 as usize))) {
                dst[k as usize - slots.start] += scale * v * rows.at(r as usize);
            }
        }
    }
}

/// `acc[i] += coef·weights[i][s]` for every claim `i`, a coefficient of
/// one (`None`) adding the weight itself.
#[inline]
fn add_weighted(acc: &mut [F128], weights: &[Vec<F128>], s: usize, coef: Option<F128>) {
    match coef {
        None => acc.iter_mut().zip_eq(weights).for_each(|(a, w)| *a += w[s]),
        Some(c) => acc.iter_mut().zip_eq(weights).for_each(|(a, w)| *a += c * w[s]),
    }
}
