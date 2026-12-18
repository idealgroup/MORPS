//! The one sparse matrix ([`WeightedRows`]): rows compressed, columns and
//! coefficients as slots (`docs/sumcheck-kernels.md` §6).

use super::{ColumnWeight, FoldMatrixProver, RowWeight};
use morps_core::F128;
use morps_field::ZipEq;
use std::collections::HashMap;

/// **A coefficient table as it is built**: each value's slot, so a value is
/// held once; slot 0 is one, the rest in the order first named. The hash
/// is SipHash under a random key: an artifact chooses these values
/// (`morps_core::fxhash`).
pub struct Interner {
    table: Vec<F128>,
    slot: HashMap<u128, u32>,
}

impl Default for Interner {
    fn default() -> Self {
        Self { table: vec![F128::ONE], slot: HashMap::new() }
    }
}

impl Interner {
    /// The slot of `v`, added if new; one, most entries' coefficient,
    /// without a lookup.
    pub fn slot(&mut self, v: F128) -> u32 {
        if v == F128::ONE {
            return 0;
        }
        let table = &mut self.table;
        *self.slot.entry(v.to_u128()).or_insert_with(|| {
            table.push(v);
            (table.len() - 1) as u32
        })
    }

    /// The values, by slot.
    pub fn table(&self) -> &[F128] {
        &self.table
    }

    /// The table, its map dropped.
    pub fn into_table(mut self) -> Vec<F128> {
        self.table.shrink_to_fit();
        self.table
    }
}

/// **The distinct coefficients a [`WeightedRows`] holds** ([`Interner`]'s
/// table) and each entry's slot, row-major. Equal entries in equal order
/// make equal tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coefs {
    /// The distinct values, slot 0 one.
    pub table: Vec<F128>,
    /// Each entry's slot.
    pub of_entry: Vec<u32>,
}

impl Coefs {
    /// Entries `at`'s, in order.
    pub fn span(&self, at: std::ops::Range<usize>) -> impl ExactSizeIterator<Item = F128> + '_ {
        self.of_entry[at].iter().map(|&i| self.table[i as usize])
    }
}

/// **The distinct columns a [`WeightedRows`] reads**, increasing, and each
/// entry's slot, row-major: a pass over the entries reads a per-column
/// value with one load, no search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadColumns {
    /// The distinct columns, increasing.
    pub cols: Vec<u32>,
    /// Each entry's slot.
    pub of_entry: Vec<u32>,
}

impl ReadColumns {
    /// Of the entries' columns `cols`, in entry order.
    pub fn of(cols: &[u32]) -> Self {
        let mut read = cols.to_vec();
        read.sort_unstable();
        read.dedup();
        read.shrink_to_fit();
        let slot: morps_core::fxhash::FxHashMap<u32, u32> = read.iter().enumerate().map(|(i, &c)| (c, i as u32)).collect();
        let of_entry = cols.iter().map(|c| slot[c]).collect();
        Self { cols: read, of_entry }
    }

    /// The slots.
    #[allow(clippy::len_without_is_empty, reason = "a slot count; no caller asks whether it is empty")]
    pub fn len(&self) -> usize {
        self.cols.len()
    }

    /// Entry `e`'s column.
    pub fn col(&self, e: usize) -> u32 {
        self.cols[self.of_entry[e] as usize]
    }
}

/// **A sparse matrix with field coefficients**, row-major:
/// `row_starts[r]..row_starts[r + 1]` are row `r`'s entries, each a slot of
/// the columns read ([`ReadColumns`]) and of the distinct coefficients
/// ([`Coefs`]). Rows past `row_starts` are zero; a row's entries stay in
/// the order given, and a column may appear twice in one row (the entries
/// then add).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightedRows {
    /// Row-cube variables.
    pub nu_rows: usize,
    /// Column-cube variables.
    pub nu_cols: usize,
    /// Row starts, one past the last row held.
    pub row_starts: Vec<u32>,
    /// The columns the entries read.
    pub read: ReadColumns,
    /// The entries' coefficients.
    pub coefs: Coefs,
}

/// **A [`WeightedRows`] as it is built**, a row at a time.
pub struct RowsBuilder {
    row_starts: Vec<u32>,
    cols: Vec<u32>,
    slots: Vec<u32>,
    interner: Interner,
}

impl RowsBuilder {
    /// Room for `nnz` entries.
    pub fn with_capacity(nnz: usize) -> Self {
        Self { row_starts: vec![0], cols: Vec::with_capacity(nnz), slots: Vec::with_capacity(nnz), interner: Interner::default() }
    }

    /// The next row's entries.
    pub fn push_row(&mut self, row: impl IntoIterator<Item = (u32, F128)>) {
        for (c, v) in row {
            self.cols.push(c);
            self.slots.push(self.interner.slot(v));
        }
        self.row_starts.push(self.cols.len() as u32);
    }

    /// Empty rows up to row `r`, the next pushed.
    pub fn skip_to(&mut self, r: usize) {
        self.row_starts.resize(r + 1, self.cols.len() as u32);
    }

    /// The matrix over `2^nu_rows × 2^nu_cols`.
    pub fn finish(self, nu_rows: usize, nu_cols: usize) -> WeightedRows {
        debug_assert!(self.row_starts.len() <= (1 << nu_rows) + 1 && self.cols.iter().all(|&c| (c as u64) >> nu_cols == 0));
        let mut slots = self.slots;
        slots.shrink_to_fit();
        let mut row_starts = self.row_starts;
        trim_rows(&mut row_starts);
        let read = ReadColumns::of(&self.cols);
        WeightedRows { nu_rows, nu_cols, row_starts, read, coefs: Coefs { table: self.interner.into_table(), of_entry: slots } }
    }
}

impl WeightedRows {
    /// The matrix of these rows.
    pub fn from_rows<R: IntoIterator<Item = (u32, F128)>>(nu_rows: usize, nu_cols: usize, rows: impl IntoIterator<Item = R>) -> Self {
        let mut b = RowsBuilder::with_capacity(0);
        rows.into_iter().for_each(|r| b.push_row(r));
        b.finish(nu_rows, nu_cols)
    }

    /// **The matrix whose entries `walk` hands its callback**, `(row,
    /// column, coefficient)` row-major, rows to the last nonempty one held,
    /// each entry held as it comes: what a reader of a CART file's walk builds, keeping no
    /// copy. A row's columns stay in the order given.
    ///
    /// # Errors
    ///
    /// An entry past the matrix, entries not row-major, or a column
    /// repeated within a row; entries after the first refused are not read.
    pub fn from_walk(nu_rows: usize, nu_cols: usize, walk: impl FnOnce(&mut dyn FnMut(u64, u64, F128))) -> Result<Self, String> {
        let mut b = RowsBuilder::with_capacity(0);
        let (mut row, mut at): (Vec<(u32, F128)>, usize) = (Vec::new(), 0);
        let mut refused = Ok(());
        walk(&mut |r, c, v| {
            if refused.is_err() {
                return;
            }
            if r >> nu_rows != 0 || c >> nu_cols != 0 {
                refused = Err(format!("an entry ({r}, {c}) past 2^{nu_rows} rows or 2^{nu_cols} columns"));
                return;
            }
            let r = r as usize;
            if r < at {
                refused = Err(format!("row {r}'s entries are not row-major"));
                return;
            }
            if r > at {
                refused = close(&mut b, &mut row);
                b.skip_to(r);
                at = r;
            }
            row.push((c as u32, v));
        });
        refused?;
        close(&mut b, &mut row)?;
        Ok(b.finish(nu_rows, nu_cols))
    }

    /// **The matrix a CART `Csr` body stores** (`docs/cart-format.md` §5.2)
    /// over `2^nu_rows × 2^nu_cols`, rows to the last nonempty one held, equal to
    /// [`Self::from_walk`] over its entries: the row table and the
    /// exceptions read in place, the read columns ranked off a bitmap and
    /// the coefficients slotted by constant, no map, sort or search an
    /// entry (`docs/prover-cost.md`).
    ///
    /// The body is taken as its CART file's validation leaves it (rows
    /// ascending and contiguous, columns ascending inside their group,
    /// exceptions ascending: `morps_cart`'s reader, which a validating
    /// loader runs), and only its bounds checked here.
    ///
    /// # Errors
    ///
    /// A row or column past the matrix, or an exception naming no constant.
    pub fn from_csr(nu_rows: usize, nu_cols: usize, csr: &morps_cart::Csr<'_>) -> Result<Self, String> {
        let cols = csr.columns();
        let mut row_starts: Vec<u32> = Vec::new();
        let mut past = false;
        csr.for_rows(|r, s, _| {
            past |= r >> nu_rows != 0;
            if !past {
                row_starts.resize(r as usize + 1, s as u32);
            }
        });
        let max_col = cols.iter().copied().max().unwrap_or(0);
        if past || u64::from(max_col) >> nu_cols != 0 {
            return Err(format!("a row or column past 2^{nu_rows} × 2^{nu_cols}"));
        }
        row_starts.push(cols.len() as u32);
        trim_rows(&mut row_starts);
        // The read columns: a bit a column, its slot the bits set below it.
        let mut bits = vec![0u64; if cols.is_empty() { 0 } else { max_col as usize / 64 + 1 }];
        cols.iter().for_each(|&c| bits[c as usize / 64] |= 1 << (c % 64));
        let mut rank = Vec::with_capacity(bits.len());
        let mut read_cols = Vec::with_capacity(bits.iter().map(|w| w.count_ones() as usize).sum());
        for (i, &w) in bits.iter().enumerate() {
            rank.push(read_cols.len() as u32);
            let mut w = w;
            while w != 0 {
                read_cols.push(64 * i as u32 + w.trailing_zeros());
                w &= w - 1;
            }
        }
        let of_col = cols.iter().map(|&c| rank[c as usize / 64] + (bits[c as usize / 64] & ((1 << (c % 64)) - 1)).count_ones()).collect();
        // The column bitmap and its ranks are freed before the coefficients
        // are read: a reader's peak is the matrix, not its scaffolding.
        drop((bits, rank));
        // The coefficients: one slot a constant, in the order first named.
        let (mut table, mut slot_of) = (vec![F128::ONE], vec![u32::MAX; csr.n_constants()]);
        let mut of_entry = vec![0u32; cols.len()];
        for &[e, id] in csr.exceptions() {
            let (Some(slot), Some(v)) = (slot_of.get_mut(id as usize), csr.value(id)) else { return Err(format!("an exception names no constant {id}")) };
            if *slot == u32::MAX {
                *slot = if v == F128::ONE {
                    0
                } else {
                    table.push(v);
                    (table.len() - 1) as u32
                };
            }
            of_entry[e as usize] = *slot;
        }
        table.shrink_to_fit();
        Ok(Self { nu_rows, nu_cols, row_starts, read: ReadColumns { cols: read_cols, of_entry: of_col }, coefs: Coefs { table, of_entry } })
    }

    /// The rows held: rows past them are zero.
    pub fn rows_held(&self) -> usize {
        self.row_starts.len() - 1
    }

    /// Row `r`'s entries' range in the slots, empty past the rows held.
    #[inline]
    pub fn span(&self, r: usize) -> std::ops::Range<usize> {
        match self.row_starts.get(r + 1) {
            Some(&end) => self.row_starts[r] as usize..end as usize,
            None => 0..0,
        }
    }

    /// Entries.
    pub fn nnz(&self) -> usize {
        self.coefs.of_entry.len()
    }

    /// Row `r`'s entries, `(column, coefficient)`.
    pub fn row(&self, r: usize) -> impl Iterator<Item = (u32, F128)> + '_ {
        let at = self.span(r);
        self.read.of_entry[at.clone()].iter().map(|&s| self.read.cols[s as usize]).zip_eq(self.coefs.span(at))
    }

    /// Every entry, row-major: `(row, column, coefficient)`.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, F128)> + '_ {
        (0..self.rows_held()).flat_map(move |r| self.row(r).map(move |(c, v)| (r, c as usize, v)))
    }

    /// `Σ coef·x[slot]` over row `r`'s entries, `x` one value a read column.
    #[inline]
    pub fn row_on_read(&self, r: usize, x: &[F128]) -> F128 {
        let at = self.span(r);
        let table = &self.coefs.table;
        self.read.of_entry[at.clone()].iter().zip_eq(&self.coefs.of_entry[at]).fold(F128::ZERO, |a, (&s, &c)| {
            let x = x[s as usize];
            a + if c == 0 { x } else { table[c as usize] * x }
        })
    }

    /// The rows held with an entry, increasing.
    pub fn nonempty(&self) -> impl Iterator<Item = usize> + '_ {
        self.row_starts.windows(2).enumerate().filter(|(_, w)| w[1] > w[0]).map(|(r, _)| r)
    }

    /// `Σ_r w_r·M[r, ·]` over `rows`' `(r, w_r)`, as `(column, value)` by
    /// increasing column, zeros left out: each entry summed into its read
    /// column's slot, so the list is sorted as it is read off.
    pub fn transpose_on_read(&self, rows: impl IntoIterator<Item = (usize, F128)>) -> Vec<(u64, F128)> {
        let mut acc = vec![F128::ZERO; self.read.len()];
        for (r, w) in rows {
            let at = self.span(r);
            for (&s, &c) in self.read.of_entry[at.clone()].iter().zip_eq(&self.coefs.of_entry[at]) {
                acc[s as usize] += if c == 0 { w } else { self.coefs.table[c as usize] * w };
            }
        }
        let mut out = Vec::with_capacity(acc.iter().filter(|x| !x.is_zero()).count());
        out.extend(self.read.cols.iter().zip_eq(&acc).filter(|e| !e.1.is_zero()).map(|(&c, &x)| (u64::from(c), x)));
        out
    }

    /// `Σ coef·w[col]` over row `r`'s entries.
    #[inline]
    pub fn row_dot(&self, r: usize, w: &[F128]) -> F128 {
        self.row(r).fold(F128::ZERO, |a, (c, v)| a + v * w[c as usize])
    }

    /// `out[col] += s·coef` over row `r`'s entries.
    #[inline]
    pub fn add_row(&self, r: usize, s: F128, out: &mut [F128]) {
        for (c, v) in self.row(r) {
            out[c as usize] += s * v;
        }
    }

    /// The multilinear extension at `(rp, cp)`: one eq table per axis and a
    /// walk over the nonzeros.
    pub fn mle(&self, rp: &[F128], cp: &[F128]) -> F128 {
        let (er, ec) = (morps_field::eq_table(rp), morps_field::eq_table(cp));
        (0..self.rows_held()).fold(F128::ZERO, |a, r| a + er[r] * self.row_dot(r, &ec))
    }
}

/// `(key, value)` pairs sorted by key, each run of one key summed into one,
/// appended to `out`: what a contraction of sparse entries leaves.
pub fn sum_runs<K: Copy + PartialEq>(sorted: impl IntoIterator<Item = (K, F128)>, out: &mut Vec<(K, F128)>) {
    for (k, v) in sorted {
        match out.last_mut() {
            Some(last) if last.0 == k => last.1 += v,
            _ => out.push((k, v)),
        }
    }
}

/// Close the row being read, refusing a column repeated in it.
/// A row table cut after its last nonempty row, which is what both
/// builders hold: rows past it read as zero ([`WeightedRows::span`]).
fn trim_rows(row_starts: &mut Vec<u32>) {
    while row_starts.len() > 1 && row_starts[row_starts.len() - 1] == row_starts[row_starts.len() - 2] {
        row_starts.pop();
    }
    row_starts.shrink_to_fit();
}

fn close(b: &mut RowsBuilder, row: &mut Vec<(u32, F128)>) -> Result<(), String> {
    if !row.is_sorted_by(|x, y| x.0 < y.0) {
        let mut cols: Vec<u32> = row.iter().map(|e| e.0).collect();
        cols.sort_unstable();
        if cols.windows(2).any(|p| p[0] == p[1]) {
            return Err("a column repeated within a row".into());
        }
    }
    b.push_row(row.drain(..));
    Ok(())
}

impl FoldMatrixProver for WeightedRows {
    fn nu_rows(&self) -> usize {
        self.nu_rows
    }
    fn nu_cols(&self) -> usize {
        self.nu_cols
    }
    fn apply(&self, w: &[F128]) -> Vec<F128> {
        let mut out = vec![F128::ZERO; 1usize << self.nu_rows];
        for (r, o) in out[..self.rows_held()].iter_mut().enumerate() {
            *o = self.row_dot(r, w);
        }
        out
    }
    fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
        let mut out = vec![F128::ZERO; 1usize << self.nu_cols];
        for (r, &wr) in w[..self.rows_held()].iter().enumerate() {
            if !wr.is_zero() {
                self.add_row(r, wr, &mut out);
            }
        }
        out
    }
    /// `eq(col)` at the columns read alone, a split table
    /// ([`SplitEq`](morps_field::split_eq::SplitEq)): nothing over the column cube.
    fn apply_eq(&self, col: &[F128]) -> Vec<F128> {
        let eq = morps_field::split_eq::SplitEq::new(col);
        let at: Vec<F128> = self.read.cols.iter().map(|&c| eq.at(c as usize)).collect();
        let mut out = vec![F128::ZERO; 1usize << self.nu_rows];
        for (r, o) in out[..self.rows_held()].iter_mut().enumerate() {
            *o = self.row_on_read(r, &at);
        }
        out
    }
}

/// A column is a scan of the rows for its entries: for a matrix whose
/// columns a lincheck reads rarely (a reference, or a child's matrix no
/// claim row names).
impl ColumnWeight for WeightedRows {
    fn column_weight(&self, rows: &RowWeight<'_>, c: usize) -> F128 {
        self.entries().filter(|e| e.1 == c).fold(F128::ZERO, |a, (r, _, v)| a + v * rows.at(r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`WeightedRows::from_csr`] is [`WeightedRows::from_walk`] over the
    /// file's entries, at both row encodings, and refuses a body past its
    /// matrix.
    #[test]
    fn a_csr_body_reads_as_its_walk() {
        let v = |x: u128| F128::from_u128(x);
        let sparse = vec![vec![(9, v(1)), (3, v(5))], vec![], vec![(0, v(7)), (64, v(5)), (130, v(1))]];
        let dense: Vec<Vec<(u32, F128)>> = (0..4).map(|r| vec![(r as u32 * 40, v(r as u128 + 1)), (200, v(3))]).collect();
        for rows in [sparse, dense] {
            let mut b = morps_cart::Builder::new();
            let rs = b.space("r", &[("r", 2)]).unwrap();
            let cs = b.space("c", &[("c", 8)]).unwrap();
            let body = b.csr(2, &rows);
            b.matrix("m", rs, cs, &[], body).unwrap();
            let bytes = morps_cart::AlignedBytes::from_slice(&b.build());
            let a = morps_cart::Artifact::parse(&bytes).unwrap();
            let m = a.matrix_named("m").unwrap();
            let mut walked = Vec::new();
            m.walk_local(|r, c, x| walked.push((r, c, x))).unwrap();
            let want = WeightedRows::from_walk(2, 8, |f| walked.into_iter().for_each(|(r, c, x)| f(r, c, x))).unwrap();
            assert_eq!(WeightedRows::from_csr(2, 8, m.csr().unwrap()), Ok(want));
            let past = |r: Result<WeightedRows, String>| matches!(r, Err(e) if e.starts_with("a row or column past"));
            assert!(past(WeightedRows::from_csr(1, 8, m.csr().unwrap())) && past(WeightedRows::from_csr(2, 7, m.csr().unwrap())));
        }
    }
}
