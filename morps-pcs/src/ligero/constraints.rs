//! The batch as the backend's one constraint source, with the rank-1 fast paths.

use crate::ligero::fast::residual_weight_fast;
use crate::ligero::protocol::{self, ConstraintSource};
use crate::ligero::twist::kappa_of;
use morps_cart::builtin::{dual_basis, packing_basis};
use morps_core::F128;
use morps_core::cs::Grid;
use morps_core::cs::{CellShape, Constraint, Folded};
use morps_core::sym::Arith;
use morps_field::F2Map;
use morps_field::PACKING;
use morps_field::ZipEq;

/// The batch as the backend's one constraint source: the rank-1 fast paths
/// key on `rank1.is_some()`, the sparse cells stream as they are, and the
/// parts add.
pub(crate) struct Constraints<'a, V = F128> {
    cs: &'a [Constraint<V>],
    /// Per constraint, its rank-1 term's `(row weights, column weights)`
    /// tables ([`Grid::rank1_tables`]), `None` without one.
    eq: Vec<Option<(Vec<F128>, Vec<F128>)>>,
    /// Per constraint, its sparse cells as `(row, column)` of the box,
    /// [`Grid::cell`] of a named cell's flat index.
    cells: Vec<Vec<(usize, usize)>>,
    /// Per constraint, each field tensor's block as `(row, first column)`
    /// ([`FieldTensor`](morps_core::cs::FieldTensor)), checked to be an
    /// aligned run of one row.
    tensors: Vec<Vec<(usize, usize)>>,
    /// The prover's folds of rank-1 terms ([`Folded`], checked by
    /// [`Constraints::with_folded`]); a rank-1 term with none is read
    /// off the committed cells.
    folded: &'a [Folded<'a>],
    /// log₂ of the box column cube: what a claim's point is over and what a
    /// named cell's flat index strides by.
    cbits: usize,
    /// The grid's `P`-rows: the rows a bit-weighted species may touch.
    p_rows: usize,
}

impl<'a, V: Arith> Constraints<'a, V> {
    /// A constraint value as a field element. Every path here runs on concrete
    /// data; a value with no public reading is a caller mistake.
    fn f(v: &V) -> F128 {
        v.public().expect("constraint values are field elements on this path")
    }

    /// Validate the batch against the grid ([`Constraint::fits`], and
    /// Ligero's own refusal of a field tensor that leaves a box row) and
    /// precompute the rank-1 eq tables. Every shape error a constraint can
    /// have is caught here; the prover `expect`s it.
    pub(crate) fn new(grid: &Grid, cs: &'a [Constraint<V>]) -> Result<Self, String> {
        let cbits = grid.log_wit_cols;
        let n_cells = grid.rows() << cbits;
        let mut eq = Vec::with_capacity(cs.len());
        let mut cells = Vec::with_capacity(cs.len());
        let mut tensors = Vec::with_capacity(cs.len());
        for c in cs {
            // **A field tensor's block** ([`FieldTensor`](morps_core::cs::FieldTensor)):
            // `2^k` cells of one row, aligned — the shape S7's closed form
            // reads — and none of them a mask cell.
            let mut blocks = Vec::with_capacity(c.tensors.len());
            for t in &c.tensors {
                let len = 1usize << t.point.len();
                let (row, col) = grid.cell(t.first);
                let aligned = t.first.is_multiple_of(len) && col + len <= 1usize << cbits && t.first + len <= n_cells;
                if !aligned {
                    return Err(format!(
                        "a field tensor over 2^{} cells from cell {} is not an aligned run of committed columns in one row",
                        t.point.len(),
                        t.first
                    ));
                }
                blocks.push((row, col));
            }
            tensors.push(blocks);
            c.fits(grid)?;
            cells.push(c.cells.iter().map(|(idx, _, _)| grid.cell(*idx)).collect());
            eq.push(c.rank1.as_ref().map(|r1| {
                let point: Vec<F128> = r1.point.iter().map(Self::f).collect();
                grid.rank1_tables(&point)
            }));
        }
        Ok(Self { cs, eq, cells, tensors, folded: &[], cbits, p_rows: grid.p_rows })
    }

    /// Attach the prover's folds ([`Folded`]): each names a constraint with a
    /// rank-1 term, at most once, and carries `w` slots.
    pub(crate) fn with_folded(mut self, folded: &'a [Folded<'a>]) -> Result<Self, String> {
        for (k, f) in folded.iter().enumerate() {
            if self.cs.get(f.at).is_none_or(|c| c.rank1.is_none()) {
                return Err(format!("a fold names constraint {}, which has no rank-1 term", f.at));
            }
            if f.residual.len() != PACKING {
                return Err(format!("a fold has {} slots, not {PACKING}", f.residual.len()));
            }
            if folded[..k].iter().any(|g| g.at == f.at) {
                return Err(format!("constraint {} is folded twice", f.at));
            }
        }
        self.folded = folded;
        Ok(self)
    }

    /// Move the batch, built over the logical grid (the box's `P`-rows, then the
    /// `L`-rows), onto the physical rows `grid` commits (its first
    /// `committed` `P`-rows, `docs/zk-lincheck.md` §1). An unboxed grid
    /// returns the batch untouched.
    ///
    /// A named cell's row goes through `ρ` (kept below the committed `P`-rows,
    /// shifted down by the virtual count on an `L`-row, refused on a virtual
    /// row); a rank-1 row table stops at the committed `P`-rows (the virtual
    /// rows are zero, which `Pcs::commit` enforces); the `P`-row bound becomes
    /// the committed one. `new`'s checks carry over, `ρ` being order-preserving.
    pub(crate) fn with_row_map(mut self, grid: &Grid) -> Result<Self, String> {
        let (box_rows, kept) = (grid.p_rows, grid.committed);
        if kept == box_rows {
            return Ok(self);
        }
        debug_assert_eq!(self.p_rows, box_rows, "the grid's P-rows are the box's");
        for (i, cells) in self.cells.iter_mut().enumerate() {
            for (k, (row, _)) in cells.iter_mut().enumerate() {
                if *row < kept {
                    continue;
                }
                if *row < box_rows {
                    return Err(format!(
                        "constraint {i}'s cell {} is on virtual row {row}: the box's rows \
                         past the {kept} committed P-rows are zeros no committed row carries \
                         (docs/zk-lincheck.md §1, the box is virtual)",
                        self.cs[i].cells[k].0
                    ));
                }
                *row -= box_rows - kept;
            }
        }
        // A field tensor's row moves as a named cell's does.
        for (i, blocks) in self.tensors.iter_mut().enumerate() {
            for (row, _) in blocks.iter_mut() {
                if *row < kept {
                    continue;
                }
                if *row < box_rows {
                    return Err(format!("constraint {i}'s field tensor is on virtual row {row} (docs/zk-lincheck.md §1, the box is virtual)"));
                }
                *row -= box_rows - kept;
            }
        }
        for (rows, _) in self.eq.iter_mut().flatten() {
            rows.truncate(kept);
        }
        self.p_rows = kept;
        Ok(self)
    }

    /// Constraint `i`'s sparse cells as `(row, column)`, in
    /// [`Constraint::cells`] order.
    pub(crate) fn cell_at(&self, i: usize, k: usize) -> (usize, usize) {
        self.cells[i][k]
    }

    /// The rank-1 term's weight vector, when constraint `i` has one.
    fn weights(&self, i: usize) -> Vec<F128> {
        self.cs[i].rank1.as_ref().expect("checked by eq[i]").weights.iter().map(Self::f).collect()
    }

    /// Constraint `i`'s sparse cells' contribution to the orbit values, the
    /// dense way.
    fn cells_orbit(&self, i: usize, pow: F128, get_f: &mut dyn FnMut(usize, usize) -> F128, t: &mut [F128]) {
        // Field cells have no bit form and no orbit weights at all
        // (`CellShape::Field`).
        for (k, (_, shape, coeff)) in self.cs[i].cells.iter().enumerate().filter(|(_, (_, s, _))| !s.is_field()) {
            let mut w = shape.weights(Self::f(coeff));
            for wu in w.iter_mut() {
                *wu *= pow;
            }
            let a = kappa_of(&w);
            let (row, col) = self.cell_at(i, k);
            let f = get_f(row, col);
            for (tk, ak) in t.iter_mut().zip_eq(a.iter()) {
                *tk += f * *ak;
            }
        }
    }

    /// The witness-sized pass `F_g = Σ_cells bit_g(pow·a)·f` over the rank-1
    /// term's cells, for a term the prover did not fold ([`Folded`]).
    fn f_acc_from_cells(&self, eq_rows: &[F128], eq_cols: &[F128], pow: F128, get_f: &mut dyn FnMut(usize, usize) -> F128) -> Vec<F128> {
        use rayon::prelude::*;
        // `F` is indexed by the **`L` basis**, not by the packing slot:
        // it scatters the bits of the eq scalar `pow·a ∈ L`, of which
        // there are 128
        // (`ligero::fast::f_acc_from_residual`, which this is the
        // rebuild of, and `docs/packing-field.md` §3).
        let dim = morps_field::PACKING;
        let wit_cols = eq_cols.len();
        // The sink interface is serial; gather the cell values first
        // (cheap reads), then run the heavy pass in parallel.
        let mut fs = vec![F128::ZERO; eq_rows.len() * wit_cols];
        for (x, row) in fs.chunks_mut(wit_cols).enumerate() {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = get_f(x, c);
            }
        }
        // Accumulate per block of rows and `collect`, rather than reduce over
        // the rows themselves. A rayon reduce makes the accumulator the value
        // every split level returns, and this one is a 2 KiB slot vector:
        // the join plumbing copies it through a dozen frames per level, and a
        // worker that nests stolen jobs while waiting on a latch can run a
        // 2 MiB stack out. The row count is the witness height, so the split
        // depth is otherwise unbounded. `collect` carries only a slice handle,
        // and blocking to 4x the thread count caps the depth.
        let tasks = rayon::current_num_threads() * 4;
        let rows_per_block = eq_rows.len().div_ceil(tasks.max(1)).max(64);
        let blocks: Vec<Vec<F128>> = fs
            .par_chunks(rows_per_block * wit_cols)
            .zip_eq(eq_rows.par_chunks(rows_per_block))
            .map(|(fs_block, ex_block)| {
                // **By bytes**: `f` lands in bucket `[m][byte m of the
                // scalar]` for each of its 16 bytes — sixteen additions a
                // cell where scattering into every set bit is about
                // sixty-four — and a bucket's sum goes to each bit its
                // byte has set once the block is done.
                let mut buckets = vec![[F128::ZERO; 256]; dim / 8];
                for (f_row, &ex) in fs_block.chunks(wit_cols).zip_eq(ex_block) {
                    let exp = pow * ex;
                    for (&ec, &f) in eq_cols.iter().zip_eq(f_row) {
                        let bytes = (exp * ec).to_le_bytes();
                        for (bucket, &x) in buckets.iter_mut().zip_eq(&bytes) {
                            bucket[x as usize] += f;
                        }
                    }
                }
                let mut acc = vec![F128::ZERO; dim];
                for (m, bucket) in buckets.iter().enumerate() {
                    for (x, &v) in bucket.iter().enumerate().skip(1) {
                        let mut bits = x;
                        while bits != 0 {
                            acc[8 * m + bits.trailing_zeros() as usize] += v;
                            bits &= bits - 1;
                        }
                    }
                }
                acc
            })
            .collect();
        let mut f_acc = vec![F128::ZERO; dim];
        for block in &blocks {
            for (ax, bx) in f_acc.iter_mut().zip_eq(block) {
                *ax += *bx;
            }
        }
        f_acc
    }

    /// The rank-1 term's structure as one byte-sliced map: with
    /// `G_g = Σ_u Λ′(w_u·x^g)·β_u^∨`, cell `(x, c)`'s residual weight is
    /// `Σ_g bit_g(pow·a)·G_g`, one [`F2Map`] application to the cell's
    /// scalar. Built from `w` `eq_map` applications, independent of the grid's
    /// size.
    fn rank1_gmap(&self, i: usize, eq_map: &F2Map) -> F2Map {
        // **`u` is a packing slot, `g` is an `L`-basis index**, both
        // under 128 (`docs/packing-field.md` §3).
        let dual = dual_basis();
        let x_gen = packing_basis(1);
        let mut g_imgs = vec![F128::ZERO; PACKING];
        for (u, &wu) in self.weights(i).iter().enumerate() {
            let mut p = wu;
            for gg in g_imgs.iter_mut() {
                if !p.is_zero() {
                    let lam = eq_map.apply(p.to_u128());
                    if !lam.is_zero() {
                        *gg += dual[u] * lam;
                    }
                }
                p *= x_gen;
            }
        }
        F2Map::new(&g_imgs)
    }

    /// Constraint `i`'s sparse cells' residual weights, the dense way.
    fn cells_residual(&self, i: usize, pow: F128, eq_map: &F2Map, sink: &mut dyn FnMut(usize, usize, F128)) {
        // Field cells' residual weight is the coefficient itself and is
        // added by `for_each_field_weight_scaled`'s stream; this is the
        // bit-weighted one and skips them.
        for (k, (_, shape, coeff)) in self.cs[i].cells.iter().enumerate().filter(|(_, (_, s, _))| !s.is_field()) {
            let mut w = shape.weights(Self::f(coeff));
            for wu in w.iter_mut() {
                *wu *= pow;
            }
            let (row, col) = self.cell_at(i, k);
            sink(row, col, residual_weight_fast(eq_map, &w));
        }
    }
}

impl<V: Arith> ConstraintSource<V> for Constraints<'_, V> {
    fn len(&self) -> usize {
        self.cs.len()
    }
    fn value(&self, i: usize) -> V {
        self.cs[i].value.clone()
    }
    fn for_each_weight(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[F128])) {
        // **Isolation by alphabet**, at the one place this source
        // produces bit weights (`docs/packing-field.md` §2): the rank-1
        // row table stops at the `P`-rows by construction, and a
        // bit-weighted cell on an `L`-row was refused in
        // [`Constraints::new`]. Asserted rather than trusted, because a
        // future species could stream past either.
        let p_rows = self.p_rows;
        let sink = &mut |r: usize, c: usize, w: &[F128]| {
            debug_assert!(r < p_rows, "bit weight on L-row {r} (isolation by alphabet)");
            sink(r, c, w)
        };
        // The rank-1 term: cell `(x, c)` takes `eq_row(x)·eq_col(c)·w`.
        if let Some((rows, cols)) = &self.eq[i] {
            let w = self.weights(i);
            let mut ws = vec![F128::ZERO; PACKING];
            for (x, &ex) in rows.iter().enumerate() {
                for (c, &ec) in cols.iter().enumerate() {
                    let s = ex * ec;
                    for (wu, wi) in ws.iter_mut().zip_eq(w.iter()) {
                        *wu = s * *wi;
                    }
                    sink(x, c, &ws);
                }
            }
        }
        // The sparse term, as given. Field cells have no slot weights
        // and are not this stream's to report (`CellShape::Field`).
        for (k, (_, shape, coeff)) in self.cs[i].cells.iter().enumerate().filter(|(_, (_, s, _))| !s.is_field()) {
            let (row, col) = self.cell_at(i, k);
            sink(row, col, &shape.weights(Self::f(coeff)));
        }
    }

    /// The field cells, as `(row, col, coefficient)`, the coefficient in `V`
    /// as the constraint carries it (the verifier's field species is domain
    /// arithmetic).
    fn for_each_field_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, V)) {
        for (k, (_, _, coeff)) in self.cs[i].cells.iter().enumerate().filter(|(_, (_, s, _))| *s == CellShape::Field) {
            let (row, col) = self.cell_at(i, k);
            sink(row, col, coeff.clone());
        }
    }

    /// The field tensors, as `(row, first committed column, point,
    /// coefficient)`, in the value ring.
    fn for_each_field_tensor(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[V], V)) {
        for (t, &(row, col)) in self.cs[i].tensors.iter().zip_eq(&self.tensors[i]) {
            sink(row, col, &t.point, t.coeff.clone());
        }
    }

    /// The row cells, as `(row, col, coefficient)`, which the verifier
    /// contracts through `pcs.p_hat` ([`CellShape::Row`]).
    fn for_each_row_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, V)) {
        for (k, (_, _, coeff)) in self.cs[i].cells.iter().enumerate().filter(|(_, (_, s, _))| *s == CellShape::Row) {
            let (row, col) = self.cell_at(i, k);
            sink(row, col, coeff.clone());
        }
    }

    /// Rank-1 orbit accumulation: `t_i = κ_i[w]·Σ_g (x^g)^{2^i}·F_g` with
    /// `F_g = Σ_cells bit_g(a)·f`, `a = pow·eq_row·eq_col`; one XOR-only pass
    /// then a constant multiply (`ligero::fast::orbit_from_f_acc`). For a
    /// [`Folded`] term, pass 1 is a bit transpose plus one F₂ matmul for the
    /// batching power (`fast::f_acc_from_residual`, `docs/zk-lincheck.md` §3);
    /// the two routes are pinned bit-identical by
    /// `morps-pcs/tests/residual_port.rs`. The sparse cells take the dense route
    /// and add.
    fn accumulate_orbit(&self, i: usize, pow: F128, get_f: &mut dyn FnMut(usize, usize) -> F128, t: &mut [F128]) {
        self.cells_orbit(i, pow, get_f, t);
        let Some((eq_rows, eq_cols)) = &self.eq[i] else {
            return;
        };
        // Pass 1: a supplied fold is `F` transposed, a 128-row bit
        // transpose; otherwise the pass over the cells.
        let f_acc = match self.folded.iter().find(|f| f.at == i) {
            Some(f) => crate::ligero::fast::f_acc_from_residual(f.residual, pow),
            None => self.f_acc_from_cells(eq_rows, eq_cols, pow, get_f),
        };
        // Pass 2: the slot vector's `κ_i[w]` against the `F_g` twisted by
        // the packing basis's orbit — `w²` multiplications by
        // constants, no witness in sight.
        let w = self.weights(i);
        let contrib = crate::ligero::fast::orbit_from_f_acc(&f_acc, &crate::ligero::twist::kappa_of(&w));
        for (tk, ck) in t.iter_mut().zip_eq(contrib) {
            *tk += ck;
        }
    }

    /// Rank-1 residual weights: each cell's `W′ = Σ_g bit_g(pow·a)·G_g` is one
    /// byte-sliced map application. The sparse cells take the dense route and
    /// add. Bit-weighted only: [`ConstraintSource::for_each_residual_weight`]
    /// adds the field cells on top.
    fn for_each_bit_residual_weight(&self, i: usize, pow: F128, eq_map: &F2Map, sink: &mut dyn FnMut(usize, usize, F128)) {
        self.cells_residual(i, pow, eq_map, sink);
        let Some((eq_rows, eq_cols)) = &self.eq[i] else {
            return;
        };
        let gmap = self.rank1_gmap(i, eq_map);
        // Compute all cell weights in parallel, then stream them through
        // the (serial) sink.
        use rayon::prelude::*;
        let wit_cols = eq_cols.len();
        let mut vals = vec![F128::ZERO; eq_rows.len() * wit_cols];
        vals.par_chunks_mut(wit_cols).zip_eq(eq_rows.par_iter()).for_each(|(row, &ex)| {
            let exp = pow * ex;
            for (slot, &ec) in row.iter_mut().zip_eq(eq_cols.iter()) {
                *slot = gmap.apply((exp * ec).to_u128());
            }
        });
        for (x, row) in vals.chunks(wit_cols).enumerate() {
            for (c, &wp) in row.iter().enumerate() {
                sink(x, c, wp);
            }
        }
    }

    /// The prover's fused residual-weight pass: the values of
    /// [`Self::for_each_residual_weight`], written straight down the table's
    /// columns (this source has no orbit cell, so `eq` goes unread).
    ///
    /// Column `c` of the rank-1 term is `pow·eq_cols[c]` times the row table, so
    /// each column is written in order and columns run in parallel.
    /// Bit-identical to the stream (the per-cell scalar is the same product,
    /// reassociated, and the XORs reorder):
    /// `fused_residual_table_matches_the_two_pass_form`.
    fn add_residual_weights(&self, i: usize, pow: F128, _eq: &[F128], eq_map: &F2Map, tab: &mut protocol::ResidualTable<'_>) {
        self.cells_residual(i, pow, eq_map, &mut |r, c, w| tab.add_bit(r, c, w));
        self.for_each_field_weight_scaled(i, pow, &mut |r, c, g| tab.add(r, c, g));
        let Some((eq_rows, eq_cols)) = &self.eq[i] else {
            return;
        };
        let gmap = self.rank1_gmap(i, eq_map);
        use rayon::prelude::*;
        let cube = tab.cube();
        tab.columns_mut(eq_cols.len()).par_chunks_mut(cube).zip_eq(eq_cols.par_iter()).for_each(|(col, &ec)| {
            let pc = pow * ec;
            // Pairing the column's prefix with the (truncated) row
            // table leaves the ghost rows past `eq_rows.len()` untouched — zero, as
            // the sumcheck's zero-extension requires.
            // `eq_rows` stops at the `P`-rows, so the tensor writes
            // nowhere else (`docs/packing-field.md` §2).
            for (slot, &ex) in col[..eq_rows.len()].iter_mut().zip_eq(eq_rows.iter()) {
                *slot += gmap.apply((pc * ex).to_u128());
            }
        });
    }

    /// The values in the order the leaf reads them: the rank-1 term's point and
    /// its `w` slot weights when there is one, then one coefficient per cell in
    /// `for_each_weight`'s cell order.
    fn values(&self, i: usize) -> Vec<V> {
        let c = &self.cs[i];
        let mut out = Vec::new();
        if let Some(r1) = &c.rank1 {
            out.extend(r1.point.iter().cloned());
            out.extend(r1.weights.iter().cloned());
        }
        out.extend(c.cells.iter().map(|(_, _, a)| a.clone()));
        out
    }

    /// The rank-1 geometry, read off the batch rather than off a point in a
    /// domain, the row table truncated to the committed rows. Bit-weighted
    /// cells beside it are separate species (`docs/zk-lincheck.md` §7.3, S1
    /// and S3).
    fn rank_one(&self, i: usize) -> Option<protocol::RankOneGeometry> {
        let (rows, cols) = self.eq[i].as_ref()?;
        let n_pt = self.cs[i].rank1.as_ref()?.point.len();
        let cbits = self.cbits;
        Some(protocol::RankOneGeometry { n_row_vars: n_pt - cbits, n_col_vars: cbits, n_rows: rows.len(), n_cols: cols.len() })
    }

    /// The bit-weighted sparse cells, with their fixed vectors and the position
    /// of each coefficient in [`ConstraintSource::values`] (field cells take
    /// positions there too, and are skipped here).
    fn for_each_bit_cell(&self, i: usize, sink: &mut dyn FnMut(usize, usize, &[F128], Option<usize>)) {
        let base = self.cs[i].rank1.as_ref().map_or(0, |r| r.point.len() + r.weights.len());
        for (k, (_, shape, _)) in self.cs[i].cells.iter().enumerate() {
            if shape.is_field() {
                continue;
            }
            // The shape's own vector: the coefficient rides separately,
            // so this is `weights(1)`.
            let w = shape.weights(F128::ONE);
            let (row, col) = self.cell_at(i, k);
            sink(row, col, &w, Some(base + k));
        }
    }
}
